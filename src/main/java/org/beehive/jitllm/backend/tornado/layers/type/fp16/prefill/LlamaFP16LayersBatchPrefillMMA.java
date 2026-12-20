/*
 * Copyright (c) 2024-2026, APT Group, Department of Computer Science,
 * The University of Manchester.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 */
package org.beehive.jitllm.backend.tornado.layers.type.fp16.prefill;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.IntStream;
import org.beehive.jitllm.backend.tornado.TornadoVMMasterPlanBatchPrefillDecode;
import org.beehive.jitllm.backend.tornado.kernels.Qwen3PagedKvKernels;
import org.beehive.jitllm.backend.tornado.kernels.TransformerBatchPrefillKernels;
import org.beehive.jitllm.backend.tornado.kernels.TransformerPagedKvBatchPrefillKernels;
import org.beehive.jitllm.backend.tornado.layers.BatchPrefillTransformerLayerTaskGraphs;
import org.beehive.jitllm.backend.tornado.layers.GraphNames;
import org.beehive.jitllm.backend.tornado.layers.LlamaPrefillRegions;
import org.beehive.jitllm.backend.tornado.layers.PrefillFamily;
import org.beehive.jitllm.backend.tornado.layers.TensorCoreBatchAttention;
import org.beehive.jitllm.backend.tornado.memory.BatchPrefillWorkspace;
import org.beehive.jitllm.backend.tornado.ops.Implementation;
import org.beehive.jitllm.backend.tornado.ops.Implementations;
import org.beehive.jitllm.backend.tornado.ops.Operands;
import org.beehive.jitllm.backend.tornado.ops.Region;
import org.beehive.jitllm.backend.tornado.ops.Target;
import org.beehive.jitllm.backend.tornado.ops.WorkPlan;
import org.beehive.jitllm.backend.tornado.plan.UnifiedMemoryWeights;
import org.beehive.jitllm.backend.tornado.scheduling.WorkerGridFactory;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.inference.weights.tornado.TornadoWeights;
import org.beehive.jitllm.model.Configuration;
import org.beehive.jitllm.program.op.Operation;
import org.beehive.jitllm.runtime.backend.DeviceCapabilities;
import org.beehive.jitllm.runtime.backend.DeviceCapability;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.beehive.jitllm.runtime.tensor.DataType;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.ImmutableTaskGraph;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.WorkerGrid;
import uk.ac.manchester.tornado.api.WorkerGrid1D;
import uk.ac.manchester.tornado.api.WorkerGrid2D;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;

/**
 * Batched-prefill transformer-layer TaskGraphs for the unified batched prefill-decode plan ({@link
 * TornadoVMMasterPlanBatchPrefillDecode}).
 *
 * <p>One {@link ImmutableTaskGraph} per transformer layer, each processing {@code batchSize} tokens
 * simultaneously via {@link TransformerBatchPrefillKernels}.
 *
 * <p>Tensor-core layer pipeline (12 tasks, all GEMMs on MMA):
 *
 * <pre>
 *   batch_attn_rms        parallel RMS square-sum reduction (256 thr/token)
 *   batch_attn_rms_apply  RMS apply + FP16 quantize → wrapXbFP16Batch
 *   qkvProj               ONE fused MMA GEMM → packed qkvResultBatch [q|k|v]
 *   batch_rope_kv         RoPE over the packed buffer + KV cache write
 *   batch_attention       flash attention (register-partitioned P·V) → attnOutFP16
 *   woProj                MMA GEMM → woOut
 *   batch_ffn_rms         parallel RMS reduce FUSED with x += woOut
 *   batch_ffn_rms_apply   RMS apply + FP16 quantize → normedXFFNFP16
 *   gateUpProj            ONE fused MMA GEMM → packed gateUpResultBatch [gate|up]
 *   swiglu                SiLU(gate)*up over packed buffer → wrapHbFP16Batch
 *   w2Proj                MMA GEMM → w2Out
 *   w2Resid               x += w2Out
 * </pre>
 *
 * <p>KV cache ({@code wrapKeyCache}, {@code wrapValueCache}) is persisted on device after every
 * layer so the subsequent single-token decode layers can consume it.
 */
public class LlamaFP16LayersBatchPrefillMMA implements BatchPrefillTransformerLayerTaskGraphs {

    @Override
    public String describeProjections() {
        return "FP16 tensor-core MMA";
    }

    @Override
    public String describeNativeLibraries() {
        return plan.libraries();
    }

    // Local size for the parallel RMS reductions (one workgroup per token).
    static final int RMS_LOCAL_SIZE = 256;

    protected final State state;
    private final boolean packedHalf2Attention;
    protected final TornadoWeights weights;
    protected final Configuration config;
    protected final KernelContext context;
    protected final PrefillFamily family;
    protected final int batchSize;
    // GEMM M dimension rounded up to whole 128-row tiles (BM). The GEMM-adjacent
    // buffers in State are allocated at this padded size; rows >= batchSize are
    // computed but never consumed. All non-GEMM kernels use the true batchSize.
    protected final int paddedBatch;
    private final List<ImmutableTaskGraph> layerITGs;
    private String lastLayerTaskGraphID;

    /**
     * The layers {@code [firstLayer, endLayer)} this stack builds: all of them, or one pipeline
     * stage's. A stage's key/value cache holds only its own layers, so they address it from 0.
     */
    private final int firstLayer;

    private final int endLayer;

    /** The attention as tensor-core GEMMs, or null for the flash-attention kernel. */
    private final TensorCoreBatchAttention tcAttention;

    /**
     * Each layer's operations, split where a family runs tasks of its own ({@link
     * LlamaPrefillRegions}).
     */
    private final List<LlamaPrefillRegions.Layer> regions;

    /** Each layer's {@link #familyOperations}, run by {@link #emitFamilyOperations}. */
    private final List<Region> familyRegions;

    /**
     * Runs those operations: the projections on cuBLAS or on the JIT GEMMs ({@link #candidates}).
     */
    private final WorkPlan plan;

    /** The workspace buffers behind the activation names the operations use. */
    private final Operands operands;

    /**
     * The batched-prefill graphs only run on the CUDA backend (tensor-core gated), which is the
     * same backend the FP16 KV cache path targets.
     */
    private boolean useFp16KVCache() {
        return state.usesFp16KeyValueCache();
    }

    /** What these layers allocate for one session at {@code batchSize}; see the constructor. */
    public static BatchPrefillWorkspace workspace(
            Configuration config, int batchSize, ExecutionPolicy policy, boolean fp16Cache) {
        int padded = (batchSize + 127) & ~127;
        int qDim = config.numberOfHeads() * config.headSize();
        long attention =
                TensorCoreBatchAttention.applies(fp16Cache, padded, config.headSize())
                        ? TensorCoreBatchAttention.bytes(
                                qDim,
                                config.kvDim(),
                                config.headSize(),
                                config.numberOfHeads(),
                                padded,
                                config.contextLength())
                        : 0;
        // Asked on a tensor-core device only (TensorCoreSupport.isTensorCoreCapableBackend), so
        // the projections are planned for one.
        return WorkPlan.needs(
                        LlamaPrefillRegions.all(
                                LlamaPrefillRegions.of(
                                        config,
                                        batchSize,
                                        padded,
                                        false,
                                        true,
                                        (role, layer) -> DataType.F16)),
                        Implementations.f16TensorCorePrefill(),
                        new Target(policy, DeviceCapabilities.of(DeviceCapability.TENSOR_CORE_MMA)))
                .plus(attention);
    }

    public LlamaFP16LayersBatchPrefillMMA(
            State state, TornadoWeights weights, Configuration config, int batchSize) {
        this(state, weights, config, batchSize, 0, config.numberOfLayers());
    }

    /**
     * The layers {@code [firstLayer, endLayer)} only: one stage of a model split across devices.
     */
    public LlamaFP16LayersBatchPrefillMMA(
            State state,
            TornadoWeights weights,
            Configuration config,
            int batchSize,
            int firstLayer,
            int endLayer) {
        if (firstLayer < 0 || endLayer > config.numberOfLayers() || firstLayer >= endLayer) {
            throw new IllegalArgumentException(
                    "layer range [" + firstLayer + ", " + endLayer + ") outside the model");
        }
        this.firstLayer = firstLayer;
        this.endLayer = endLayer;
        this.state = state;
        this.family = PrefillFamily.of(state);
        // The narrow family takes its primary's context, attention and projections.
        LlamaFP16LayersBatchPrefillMMA primary =
                family.primary(LlamaFP16LayersBatchPrefillMMA.class);
        this.context = primary != null ? primary.context : new KernelContext();
        // Resolved once from the session's policy, not read from a class constant.
        this.packedHalf2Attention = state.executionPolicy().packedHalf2Attention();
        this.weights = weights;
        this.config = config;
        this.batchSize = batchSize;
        this.paddedBatch = (batchSize + 127) & ~127;
        if (batchSize % 128 != 0
                && (Boolean.getBoolean("jitllm.verbose")
                        || Boolean.getBoolean("jitllm.EnableTimingForTornadoVMInit"))) {
            System.err.printf(
                    "[jitllm] prefill batch %d padded to %d for tensor-core tiles; "
                            + "GEMM efficiency is %d/%d — use a multiple of 128 for best throughput.%n",
                    batchSize, paddedBatch, batchSize, paddedBatch);
        }
        int qDim = config.numberOfHeads() * config.headSize();
        this.tcAttention =
                TensorCoreBatchAttention.applies(useFp16KVCache(), paddedBatch, config.headSize())
                        ? primary != null
                                ? primary.tcAttention.narrowed(paddedBatch)
                                : new TensorCoreBatchAttention(
                                        state,
                                        qDim,
                                        config.kvDim(),
                                        config.headSize(),
                                        config.numberOfHeads(),
                                        config.kvMul(),
                                        paddedBatch,
                                        config.contextLength())
                        : null;
        this.regions =
                LlamaPrefillRegions.of(
                        config,
                        batchSize,
                        paddedBatch,
                        fusedProjections(),
                        true,
                        (role, layer) -> weights.tensor(role, layer).dataType());
        this.familyRegions = new ArrayList<>(config.numberOfLayers());
        for (int i = 0; i < config.numberOfLayers(); i++) {
            familyRegions.add(new Region(i, "family", batchSize, familyOperations(i)));
        }
        List<Region> all = new ArrayList<>(LlamaPrefillRegions.all(regions));
        familyRegions.stream().filter(r -> !r.ops().isEmpty()).forEach(all::add);
        this.plan =
                WorkPlan.of(
                        primary != null ? primary.plan : null,
                        all,
                        candidates(),
                        Target.of(state.executionPolicy()),
                        context,
                        state.workspace.prepacking);
        Map<String, Object> activations =
                new HashMap<>(
                        Map.ofEntries(
                                Map.entry("x", state.workspace.wrapXBatch),
                                Map.entry("attnIn", state.workspace.wrapXbFP16Batch),
                                Map.entry("attnIn.scale", state.workspace.attnScaleBatch),
                                Map.entry("q", state.workspace.qkvResultBatch),
                                Map.entry("k", state.workspace.qkvResultBatch),
                                Map.entry("v", state.workspace.qkvResultBatch),
                                Map.entry("qkv", state.workspace.qkvResultBatch),
                                Map.entry("attn", state.workspace.attnOutFP16),
                                Map.entry("o", state.workspace.woOut),
                                Map.entry("ffnIn", state.workspace.normedXFFNFP16),
                                Map.entry("ffnIn.scale", state.workspace.ffnScaleBatch),
                                Map.entry("gate", state.workspace.gateUpResultBatch),
                                Map.entry("up", state.workspace.gateUpResultBatch),
                                Map.entry("gateUp", state.workspace.gateUpResultBatch),
                                Map.entry("hidden", state.workspace.wrapHbFP16Batch),
                                Map.entry("down", state.workspace.w2Out)));
        activations.putAll(familyActivations());
        this.operands = Operands.of(activations, weights::tensor, all);
        this.layerITGs =
                IntStream.range(firstLayer, endLayer)
                        .mapToObj(this::createBatchPrefillLayerTaskGraph)
                        .map(TaskGraph::snapshot)
                        .toList();
    }

    // @formatter:off
    private TaskGraph createBatchPrefillLayerTaskGraph(int layerIndex) {
        String graphName = GraphNames.batchPrefillLayer(layerIndex);
        if (layerIndex == endLayer - 1) lastLayerTaskGraphID = graphName;

        TaskGraph batchPrefillLayer = family.taskGraph(graphName);

        Object keyCache =
                useFp16KVCache() ? state.workspace.wrapKeyCacheFP16 : state.workspace.wrapKeyCache;
        Object valueCache =
                useFp16KVCache()
                        ? state.workspace.wrapValueCacheFP16
                        : state.workspace.wrapValueCache;

        // ── Data Transfers ─────────────────────────────────────────────────────
        if (layerIndex == firstLayer) {
            // batchStartPosHolder is set by host before each chunk → EVERY_EXECUTION
            batchPrefillLayer.transferToDevice(
                    DataTransferMode.EVERY_EXECUTION, state.workspace.batchStartPosHolder);
            // Allocate persistent GPU-side intermediates once
            batchPrefillLayer.transferToDevice(
                    DataTransferMode.FIRST_EXECUTION,
                    context,
                    state.workspace.attnScaleBatch,
                    state.workspace.ffnScaleBatch,
                    state.workspace.wrapXbFP16Batch,
                    state.workspace.qkvResultBatch,
                    keyCache,
                    valueCache,
                    state.workspace.normedXFFNFP16,
                    state.workspace.gateUpResultBatch,
                    state.workspace.attnOutFP16,
                    state.workspace.woOut,
                    state.workspace.wrapHbFP16Batch,
                    state.workspace.w2Out);
            batchPrefillLayer.transferToDevice(DataTransferMode.FIRST_EXECUTION, plan.buffers());
            if (tcAttention != null) {
                batchPrefillLayer.transferToDevice(
                        DataTransferMode.FIRST_EXECUTION, tcAttention.buffers());
            }
            // wrapXBatch produced by the prefillActivation graph and persists in device memory
            // to consume it from there we should use the explicit uniqueTaskGraph name
            // the no-arg form would use current graph name, which causes NPE without CUDA Graphs
            batchPrefillLayer.consumeFromDevice(
                    GraphNames.PREFILL_ACTIVATION, state.workspace.wrapXBatch);
        } else {
            // for the same reasons as above, we should use the explicit uniqueTaskGraph name to
            // consume
            String pred = family.batchPrefillLayer(layerIndex - 1);
            batchPrefillLayer.consumeFromDevice(
                    pred,
                    context,
                    state.workspace.wrapXBatch,
                    state.workspace.batchStartPosHolder,
                    state.workspace.attnScaleBatch,
                    state.workspace.ffnScaleBatch,
                    state.workspace.wrapXbFP16Batch,
                    state.workspace.qkvResultBatch,
                    keyCache,
                    valueCache,
                    state.workspace.normedXFFNFP16,
                    state.workspace.gateUpResultBatch,
                    state.workspace.attnOutFP16,
                    state.workspace.woOut,
                    state.workspace.wrapHbFP16Batch,
                    state.workspace.w2Out);
            batchPrefillLayer.consumeFromDevice(pred, plan.buffers());
            if (tcAttention != null) {
                batchPrefillLayer.consumeFromDevice(pred, tcAttention.buffers());
            }
        }

        if (layerIndex == firstLayer) {
            // EVERY_EXECUTION, not once: acquiring or releasing a lease rewrites the table,
            // and a stale block index is still a valid index, so a table uploaded once leaves
            // the kernels reading a mapping that no longer exists, silently.
            batchPrefillLayer.transferToDevice(
                    DataTransferMode.EVERY_EXECUTION, state.workspace.wrapBlockTable);
        } else {
            batchPrefillLayer.consumeFromDevice(
                    family.batchPrefillLayer(layerIndex - 1), state.workspace.wrapBlockTable);
        }

        // Per-layer weights: upload once
        uploadLayerWeights(batchPrefillLayer, layerIndex);
        Object[] extraWeights = extraLayerWeights(layerIndex);
        if (extraWeights.length > 0) {
            UnifiedMemoryWeights.upload(batchPrefillLayer, state.workspace, extraWeights);
        }

        int dim = config.dim();
        int kvDim = config.kvDim();
        int qDim = config.numberOfHeads() * config.headSize();
        // The layer's slot in this stack's key/value cache.
        int kvLayer = layerIndex - firstLayer;

        atLayerStart(batchPrefillLayer, layerIndex);

        // ── Attention Block ────────────────────────────────────────────────────
        // RMS norm, then Q, K and V in ONE tensor-core GEMM → packed [q|k|v] rows: no grid
        // starvation on the skinny GQA projections, and the A operand is read once, not thrice.
        emit(batchPrefillLayer, regions.get(layerIndex).beforeAttention());

        afterQkvProjection(batchPrefillLayer, layerIndex);

        if (useFp16KVCache()) {
            if (familyRopeAndCache(batchPrefillLayer, layerIndex, kvLayer)) {
                // The family added its own "batch_rope_kv".
            } else if (splitHalfRope()) {
                batchPrefillLayer.task(
                        "batch_rope_kv",
                        Qwen3PagedKvKernels::batchedRopeWithKVCacheQwen3PackedFP16Paged,
                        context,
                        state.workspace.batchStartPosHolder,
                        state.workspace.qkvResultBatch,
                        state.workspace.wrapKeyCacheFP16,
                        state.workspace.wrapValueCacheFP16,
                        ropeTheta(),
                        kvDim,
                        config.headSize(),
                        kvLayer,
                        state.workspace.wrapBlockTable,
                        state.kvBlockCfg,
                        state.kvBlockStride,
                        qDim);
            } else {
                batchPrefillLayer.task(
                        "batch_rope_kv",
                        TransformerPagedKvBatchPrefillKernels
                                ::batchedRopeWithKVCachePackedFP16Paged,
                        context,
                        state.workspace.batchStartPosHolder,
                        state.workspace.qkvResultBatch,
                        state.workspace.wrapKeyCacheFP16,
                        state.workspace.wrapValueCacheFP16,
                        weights.freq_cis_realFlat.asFloatArray(),
                        weights.freq_cis_imagFlat.asFloatArray(),
                        kvDim,
                        config.headSize(),
                        kvLayer,
                        state.workspace.wrapBlockTable,
                        state.kvBlockCfg,
                        state.kvBlockStride,
                        qDim);
            }

            if (tcAttention != null) {
                tcAttention.appendTasks(
                        batchPrefillLayer, context, kvLayer, "", attentionWindow(layerIndex));
            } else {
                batchPrefillLayer.task(
                        "batch_attention",
                        packedHalf2Attention
                                ? TransformerPagedKvBatchPrefillKernels
                                        ::batchedFlashAttentionFP16OutKVFP16PackedTilePaged
                                : TransformerPagedKvBatchPrefillKernels
                                        ::batchedFlashAttentionFP16OutKVFP16Paged,
                        context,
                        state.workspace.batchStartPosHolder,
                        state.workspace.qkvResultBatch,
                        state.workspace.wrapKeyCacheFP16,
                        state.workspace.wrapValueCacheFP16,
                        state.workspace.attnOutFP16,
                        config.numberOfHeads(),
                        config.headSize(),
                        kvDim,
                        config.kvMul(),
                        kvLayer,
                        state.workspace.wrapBlockTable,
                        state.kvBlockCfg,
                        state.kvBlockStride,
                        qDim);
            }
        } else {
            if (splitHalfRope()) {
                batchPrefillLayer.task(
                        "batch_rope_kv",
                        Qwen3PagedKvKernels::batchedRopeWithKVCacheQwen3PackedPaged,
                        context,
                        state.workspace.batchStartPosHolder,
                        state.workspace.qkvResultBatch,
                        state.workspace.wrapKeyCache,
                        state.workspace.wrapValueCache,
                        ropeTheta(),
                        kvDim,
                        config.headSize(),
                        kvLayer,
                        state.workspace.wrapBlockTable,
                        state.kvBlockCfg,
                        state.kvBlockStride,
                        qDim);
            } else {
                batchPrefillLayer.task(
                        "batch_rope_kv",
                        TransformerPagedKvBatchPrefillKernels::batchedRopeWithKVCachePackedPaged,
                        context,
                        state.workspace.batchStartPosHolder,
                        state.workspace.qkvResultBatch,
                        state.workspace.wrapKeyCache,
                        state.workspace.wrapValueCache,
                        weights.freq_cis_realFlat.asFloatArray(),
                        weights.freq_cis_imagFlat.asFloatArray(),
                        kvDim,
                        config.headSize(),
                        kvLayer,
                        state.workspace.wrapBlockTable,
                        state.kvBlockCfg,
                        state.kvBlockStride,
                        qDim);
            }

            // Register-partitioned P·V accumulation + direct FP16 emission
            // (replaces batchedFlashAttention + attnCast).
            batchPrefillLayer.task(
                    "batch_attention",
                    TransformerPagedKvBatchPrefillKernels::batchedFlashAttentionFP16OutPaged,
                    context,
                    state.workspace.batchStartPosHolder,
                    state.workspace.qkvResultBatch,
                    state.workspace.wrapKeyCache,
                    state.workspace.wrapValueCache,
                    state.workspace.attnOutFP16,
                    config.numberOfHeads(),
                    config.headSize(),
                    kvDim,
                    config.kvMul(),
                    kvLayer,
                    state.workspace.wrapBlockTable,
                    state.kvBlockCfg,
                    state.kvBlockStride,
                    qDim);
        }

        beforeAttentionOutputProjection(batchPrefillLayer, layerIndex);
        emit(batchPrefillLayer, regions.get(layerIndex).attentionOutput());
        afterAttentionOutputProjection(batchPrefillLayer, layerIndex);

        feedForward(batchPrefillLayer, layerIndex);

        // Persist wrapXBatch for the next layer, and KV cache so the decode
        // layers can consume it via the activation graph pass-through.
        batchPrefillLayer.persistOnDevice(state.workspace.wrapXBatch, keyCache, valueCache);

        return batchPrefillLayer;
    }

    // @formatter:on

    /** Uploads {@link #layerWeights} to the layer graph once. */
    protected void uploadLayerWeights(TaskGraph batchPrefillLayer, int layerIndex) {
        UnifiedMemoryWeights.upload(batchPrefillLayer, state.workspace, layerWeights(layerIndex));
    }

    /** The per-layer weights this layer's tasks read, uploaded once. */
    protected Object[] layerWeights(int layerIndex) {
        return new Object[] {
            weights.rms_att_weightLayered[layerIndex].asFloatArray(),
            weights.wqLayered[layerIndex].deviceArray(),
            weights.wkLayered[layerIndex].deviceArray(),
            weights.wvLayered[layerIndex].deviceArray(),
            weights.woLayered[layerIndex].deviceArray(),
            weights.rms_ffn_weightLayered[layerIndex].asFloatArray(),
            weights.w1Layered[layerIndex].deviceArray(),
            weights.w2Layered[layerIndex].deviceArray(),
            weights.w3Layered[layerIndex].deviceArray(),
            weights.freq_cis_realFlat.asFloatArray(),
            weights.freq_cis_imagFlat.asFloatArray()
        };
    }

    /**
     * The feed-forward block: the attention output added to the stream, RMS norm, gate and up,
     * SwiGLU, down, and the residual add. A family with another feed-forward replaces it whole.
     */
    protected void feedForward(TaskGraph batchPrefillLayer, int layerIndex) {
        LlamaPrefillRegions.Layer layer = regions.get(layerIndex);
        // x += woOut is fused into the FFN RMS reduction (drops the woResid task); W1 and W3 in
        // ONE tensor-core launch → packed [gate|up] rows.
        emit(batchPrefillLayer, layer.feedForwardInput());
        swiglu(batchPrefillLayer, layerIndex);
        emit(batchPrefillLayer, layer.down());
        afterDownProjection(batchPrefillLayer, layerIndex);
        emit(batchPrefillLayer, layer.residual());
    }

    /** Adds the tasks of {@code region}'s operations, as the plan split them. */
    private void emit(TaskGraph batchPrefillLayer, Region region) {
        plan.emit(batchPrefillLayer, region, operands, state.workspace.weightBindings);
    }

    /**
     * The grids of {@link #feedForward}'s own tasks in layer {@code layerIndex}, under its prefix;
     * the plan registers those of the operations it ran.
     */
    protected void addFeedForwardGrids(GridScheduler scheduler, String p, int layerIndex) {
        scheduler.addWorkerGrid(p + "swiglu", elementwiseGrid(batchSize * config.hiddenDim()));
    }

    /**
     * The implementations that run the projections, best first: cuBLAS, then the JIT GEMMs that
     * read the F16 weights in place. A layer over quantized weights decoded one projection at a
     * time names its own. Called from the constructor, so an override returns a constant.
     */
    protected List<Implementation> candidates() {
        return Implementations.f16TensorCorePrefill();
    }

    /**
     * Whether q|k|v and gate|up are one weight each, as in Phi-3. Called from the constructor, so
     * an override returns a constant.
     */
    protected boolean fusedProjections() {
        return false;
    }

    /** Per-layer weights a family adds to the shared projection set, uploaded with it. */
    protected Object[] extraLayerWeights(int layerIndex) {
        return new Object[0];
    }

    /** Tasks a family runs between the fused QKV GEMM and RoPE, over the packed rows. */
    protected void afterQkvProjection(TaskGraph batchPrefillLayer, int layerIndex) {}

    /**
     * Operations a family adds to layer {@code layerIndex}, planned with the shared ones and run
     * where it calls {@link #emitFamilyOperations}. Example: a projection of the attention input
     * that gates the attention output. Called from the constructor, after the fields above it.
     */
    protected List<Operation> familyOperations(int layerIndex) {
        return List.of();
    }

    /** The buffers behind the activation names {@link #familyOperations} adds. */
    protected Map<String, Object> familyActivations() {
        return Map.of();
    }

    /** Adds the tasks of {@link #familyOperations} to the layer graph. */
    protected final void emitFamilyOperations(TaskGraph batchPrefillLayer, int layerIndex) {
        emit(batchPrefillLayer, familyRegions.get(layerIndex));
    }

    /**
     * Adds a family's own {@code batch_rope_kv} over the packed rows and the FP16 cache, and
     * answers true; or answers false for the shared rotation. Its grid is set by {@link
     * #addFamilyTaskGrids}.
     */
    protected boolean familyRopeAndCache(TaskGraph batchPrefillLayer, int layerIndex, int kvLayer) {
        return false;
    }

    /** The positions layer {@code layerIndex} attends to, or 0 for the whole context. */
    protected int attentionWindow(int layerIndex) {
        return 0;
    }

    /** Tasks a family runs on {@code attnOutFP16} before the attention output projection. */
    protected void beforeAttentionOutputProjection(TaskGraph batchPrefillLayer, int layerIndex) {}

    /** Tasks a family runs at the start of a layer, before the attention RMS norm. */
    protected void atLayerStart(TaskGraph batchPrefillLayer, int layerIndex) {}

    /** Tasks a family runs on {@code woOut} before it is added to the stream. */
    protected void afterAttentionOutputProjection(TaskGraph batchPrefillLayer, int layerIndex) {}

    /** Tasks a family runs on {@code w2Out} before it is added to the stream. */
    protected void afterDownProjection(TaskGraph batchPrefillLayer, int layerIndex) {}

    /**
     * SwiGLU over the packed {@code [gate|up]} rows into {@code wrapHbFP16Batch}, the FP16 operand
     * of the down projection. A family whose activations can leave the FP16 range scales them here.
     */
    protected void swiglu(TaskGraph batchPrefillLayer, int layerIndex) {
        batchPrefillLayer.task(
                "swiglu",
                TransformerBatchPrefillKernels::batchedFFNSwiGLUFP16Packed,
                context,
                state.workspace.wrapHbFP16Batch,
                state.workspace.gateUpResultBatch,
                config.hiddenDim());
    }

    /**
     * The grids of the family's own tasks in layer {@code layerIndex}, under its prefix {@code p}.
     */
    protected void addFamilyTaskGrids(GridScheduler scheduler, String p, int layerIndex) {}

    /**
     * Whether RoPE pairs element {@code i} with {@code i + headSize/2} (NeoX), computed from {@link
     * #ropeTheta()}, instead of Llama's adjacent pairs over the precomputed tables.
     */
    protected boolean splitHalfRope() {
        return false;
    }

    /** The RoPE base for {@link #splitHalfRope()}. */
    protected float ropeTheta() {
        throw new UnsupportedOperationException("adjacent-pair RoPE reads the precomputed tables");
    }

    // gemmMMA family: 256 threads/block (1D within block), grid over M- and N-blocks.
    static WorkerGrid mmaGrid(int paddedM, int N) {
        int mBlocks = paddedM / 128; // BM
        int nBlocks = N / 128; // BN
        WorkerGrid2D g = new WorkerGrid2D(mBlocks * 256, nBlocks);
        g.setLocalWork(256, 1, 1); // groupIdx∈[0,mBlocks), groupIdy∈[0,nBlocks)
        return g;
    }

    static WorkerGrid elementwiseGrid(int n) { // n must be a multiple of 256
        WorkerGrid1D g = new WorkerGrid1D(n);
        g.setLocalWork(256, 1, 1);
        return g;
    }

    /** Registers all batch layer workers in the shared {@link GridScheduler}. */
    public void updateGridScheduler(GridScheduler scheduler) {
        int dim = config.dim();
        int kvDim = config.kvDim();
        int qDim = config.numberOfHeads() * config.headSize();
        int nHeads = config.numberOfHeads();
        int headSz = config.headSize();

        // RoPE+KV cache: B*(dim/2) threads, local=512
        int ropeGlobal = batchSize * (qDim / 2);
        int ropeLocal = Math.min(512, ropeGlobal);
        while (ropeLocal > 1 && ropeGlobal % ropeLocal != 0) ropeLocal--;
        WorkerGrid ropeWorker = WorkerGridFactory.genericWorker(ropeGlobal, ropeLocal);

        // Attention (flash): B*nHeads workgroups × min(headSize,128) threads.
        // The kernel requires headSize <= 2*localSize.
        int attnLocal = Math.min(headSz, 128);
        WorkerGrid attnWorker =
                WorkerGridFactory.genericWorker(batchSize * nHeads * attnLocal, attnLocal);

        for (int i = firstLayer; i < endLayer; i++) {
            String p = family.batchPrefillLayer(i) + ".";
            scheduler.addWorkerGrid(p + "batch_rope_kv", ropeWorker);
            addFamilyTaskGrids(scheduler, p, i);
            if (tcAttention != null) {
                tcAttention.addGrids(scheduler, family.batchPrefillLayer(i));
            } else {
                scheduler.addWorkerGrid(p + "batch_attention", attnWorker);
            }
            addFeedForwardGrids(scheduler, p, i);
        }
        plan.addGrids(scheduler);
    }

    public List<ImmutableTaskGraph> getLayerImmutableTaskGraphs() {
        return layerITGs;
    }

    public String getLastLayerTaskGraphID() {
        return lastLayerTaskGraphID;
    }

    public KernelContext getContext() {
        return context;
    }
}

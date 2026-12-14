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
package org.beehive.jitllm.backend.tornado.layers.type.fp16;

import org.beehive.jitllm.backend.tornado.kernels.Fp16WideGemvKernels;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernels;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsLayered;
import org.beehive.jitllm.backend.tornado.kernels.TransformerPagedKvKernels;
import org.beehive.jitllm.backend.tornado.layers.AbstractTransformerLayerTaskGraphs;
import org.beehive.jitllm.backend.tornado.layers.GraphNames;
import org.beehive.jitllm.backend.tornado.scheduling.Fp16GemvUnrollPolicy;
import org.beehive.jitllm.backend.tornado.scheduling.LaneAttentionPolicy;
import org.beehive.jitllm.backend.tornado.scheduling.RmsReductionPolicy;
import org.beehive.jitllm.backend.tornado.scheduling.SchedulerDetectionService;
import org.beehive.jitllm.backend.tornado.scheduling.SchedulerType;
import org.beehive.jitllm.backend.tornado.scheduling.SplitKvAttentionPolicy;
import org.beehive.jitllm.backend.tornado.scheduling.WorkerGridFactory;
import org.beehive.jitllm.inference.state.LlamaState;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.inference.weights.tornado.LlamaTornadoWeights;
import org.beehive.jitllm.model.llama.LlamaConfiguration;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.WorkerGrid;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;

public class LlamaFP16FFNLayers
        extends AbstractTransformerLayerTaskGraphs<LlamaTornadoWeights, LlamaConfiguration> {
    /**
     * Whether this graph uses split-KV (flash-decoding) attention, resolved once from the session's
     * policy.
     *
     * <p>It was a {@code static final} read from {@code jitllm.attention.splitKv} at class
     * initialization. <b>Selection is policy; the partition count is capacity</b> — the count sizes
     * {@code wrapAttSplit}, so it stays where the array is allocated, and the working value is
     * checked against it rather than assumed equal.
     */
    private final boolean splitKvAttention;

    /** Working partitions per head, never more than the scratch array was sized for. */
    private final int attentionSplits;

    /**
     * QKV-projection and residual-MatVec reduction strategy: 32-lane subgroup shuffle where
     * verified correct (Metal), shared-memory reduction elsewhere — the same
     * NVIDIA/non-NVIDIA-style capability selection {@code Qwen3FP16FFNLayers.useWarpMatmul} already
     * uses for its own GEMV kernel choice, on its own capability rather than reusing that one
     * (Metal parity task 5→6 follow-up: {@code DeviceCapability.SUBGROUP_SHUFFLE_32} is verified
     * for the QKV projection's and {@code matrixVectorGenericWithResidual}'s reduction shape
     * specifically — both a five-step butterfly over one 32-lane workgroup per output row — not for
     * warp shuffle in general). Gates {@code qkv_projection}, {@code attn_output_proj} and {@code
     * ffn_down_proj}.
     */
    private final boolean useSimd32Reduction =
            SchedulerDetectionService.isSubgroupShuffle32Supported();

    /**
     * Lanes per row of {@link Fp16WideGemvKernels}, or 0 where the 32-lane kernels stay (every
     * backend but HIP). See {@link #wideGemv}.
     */
    private final int wideGemvLocal = Fp16WideGemvKernels.localSize();

    /**
     * Whether the four projections run {@link Fp16WideGemvKernels}: on HIP, where the shuffle is
     * supported, and only for row lengths its four-weight loads divide. The QKV kernel applies the
     * RMS norm itself, from the raw input and the reduced scale.
     */
    private boolean wideGemv() {
        return wideGemvLocal > 0
                && useSimd32Reduction
                && config.dim() % 4 == 0
                && config.hiddenDim() % 4 == 0;
    }

    /** The projection task's name, suffixed for the wide kernels. */
    private String gemvTask(String taskName) {
        return wideGemv() ? taskName + "_wide" : taskName;
    }

    /** Lanes per row of the projection tasks. */
    private int gemvLocal() {
        return wideGemv() ? wideGemvLocal : LOCAL_WORK_GROUP_SIZE_ALLOC;
    }

    /**
     * Whether the packed FP16 multiply is accurate enough here to keep CPU parity. Where it is not,
     * the QKV projection widens each pair before multiplying instead.
     */
    private final boolean packedHalf2Math = SchedulerDetectionService.isPackedHalf2MathSupported();

    private final LlamaState llamaState;

    public LlamaFP16FFNLayers(
            State state,
            LlamaTornadoWeights weights,
            LlamaConfiguration config,
            SchedulerType schedulerType) {
        super(state, weights, config, schedulerType);
        this.llamaState = (LlamaState) state;
        var partitions = state.executionPolicy().splitKvPartitions();
        // Split by default where the lane-cooperative kernel runs (CUDA, FP16 cache) and where the
        // 32-thread split kernel runs (Metal): one workgroup per head leaves most of the device
        // idle and walks the whole context serially. See SplitKvAttentionPolicy.
        this.splitKvAttention =
                partitions.isPresent()
                        || laneAttention(config.headSize())
                        || SplitKvAttentionPolicy.narrow();
        int working = partitions.orElse(SplitKvAttentionPolicy.splits(State.SPLIT_KV));
        if (working > State.SPLIT_KV) {
            // The scratch array was allocated for State.SPLIT_KV partitions. A working value above
            // it would index past the end — silently, since the kernels take the count as an
            // argument. Sizing maxima belong to whoever allocates; the working value must fit
            // inside one.
            throw new IllegalArgumentException(
                    "split-KV working partitions "
                            + working
                            + " exceed the "
                            + State.SPLIT_KV
                            + " the attention scratch was sized for;"
                            + " raise jitllm.attention.splitKv.count, which is the capacity");
        }
        this.attentionSplits = working;
        this.fp32LaneAttention =
                splitKvAttentionEnabled()
                        && !useFp16KVCache()
                        && LaneAttentionPolicy.laneCooperativeAttentionFp32CacheAnyHead(
                                config.headSize());
        setupFFNLayers();
    }

    /**
     * Whether split-KV attention over the FP32 cache runs the lane-cooperative kernel for this head
     * width (Metal); see {@link LaneAttentionPolicy#laneCooperativeAttentionFp32CacheAnyHead}. The
     * FP16-cache lane kernels are chosen by {@code laneAttention(headSize)}.
     */
    private final boolean fp32LaneAttention;

    /** Without a separate finalize task on Metal; see {@link RmsReductionPolicy}. */
    @Override
    protected boolean shouldUseFinalNormalization() {
        return super.shouldUseFinalNormalization() && !RmsReductionPolicy.singleWorkgroup();
    }

    /**
     * The worker grid of the attention task. The kernel it is for is chosen in {@link
     * #configureAttention}; the two must agree, since the narrow and lane-cooperative kernels size
     * their local arrays for their own workgroup.
     */
    protected WorkerGrid attentionWorker() {
        if (!splitKvAttentionEnabled()) {
            return WorkerGridFactory.createAttentionWorker(
                    config.numberOfHeads(), config.headSize());
        }
        int groups = config.numberOfHeads() * attentionSplits;
        if (fp32LaneAttention) {
            return WorkerGridFactory.createLaneAttentionWorker(
                    groups, LaneAttentionPolicy.WARPS_PER_GROUP);
        }
        if (SplitKvAttentionPolicy.narrow() && !useFp16KVCache()) {
            return WorkerGridFactory.genericWorker(
                    groups * SplitKvAttentionPolicy.NARROW_GROUP,
                    SplitKvAttentionPolicy.NARROW_GROUP);
        }
        if (laneAttention(config.headSize())) {
            return LaneAttentionPolicy.worker(groups, config.headSize());
        }
        return WorkerGridFactory.createAttentionWorker(groups, config.headSize());
    }

    @Override
    public GridScheduler updateGridScheduler(GridScheduler tornadoForwardScheduler) {
        WorkerGrid rmsNormWorker = WorkerGridFactory.createRmsNormWorker(config.dim(), 256);
        // Race-free single-workgroup reduction on the NVIDIA path; see rmsReduceKernel().
        WorkerGrid rmsReduceWorker = rmsReduceWorker(rmsNormWorker);

        int gemvLocal = gemvLocal();
        int configDimRowMajorGlobal = config.dim() * gemvLocal;
        WorkerGrid configDimRowMajorGlobalWorker =
                WorkerGridFactory.genericWorker(configDimRowMajorGlobal, gemvLocal);

        int configHiddenDimRowMajor = config.hiddenDim() * gemvLocal;
        WorkerGrid configHiddenDimRowMajorWorker =
                WorkerGridFactory.genericWorker(configHiddenDimRowMajor, gemvLocal);

        WorkerGrid parallelAttentionWorker = attentionWorker();
        WorkerGrid attentionCombineWorker =
                WorkerGridFactory.createAttentionWorker(config.numberOfHeads(), config.headSize());

        int fusedQKVRows = config.dim() + 2 * config.kvDim();
        int fusedQKVGlobal = fusedQKVRows * gemvLocal;
        WorkerGrid fusedQKVWorker = WorkerGridFactory.genericWorker(fusedQKVGlobal, gemvLocal);
        WorkerGrid ropeWithCacheWorker = WorkerGridFactory.genericWorker(config.dim() / 2, 512);

        // Map workers to tasks
        for (int i = 0; i < config.numberOfLayers(); i++) {
            String l = layerGraphName(i) + "." + layerTaskPrefix(i);
            // === Attention Block ===
            tornadoForwardScheduler.addWorkerGrid(l + "attn_rms_reduce", rmsReduceWorker);
            tornadoForwardScheduler.addWorkerGrid(l + "attn_rms_apply_fp16", rmsNormWorker);
            tornadoForwardScheduler.addWorkerGrid(
                    l + gemvTask("qkv_projection"), fusedQKVWorker);
            tornadoForwardScheduler.addWorkerGrid(l + "rope_and_kv_cache", ropeWithCacheWorker);
            tornadoForwardScheduler.addWorkerGrid(l + "attention", parallelAttentionWorker);
            if (splitKvAttentionEnabled()) {
                tornadoForwardScheduler.addWorkerGrid(
                        l + "attention_combine", attentionCombineWorker);
            }
            tornadoForwardScheduler.addWorkerGrid(
                    l + gemvTask("attn_output_proj"), configDimRowMajorGlobalWorker);
            // === FFN Block ===
            tornadoForwardScheduler.addWorkerGrid(l + "ffn_rms_reduce", rmsReduceWorker);
            addRmsFinalizeWorkers(tornadoForwardScheduler, l);
            tornadoForwardScheduler.addWorkerGrid(
                    l + gemvTask("rms_ffn_gate_up"), configHiddenDimRowMajorWorker);
            tornadoForwardScheduler.addWorkerGrid(
                    l + gemvTask("ffn_down_proj"), configDimRowMajorGlobalWorker);
        }
        return tornadoForwardScheduler;
    }

    // @formatter:off
    /**
     * Transformer Layer Task Flow (LlamaFP16FFNLayers)
     *
     * <p>══════════════════════════════════════════════════════════════════════════════ ATTENTION
     * BLOCK ══════════════════════════════════════════════════════════════════════════════
     *
     * <p>wrapX (FP32) │ ▼ ┌─────────────────┐ │ attn_rms_reduce │──▶ temp (partial sums)
     * └────────┬────────┘ │ ▼ (optional: NON_NVIDIA only) ┌──────────────────┐ │
     * attn_rms_finalize│──▶ temp (final scale) └────────┬─────────┘ │ ▼ ┌─────────────────────┐ │
     * attn_rms_apply_fp16 │──▶ wrapXbFP16 (normalized, FP16) └──────────┬──────────┘ │ ▼
     * ┌────────────────┐ ┌─────────────────────────────┐ │ qkv_projection │──────▶│ wrapQ, wrapK,
     * wrapV (FP32) │ └───────┬────────┘ └─────────────────────────────┘ │ ▼ ┌───────────────────┐
     * ┌─────────────────────────────────────┐ │ rope_and_kv_cache │───▶│ Q,K rotated + KeyCache,
     * ValueCache │ └─────────┬─────────┘ └─────────────────────────────────────┘ │ ▼ ┌───────────┐
     * │ attention │──▶ wrapXb (attention output) └─────┬─────┘ │ ▼ ┌──────────────────┐ │
     * attn_output_proj │──▶ wrapX += Wo · wrapXb (residual connection) └────────┬─────────┘ │
     * ══════════╪═══════════════════════════════════════════════════════════════════ │ FFN BLOCK
     * ══════════╪═══════════════════════════════════════════════════════════════════ │ ▼
     * ┌────────────────┐ │ ffn_rms_reduce │──▶ tempFFN (partial sums) └───────┬────────┘ │ ▼
     * (optional: NON_NVIDIA only) ┌─────────────────┐ │ ffn_rms_finalize│──▶ tempFFN (final scale)
     * └────────┬────────┘ │ ▼ ┌─────────────────┐ │ rms_ffn_gate_up │──▶ wrapHb =
     * SiLU(RMSNorm(x)·W1) ⊙ (RMSNorm(x)·W3) └────────┬────────┘ (fused: RMS apply + W1/W3 matmuls +
     * SiLU + GLU) │ ▼ ┌──────────────┐ │ ffn_down_proj│──▶ wrapX += W2 · wrapHb (residual
     * connection) └──────┬───────┘ │ ▼ wrapX (FP32) ──▶ [next layer or logits]
     *
     * <p>══════════════════════════════════════════════════════════════════════════════
     *
     * <p>Task Count: 9 tasks (7 if NVIDIA, skipping rms_finalize steps)
     *
     * <p>Data Flow Summary: Input: wrapX (FP32) - hidden state from previous layer Output: wrapX
     * (FP32) - updated hidden state with residual connections
     *
     * <p>Key Fusion Points: • qkv_projection: Fused Q/K/V matmuls (3→1 kernel) • rope_and_kv_cache:
     * Fused RoPE rotation + cache write (2→1 kernel) • rms_ffn_gate_up: Fused RMS apply + W1/W3
     * matmuls + SiLU + GLU (4→1 kernel)
     */
    @Override
    protected TaskGraph createFFNLayerTaskGraph(int layerIndex) {
        return appendFFNLayer(null, layerIndex);
    }

    @Override
    protected TaskGraph appendFFNLayer(TaskGraph existing, int layerIndex) {
        boolean firstInGraph = existing == null;
        String tp = layerTaskPrefix(layerIndex);
        TaskGraph unifiedLayer =
                firstInGraph ? new TaskGraph(layerGraphName(layerIndex)) : existing;

        // === Data Setup ===
        // consumeFromDevice for wrapX: the no-arg form uses the current graph's own name as the
        // source key, which works in CUDA-graph mode (pointers are frozen) but fails in interpreter
        // mode (updatePersistedObjectState looks up the predecessor's name, not the current name).
        // Subclasses that receive wrapX across a graph boundary override predecessorGraphName() to
        // return the correct predecessor graph name so the XPUBuffer is propagated in both modes.
        if (firstInGraph) {
            String wrapXSrc = predecessorGraphName(layerIndex);
            if (wrapXSrc != null) {
                unifiedLayer.consumeFromDevice(wrapXSrc, state.workspace.wrapX);
            } else {
                unifiedLayer.consumeFromDevice(state.workspace.wrapX);
            }
        }
        Object[] layerWeights = {
            weights.rms_att_weightLayered[layerIndex].asFloatArray(),
            weights.wqLayered[layerIndex].asHalfFloatArray(),
            weights.wkLayered[layerIndex].asHalfFloatArray(),
            weights.wvLayered[layerIndex].asHalfFloatArray(),
            weights.woLayered[layerIndex].asHalfFloatArray(),
            weights.rms_ffn_weightLayered[layerIndex].asFloatArray(),
            weights.w1Layered[layerIndex].asHalfFloatArray(),
            weights.w2Layered[layerIndex].asHalfFloatArray(),
            weights.w3Layered[layerIndex].asHalfFloatArray()
        };
        bindLayerWeights(unifiedLayer, weightSourceGraphName(layerIndex), layerIndex, layerWeights);
        if (firstInGraph) {
            unifiedLayer = configureLayerDataTransfers(unifiedLayer, layerIndex);
        }

        // === Attention Block ===
        // RMS Normalization
        unifiedLayer.task(
                tp + "attn_rms_reduce",
                rmsReduceKernel(),
                context,
                state.workspace.temp,
                state.workspace.wrapX,
                config.dim(),
                config.rmsNormEps(),
                state.localSize);

        if (shouldUseFinalNormalization()) {
            unifiedLayer.task(
                    tp + "attn_rms_finalize",
                    TransformerComputeKernelsLayered::reductionFinalNormalization,
                    context,
                    state.workspace.temp,
                    config.dim(),
                    config.rmsNormEps());
        }

        unifiedLayer.task(
                tp + "attn_rms_apply_fp16",
                TransformerComputeKernels::mapContextWithQuantize,
                context,
                state.workspace.wrapXbFP16,
                state.workspace.wrapX,
                weights.rms_att_weightLayered[layerIndex].asFloatArray(),
                state.workspace.temp);

        // QKV Projection (fused). Same logical operation, same task name, same Q/K/V output
        // contract either way — only the reduction kernel differs, by device capability (Metal
        // parity task 5->6 follow-up). Both variants share the same 32-wide worker grid
        // (LOCAL_WORK_GROUP_SIZE_ALLOC == 32), so no grid-scheduler change is needed here.
        if (wideGemv()) {
            unifiedLayer.task(
                    tp + gemvTask("qkv_projection"),
                    Fp16WideGemvKernels::fusedRmsNormQKVMatmul,
                    context,
                    state.workspace.wrapX,
                    state.workspace.wrapQ,
                    state.workspace.wrapK,
                    state.workspace.wrapV,
                    weights.rms_att_weightLayered[layerIndex].asFloatArray(),
                    state.workspace.temp,
                    weights.wqLayered[layerIndex].asHalfFloatArray(),
                    weights.wkLayered[layerIndex].asHalfFloatArray(),
                    weights.wvLayered[layerIndex].asHalfFloatArray(),
                    config.dim(),
                    config.dim(),
                    config.kvDim(),
                    wideGemvLocal);
        } else if (useSimd32Reduction) {
            unifiedLayer.task(
                    tp + "qkv_projection",
                    TransformerComputeKernelsLayered::fusedQKVMatmulXSimd32,
                    context,
                    state.workspace.wrapXbFP16,
                    state.workspace.wrapQ,
                    state.workspace.wrapK,
                    state.workspace.wrapV,
                    weights.wqLayered[layerIndex].asHalfFloatArray(),
                    weights.wkLayered[layerIndex].asHalfFloatArray(),
                    weights.wvLayered[layerIndex].asHalfFloatArray(),
                    config.dim(),
                    config.kvDim());
        } else {
            unifiedLayer.task(
                    tp + "qkv_projection",
                    packedHalf2Math
                            ? TransformerComputeKernelsLayered::fusedQKVMatmulX
                            : TransformerComputeKernelsLayered::fusedQKVMatmulXFp32Products,
                    context,
                    state.workspace.wrapXbFP16, // input (FP32)
                    state.workspace.wrapQ, // output Q
                    state.workspace.wrapK, // output K
                    state.workspace.wrapV, // output V
                    weights.wqLayered[layerIndex].asHalfFloatArray(), // Wq
                    weights.wkLayered[layerIndex].asHalfFloatArray(), // Wk
                    weights.wvLayered[layerIndex].asHalfFloatArray(), // Wv
                    config.dim(), // dim
                    config.kvDim(), // kvDim
                    LOCAL_WORK_GROUP_SIZE_ALLOC);
        }

        // RoPE + KV Cache. The paged twins differ from the legacy kernels in the KV index only:
        // the block-table walk replaces layer*contextLength*kvDim + pos*kvDim.
        if (useFp16KVCache()) {
            unifiedLayer.task(
                    tp + "rope_and_kv_cache",
                    TransformerPagedKvKernels::ropeRotationWithCacheCopyPrecomputedFP16Paged,
                    context,
                    state.workspace.positionHolder,
                    state.workspace.wrapQ, // Q (in/out)
                    state.workspace.wrapK, // K (in/out)
                    state.workspace.wrapV, // V (in only)
                    state.workspace.wrapKeyCacheFP16, // Key cache (out, FP16)
                    state.workspace.wrapValueCacheFP16, // Value cache (out, FP16)
                    weights.freq_cis_realFlat.asFloatArray(),
                    weights.freq_cis_imagFlat.asFloatArray(),
                    config.kvDim(),
                    config.headSize(),
                    layerIndex,
                    state.workspace.wrapBlockTable,
                    state.kvBlockCfg,
                    state.kvBlockStride);
        } else {
            unifiedLayer.task(
                    tp + "rope_and_kv_cache",
                    TransformerPagedKvKernels::ropeRotationWithCacheCopyPrecomputedPaged,
                    context,
                    state.workspace.positionHolder,
                    state.workspace.wrapQ, // Q (in/out)
                    state.workspace.wrapK, // K (in/out)
                    state.workspace.wrapV, // V (in only)
                    state.workspace.wrapKeyCache, // Key cache (out)
                    state.workspace.wrapValueCache, // Value cache (out)
                    weights.freq_cis_realFlat.asFloatArray(),
                    weights.freq_cis_imagFlat.asFloatArray(),
                    config.kvDim(),
                    config.headSize(),
                    layerIndex,
                    state.workspace.wrapBlockTable,
                    state.kvBlockCfg,
                    state.kvBlockStride);
        }
        // Attention
        configureAttention(unifiedLayer, layerIndex);
        // Output Projection (Wo) with residual. Same logical operation, same task name, same
        // output contract either way; only the reduction kernel differs, by device capability.
        if (wideGemv()) {
            unifiedLayer.task(
                    tp + gemvTask("attn_output_proj"),
                    Fp16WideGemvKernels::matrixVectorWithResidual,
                    context,
                    state.workspace.wrapXb,
                    state.workspace.wrapX,
                    weights.woLayered[layerIndex].asHalfFloatArray(),
                    config.dim(),
                    config.dim(),
                    wideGemvLocal);
        } else if (useSimd32Reduction) {
            unifiedLayer.task(
                    tp + "attn_output_proj",
                    (Fp16GemvUnrollPolicy.unrolled()
                            ? TransformerComputeKernelsLayered
                                    ::matrixVectorGenericWithResidualSimd32Unrolled
                            : TransformerComputeKernelsLayered
                                    ::matrixVectorGenericWithResidualSimd32),
                    context,
                    state.workspace.wrapXb,
                    state.workspace.wrapX,
                    weights.woLayered[layerIndex].asHalfFloatArray(),
                    config.dim(),
                    config.dim());
        } else {
            unifiedLayer.task(
                    tp + "attn_output_proj",
                    TransformerComputeKernelsLayered::matrixVectorGenericWithResidual,
                    context,
                    state.workspace.wrapXb,
                    state.workspace.wrapX,
                    weights.woLayered[layerIndex].asHalfFloatArray(),
                    config.dim(),
                    config.dim(),
                    LOCAL_WORK_GROUP_SIZE_ALLOC);
        }

        // === FFN Block ===
        // RMS Normalization
        unifiedLayer.task(
                tp + "ffn_rms_reduce",
                rmsReduceKernel(),
                context,
                state.workspace.tempFFN,
                state.workspace.wrapX,
                config.dim(),
                config.rmsNormEps(),
                state.localSize);

        if (shouldUseFinalNormalization()) {
            unifiedLayer.task(
                    tp + "ffn_rms_finalize",
                    TransformerComputeKernelsLayered::reductionFinalNormalization,
                    context,
                    state.workspace.tempFFN,
                    config.dim(),
                    config.rmsNormEps());
        }

        // Same logical operation, same task name, same output contract either way; only the
        // reduction kernel differs, by device capability (fusedRmsNormFFNGateUpWarp is the same
        // kernel Qwen3FP16FFNLayers already selects on CUDA via isWarpShuffleSupported() -
        // reused here, not duplicated, gated on the separately-verified Metal capability so
        // CUDA and OpenCL selection for Llama is unchanged).
        if (wideGemv()) {
            unifiedLayer.task(
                    tp + gemvTask("rms_ffn_gate_up"),
                    Fp16WideGemvKernels::fusedRmsNormFFNGateUp,
                    context,
                    state.workspace.wrapX,
                    state.workspace.wrapHb,
                    weights.rms_ffn_weightLayered[layerIndex].asFloatArray(),
                    state.workspace.tempFFN,
                    weights.w1Layered[layerIndex].asHalfFloatArray(),
                    weights.w3Layered[layerIndex].asHalfFloatArray(),
                    config.dim(),
                    config.hiddenDim(),
                    wideGemvLocal);
        } else if (useSimd32Reduction) {
            unifiedLayer.task(
                    tp + "rms_ffn_gate_up",
                    (Fp16GemvUnrollPolicy.unrolled()
                            ? TransformerComputeKernelsLayered::fusedRmsNormFFNGateUpWarpUnrolled
                            : TransformerComputeKernelsLayered::fusedRmsNormFFNGateUpWarp),
                    context,
                    state.workspace.wrapX,
                    state.workspace.wrapHb,
                    weights.rms_ffn_weightLayered[layerIndex].asFloatArray(),
                    state.workspace.tempFFN,
                    weights.w1Layered[layerIndex].asHalfFloatArray(),
                    weights.w3Layered[layerIndex].asHalfFloatArray(),
                    config.dim(),
                    config.hiddenDim(),
                    LOCAL_WORK_GROUP_SIZE_ALLOC);
        } else {
            unifiedLayer.task(
                    tp + "rms_ffn_gate_up",
                    TransformerComputeKernelsLayered::fusedRmsNormFFNGateUp,
                    context,
                    state.workspace.wrapX, // raw input (FP32)
                    state.workspace.wrapHb, // output
                    weights.rms_ffn_weightLayered[layerIndex].asFloatArray(), // RMS weights
                    state.workspace.tempFFN, // RMS scale factor
                    weights.w1Layered[layerIndex].asHalfFloatArray(), // W1
                    weights.w3Layered[layerIndex].asHalfFloatArray(), // W3
                    config.dim(), // input dimension
                    config.hiddenDim(), // output dimension
                    LOCAL_WORK_GROUP_SIZE_ALLOC);
        }

        // Down projection (W2) with residual. Same logical operation, same task name, same
        // output contract either way; only the reduction kernel differs, by device capability.
        if (wideGemv()) {
            unifiedLayer.task(
                    tp + gemvTask("ffn_down_proj"),
                    Fp16WideGemvKernels::matrixVectorWithResidual,
                    context,
                    state.workspace.wrapHb,
                    state.workspace.wrapX,
                    weights.w2Layered[layerIndex].asHalfFloatArray(),
                    config.hiddenDim(),
                    config.dim(),
                    wideGemvLocal);
        } else if (useSimd32Reduction) {
            unifiedLayer.task(
                    tp + "ffn_down_proj",
                    (Fp16GemvUnrollPolicy.unrolled()
                            ? TransformerComputeKernelsLayered
                                    ::matrixVectorGenericWithResidualSimd32Unrolled
                            : TransformerComputeKernelsLayered
                                    ::matrixVectorGenericWithResidualSimd32),
                    context,
                    state.workspace.wrapHb,
                    state.workspace.wrapX,
                    weights.w2Layered[layerIndex].asHalfFloatArray(),
                    config.hiddenDim(),
                    config.dim());
        } else {
            unifiedLayer.task(
                    tp + "ffn_down_proj",
                    TransformerComputeKernelsLayered::matrixVectorGenericWithResidual,
                    context,
                    state.workspace.wrapHb,
                    state.workspace.wrapX,
                    weights.w2Layered[layerIndex].asHalfFloatArray(),
                    config.hiddenDim(),
                    config.dim(),
                    LOCAL_WORK_GROUP_SIZE_ALLOC);
        }

        if (useFp16KVCache()) {
            unifiedLayer.persistOnDevice(
                    state.workspace.wrapX,
                    state.workspace.wrapKeyCacheFP16,
                    state.workspace.wrapValueCacheFP16);
        } else {
            unifiedLayer.persistOnDevice(
                    state.workspace.wrapX,
                    state.workspace.wrapKeyCache,
                    state.workspace.wrapValueCache);
        }

        // Diagnostic, default off: pulls the per-layer intermediates back so an FP16
        // divergence can be localized. The shipped task graph is unchanged.
        if (Boolean.getBoolean("jitllm.diag.transfers")
                && layerIndex == Integer.getInteger("jitllm.diag.layer", 0)) {
            unifiedLayer.transferToHost(
                    uk.ac.manchester.tornado.api.enums.DataTransferMode.EVERY_EXECUTION,
                    keyCache(),
                    state.workspace.wrapX,
                    state.workspace.wrapQ,
                    state.workspace.wrapXbFP16,
                    state.workspace.temp);
        }

        return unifiedLayer;
    }

    /**
     * The graph that has already uploaded this layer's weights, or {@code null} to upload them
     * here.
     *
     * <p>A weight array bound with {@code transferToDevice} in two task graphs of one execution
     * plan gets a device buffer in each, so the pool has to hold the whole model twice. That is
     * what put batched prefill/decode at roughly 2x the weights on the device and left 8B FP16
     * models unable to allocate on a 24GB card while the same model ran in standard mode. The
     * batched decode graphs consume the copy their layer's prefill graph already uploaded, the way
     * they already consume the KV cache and the block table.
     *
     * <p>Only override this where the named graph is guaranteed to be in the same execution plan
     * and to have run first. Decode-only plans have no prefill graph to consume from and must keep
     * uploading.
     */
    protected String weightSourceGraphName(int layerIndex) {
        return null;
    }

    /**
     * Returns the name of the predecessor TaskGraph from which {@code wrapX} should be consumed, or
     * {@code null} to fall back to the no-arg form (source key = own graph name).
     *
     * <p>The no-arg form is safe in CUDA-graph mode (device pointers are frozen at capture time)
     * but fails in interpreter mode: {@code updatePersistedObjectState} looks up the predecessor's
     * graph name, not the current graph's name, so the XPUBuffer is never propagated and {@code
     * executeAlloc} NPEs on a null buffer.
     *
     * <p>Override in subclasses that receive {@code wrapX} from a named predecessor graph:
     *
     * <ul>
     *   <li>layer 0: return the activation graph name (e.g. {@code "activationUpdate"})
     *   <li>layer k &gt; 0: return {@code layerGraphName(k - 1)}, the graph holding layer k-1
     * </ul>
     */
    protected String predecessorGraphName(int layerIndex) {
        return (layerIndex == 0) ? GraphNames.ACTIVATION_UPDATE : layerGraphName(layerIndex - 1);
    }

    /** Adjacent decode layers per graph, which removes all but one host round trip per group. */
    @Override
    protected int layersPerGraph() {
        return LAYERS_PER_GRAPH;
    }

    static final int LAYERS_PER_GRAPH = 8;

    /**
     * Split-KV on the NVIDIA path, and on Metal where a split kernel fits: the 32-thread FP32-cache
     * kernels, or the lane-cooperative FP16-cache kernel for its head width. The per-key FP16 split
     * kernel needs more threadgroup memory than Metal allows.
     */
    protected boolean splitKvAttentionEnabled() {
        return splitKvAttention
                && (schedulerType == SchedulerType.NVIDIA
                        || (SplitKvAttentionPolicy.narrow()
                                && (!useFp16KVCache() || laneAttention(config.headSize()))));
    }

    /** The key cache every graph of this family binds: FP16 when the state holds one. */
    protected Object keyCache() {
        return useFp16KVCache() ? state.workspace.wrapKeyCacheFP16 : state.workspace.wrapKeyCache;
    }

    /** The value cache, following {@link #keyCache()}. */
    protected Object valueCache() {
        return useFp16KVCache()
                ? state.workspace.wrapValueCacheFP16
                : state.workspace.wrapValueCache;
    }

    /**
     * Whether this graph addresses KV through the block table.
     *
     * <p>Follows the state, because the state is what chose the cache layout. Off puts the graph
     * back on the legacy contiguous kernels, which are still bound by every other family.
     */
    protected TaskGraph configureLayerDataTransfers(TaskGraph unifiedLayer, int layerIndex) {
        Object keyCache =
                useFp16KVCache() ? state.workspace.wrapKeyCacheFP16 : state.workspace.wrapKeyCache;
        Object valueCache =
                useFp16KVCache()
                        ? state.workspace.wrapValueCacheFP16
                        : state.workspace.wrapValueCache;
        if (layerIndex == 0) {
            // First layer: Transfer initial data to device (one-time transfer)
            unifiedLayer.transferToDevice(
                    DataTransferMode.EVERY_EXECUTION,
                    state.workspace.positionHolder,
                    state.workspace.temp,
                    state.workspace.tempFFN);
            unifiedLayer.transferToDevice(
                    DataTransferMode.FIRST_EXECUTION,
                    // Kernel context
                    context,
                    // Intermediate buffers
                    state.workspace.wrapXb,
                    state.workspace.wrapXb2,
                    // QKV vectors
                    state.workspace.wrapQ,
                    state.workspace.wrapK,
                    state.workspace.wrapV,
                    // KV cache
                    keyCache,
                    valueCache,
                    // Attention & FFN buffers
                    state.workspace.wrapAtt,
                    state.workspace.wrapHb,
                    state.workspace.wrapXbFP16,
                    weights.freq_cis_realFlat.asFloatArray(),
                    weights.freq_cis_imagFlat.asFloatArray());
            if (splitKvAttentionEnabled()) {
                unifiedLayer.transferToDevice(
                        DataTransferMode.FIRST_EXECUTION, state.workspace.wrapAttSplit);
            }
            // The block table is read by every KV kernel. A buffer a kernel reads and the graph
            // does not carry is the silent-wrong-answer bug in this codebase, so it is bound
            // explicitly. EVERY_EXECUTION, not once: acquiring or releasing a lease rewrites the
            // table, and a stale block index is still a valid index, so a table uploaded once
            // leaves the kernels reading a mapping that no longer exists, silently.
            unifiedLayer.transferToDevice(
                    DataTransferMode.EVERY_EXECUTION, state.workspace.wrapBlockTable);
        } else {
            // Subsequent layers: consume from the previous layer graph by name.
            // The no-arg consumeFromDevice form uses the current graph's own name as source key,
            // which never matches the predecessor in interpreter mode (no CUDA graphs).
            String pred = layerGraphName(layerIndex - 1);
            unifiedLayer.consumeFromDevice(
                    pred,
                    // Kernel context
                    context,
                    // Intermediate buffers
                    state.workspace.wrapXb,
                    state.workspace.wrapXb2,
                    // QKV vectors
                    state.workspace.wrapQ,
                    state.workspace.wrapK,
                    state.workspace.wrapV,
                    // KV cache
                    keyCache,
                    valueCache,
                    // Attention & FFN buffers
                    state.workspace.wrapAtt,
                    state.workspace.wrapHb,
                    // Position & misc
                    state.workspace.positionHolder,
                    state.workspace.wrapXbFP16,
                    weights.freq_cis_realFlat.asFloatArray(),
                    weights.freq_cis_imagFlat.asFloatArray());
            if (splitKvAttentionEnabled()) {
                unifiedLayer.consumeFromDevice(pred, state.workspace.wrapAttSplit);
            }
            unifiedLayer.consumeFromDevice(pred, state.workspace.wrapBlockTable);
        }
        return unifiedLayer;
    }

    private TaskGraph configureAttention(TaskGraph unifiedLayer, int layerIndex) {
        String tp = layerTaskPrefix(layerIndex);
        if (splitKvAttentionEnabled()) {
            if (useFp16KVCache()) {
                LaneAttentionPolicy.Kernel kernel =
                        laneAttention(config.headSize())
                                ? LaneAttentionPolicy.kernel(config.headSize())
                                : packedHalf2Attention
                                        ? TransformerPagedKvKernels
                                                ::processHeadsFlashAttentionSplitKVFP16PackedPaged
                                        : TransformerPagedKvKernels
                                                ::processHeadsFlashAttentionSplitKVFP16Paged;
                unifiedLayer.task(
                        tp + "attention",
                        kernel,
                        context,
                        state.workspace.wrapQ,
                        state.workspace.wrapKeyCacheFP16,
                        state.workspace.wrapValueCacheFP16,
                        state.workspace.wrapAttSplit,
                        config.numberOfHeads(),
                        config.headSize(),
                        config.kvDim(),
                        config.kvMul(),
                        state.workspace.positionHolder,
                        layerIndex,
                        state.workspace.wrapBlockTable,
                        state.kvBlockCfg,
                        state.kvBlockStride,
                        attentionSplits);
            } else {
                unifiedLayer.task(
                        tp + "attention",
                        fp32LaneAttention
                                ? config.headSize() == LaneAttentionPolicy.NARROW_HEAD_SIZE
                                        ? TransformerPagedKvKernels
                                                ::processHeadsFlashAttentionSplitKVPagedLaneHead64
                                        : TransformerPagedKvKernels
                                                ::processHeadsFlashAttentionSplitKVPagedLaneHead128
                                : SplitKvAttentionPolicy.narrow()
                                        ? TransformerPagedKvKernels
                                                ::processHeadsFlashAttentionSplitKVPaged32
                                        : TransformerPagedKvKernels
                                                ::processHeadsFlashAttentionSplitKVPaged,
                        context,
                        state.workspace.wrapQ,
                        state.workspace.wrapKeyCache,
                        state.workspace.wrapValueCache,
                        state.workspace.wrapAttSplit,
                        config.numberOfHeads(),
                        config.headSize(),
                        config.kvDim(),
                        config.kvMul(),
                        state.workspace.positionHolder,
                        layerIndex,
                        state.workspace.wrapBlockTable,
                        state.kvBlockCfg,
                        state.kvBlockStride,
                        attentionSplits);
            }
            // The combine pass reads no KV, so it is the same task on both paths.
            return unifiedLayer.task(
                    tp + "attention_combine",
                    TransformerComputeKernelsLayered::combineSplitKVAttention,
                    context,
                    state.workspace.wrapAttSplit,
                    state.workspace.wrapXb,
                    config.numberOfHeads(),
                    config.headSize(),
                    attentionSplits);
        }
        if (useFp16KVCache()) {
            // Flash Attention over the half-precision KV cache (FP32 accumulation).
            // The scalar-read variant is an evaluation aid; the packed variant is the default.
            if (scalarFp16KeyValueReads) {
                return unifiedLayer.task(
                        tp + "attention",
                        TransformerPagedKvKernels::processHeadsFlashAttentionFP16ScalarPaged,
                        context,
                        state.workspace.wrapQ,
                        state.workspace.wrapKeyCacheFP16,
                        state.workspace.wrapValueCacheFP16,
                        state.workspace.wrapXb,
                        config.numberOfHeads(),
                        config.headSize(),
                        config.kvDim(),
                        config.kvMul(),
                        state.workspace.positionHolder,
                        layerIndex,
                        state.workspace.wrapBlockTable,
                        state.kvBlockCfg,
                        state.kvBlockStride);
            }
            return unifiedLayer.task(
                    tp + "attention",
                    TransformerPagedKvKernels::processHeadsFlashAttentionFP16Paged,
                    context,
                    state.workspace.wrapQ,
                    state.workspace.wrapKeyCacheFP16,
                    state.workspace.wrapValueCacheFP16,
                    state.workspace.wrapXb,
                    config.numberOfHeads(),
                    config.headSize(),
                    config.kvDim(),
                    config.kvMul(),
                    state.workspace.positionHolder,
                    layerIndex,
                    state.workspace.wrapBlockTable,
                    state.kvBlockCfg,
                    state.kvBlockStride);
        } else if (schedulerType == SchedulerType.NVIDIA) {
            // Flash Attention (optimized for NVIDIA GPUs)
            return unifiedLayer.task(
                    tp + "attention",
                    TransformerPagedKvKernels::processHeadsFlashAttentionPaged,
                    context,
                    state.workspace.wrapQ, // Query
                    state.workspace.wrapKeyCache, // Key cache
                    state.workspace.wrapValueCache, // Value cache
                    state.workspace.wrapXb, // Output
                    config.numberOfHeads(),
                    config.headSize(),
                    config.kvDim(),
                    config.kvMul(),
                    state.workspace.positionHolder,
                    layerIndex,
                    state.workspace.wrapBlockTable,
                    state.kvBlockCfg,
                    state.kvBlockStride);
        } else {
            // Standard parallel attention (for non-NVIDIA backends)
            return unifiedLayer.task(
                    tp + "attention",
                    TransformerPagedKvKernels::processHeadsParallelPaged,
                    state.workspace.wrapQ, // Query
                    state.workspace.wrapKeyCache, // Key cache
                    state.workspace.wrapValueCache, // Value cache
                    state.workspace.wrapXb, // Output
                    config.numberOfHeads(),
                    config.headSize(),
                    config.kvDim(),
                    config.kvMul(),
                    config.contextLength(), // seqLen parameter
                    state.workspace.positionHolder,
                    state.workspace.wrapAtt, // Attention weights buffer
                    layerIndex,
                    state.workspace.wrapBlockTable,
                    state.kvBlockCfg,
                    state.kvBlockStride);
        }
    }

    // @formatter:on

}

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
package org.beehive.jitllm.backend.tornado.layers;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.beehive.jitllm.backend.tornado.device.TornadoDevices;
import org.beehive.jitllm.backend.tornado.kernels.Lfm2Kernels;
import org.beehive.jitllm.backend.tornado.kernels.Qwen35AttentionKernels;
import org.beehive.jitllm.backend.tornado.kernels.Qwen3Kernels;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernels;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsLayered;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsQ4_K;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsQ5_K;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsQ6_K;
import org.beehive.jitllm.backend.tornado.kernels.TransformerPagedKvKernels;
import org.beehive.jitllm.backend.tornado.plan.FusedOperandSupport;
import org.beehive.jitllm.backend.tornado.scheduling.LaneAttentionPolicy;
import org.beehive.jitllm.backend.tornado.scheduling.SchedulerDetectionService;
import org.beehive.jitllm.backend.tornado.scheduling.SchedulerType;
import org.beehive.jitllm.backend.tornado.scheduling.SplitKvAttentionPolicy;
import org.beehive.jitllm.backend.tornado.scheduling.WorkerGridFactory;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.backend.tornado.workspace.TornadoWorkspace;
import org.beehive.jitllm.inference.state.Lfm2State;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.inference.weights.tornado.Lfm2TornadoWeights;
import org.beehive.jitllm.model.lfm2.Lfm2Configuration;
import org.beehive.jitllm.runtime.backend.BackendId;
import org.beehive.jitllm.runtime.tensor.DataType;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.WorkerGrid;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;

// @formatter:off
/**
 * The {@code lfm2moe} transformer layers, one task graph per layer, for single-token decode.
 *
 * <h2>Two independent choices per layer</h2>
 *
 * <p>The mixer is attention or the gated short convolution ({@link
 * Lfm2Configuration#isAttentionLayer(int)}), and the feed-forward is dense or a routed mixture of
 * experts ({@link Lfm2Configuration#isMoeLayer(int)}) — the same answers the host path uses. Both
 * mixers and both feed-forwards share one outer residual shape.
 *
 * <h2>The mixture of experts runs entirely on the device</h2>
 *
 * <p>The router's projection, the sigmoid top-k selection and the selected experts' projections are
 * consecutive tasks of one graph. The selection is written to a device buffer and the expert
 * kernels read their expert ids from it, so a token's routing never returns to the host, and only
 * the selected experts' rows are read from the stacked expert tensors.
 *
 * <h2>Every task is selected by the representation of the tensor it reads</h2>
 *
 * <p>The 24B mixes Q4_K, Q5_K and Q6_K experts with Q8_0 attention and dense layers. Nothing is
 * materialized; a representation with no kernel for a task is refused by name at construction.
 */
// @formatter:on
public class Lfm2Layers
        extends AbstractTransformerLayerTaskGraphs<Lfm2TornadoWeights, Lfm2Configuration> {

    /** Lanes per workgroup for a matrix-vector task: one workgroup reduces one output row. */
    private static final int MATVEC_LOCAL = 128;

    /** Lanes per workgroup for an elementwise task. */
    private static final int ELEMENTWISE_LOCAL = 128;

    private final Lfm2State lfm2State;

    /** The graph layer 0 consumes its activation from. */
    private final String activationGraphName;

    /** The dense projections, each weight's kernel chosen from its representation. */
    private final QuantizedProjections projections;

    /**
     * Whether these are the decode layers of a batched-prefill plan: layer 0 then binds the
     * key/value store, the block table and the convolution windows from the decode activation,
     * which relays them from the prompt's graphs, instead of uploading empty copies.
     */
    private final boolean afterBatchPrefill;

    public Lfm2Layers(
            Lfm2State state,
            Lfm2TornadoWeights weights,
            Lfm2Configuration config,
            SchedulerType schedulerType) {
        this(state, weights, config, schedulerType, GraphNames.ACTIVATION_UPDATE);
    }

    public Lfm2Layers(
            Lfm2State state,
            Lfm2TornadoWeights weights,
            Lfm2Configuration config,
            SchedulerType schedulerType,
            String activationGraphName) {
        this(state, weights, config, schedulerType, activationGraphName, false);
    }

    /** {@link #afterBatchPrefill} where {@code afterBatchPrefill}. */
    public Lfm2Layers(
            Lfm2State state,
            Lfm2TornadoWeights weights,
            Lfm2Configuration config,
            SchedulerType schedulerType,
            String activationGraphName,
            boolean afterBatchPrefill) {
        super(state, weights, config, schedulerType);
        this.afterBatchPrefill = afterBatchPrefill;
        this.lfm2State = state;
        this.activationGraphName = activationGraphName;
        this.projections =
                new QuantizedProjections(
                        context,
                        state.workspace,
                        MATVEC_LOCAL,
                        0,
                        shuffle32(),
                        TornadoDevices.current().backend().equals(BackendId.CUDA));
        setupFFNLayers();
    }

    /**
     * The split-KV partitions of decode attention over the FP16 cache, or 0 for the per-head
     * kernel: split where the lane-cooperative kernel exists for the head width on this device
     * (CUDA, 64-wide heads), as Qwen3 does.
     */
    private int attentionSplits() {
        return fp16Kv() && laneAttention(config.headSize())
                ? SplitKvAttentionPolicy.splits(State.SPLIT_KV)
                : 0;
    }

    // ── validation ────────────────────────────────────────────────────────────

    private TornadoTensor require(TornadoTensor[] tensors, int layer, String role) {
        TornadoTensor tensor = tensors == null || layer >= tensors.length ? null : tensors[layer];
        if (tensor == null) {
            throw new IllegalStateException(
                    "lfm2moe layer "
                            + layer
                            + " must carry "
                            + role
                            + ", which this model does not hold for it");
        }
        return tensor;
    }

    private static UnsupportedOperationException unsupported(
            int layer, String task, String role, DataType type) {
        return new UnsupportedOperationException(
                "lfm2moe layer "
                        + layer
                        + " task '"
                        + task
                        + "' reads "
                        + role
                        + " as "
                        + type
                        + ", for which this backend has no kernel. It is not converted to another"
                        + " representation to get one.");
    }

    private static void requireWholeBlocks(int layer, String role, DataType type, int n) {
        int blockSize =
                switch (type) {
                    case Q4_0, Q4_1, Q8_0 -> 32;
                    case Q4_K, Q5_K, Q6_K -> 256;
                    default -> 1;
                };
        if (n % blockSize != 0) {
            throw new UnsupportedOperationException(
                    "lfm2moe layer "
                            + layer
                            + " reads "
                            + role
                            + " as "
                            + type
                            + " with rows of "
                            + n
                            + " weights, not a whole number of "
                            + blockSize
                            + "-weight blocks");
        }
    }

    // ── per-representation matrix-vector dispatch ─────────────────────────────

    /**
     * {@code out = w · x}, or {@code wrapX += w · x}, by the representation {@code w} is in: the
     * F32 router here, every quantized weight through {@link QuantizedProjections}.
     */
    private void matVec(
            TaskGraph graph,
            int layer,
            String task,
            String role,
            TornadoTensor w,
            FloatArray x,
            FloatArray out,
            int n,
            int d,
            boolean residual) {
        requireWholeBlocks(layer, role, w.dataType(), n);
        if (w.dataType() == DataType.F32) {
            if (residual) {
                throw unsupported(layer, task, role, w.dataType());
            }
            if (warpRouter()) {
                graph.task(
                        task,
                        Lfm2Kernels::routerLogitsWarps,
                        context,
                        x,
                        out,
                        w.asFloatArray(),
                        n,
                        d);
                return;
            }
            graph.task(
                    task,
                    TransformerComputeKernelsLayered::matrixVectorGeneric,
                    context,
                    x,
                    out,
                    w.asFloatArray(),
                    n,
                    d,
                    MATVEC_LOCAL);
            return;
        }
        if (residual) {
            if (out != lfm2State.workspace.wrapX) {
                throw new IllegalStateException(
                        "lfm2moe layer " + layer + " task '" + task + "' adds into wrapX only");
            }
            projections.residualMatvec(graph, task + "_quantize", task, x, w, n, d);
        } else {
            projections.floatMatvec(graph, task, x, out, w, n, d);
        }
    }

    // ── the layer graphs ──────────────────────────────────────────────────────

    @Override
    protected TaskGraph createFFNLayerTaskGraph(int layerIndex) {
        return appendFFNLayer(null, layerIndex);
    }

    /**
     * Decode layers per graph. Every graph submission ends in a device wait: on CUDA about 19 µs of
     * idle GPU between two layer graphs, 40 of them per LFM2.5-24B-A2B token at one layer per
     * graph.
     */
    static final int LAYERS_PER_GRAPH = 8;

    @Override
    protected int layersPerGraph() {
        return LAYERS_PER_GRAPH;
    }

    /** The task-name prefix of the layer being built; see {@link #layerTaskPrefix}. */
    private String tp = "";

    @Override
    protected TaskGraph appendFFNLayer(TaskGraph existing, int layerIndex) {
        TaskGraph layer = existing != null ? existing : new TaskGraph(layerGraphName(layerIndex));
        tp = layerTaskPrefix(layerIndex);
        if (opensGraph(layerIndex)) {
            String predecessor =
                    layerIndex == firstLayer ? activationGraphName : layerGraphName(layerIndex - 1);
            layer.consumeFromDevice(predecessor, lfm2State.workspace.wrapX);
            configureLayerDataTransfers(layer, layerIndex);
        }
        transferLayerWeights(layer, layerIndex);

        if (normProjections(layerIndex)) {
            layer.task(
                    tp + "attn_rms_reduce",
                    TransformerComputeKernels::reductionOneBlockWithLayerWeighted,
                    context,
                    lfm2State.workspace.temp,
                    lfm2State.workspace.wrapX,
                    require(weights.rms_att_weightLayered, layerIndex, "attn_norm").asFloatArray(),
                    lfm2State.workspace.wrapXb,
                    config.dim(),
                    lfm2State.localSize);
        } else {
            normalize(
                    layer,
                    tp + "attn_rms_reduce",
                    tp + "attn_rms_finalize",
                    tp + "attn_rms_apply",
                    lfm2State.workspace.temp,
                    require(weights.rms_att_weightLayered, layerIndex, "attn_norm"));
        }

        if (config.isAttentionLayer(layerIndex)) {
            attentionBranch(layer, layerIndex);
        } else {
            shortConvBranch(layer, layerIndex);
        }

        if (normRouter(layerIndex)) {
            layer.task(
                    tp + "ffn_rms_reduce",
                    rmsReduceKernel(),
                    context,
                    lfm2State.workspace.tempFFN,
                    lfm2State.workspace.wrapX,
                    config.dim(),
                    config.rmsNormEps(),
                    lfm2State.localSize);
        } else {
            normalize(
                    layer,
                    tp + "ffn_rms_reduce",
                    tp + "ffn_rms_finalize",
                    tp + "ffn_rms_apply",
                    lfm2State.workspace.tempFFN,
                    require(weights.rms_ffn_weightLayered, layerIndex, "ffn_norm"));
        }

        if (config.isMoeLayer(layerIndex)) {
            mixtureOfExperts(layer, layerIndex);
        } else {
            denseFeedForward(layer, layerIndex);
        }

        if (closesGraph(layerIndex)) {
            layer.persistOnDevice(
                    lfm2State.workspace.wrapX,
                    keyStore(),
                    valueStore(),
                    lfm2State.workspace.wrapConvState);
        }
        return layer;
    }

    /** Whether {@code layerIndex} is the last layer of its graph. */
    private boolean closesGraph(int layerIndex) {
        return (layerIndex - firstLayer) % layersPerGraph() == layersPerGraph() - 1
                || layerIndex == config.numberOfLayers() - 1;
    }

    /** {@code xb = weight ⊙ rms(x)}: the reduction, its finalize where needed, and the apply. */
    private void normalize(
            TaskGraph layer,
            String reduce,
            String finalize,
            String apply,
            FloatArray scratch,
            TornadoTensor weight) {
        layer.task(
                reduce,
                rmsReduceKernel(),
                context,
                scratch,
                lfm2State.workspace.wrapX,
                config.dim(),
                config.rmsNormEps(),
                lfm2State.localSize);
        if (shouldUseFinalNormalization()) {
            layer.task(
                    finalize,
                    TransformerComputeKernelsLayered::reductionFinalNormalization,
                    context,
                    scratch,
                    config.dim(),
                    config.rmsNormEps());
        }
        layer.task(
                apply,
                TransformerComputeKernelsLayered::reductionOneBlock2WithLayer,
                context,
                lfm2State.workspace.wrapXb,
                lfm2State.workspace.wrapX,
                weight.asFloatArray(),
                scratch);
    }

    /**
     * {@code out = w · xb} for a projection of the attention norm's output: with the norm's
     * finalize and scale inside it where {@link #normProjections} holds, else from {@code wrapXb}.
     */
    private void normMatVec(
            TaskGraph layer,
            int layerIndex,
            String task,
            String role,
            TornadoTensor w,
            FloatArray out,
            int d) {
        if (!normProjections(layerIndex)) {
            matVec(
                    layer,
                    layerIndex,
                    task,
                    role,
                    w,
                    lfm2State.workspace.wrapXb,
                    out,
                    config.dim(),
                    d,
                    false);
            return;
        }
        requireWholeBlocks(layerIndex, role, w.dataType(), config.dim());
        projections.rmsScaleMatvec(
                layer,
                task,
                lfm2State.workspace.wrapXb,
                lfm2State.workspace.temp,
                out,
                w,
                config.dim(),
                d,
                config.rmsNormEps());
    }

    /**
     * Whether layer {@code layerIndex}'s attention norm finalizes and scales inside the projections
     * that read it ({@code conv_in_proj}, or {@code attn_q/k/v_proj}), two dispatches fewer: on
     * Metal, when each is a SIMD-group Q4_K projection.
     */
    private boolean normProjections(int layerIndex) {
        if (!TornadoDevices.current().backend().equals(BackendId.METAL)
                || !shouldUseFinalNormalization()) {
            return false;
        }
        if (config.isAttentionLayer(layerIndex)) {
            return simdgroupRmsScale(weights.wqLayered, layerIndex)
                    && simdgroupRmsScale(weights.wkLayered, layerIndex)
                    && simdgroupRmsScale(weights.wvLayered, layerIndex);
        }
        return simdgroupRmsScale(weights.convInProj, layerIndex);
    }

    private boolean simdgroupRmsScale(TornadoTensor[] tensors, int layer) {
        return tensors != null
                && layer < tensors.length
                && tensors[layer] != null
                && projections.simdgroupRmsScale(tensors[layer]);
    }

    /** Whether this state's key/value store is half precision. */
    private boolean fp16Kv() {
        return state.usesFp16KeyValueCache();
    }

    private Object keyStore() {
        return fp16Kv() ? state.workspace.wrapKeyCacheFP16 : state.workspace.wrapKeyCache;
    }

    private Object valueStore() {
        return fp16Kv() ? state.workspace.wrapValueCacheFP16 : state.workspace.wrapValueCache;
    }

    /**
     * Grouped-query attention with per-head query/key RMS norms and NEOX RoPE over the whole head,
     * from {@code wrapXb} back into {@code wrapX}.
     */
    private void attentionBranch(TaskGraph layer, int layerIndex) {
        final int headDim = config.headSize();
        final int kvDim = config.kvDim();
        var ws = lfm2State.workspace;

        normMatVec(
                layer,
                layerIndex,
                tp + "attn_q_proj",
                "attn_q",
                require(weights.wqLayered, layerIndex, "attn_q"),
                ws.wrapQ,
                config.dim());
        normMatVec(
                layer,
                layerIndex,
                tp + "attn_k_proj",
                "attn_k",
                require(weights.wkLayered, layerIndex, "attn_k"),
                ws.wrapK,
                kvDim);
        normMatVec(
                layer,
                layerIndex,
                tp + "attn_v_proj",
                "attn_v",
                require(weights.wvLayered, layerIndex, "attn_v"),
                ws.wrapV,
                kvDim);

        layer.task(
                tp + "attn_qk_norm",
                Qwen3Kernels::fusedQKRmsNorm,
                context,
                ws.wrapQ,
                ws.wrapK,
                require(weights.attnQNorm, layerIndex, "attn_q_norm").asFloatArray(),
                require(weights.attnKNorm, layerIndex, "attn_k_norm").asFloatArray(),
                config.numberOfHeads(),
                config.numberOfKeyValueHeads(),
                headDim,
                headDim,
                config.rmsNormEps());

        // NEOX rotation over the whole head: the partial-rotation kernel with the rotary width
        // equal to the head's.
        layer.task(
                tp + "attn_rope",
                Qwen35AttentionKernels::ropeNeoxPartial,
                context,
                ws.positionHolder,
                ws.wrapQ,
                ws.wrapK,
                weights.freq_cis_realFlat.asFloatArray(),
                weights.freq_cis_imagFlat.asFloatArray(),
                config.numberOfHeads(),
                config.numberOfKeyValueHeads(),
                headDim,
                headDim);

        // The store is sized by the layers that attend; this layer addresses it by its dense
        // index.
        int kvLayer = config.keyValueLayerIndex(layerIndex);
        if (fp16Kv()) {
            layer.task(
                    tp + "attn_kv_append",
                    Qwen35AttentionKernels::appendKeyValueFP16Paged,
                    context,
                    ws.positionHolder,
                    ws.wrapK,
                    ws.wrapV,
                    ws.wrapKeyCacheFP16,
                    ws.wrapValueCacheFP16,
                    ws.wrapBlockTable,
                    kvDim,
                    kvLayer,
                    lfm2State.kvBlockCfg,
                    lfm2State.kvBlockStride);
            if (attentionSplits() > 0) {
                // Flash-decoding: each head's positions across several workgroups of whole
                // warps, merged by a combine pass, so a long context keeps the device busy.
                layer.task(
                        tp + "attention",
                        LaneAttentionPolicy.kernel(headDim),
                        context,
                        ws.wrapQ,
                        ws.wrapKeyCacheFP16,
                        ws.wrapValueCacheFP16,
                        ws.wrapAttSplit,
                        config.numberOfHeads(),
                        headDim,
                        kvDim,
                        config.kvMul(),
                        ws.positionHolder,
                        kvLayer,
                        ws.wrapBlockTable,
                        lfm2State.kvBlockCfg,
                        lfm2State.kvBlockStride,
                        attentionSplits());
                layer.task(
                        tp + "attention_combine",
                        TransformerComputeKernelsLayered::combineSplitKVAttention,
                        context,
                        ws.wrapAttSplit,
                        ws.wrapXb,
                        config.numberOfHeads(),
                        headDim,
                        attentionSplits());
            } else {
                layer.task(
                        tp + "attention",
                        TransformerPagedKvKernels::processHeadsFlashAttentionFP16Paged,
                        context,
                        ws.wrapQ,
                        ws.wrapKeyCacheFP16,
                        ws.wrapValueCacheFP16,
                        ws.wrapXb,
                        config.numberOfHeads(),
                        headDim,
                        kvDim,
                        config.kvMul(),
                        ws.positionHolder,
                        kvLayer,
                        ws.wrapBlockTable,
                        lfm2State.kvBlockCfg,
                        lfm2State.kvBlockStride);
            }
        } else {
            layer.task(
                    tp + "attn_kv_append",
                    Qwen35AttentionKernels::appendKeyValuePaged,
                    context,
                    ws.positionHolder,
                    ws.wrapK,
                    ws.wrapV,
                    ws.wrapKeyCache,
                    ws.wrapValueCache,
                    ws.wrapBlockTable,
                    kvDim,
                    kvLayer,
                    lfm2State.kvBlockCfg,
                    lfm2State.kvBlockStride);
            layer.task(
                    tp + "attention",
                    TransformerPagedKvKernels::processHeadsFlashAttentionPaged,
                    context,
                    ws.wrapQ,
                    ws.wrapKeyCache,
                    ws.wrapValueCache,
                    ws.wrapXb,
                    config.numberOfHeads(),
                    headDim,
                    kvDim,
                    config.kvMul(),
                    ws.positionHolder,
                    kvLayer,
                    ws.wrapBlockTable,
                    lfm2State.kvBlockCfg,
                    lfm2State.kvBlockStride);
        }

        matVec(
                layer,
                layerIndex,
                tp + "attn_output_proj",
                "attn_output",
                require(weights.woLayered, layerIndex, "attn_output"),
                ws.wrapXb,
                ws.wrapX,
                config.dim(),
                config.dim(),
                true);
    }

    /**
     * The gated short convolution, from {@code wrapXb} back into {@code wrapX}: {@code in_proj},
     * the convolution with both gates, and {@code out_proj} folding the residual.
     */
    private void shortConvBranch(TaskGraph layer, int layerIndex) {
        var ws = lfm2State.workspace;
        normMatVec(
                layer,
                layerIndex,
                tp + "conv_in_proj",
                "shortconv.in_proj",
                require(weights.convInProj, layerIndex, "shortconv.in_proj"),
                ws.wrapSsmQkv,
                config.shortConvProjectionDim());
        layer.task(
                tp + "conv",
                Lfm2Kernels::shortConv,
                context,
                ws.wrapSsmQkv,
                require(weights.convKernel, layerIndex, "shortconv.conv").asFloatArray(),
                ws.wrapConvState,
                ws.wrapSsmConvOut,
                config.dim(),
                config.shortConvCache(),
                config.convLayerIndex(layerIndex) * config.convStateSize());
        matVec(
                layer,
                layerIndex,
                tp + "conv_out_proj",
                "shortconv.out_proj",
                require(weights.convOutProj, layerIndex, "shortconv.out_proj"),
                ws.wrapSsmConvOut,
                ws.wrapX,
                config.dim(),
                config.dim(),
                true);
    }

    /** The dense SwiGLU of the leading layers, from {@code wrapXb} back into {@code wrapX}. */
    private void denseFeedForward(TaskGraph layer, int layerIndex) {
        var ws = lfm2State.workspace;
        TornadoTensor gate = require(weights.w1Layered, layerIndex, "ffn_gate");
        TornadoTensor up = require(weights.w3Layered, layerIndex, "ffn_up");
        requireWholeBlocks(layerIndex, "ffn_gate", gate.dataType(), config.dim());
        projections.gateUp(layer, tp + "ffn_gate_up", gate, up, config.dim(), config.hiddenDim());
        matVec(
                layer,
                layerIndex,
                tp + "ffn_down_proj",
                "ffn_down",
                require(weights.w2Layered, layerIndex, "ffn_down"),
                ws.wrapHb,
                ws.wrapX,
                config.hiddenDim(),
                config.dim(),
                true);
    }

    /**
     * The routed feed-forward: router projection, sigmoid top-k selection, the selected experts'
     * gate/up with SwiGLU, and their down projections weighted into {@code wrapX}.
     */
    private void mixtureOfExperts(TaskGraph layer, int layerIndex) {
        var ws = lfm2State.workspace;
        final int dim = config.dim();
        final int expertHidden = config.expertHiddenDim();
        final int used = config.expertUsedCount();

        if (normRouter(layerIndex)) {
            layer.task(
                    tp + "moe_router",
                    Lfm2Kernels::routerLogitsRmsApply,
                    context,
                    ws.wrapX,
                    ws.wrapXb,
                    require(weights.rms_ffn_weightLayered, layerIndex, "ffn_norm").asFloatArray(),
                    ws.tempFFN,
                    ws.wrapRouterLogits,
                    weights.ffnGateInp[layerIndex].asFloatArray(),
                    dim,
                    config.expertCount(),
                    config.rmsNormEps());
        } else {
            matVec(
                    layer,
                    layerIndex,
                    tp + "moe_router",
                    "ffn_gate_inp",
                    require(weights.ffnGateInp, layerIndex, "ffn_gate_inp"),
                    ws.wrapXb,
                    ws.wrapRouterLogits,
                    dim,
                    config.expertCount(),
                    false);
        }
        if (!selectGateUp(layerIndex)) {
            layer.task(
                    tp + "moe_select",
                    simdgroupSelect()
                            ? Lfm2Kernels::selectExpertsSigmoidSimdgroup
                            : Lfm2Kernels::selectExpertsSigmoid,
                    context,
                    ws.wrapRouterLogits,
                    require(weights.expProbsBias, layerIndex, "exp_probs_b").asFloatArray(),
                    ws.wrapSelectedExperts,
                    ws.wrapSelectedExpertWeights,
                    config.expertCount(),
                    used);
        }

        TornadoTensor gate = require(weights.ffnGateExps, layerIndex, "ffn_gate_exps");
        TornadoTensor up = require(weights.ffnUpExps, layerIndex, "ffn_up_exps");
        TornadoTensor down = require(weights.ffnDownExps, layerIndex, "ffn_down_exps");
        FusedOperandSupport.requireUniform(
                "lfm2moe layer " + layerIndex + " expert gate/up",
                List.of("ffn_gate_exps", "ffn_up_exps"),
                gate,
                up);
        requireWholeBlocks(layerIndex, "ffn_gate_exps", gate.dataType(), dim);
        requireWholeBlocks(layerIndex, "ffn_down_exps", down.dataType(), expertHidden);

        if (selectGateUp(layerIndex)) {
            layer.task(
                    tp + "moe_gate_up",
                    gate.dataType() == DataType.Q4_K
                            ? TransformerComputeKernelsQ4_K::expertGateUpSiLUQ4_KSimdgroupSelect
                            : TransformerComputeKernelsQ5_K::expertGateUpSiLUQ5_KSimdgroupSelect,
                    context,
                    ws.wrapXb,
                    ws.wrapHb,
                    gate.asByteArray(),
                    up.asByteArray(),
                    ws.wrapRouterLogits,
                    require(weights.expProbsBias, layerIndex, "exp_probs_b").asFloatArray(),
                    ws.wrapSelectedExperts,
                    ws.wrapSelectedExpertWeights,
                    config.expertCount(),
                    dim,
                    expertHidden,
                    used);
        } else if (simdgroupExperts(gate.dataType(), true)) {
            layer.task(
                    tp + "moe_gate_up",
                    gate.dataType() == DataType.Q4_K
                            ? TransformerComputeKernelsQ4_K::expertGateUpSiLUQ4_KSimdgroup
                            : warpExperts()
                                    ? TransformerComputeKernelsQ5_K::expertGateUpSiLUQ5_KSimdgroup
                                    : TransformerComputeKernelsQ5_K::expertGateUpSiLUQ5_KSimd32,
                    context,
                    ws.wrapXb,
                    ws.wrapHb,
                    gate.asByteArray(),
                    up.asByteArray(),
                    ws.wrapSelectedExperts,
                    dim,
                    expertHidden,
                    used);
        } else if (q8Experts(gate.dataType())) {
            layer.task(
                    tp + "moe_gate_up",
                    Lfm2Kernels::expertGateUpSiLUQ8_0Simdgroup,
                    context,
                    ws.wrapXb,
                    ws.wrapHb,
                    gate.asByteArray(),
                    up.asByteArray(),
                    ws.wrapSelectedExperts,
                    dim,
                    expertHidden,
                    used);
        } else {
            expertGateUpGeneric(layer, layerIndex, gate, up);
        }
        if (simdgroupExperts(down.dataType(), false)) {
            layer.task(
                    tp + "moe_down",
                    switch (down.dataType()) {
                        case Q4_K ->
                                TransformerComputeKernelsQ4_K::expertDownResidualQ4_KWarpPerSlot;
                        case Q5_K ->
                                TransformerComputeKernelsQ5_K::expertDownResidualQ5_KWarpPerSlot;
                        default ->
                                warpExperts()
                                        ? TransformerComputeKernelsQ6_K
                                                ::expertDownResidualQ6_KWarpPerSlot
                                        : TransformerComputeKernelsQ6_K
                                                ::expertDownResidualQ6_KSimd32;
                    },
                    context,
                    ws.wrapHb,
                    ws.wrapX,
                    down.asByteArray(),
                    ws.wrapSelectedExperts,
                    ws.wrapSelectedExpertWeights,
                    dim,
                    expertHidden,
                    used);
        } else if (q8Experts(down.dataType()) && used <= Lfm2Kernels.Q8_MAX_SLOTS) {
            layer.task(
                    tp + "moe_down",
                    Lfm2Kernels::expertDownResidualQ8_0WarpPerSlot,
                    context,
                    ws.wrapHb,
                    ws.wrapX,
                    down.asByteArray(),
                    ws.wrapSelectedExperts,
                    ws.wrapSelectedExpertWeights,
                    dim,
                    expertHidden,
                    used);
        } else {
            expertDownGeneric(layer, layerIndex, down);
        }
    }

    /**
     * Whether an expert tensor in {@code type} projects through the SIMD-group kernels on a device
     * with a 32-lane shuffle, as {@code QuantizedProjections} decides for the dense ones: Q4_K and
     * Q5_K gate/up, Q4_K, Q5_K and Q6_K down.
     */
    private static boolean q8Experts(DataType type) {
        return type == DataType.Q8_0 && shuffle32() && Q8_SIMDGROUP_EXPERTS;
    }

    /**
     * {@code -Djitllm.lfm2.q8SimdgroupExperts=false}: Q8_0 experts on the one-row-per-work-group
     * kernels instead of {@link Lfm2Kernels#expertGateUpSiLUQ8_0Simdgroup} and {@link
     * Lfm2Kernels#expertDownResidualQ8_0WarpPerSlot}.
     */
    private static final boolean Q8_SIMDGROUP_EXPERTS =
            !"false".equalsIgnoreCase(System.getProperty("jitllm.lfm2.q8SimdgroupExperts"));

    private static boolean simdgroupExperts(DataType type, boolean gateUp) {
        boolean kernel =
                type == DataType.Q4_K
                        || type == DataType.Q5_K
                        || (!gateUp && type == DataType.Q6_K);
        return kernel && shuffle32();
    }

    /**
     * Whether the 32-lane shuffle reductions the SIMD-group kernels end with are verified on this
     * device: Metal's grant, and CUDA's warp shuffle, which the packed kernels already reduce with.
     * Not OpenCL, whose backend miscompiles the shuffle.
     */
    /**
     * Whether the F32 router runs four warps per row ({@code Lfm2Kernels.routerLogitsWarps}): on
     * CUDA, where the workgroup-per-row kernel leaves most lanes waiting on its reduction tree.
     */
    private boolean warpRouter() {
        return TornadoDevices.current().backend().equals(BackendId.CUDA) && config.dim() % 128 == 0;
    }

    /**
     * Whether layer {@code layerIndex}'s FFN norm finalizes and applies inside its router ({@code
     * Lfm2Kernels.routerLogitsRmsApply}), two dispatches fewer: on Metal, for an F32 router.
     */
    private boolean normRouter(int layerIndex) {
        return TornadoDevices.current().backend().equals(BackendId.METAL)
                && config.isMoeLayer(layerIndex)
                && weights.ffnGateInp[layerIndex] != null
                && weights.ffnGateInp[layerIndex].dataType() == DataType.F32
                && shouldUseFinalNormalization()
                && config.dim() % lfm2State.localSize == 0
                && config.dim() <= Lfm2Kernels.ROUTER_NORM_MAX_DIM;
    }

    /**
     * Whether Q5_K gate/up and Q6_K down take {@code expertGateUpSiLUQ5_KSimdgroup} and {@code
     * expertDownResidualQ6_KWarpPerSlot}: on CUDA. Metal keeps the {@code Simd32} kernels.
     */
    public static boolean warpExperts() {
        return TornadoDevices.current().backend().equals(BackendId.CUDA);
    }

    /**
     * Whether layer {@code layerIndex}'s expert gate/up also selects the experts ({@code
     * expertGateUpSiLUQ4_KSimdgroupSelect}, {@code expertGateUpSiLUQ5_KSimdgroupSelect}), one
     * dispatch fewer: on CUDA, for warp Q4_K and Q5_K gate/up and at most {@code
     * Lfm2Kernels.REGISTER_EXPERTS} experts.
     */
    private boolean selectGateUp(int layerIndex) {
        if (!warpExperts()
                || !config.isMoeLayer(layerIndex)
                || weights.ffnGateExps[layerIndex] == null
                || config.expertCount() > Lfm2Kernels.REGISTER_EXPERTS) {
            return false;
        }
        DataType type = weights.ffnGateExps[layerIndex].dataType();
        return (type == DataType.Q4_K || type == DataType.Q5_K) && simdgroupExperts(type, true);
    }

    public static boolean shuffle32() {
        return SchedulerDetectionService.isSubgroupShuffle32Supported()
                || TornadoDevices.current().backend().equals(BackendId.CUDA);
    }

    /** The selected experts' gate/up with SwiGLU, one workgroup per (slot, row). */
    private void expertGateUpGeneric(
            TaskGraph layer, int layerIndex, TornadoTensor gate, TornadoTensor up) {
        var ws = lfm2State.workspace;
        final int dim = config.dim();
        final int expertHidden = config.expertHiddenDim();
        final int used = config.expertUsedCount();
        switch (gate.dataType()) {
            case Q4_K ->
                    layer.task(
                            tp + "moe_gate_up",
                            Lfm2Kernels::expertGateUpSiLUQ4_K,
                            context,
                            ws.wrapXb,
                            ws.wrapHb,
                            gate.asByteArray(),
                            up.asByteArray(),
                            ws.wrapSelectedExperts,
                            dim,
                            expertHidden,
                            used,
                            MATVEC_LOCAL);
            case Q5_K ->
                    layer.task(
                            tp + "moe_gate_up",
                            Lfm2Kernels::expertGateUpSiLUQ5_K,
                            context,
                            ws.wrapXb,
                            ws.wrapHb,
                            gate.asByteArray(),
                            up.asByteArray(),
                            ws.wrapSelectedExperts,
                            dim,
                            expertHidden,
                            used,
                            MATVEC_LOCAL);
            case Q6_K ->
                    layer.task(
                            tp + "moe_gate_up",
                            Lfm2Kernels::expertGateUpSiLUQ6_K,
                            context,
                            ws.wrapXb,
                            ws.wrapHb,
                            gate.asByteArray(),
                            up.asByteArray(),
                            ws.wrapSelectedExperts,
                            dim,
                            expertHidden,
                            used,
                            MATVEC_LOCAL);
            case Q8_0 ->
                    layer.task(
                            tp + "moe_gate_up",
                            Lfm2Kernels::expertGateUpSiLUQ8_0,
                            context,
                            ws.wrapXb,
                            ws.wrapHb,
                            gate.asByteArray(),
                            up.asByteArray(),
                            ws.wrapSelectedExperts,
                            dim,
                            expertHidden,
                            used,
                            MATVEC_LOCAL);
            default ->
                    throw unsupported(layerIndex, "moe_gate_up", "ffn_gate_exps", gate.dataType());
        }
    }

    /**
     * The selected experts' down projections weighted into {@code wrapX}, one workgroup per row.
     */
    private void expertDownGeneric(TaskGraph layer, int layerIndex, TornadoTensor down) {
        var ws = lfm2State.workspace;
        final int dim = config.dim();
        final int expertHidden = config.expertHiddenDim();
        final int used = config.expertUsedCount();
        switch (down.dataType()) {
            case Q4_K ->
                    layer.task(
                            tp + "moe_down",
                            Lfm2Kernels::expertDownResidualQ4_K,
                            context,
                            ws.wrapHb,
                            ws.wrapX,
                            down.asByteArray(),
                            ws.wrapSelectedExperts,
                            ws.wrapSelectedExpertWeights,
                            dim,
                            expertHidden,
                            used,
                            MATVEC_LOCAL);
            case Q5_K ->
                    layer.task(
                            tp + "moe_down",
                            Lfm2Kernels::expertDownResidualQ5_K,
                            context,
                            ws.wrapHb,
                            ws.wrapX,
                            down.asByteArray(),
                            ws.wrapSelectedExperts,
                            ws.wrapSelectedExpertWeights,
                            dim,
                            expertHidden,
                            used,
                            MATVEC_LOCAL);
            case Q6_K ->
                    layer.task(
                            tp + "moe_down",
                            Lfm2Kernels::expertDownResidualQ6_K,
                            context,
                            ws.wrapHb,
                            ws.wrapX,
                            down.asByteArray(),
                            ws.wrapSelectedExperts,
                            ws.wrapSelectedExpertWeights,
                            dim,
                            expertHidden,
                            used,
                            MATVEC_LOCAL);
            case Q8_0 ->
                    layer.task(
                            tp + "moe_down",
                            Lfm2Kernels::expertDownResidualQ8_0,
                            context,
                            ws.wrapHb,
                            ws.wrapX,
                            down.asByteArray(),
                            ws.wrapSelectedExperts,
                            ws.wrapSelectedExpertWeights,
                            dim,
                            expertHidden,
                            used,
                            MATVEC_LOCAL);
            default -> throw unsupported(layerIndex, "moe_down", "ffn_down_exps", down.dataType());
        }
    }

    // ── transfers ─────────────────────────────────────────────────────────────

    /**
     * This layer's weights, bound in the graph that reads them: read in place from the mapped file
     * on a device that shares memory with the host, uploaded once otherwise ({@link
     * org.beehive.jitllm.backend.tornado.plan.UnifiedMemoryWeights}).
     */
    private void transferLayerWeights(TaskGraph layer, int layerIndex) {
        List<Object> tensors = new ArrayList<>();
        tensors.add(require(weights.rms_att_weightLayered, layerIndex, "attn_norm").asFloatArray());
        tensors.add(require(weights.rms_ffn_weightLayered, layerIndex, "ffn_norm").asFloatArray());
        if (config.isMoeLayer(layerIndex)) {
            tensors.add(deviceArray(require(weights.ffnGateInp, layerIndex, "ffn_gate_inp")));
            tensors.add(require(weights.expProbsBias, layerIndex, "exp_probs_b").asFloatArray());
            tensors.add(deviceArray(require(weights.ffnGateExps, layerIndex, "ffn_gate_exps")));
            tensors.add(deviceArray(require(weights.ffnUpExps, layerIndex, "ffn_up_exps")));
            tensors.add(deviceArray(require(weights.ffnDownExps, layerIndex, "ffn_down_exps")));
        } else {
            tensors.add(deviceArray(require(weights.w1Layered, layerIndex, "ffn_gate")));
            tensors.add(deviceArray(require(weights.w2Layered, layerIndex, "ffn_down")));
            tensors.add(deviceArray(require(weights.w3Layered, layerIndex, "ffn_up")));
        }
        if (config.isAttentionLayer(layerIndex)) {
            tensors.add(deviceArray(require(weights.wqLayered, layerIndex, "attn_q")));
            tensors.add(deviceArray(require(weights.wkLayered, layerIndex, "attn_k")));
            tensors.add(deviceArray(require(weights.wvLayered, layerIndex, "attn_v")));
            tensors.add(deviceArray(require(weights.woLayered, layerIndex, "attn_output")));
            tensors.add(require(weights.attnQNorm, layerIndex, "attn_q_norm").asFloatArray());
            tensors.add(require(weights.attnKNorm, layerIndex, "attn_k_norm").asFloatArray());
        } else {
            tensors.add(deviceArray(require(weights.convInProj, layerIndex, "shortconv.in_proj")));
            tensors.add(require(weights.convKernel, layerIndex, "shortconv.conv").asFloatArray());
            tensors.add(
                    deviceArray(require(weights.convOutProj, layerIndex, "shortconv.out_proj")));
        }
        bindPrepacked(layer, lfm2State.workspace, weights, layerIndex);
        tensors.removeIf(lfm2State.workspace.prepacking::prepackedArray);
        bindLayerWeights(layer, tensors.toArray());
    }

    /**
     * Binds layer {@code layerIndex}'s prepacked projections in {@code graph}: from the graph that
     * bound them first, or, in that graph, through the prepacker, which rearranges them on the
     * device before any layer graph runs. Example: LFM2.5's Q8_0 attention on CUDA, prepacked in
     * {@code prepack_batchPrefillLayer_3} and bound from {@code batchPrefillLayer_3} by {@code
     * layer_3}.
     */
    static void bindPrepacked(
            TaskGraph graph, TornadoWorkspace ws, Lfm2TornadoWeights weights, int layerIndex) {
        List<TornadoTensor> fresh = new ArrayList<>();
        Map<String, List<Object>> bound = new LinkedHashMap<>();
        for (TornadoTensor[] role : weights.projections()) {
            TornadoTensor w = role == null || layerIndex >= role.length ? null : role[layerIndex];
            if (w == null || !ws.prepacking.prepacked(w)) {
                continue;
            }
            String owner = ws.weightBindings.owner(w.asByteArray());
            if (owner == null) {
                fresh.add(w);
            } else {
                bound.computeIfAbsent(owner, o -> new ArrayList<>()).add(w.asByteArray());
            }
        }
        bound.forEach((owner, arrays) -> graph.consumeFromDevice(owner, arrays.toArray()));
        if (!fresh.isEmpty()) {
            ws.prepacker.configureGraphInputs(graph, ws.prepacking, fresh.toArray());
            fresh.forEach(w -> ws.weightBindings.record(w.asByteArray(), graph.getTaskGraphName()));
        }
    }

    private static Object deviceArray(TornadoTensor tensor) {
        return switch (tensor.dataType()) {
            case F32 -> tensor.asFloatArray();
            case F16 -> tensor.asHalfFloatArray();
            default -> tensor.asByteArray();
        };
    }

    @Override
    protected TaskGraph configureLayerDataTransfers(TaskGraph layer, int layerIndex) {
        var ws = lfm2State.workspace;
        if (layerIndex == 0 && afterBatchPrefill) {
            layer.transferToDevice(
                    DataTransferMode.EVERY_EXECUTION, ws.positionHolder, ws.temp, ws.tempFFN);
            layer.consumeFromDevice(
                    activationGraphName,
                    keyStore(),
                    valueStore(),
                    ws.wrapBlockTable,
                    ws.wrapConvState);
            layer.transferToDevice(
                    DataTransferMode.FIRST_EXECUTION,
                    context,
                    ws.wrapXb,
                    ws.wrapQ,
                    ws.wrapK,
                    ws.wrapV,
                    ws.wrapAtt,
                    ws.wrapAttSplit,
                    ws.wrapHb,
                    ws.wrapHb2,
                    ws.wrapSsmQkv,
                    ws.wrapSsmConvOut,
                    ws.wrapRouterLogits,
                    ws.wrapSelectedExperts,
                    ws.wrapSelectedExpertWeights);
        } else if (layerIndex == 0) {
            layer.transferToDevice(
                    DataTransferMode.EVERY_EXECUTION,
                    ws.positionHolder,
                    ws.temp,
                    ws.tempFFN,
                    ws.wrapBlockTable);
            // The convolution windows persist across tokens and are updated in place: uploaded
            // once, zeroed, and never read back.
            layer.transferToDevice(
                    DataTransferMode.FIRST_EXECUTION,
                    context,
                    ws.wrapXb,
                    ws.wrapQ,
                    ws.wrapK,
                    ws.wrapV,
                    keyStore(),
                    valueStore(),
                    ws.wrapAtt,
                    ws.wrapAttSplit,
                    ws.wrapHb,
                    ws.wrapHb2,
                    ws.wrapSsmQkv,
                    ws.wrapSsmConvOut,
                    ws.wrapConvState,
                    ws.wrapRouterLogits,
                    ws.wrapSelectedExperts,
                    ws.wrapSelectedExpertWeights);
        } else {
            String predecessor = layerGraphName(layerIndex - 1);
            layer.consumeFromDevice(
                    predecessor,
                    context,
                    ws.wrapXb,
                    ws.wrapQ,
                    ws.wrapK,
                    ws.wrapV,
                    keyStore(),
                    valueStore(),
                    ws.wrapAtt,
                    ws.wrapAttSplit,
                    ws.wrapHb,
                    ws.wrapHb2,
                    ws.wrapSsmQkv,
                    ws.wrapSsmConvOut,
                    ws.wrapConvState,
                    ws.wrapRouterLogits,
                    ws.wrapSelectedExperts,
                    ws.wrapSelectedExpertWeights,
                    ws.positionHolder,
                    ws.temp,
                    ws.tempFFN,
                    ws.wrapBlockTable);
        }
        return layer;
    }

    // ── worker grids ──────────────────────────────────────────────────────────

    @Override
    public GridScheduler updateGridScheduler(GridScheduler scheduler) {
        WorkerGrid rmsReduce =
                rmsReduceWorker(
                        WorkerGridFactory.createRmsNormWorker(config.dim(), state.localSize));
        WorkerGrid rmsApply = WorkerGridFactory.createRmsNormWorker(config.dim(), state.localSize);
        WorkerGrid rmsFinalize =
                WorkerGridFactory.createRmsNormWorker(config.dim(), state.localSize);

        final int headDim = config.headSize();
        WorkerGrid qkNorm =
                WorkerGridFactory.genericWorker(
                        (config.numberOfHeads() + config.numberOfKeyValueHeads()) * headDim,
                        headDim);
        WorkerGrid rope =
                WorkerGridFactory.genericWorker(config.numberOfHeads() * (headDim / 2), 32);
        WorkerGrid kvAppend = WorkerGridFactory.genericWorker(config.kvDim(), ELEMENTWISE_LOCAL);
        WorkerGrid attention =
                attentionSplits() > 0
                        ? LaneAttentionPolicy.worker(
                                config.numberOfHeads() * attentionSplits(), headDim)
                        : WorkerGridFactory.createAttentionWorker(config.numberOfHeads(), headDim);
        WorkerGrid attentionCombine =
                WorkerGridFactory.createAttentionWorker(config.numberOfHeads(), headDim);
        WorkerGrid conv = WorkerGridFactory.genericWorker(config.dim(), ELEMENTWISE_LOCAL);
        WorkerGrid single =
                simdgroupSelect()
                        ? WorkerGridFactory.genericWorker(32, 32)
                        : WorkerGridFactory.genericWorker(1, 1);

        for (int layer = 0; layer < config.numberOfLayers(); layer++) {
            String prefix = layerGraphName(layer) + "." + layerTaskPrefix(layer);
            scheduler.addWorkerGrid(prefix + "attn_rms_reduce", rmsReduce);
            scheduler.addWorkerGrid(prefix + "ffn_rms_reduce", rmsReduce);
            if (shouldUseFinalNormalization()) {
                if (!normProjections(layer)) {
                    scheduler.addWorkerGrid(prefix + "attn_rms_finalize", rmsFinalize);
                }
                if (!normRouter(layer)) {
                    scheduler.addWorkerGrid(prefix + "ffn_rms_finalize", rmsFinalize);
                }
            }
            if (!normProjections(layer)) {
                scheduler.addWorkerGrid(prefix + "attn_rms_apply", rmsApply);
            }
            if (!normRouter(layer)) {
                scheduler.addWorkerGrid(prefix + "ffn_rms_apply", rmsApply);
            }

            if (config.isAttentionLayer(layer)) {
                scheduler.addWorkerGrid(prefix + "attn_q_proj", matVecWorker(config.dim()));
                scheduler.addWorkerGrid(prefix + "attn_k_proj", matVecWorker(config.kvDim()));
                scheduler.addWorkerGrid(prefix + "attn_v_proj", matVecWorker(config.kvDim()));
                scheduler.addWorkerGrid(prefix + "attn_qk_norm", qkNorm);
                scheduler.addWorkerGrid(prefix + "attn_rope", rope);
                scheduler.addWorkerGrid(prefix + "attn_kv_append", kvAppend);
                scheduler.addWorkerGrid(prefix + "attention", attention);
                scheduler.addWorkerGrid(prefix + "attention_combine", attentionCombine);
                scheduler.addWorkerGrid(prefix + "attn_output_proj", matVecWorker(config.dim()));
            } else {
                scheduler.addWorkerGrid(
                        prefix + "conv_in_proj", matVecWorker(config.shortConvProjectionDim()));
                scheduler.addWorkerGrid(prefix + "conv", conv);
                scheduler.addWorkerGrid(prefix + "conv_out_proj", matVecWorker(config.dim()));
            }

            if (config.isMoeLayer(layer)) {
                scheduler.addWorkerGrid(
                        prefix + "moe_router",
                        warpRouter()
                                ? WorkerGridFactory.genericWorker(
                                        (config.expertCount() + Lfm2Kernels.ROUTER_ROWS - 1)
                                                / Lfm2Kernels.ROUTER_ROWS
                                                * 256,
                                        256)
                                : matVecWorker(config.expertCount()));
                if (!selectGateUp(layer)) {
                    scheduler.addWorkerGrid(prefix + "moe_select", single);
                }
                int expertRows = config.expertUsedCount() * config.expertHiddenDim();
                scheduler.addWorkerGrid(
                        prefix + "moe_gate_up",
                        expertWorker(
                                weights.ffnGateExps[layer].dataType(),
                                true,
                                expertRows,
                                config.expertUsedCount()));
                scheduler.addWorkerGrid(
                        prefix + "moe_down",
                        expertWorker(
                                weights.ffnDownExps[layer].dataType(),
                                false,
                                config.dim(),
                                config.expertUsedCount()));
            } else {
                projections.addGateUpGrids(
                        scheduler,
                        prefix,
                        "ffn_gate_up",
                        weights.w1Layered[layer],
                        weights.w3Layered[layer],
                        config.hiddenDim());
                scheduler.addWorkerGrid(prefix + "ffn_down_proj", matVecWorker(config.dim()));
            }
        }
        projections.addGrids(scheduler);
        return scheduler;
    }

    /** Whether the router's selection runs on one SIMD group rather than one lane. */
    private boolean simdgroupSelect() {
        return config.expertCount() <= Lfm2Kernels.MAX_EXPERTS && shuffle32();
    }

    /**
     * The grid of an expert projection over {@code rows} rows of a tensor in {@code type}, {@code
     * used} experts per token.
     */
    private static WorkerGrid expertWorker(DataType type, boolean gateUp, int rows, int used) {
        if (q8Experts(type) && gateUp) {
            int groupRows = Lfm2Kernels.Q8_EXPERT_ROWS * Lfm2Kernels.Q8_EXPERT_SIMDGROUPS;
            int threads = 32 * Lfm2Kernels.Q8_EXPERT_SIMDGROUPS;
            return WorkerGridFactory.genericWorker(
                    ((rows + groupRows - 1) / groupRows) * threads, threads);
        }
        if (q8Experts(type) && used <= Lfm2Kernels.Q8_MAX_SLOTS) {
            int groups = (rows + Lfm2Kernels.Q8_DOWN_ROWS - 1) / Lfm2Kernels.Q8_DOWN_ROWS;
            return WorkerGridFactory.genericWorker(groups * 32 * used, 32 * used);
        }
        if (!simdgroupExperts(type, gateUp)) {
            return matVecWorker(rows);
        }
        if (!gateUp
                && (type == DataType.Q5_K
                        || type == DataType.Q4_K
                        || (type == DataType.Q6_K && warpExperts()))) {
            int groups =
                    (rows + TransformerComputeKernelsQ5_K.SLOT_ROWS - 1)
                            / TransformerComputeKernelsQ5_K.SLOT_ROWS;
            return WorkerGridFactory.genericWorker(groups * 32 * used, 32 * used);
        }
        if (gateUp && type == DataType.Q5_K && warpExperts()) {
            int groupRows =
                    TransformerComputeKernelsQ5_K.SLOT_ROWS
                            * TransformerComputeKernelsQ5_K.SIMDGROUPS;
            int threads = 32 * TransformerComputeKernelsQ5_K.SIMDGROUPS;
            return WorkerGridFactory.genericWorker(
                    ((rows + groupRows - 1) / groupRows) * threads, threads);
        }
        if (type == DataType.Q4_K) {
            int groupRows = TransformerComputeKernelsQ4_K.SIMDGROUP_GROUP_ROWS;
            int threads = 32 * TransformerComputeKernelsQ4_K.SIMDGROUPS;
            return WorkerGridFactory.genericWorker(
                    ((rows + groupRows - 1) / groupRows) * threads, threads);
        }
        int groupRows = TransformerComputeKernelsQ5_K.EXPERT_SIMD_ROWS;
        return WorkerGridFactory.genericWorker(
                ((rows + groupRows - 1) / groupRows) * 32 * groupRows, 32 * groupRows);
    }

    /** One workgroup per output row, which is how every matrix-vector kernel here is written. */
    private static WorkerGrid matVecWorker(int rows) {
        return WorkerGridFactory.genericWorker(rows * MATVEC_LOCAL, MATVEC_LOCAL);
    }
}

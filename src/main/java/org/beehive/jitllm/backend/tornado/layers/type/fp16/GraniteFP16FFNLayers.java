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

import org.beehive.jitllm.backend.tornado.kernels.GraniteKernels;
import org.beehive.jitllm.backend.tornado.kernels.GranitePagedKvKernels;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernels;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsLayered;
import org.beehive.jitllm.backend.tornado.layers.AbstractTransformerLayerTaskGraphs;
import org.beehive.jitllm.backend.tornado.layers.GraphNames;
import org.beehive.jitllm.backend.tornado.scheduling.LaneAttentionPolicy;
import org.beehive.jitllm.backend.tornado.scheduling.SchedulerDetectionService;
import org.beehive.jitllm.backend.tornado.scheduling.SchedulerType;
import org.beehive.jitllm.backend.tornado.scheduling.WorkerGridFactory;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.inference.weights.tornado.GraniteTornadoWeights;
import org.beehive.jitllm.model.granite.GraniteConfiguration;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.WorkerGrid;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;

public class GraniteFP16FFNLayers
        extends AbstractTransformerLayerTaskGraphs<GraniteTornadoWeights, GraniteConfiguration> {

    /**
     * @see LlamaFP16FFNLayers#useSimd32QkvFusion
     */
    private final boolean useSimd32QkvFusion =
            SchedulerDetectionService.isSubgroupShuffle32Supported();

    /**
     * @see LlamaFP16FFNLayers#packedHalf2Math
     */
    private final boolean packedHalf2Math = SchedulerDetectionService.isPackedHalf2MathSupported();

    public GraniteFP16FFNLayers(
            State state,
            GraniteTornadoWeights weights,
            GraniteConfiguration config,
            SchedulerType schedulerType) {
        super(state, weights, config, schedulerType);
        setupFFNLayers();
    }

    @Override
    public GridScheduler updateGridScheduler(GridScheduler tornadoForwardScheduler) {
        WorkerGrid rmsNormWorker = WorkerGridFactory.createRmsNormWorker(config.dim(), 256);
        // Race-free single-workgroup reduction on the NVIDIA path; see rmsReduceKernel().
        WorkerGrid rmsReduceWorker = rmsReduceWorker(rmsNormWorker);

        int configDimRowMajorGlobal = config.dim() * LOCAL_WORK_GROUP_SIZE_ALLOC;
        WorkerGrid configDimRowMajorGlobalWorker =
                WorkerGridFactory.genericWorker(
                        configDimRowMajorGlobal, LOCAL_WORK_GROUP_SIZE_ALLOC);

        int configHiddenDimRowMajor = config.hiddenDim() * LOCAL_WORK_GROUP_SIZE_ALLOC;
        WorkerGrid configHiddenDimRowMajorWorker =
                WorkerGridFactory.genericWorker(
                        configHiddenDimRowMajor, LOCAL_WORK_GROUP_SIZE_ALLOC);

        WorkerGrid parallelAttentionWorker =
                WorkerGridFactory.createAttentionWorker(config.numberOfHeads(), config.headSize());

        int fusedQKVRows = config.dim() + 2 * config.kvDim();
        int fusedQKVGlobal = fusedQKVRows * LOCAL_WORK_GROUP_SIZE_ALLOC;
        WorkerGrid fusedQKVWorker =
                WorkerGridFactory.genericWorker(fusedQKVGlobal, LOCAL_WORK_GROUP_SIZE_ALLOC);
        WorkerGrid ropeWithCacheWorker = WorkerGridFactory.genericWorker(config.dim() / 2, 512);

        // Map workers to tasks
        for (int i = 0; i < config.numberOfLayers(); i++) {
            // === Attention Block ===
            tornadoForwardScheduler.addWorkerGrid(
                    GraphNames.layer(i) + ".attn_rms_reduce", rmsReduceWorker);
            tornadoForwardScheduler.addWorkerGrid(
                    GraphNames.layer(i) + ".attn_rms_apply_fp16", rmsNormWorker);
            tornadoForwardScheduler.addWorkerGrid(
                    GraphNames.layer(i) + ".qkv_projection", fusedQKVWorker);
            tornadoForwardScheduler.addWorkerGrid(
                    GraphNames.layer(i) + ".rope_and_kv_cache", ropeWithCacheWorker);
            if (laneAttention()) {
                tornadoForwardScheduler.addWorkerGrid(
                        GraphNames.layer(i) + ".attention",
                        LaneAttentionPolicy.worker(
                                config.numberOfHeads() * State.SPLIT_KV, config.headSize()));
                tornadoForwardScheduler.addWorkerGrid(
                        GraphNames.layer(i) + ".attention_combine", parallelAttentionWorker);
            } else {
                tornadoForwardScheduler.addWorkerGrid(
                        GraphNames.layer(i) + ".attention", parallelAttentionWorker);
            }
            tornadoForwardScheduler.addWorkerGrid(
                    GraphNames.layer(i) + ".attn_output_proj", configDimRowMajorGlobalWorker);
            // === FFN Block ===
            tornadoForwardScheduler.addWorkerGrid(
                    GraphNames.layer(i) + ".ffn_rms_reduce", rmsReduceWorker);
            addRmsFinalizeWorkers(tornadoForwardScheduler, GraphNames.layer(i) + ".");
            tornadoForwardScheduler.addWorkerGrid(
                    GraphNames.layer(i) + ".rms_ffn_gate_up", configHiddenDimRowMajorWorker);
            tornadoForwardScheduler.addWorkerGrid(
                    GraphNames.layer(i) + ".ffn_down_proj", configDimRowMajorGlobalWorker);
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
        var layerTaskGraphName = GraphNames.layer(layerIndex);
        TaskGraph unifiedLayer = new TaskGraph(layerTaskGraphName);

        // === Data Setup ===
        String wrapXSrc = predecessorGraphName(layerIndex);
        if (wrapXSrc != null) {
            unifiedLayer.consumeFromDevice(wrapXSrc, state.workspace.wrapX);
        } else {
            unifiedLayer.consumeFromDevice(state.workspace.wrapX);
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
        unifiedLayer = configureLayerDataTransfers(unifiedLayer, layerIndex);

        // === Attention Block ===
        // RMS Normalization
        unifiedLayer.task(
                "attn_rms_reduce",
                rmsReduceKernel(),
                context,
                state.workspace.temp,
                state.workspace.wrapX,
                config.dim(),
                config.rmsNormEps(),
                state.localSize);

        if (shouldUseFinalNormalization()) {
            unifiedLayer.task(
                    "attn_rms_finalize",
                    TransformerComputeKernelsLayered::reductionFinalNormalization,
                    context,
                    state.workspace.temp,
                    config.dim(),
                    config.rmsNormEps());
        }

        unifiedLayer.task(
                "attn_rms_apply_fp16",
                TransformerComputeKernels::mapContextWithQuantize,
                context,
                state.workspace.wrapXbFP16,
                state.workspace.wrapX,
                weights.rms_att_weightLayered[layerIndex].asFloatArray(),
                state.workspace.temp);

        // QKV Projection (fused). Same logical operation, same task name, same Q/K/V output
        // contract either way; only the reduction kernel differs, by device capability.
        if (useSimd32QkvFusion) {
            unifiedLayer.task(
                    "qkv_projection",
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
                    "qkv_projection",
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

        // RoPE + KV Cache
        if (useFp16KVCache()) {
            unifiedLayer.task(
                    "rope_and_kv_cache",
                    GranitePagedKvKernels::ropeRotationWithCacheCopyFP16Paged,
                    context,
                    state.workspace.positionHolder,
                    state.workspace.wrapQ, // Q (in/out)
                    state.workspace.wrapK, // K (in/out)
                    state.workspace.wrapV, // V (in only)
                    state.workspace.wrapKeyCacheFP16, // Key cache (out)
                    state.workspace.wrapValueCacheFP16, // Value cache (out)
                    config.kvDim(),
                    config.headSize(),
                    config.ropeTheta(), // needs to load it from model
                    layerIndex,
                    state.workspace.wrapBlockTable,
                    state.kvBlockCfg,
                    state.kvBlockStride);
        } else {
            unifiedLayer.task(
                    "rope_and_kv_cache",
                    GranitePagedKvKernels::ropeRotationWithCacheCopyPaged,
                    context,
                    state.workspace.positionHolder,
                    state.workspace.wrapQ, // Q (in/out)
                    state.workspace.wrapK, // K (in/out)
                    state.workspace.wrapV, // V (in only)
                    state.workspace.wrapKeyCache, // Key cache (out)
                    state.workspace.wrapValueCache, // Value cache (out)
                    config.kvDim(),
                    config.headSize(),
                    config.ropeTheta(), // needs to load it from model
                    layerIndex,
                    state.workspace.wrapBlockTable,
                    state.kvBlockCfg,
                    state.kvBlockStride);
        }
        // Attention
        configureAttention(unifiedLayer, layerIndex, config);
        // Output Projection (Wo) with residual
        unifiedLayer.task(
                "attn_output_proj",
                GraniteKernels::matrixVectorGenericWithResidualGranite,
                context,
                state.workspace.wrapXb,
                state.workspace.wrapX,
                weights.woLayered[layerIndex].asHalfFloatArray(),
                config.dim(),
                config.dim(),
                LOCAL_WORK_GROUP_SIZE_ALLOC,
                config.residualScale());

        // === FFN Block ===
        // RMS Normalization
        unifiedLayer.task(
                "ffn_rms_reduce",
                rmsReduceKernel(),
                context,
                state.workspace.tempFFN,
                state.workspace.wrapX,
                config.dim(),
                config.rmsNormEps(),
                state.localSize);

        if (shouldUseFinalNormalization()) {
            unifiedLayer.task(
                    "ffn_rms_finalize",
                    TransformerComputeKernelsLayered::reductionFinalNormalization,
                    context,
                    state.workspace.tempFFN,
                    config.dim(),
                    config.rmsNormEps());
        }

        unifiedLayer.task(
                "rms_ffn_gate_up",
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

        // Down projection (W2) with residual
        unifiedLayer.task(
                "ffn_down_proj",
                GraniteKernels::matrixVectorGenericWithResidualGranite,
                context,
                state.workspace.wrapHb,
                state.workspace.wrapX,
                weights.w2Layered[layerIndex].asHalfFloatArray(),
                config.hiddenDim(),
                config.dim(),
                LOCAL_WORK_GROUP_SIZE_ALLOC,
                config.residualScale());

        unifiedLayer.persistOnDevice(state.workspace.wrapX);

        return unifiedLayer;
    }

    protected TaskGraph configureLayerDataTransfers(TaskGraph unifiedLayer, int layerIndex) {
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
                    keyCache(),
                    valueCache(),
                    // Attention & FFN buffers
                    state.workspace.wrapAtt,
                    state.workspace.wrapHb,
                    state.workspace.wrapXbFP16);
            // EVERY_EXECUTION, not once: acquiring or releasing a lease rewrites the table,
            // and a stale block index is still a valid index, so a table uploaded once leaves
            // the kernels reading a mapping that no longer exists, silently.
            unifiedLayer.transferToDevice(
                    DataTransferMode.EVERY_EXECUTION, state.workspace.wrapBlockTable);
            if (laneAttention()) {
                unifiedLayer.transferToDevice(
                        DataTransferMode.FIRST_EXECUTION, state.workspace.wrapAttSplit);
            }
        } else {
            if (laneAttention()) {
                unifiedLayer.consumeFromDevice(state.workspace.wrapAttSplit);
            }
            // Subsequent layers: Consume data already on device from previous layer
            unifiedLayer.consumeFromDevice(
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
                    keyCache(),
                    valueCache(),
                    // Attention & FFN buffers
                    state.workspace.wrapAtt,
                    state.workspace.wrapHb,
                    // Position & misc
                    state.workspace.positionHolder,
                    state.workspace.wrapXbFP16);
            unifiedLayer.transferToDevice(
                    DataTransferMode.EVERY_EXECUTION, state.workspace.wrapBlockTable);
        }
        return unifiedLayer;
    }

    private TaskGraph configureAttention(
            TaskGraph unifiedLayer, int layerIndex, GraniteConfiguration config) {
        if (laneAttention()) {
            // Split-KV with the lane-cooperative kernel, scored by Granite's attention multiplier
            // rather than 1/sqrt(headSize); the combine pass merges the partials. The flash kernel
            // below runs one workgroup per head and walks the whole context in 16-key tiles,
            // so its cost grows linearly with depth on a handful of workgroups: on an M4 Pro,
            // Granite-4.0-1B F16 spent 5.1 ms per layer in it at depth 2048 (92% of decode).
            unifiedLayer.task(
                    "attention",
                    LaneAttentionPolicy.scaledKernel(config.headSize()),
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
                    State.SPLIT_KV,
                    config.attentionScale());
            return unifiedLayer.task(
                    "attention_combine",
                    TransformerComputeKernelsLayered::combineSplitKVAttention,
                    context,
                    state.workspace.wrapAttSplit,
                    state.workspace.wrapXb,
                    config.numberOfHeads(),
                    config.headSize(),
                    State.SPLIT_KV);
        }
        // Metal runs the flash kernel too: processHeadsParallelGranitePaged produces wrong output
        // there (Granite 3.2 2B and 4.0 1B answered with punctuation in both representations).
        if (schedulerType == SchedulerType.NVIDIA
                || SchedulerDetectionService.isSubgroupShuffle32Supported()) {
            // Flash Attention (optimized for NVIDIA GPUs)
            if (useFp16KVCache()) {
                return unifiedLayer.task(
                        "attention",
                        GranitePagedKvKernels::processHeadsFlashAttentionWithGraniteScaleFP16Paged,
                        context,
                        state.workspace.wrapQ, // Query
                        state.workspace.wrapKeyCacheFP16, // Key cache
                        state.workspace.wrapValueCacheFP16, // Value cache
                        state.workspace.wrapXb, // Output
                        config.numberOfHeads(),
                        config.headSize(),
                        config.kvDim(),
                        config.kvMul(),
                        state.workspace.positionHolder,
                        layerIndex,
                        state.workspace.wrapBlockTable,
                        state.kvBlockCfg,
                        state.kvBlockStride,
                        config.attentionScale());
            }
            return unifiedLayer.task(
                    "attention",
                    GranitePagedKvKernels::processHeadsFlashAttentionWithGraniteScalePaged,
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
                    state.kvBlockStride,
                    config.attentionScale());
        } else {
            // Standard parallel attention (for non-NVIDIA backends)
            return unifiedLayer.task(
                    "attention",
                    GranitePagedKvKernels::processHeadsParallelGranitePaged,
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
                    state.kvBlockStride,
                    config.attentionScale());
        }
    }

    // @formatter:on

    /** Whether attention runs the scaled lane-cooperative split-KV kernel. */
    protected boolean laneAttention() {
        return useFp16KVCache()
                && !packedHalf2Attention
                && LaneAttentionPolicy.scaledLaneCooperativeAttention(config.headSize());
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
     * The graph {@code wrapX} is consumed from, or {@code null} for the no-arg form. The batched
     * prefill/decode plan's decode layers name their predecessor; see {@code
     * LlamaFP16FFNLayers#predecessorGraphName}.
     */
    protected String predecessorGraphName(int layerIndex) {
        return null;
    }

    /**
     * The graph that already uploaded this layer's weights, or {@code null} to upload them here;
     * see {@code LlamaFP16FFNLayers#weightSourceGraphName}.
     */
    protected String weightSourceGraphName(int layerIndex) {
        return null;
    }
}

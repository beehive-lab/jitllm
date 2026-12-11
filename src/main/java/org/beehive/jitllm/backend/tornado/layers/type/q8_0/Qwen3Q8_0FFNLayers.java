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
package org.beehive.jitllm.backend.tornado.layers.type.q8_0;

import org.beehive.jitllm.backend.tornado.device.TornadoDevices;
import org.beehive.jitllm.backend.tornado.kernels.Qwen3Kernels;
import org.beehive.jitllm.backend.tornado.kernels.Qwen3PagedKvKernels;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsLayered;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsQ8_0DP4A;
import org.beehive.jitllm.backend.tornado.kernels.TransformerPagedKvKernels;
import org.beehive.jitllm.backend.tornado.layers.AbstractTransformerLayerTaskGraphs;
import org.beehive.jitllm.backend.tornado.layers.GraphNames;
import org.beehive.jitllm.backend.tornado.layers.PackedActivationTasks;
import org.beehive.jitllm.backend.tornado.layers.QuantizedProjections;
import org.beehive.jitllm.backend.tornado.scheduling.LaneAttentionPolicy;
import org.beehive.jitllm.backend.tornado.scheduling.RmsReductionPolicy;
import org.beehive.jitllm.backend.tornado.scheduling.SchedulerDetectionService;
import org.beehive.jitllm.backend.tornado.scheduling.SchedulerType;
import org.beehive.jitllm.backend.tornado.scheduling.SplitKvAttentionPolicy;
import org.beehive.jitllm.backend.tornado.scheduling.WorkerGridFactory;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.inference.state.Qwen3State;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.inference.weights.tornado.Qwen3TornadoWeights;
import org.beehive.jitllm.model.qwen3.Qwen3Configuration;
import org.beehive.jitllm.runtime.backend.BackendId;
import org.beehive.jitllm.runtime.tensor.DataType;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.WorkerGrid;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;

/**
 * Qwen3Q8_0FFNLayers: Q8_0 transformer-layer TaskGraphs for Qwen3 with Group Query Attention (GQA)
 * support.
 *
 * <p>Key Differences from Qwen3FP16FFNLayers: - Uses Q8_0-quantized weights (getQuants() and
 * getScales()) - Same Qwen3Kernels for RMSNorm and RoPE - 8-bit integer computations with
 * dequantization - 2x memory compression vs FP16
 *
 * <p>Works directly with Qwen3State to access and mutate Qwen3-specific state fields like tempQcur
 * and tempKcur.
 */
public class Qwen3Q8_0FFNLayers
        extends AbstractTransformerLayerTaskGraphs<Qwen3TornadoWeights, Qwen3Configuration> {

    // Typed reference to Qwen3-specific state
    protected final Qwen3State qwen3State;

    // Qwen3-specific GQA parameters
    private final int nHeadKv;
    private final int nEmbdHeadK;
    private final int nEmbdHeadV;
    private final int nEmbdVGqa;
    private final int nEmbdHead;
    private final int nEmbdGqa;
    private final int gqa;
    // Decode attention is split-KV (flash-decoding) wherever the device grants
    // SPLIT_KV_ATTENTION, which every backend does; a device without it falls back to the
    // single-workgroup-per-head online-softmax kernel. On a device whose local memory cannot hold
    // the 64-thread kernel's arrays (Metal), SplitKvAttentionPolicy selects the 32-thread kernel
    // and fewer splits. Split capacity: see State.SPLIT_KV.
    private final boolean singleWorkgroupAttention =
            SchedulerDetectionService.lacksSplitKvAttention();
    private final int attentionSplits =
            singleWorkgroupAttention ? 1 : SplitKvAttentionPolicy.splits(State.SPLIT_KV);
    // GEMV reduction strategy: 32-lane warp-shuffle on CUDA, shared-memory trees elsewhere.
    // Warp is
    // faster but the OpenCL backend miscompiles simdShuffleDown, so it is auto-selected by backend.
    private final boolean useWarpMatmul = SchedulerDetectionService.isWarpShuffleSupported();

    /**
     * Lanes per output row for the packed projections: a multiple of 32, from {@code
     * jitllm.q8_0.packedLocal}. One warp covers a 1024-wide row with a block per lane elsewhere; on
     * HIP four warps share a row, which keeps more loads in flight on 2048-wide and wider rows
     * (Qwen3-1.7B decode 184 to 201 tok/s and 4B 102 to 107 on an R9700, 0.6B unchanged). The
     * per-weight projections of a mixed layer use it; the Q8_0 layer's own projections take the
     * widths below, never narrower than this.
     */
    private static final int PACKED_LOCAL = packedLocal();

    private static int packedLocal() {
        BackendId backend;
        try {
            backend = TornadoDevices.target().backend();
        } catch (RuntimeException | LinkageError e) {
            backend = null;
        }
        int fallback = BackendId.of("hip").equals(backend) ? 128 : 32;
        int lanes = Integer.getInteger("jitllm.q8_0.packedLocal", fallback);
        return Math.max(32, Math.min(256, lanes)) & ~31;
    }

    // @formatter:off
    /**
     * Lanes per output row of the fused Q, K and V projection. The four widths here are measured on
     * Qwen3-8B Q8_0 on an A100 (tg128, 106.1 tok/s with 32 lanes for all four): a wider workgroup
     * keeps more loads in flight where a projection has few rows or long ones. The down projection
     * gains most, its 4096 rows each 12288 long: 108.2 at 128 lanes, 107.6 at 256; then 109.2 with
     * 64 for the output projection; 64 for Q, K and V gave 108.5 against 108.2.
     */
    // @formatter:on
    private static final int QKV_LOCAL = PACKED_LOCAL;

    /** Lanes per output row of the attention output projection; see {@link #QKV_LOCAL}. */
    private static final int OUTPUT_LOCAL = Math.max(PACKED_LOCAL, 64);

    /** Lanes per output row of the fused gate and up projection; see {@link #QKV_LOCAL}. */
    private static final int GATE_UP_LOCAL = Math.max(PACKED_LOCAL, 64);

    /** Lanes per output row of the down projection; see {@link #QKV_LOCAL}. */
    private static final int DOWN_LOCAL = Math.max(PACKED_LOCAL, 128);

    /** The per-weight projections of a layer that is not entirely Q8_0. */
    private final QuantizedProjections projections;

    // @formatter:off
    /**
     * How many adjacent transformer layers one decode graph holds.
     *
     * <p>Every graph submission ends in a device wait, so the graphs of a token are separated by a
     * host round trip each; holding several layers in one graph removes all but one of those round
     * trips per group, for the same tasks in the same order over the same buffers.
     *
     * <p>Seven, measured on an A10 with Qwen3-0.6B (28 layers, so four full graphs): tg128 at depth
     * 0 and 680 reads 330 / 305 tok/s at one layer per graph and 372 / 339, 375 / 342, 373 / 338,
     * 372 / 340 at five, seven, ten and thirteen. Past five the remaining submissions cost little,
     * and seven keeps each graph well inside TornadoVM's fixed 8192-byte per-graph bytecode buffer.
     */
    // @formatter:on
    @Override
    protected int layersPerGraph() {
        return LAYERS_PER_GRAPH;
    }

    static final int LAYERS_PER_GRAPH = 7;

    private static WorkerGrid packedWorker(int rows, int local) {
        return PackedActivationTasks.projectionWorker(rows, local);
    }

    public Qwen3Q8_0FFNLayers(
            Qwen3State state,
            Qwen3TornadoWeights weights,
            Qwen3Configuration config,
            SchedulerType schedulerType) {
        super(state, weights, config, schedulerType);
        this.qwen3State = state;
        this.nHeadKv = config.numberOfKeyValueHeads();
        this.nEmbdHeadK = config.numberOfHeadsKey();
        this.nEmbdHeadV = config.numberOfHeadsValue();
        this.nEmbdVGqa = nEmbdHeadV * nHeadKv;
        this.nEmbdHead = nEmbdHeadV;
        this.nEmbdGqa = nEmbdVGqa;
        this.gqa = config.numberOfHeads() / config.numberOfKeyValueHeads();
        this.projections =
                new QuantizedProjections(
                        context, state.workspace, LOCAL_WORK_GROUP_SIZE_ALLOC, PACKED_LOCAL);
        setupFFNLayers();
    }

    @Override
    public GridScheduler updateGridScheduler(GridScheduler gridScheduler) {
        WorkerGrid rmsNormWorker =
                WorkerGridFactory.createRmsNormWorker(config.dim(), state.localSize);
        // Race-free single-workgroup reduction on the NVIDIA path; see rmsReduceKernel().
        WorkerGrid rmsReduceWorker = rmsReduceWorker(rmsNormWorker);

        int qkRmsNormGroups = config.numberOfHeads() + config.numberOfKeyValueHeads();
        WorkerGrid qkRmsNormWorker =
                WorkerGridFactory.genericWorker(qkRmsNormGroups * nEmbdHead, nEmbdHead);

        WorkerGrid ropeWorker =
                WorkerGridFactory.createRoPEWorker(config.numberOfHeads(), nEmbdHead);
        // Split-KV attention launches nHeads*nSplits workgroups, then a combine pass over nHeads
        // workgroups.
        // The FP32 split-KV kernel's local arrays grow with its workgroup; where 64 threads do
        // not fit (Metal), the 32-thread kernel runs on 32-thread workgroups.
        WorkerGrid parallelAttentionWorker =
                laneAttention(nEmbdHead)
                        ? LaneAttentionPolicy.worker(
                                config.numberOfHeads() * attentionSplits, nEmbdHead)
                        : SplitKvAttentionPolicy.narrow() && !useFp16KVCache()
                                ? WorkerGridFactory.genericWorker(
                                        config.numberOfHeads()
                                                * attentionSplits
                                                * SplitKvAttentionPolicy.NARROW_GROUP,
                                        SplitKvAttentionPolicy.NARROW_GROUP)
                                : WorkerGridFactory.createAttentionWorker(
                                        config.numberOfHeads() * attentionSplits, nEmbdHead);
        WorkerGrid attentionCombineWorker =
                WorkerGridFactory.createAttentionWorker(config.numberOfHeads(), nEmbdHead);
        // One warp-group per (head, split) for the lane-cooperative kernel; unused when it is not
        // selected.
        WorkerGrid laneAttentionWorker =
                WorkerGridFactory.createLaneAttentionWorker(
                        config.numberOfHeads() * attentionSplits,
                        LaneAttentionPolicy.WARPS_PER_GROUP);
        // attn_output_proj worker (output projection)
        int matmul1Global = config.dim() * LOCAL_WORK_GROUP_SIZE_ALLOC;
        WorkerGrid matmul1Worker =
                WorkerGridFactory.genericWorker(matmul1Global, LOCAL_WORK_GROUP_SIZE_ALLOC);

        int fusedFFNW1W3Global = config.hiddenDim() * LOCAL_WORK_GROUP_SIZE_ALLOC;
        WorkerGrid fusedFFNW1W3Worker =
                WorkerGridFactory.genericWorker(fusedFFNW1W3Global, LOCAL_WORK_GROUP_SIZE_ALLOC);

        int projectionTwoGlobal = config.dim() * LOCAL_WORK_GROUP_SIZE_ALLOC;
        WorkerGrid projectionTwoWorker =
                WorkerGridFactory.genericWorker(projectionTwoGlobal, LOCAL_WORK_GROUP_SIZE_ALLOC);

        int qDim0 = nEmbdHeadK * config.numberOfHeads();
        int kvDim0 = nEmbdGqa;
        int fusedQKVRows = qDim0 + 2 * kvDim0; // Q rows + K rows + V rows
        int fusedQKVGlobal = fusedQKVRows * LOCAL_WORK_GROUP_SIZE_ALLOC;
        WorkerGrid fusedQKVWorker =
                WorkerGridFactory.genericWorker(fusedQKVGlobal, LOCAL_WORK_GROUP_SIZE_ALLOC);

        boolean packed = PackedActivationTasks.enabled();
        for (int i = 0; i < config.numberOfLayers(); i++) {
            String l = layerGraphName(i) + "." + layerTaskPrefix(i);
            gridScheduler.addWorkerGrid(l + "attn_rms_reduce", rmsReduceWorker);
            if (nativeLayer(i)) {
                addNativeWorkerGrids(gridScheduler, l, i, qDim0, kvDim0);
            } else if (packed) {
                gridScheduler.addWorkerGrid(
                        l + "attn_rms_apply", PackedActivationTasks.quantizeWorker(config.dim()));
                gridScheduler.addWorkerGrid(
                        l + "qkv_projection", packedWorker(fusedQKVRows, QKV_LOCAL));
                gridScheduler.addWorkerGrid(
                        l + "attn_out_quantize", PackedActivationTasks.quantizeWorker(qDim0));
                gridScheduler.addWorkerGrid(
                        l + "attn_output_proj", packedWorker(config.dim(), OUTPUT_LOCAL));
                gridScheduler.addWorkerGrid(
                        l + "ffn_rms_apply", PackedActivationTasks.quantizeWorker(config.dim()));
                gridScheduler.addWorkerGrid(
                        l + "ffn_gate_up", packedWorker(config.hiddenDim(), GATE_UP_LOCAL));
                gridScheduler.addWorkerGrid(
                        l + "ffn_down_quantize",
                        PackedActivationTasks.quantizeWorker(config.hiddenDim()));
                gridScheduler.addWorkerGrid(
                        l + "ffn_down_proj", packedWorker(config.dim(), DOWN_LOCAL));
            } else {
                gridScheduler.addWorkerGrid(l + "attn_rms_qkv_projection", fusedQKVWorker);
                gridScheduler.addWorkerGrid(l + "attn_output_proj", matmul1Worker);
                gridScheduler.addWorkerGrid(l + "rms_ffn_gate_up", fusedFFNW1W3Worker);
                gridScheduler.addWorkerGrid(l + "ffn_down_proj", projectionTwoWorker);
            }
            gridScheduler.addWorkerGrid(l + "qk_rmsnorm", qkRmsNormWorker);
            gridScheduler.addWorkerGrid(l + "rope_and_kv_cache", ropeWorker);
            gridScheduler.addWorkerGrid(
                    l + "attention",
                    singleWorkgroupAttention
                            ? attentionCombineWorker
                            : fp32LaneAttention() ? laneAttentionWorker : parallelAttentionWorker);
            if (!singleWorkgroupAttention) {
                gridScheduler.addWorkerGrid(l + "attention_combine", attentionCombineWorker);
            }
            gridScheduler.addWorkerGrid(l + "ffn_rms_reduce", rmsReduceWorker);
            addRmsFinalizeWorkers(gridScheduler, l);
        }
        projections.addGrids(gridScheduler);
        return gridScheduler;
    }

    /** Setup a single transformer layer for Qwen3 with GQA (Q8_0 quantized) */
    // @formatter:off
    @Override
    protected TaskGraph createFFNLayerTaskGraph(int layerIndex) {
        return appendFFNLayer(null, layerIndex);
    }

    // @formatter:off
    /**
     * Layer {@code layerIndex}'s tasks, in a new graph when {@code existing} is null and appended
     * to {@code existing} otherwise. Only the layer that opens a graph binds the buffers it shares
     * with the graph before it; the layers after it find them in the graph already. Every task name
     * carries the layer's {@link #layerTaskPrefix}, so the layers of one graph do not collide.
     */
    // @formatter:on
    @Override
    protected TaskGraph appendFFNLayer(TaskGraph existing, int layerIndex) {
        boolean firstInGraph = existing == null;
        String tp = layerTaskPrefix(layerIndex);

        // === Dimension Parameters ===
        int qDim = nEmbdHeadK * config.numberOfHeads(); // Q output size (full heads)
        int kvDim = nEmbdGqa; // K/V output size (reduced for GQA)
        int inputDim = config.dim(); // Model dimension

        var unifiedLayer = firstInGraph ? new TaskGraph(layerGraphName(layerIndex)) : existing;

        // === Data Setup ===
        if (firstInGraph) {
            String wrapXSrc = predecessorGraphName(layerIndex);
            if (wrapXSrc != null) {
                unifiedLayer.consumeFromDevice(wrapXSrc, qwen3State.workspace.wrapX);
            } else {
                unifiedLayer.consumeFromDevice(qwen3State.workspace.wrapX);
            }
        }
        Object[] layerWeights = {
            // Attention weights
            weights.rms_att_weightLayered[layerIndex].asFloatArray(), // RMS norm weights
            weights.wqLayered[layerIndex].deviceArray(), // Q projection
            weights.wkLayered[layerIndex].deviceArray(), // K projection
            weights.wvLayered[layerIndex].deviceArray(), // V projection
            weights.woLayered[layerIndex].deviceArray(), // Output projection
            // Qwen3-specific Q/K norm weights
            weights.rms_att_KNormLayered[layerIndex].asFloatArray(), // K RMSNorm weights
            weights.rms_att_QNormLayered[layerIndex].asFloatArray(), // Q RMSNorm weights
            // FFN weights
            weights.rms_ffn_weightLayered[layerIndex].asFloatArray(), // FFN RMSNorm weights
            weights.w1Layered[layerIndex].deviceArray(), // FFN gate projection
            weights.w2Layered[layerIndex].deviceArray(), // FFN down projection
            weights.w3Layered[layerIndex].deviceArray() // FFN up projection
        };
        bindLayerWeights(unifiedLayer, layerWeights);
        if (firstInGraph) {
            unifiedLayer = configureLayerDataTransfers(unifiedLayer, layerIndex);
            if (PackedActivationTasks.enabled()) {
                Object[] packed = PackedActivationTasks.buffers(qwen3State.workspace);
                if (layerIndex == 0) {
                    unifiedLayer.transferToDevice(DataTransferMode.FIRST_EXECUTION, packed);
                } else {
                    unifiedLayer.consumeFromDevice(layerGraphName(layerIndex - 1), packed);
                }
            }
        }

        // ═══════════════════════════════════════════════════════════════════════
        //                           ATTENTION BLOCK
        // ═══════════════════════════════════════════════════════════════════════

        // RMS Normalization - compute scale factor
        unifiedLayer.task(
                tp + "attn_rms_reduce",
                rmsReduceKernel(),
                context,
                qwen3State.workspace.temp, // output: scale factor
                qwen3State.workspace.wrapX, // input: hidden state
                config.dim(), // dimension
                config.rmsNormEps(), // epsilon
                qwen3State.localSize); // local memory size

        if (shouldUseFinalNormalization()) {
            unifiedLayer.task(
                    tp + "attn_rms_finalize",
                    TransformerComputeKernelsLayered::reductionFinalNormalization,
                    context,
                    state.workspace.temp,
                    config.dim(),
                    config.rmsNormEps());
        }

        // Fused RMS Apply + QKV Projection
        if (nativeLayer(layerIndex)) {
            projections.rmsApply(
                    unifiedLayer,
                    tp + "attn_rms_apply",
                    weights.rms_att_weightLayered[layerIndex].asFloatArray(),
                    qwen3State.workspace.temp);
            // Three projections rather than one fused kernel: wq, wk and wv can be different
            // representations in the same layer, and one kernel cannot decode two block formats.
            projections.matvec(
                    unifiedLayer,
                    tp + "q_proj",
                    qwen3State.workspace.wrapQ,
                    weights.wqLayered[layerIndex],
                    inputDim,
                    qDim);
            projections.matvec(
                    unifiedLayer,
                    tp + "k_proj",
                    qwen3State.workspace.wrapK,
                    weights.wkLayered[layerIndex],
                    inputDim,
                    kvDim);
            projections.matvec(
                    unifiedLayer,
                    tp + "v_proj",
                    qwen3State.workspace.wrapV,
                    weights.wvLayered[layerIndex],
                    inputDim,
                    kvDim);
        } else if (PackedActivationTasks.enabled()) {
            PackedActivationTasks.rmsApplyAndQuantize(
                    unifiedLayer,
                    tp + "attn_rms_apply",
                    context,
                    qwen3State.workspace,
                    weights.rms_att_weightLayered[layerIndex].asFloatArray(),
                    qwen3State.workspace.temp);
            unifiedLayer.task(
                    tp + "qkv_projection",
                    TransformerComputeKernelsQ8_0DP4A::fusedQKVMatmulQ8_0DP4A,
                    context,
                    qwen3State.workspace.wrapXbQuants,
                    qwen3State.workspace.wrapXbScales,
                    qwen3State.workspace.wrapQ,
                    qwen3State.workspace.wrapK,
                    qwen3State.workspace.wrapV,
                    weights.wqLayered[layerIndex].asByteArray(),
                    weights.wkLayered[layerIndex].asByteArray(),
                    weights.wvLayered[layerIndex].asByteArray(),
                    inputDim,
                    qDim,
                    kvDim,
                    QKV_LOCAL);
        } else if (useWarpMatmul) {
            unifiedLayer.task(
                    tp + "attn_rms_qkv_projection",
                    Qwen3Kernels::fusedRmsNormQKVMatmulQ8_0Warp,
                    context,
                    qwen3State.workspace.wrapX, // input: raw hidden state (FP32)
                    qwen3State.workspace.wrapQ, // output: Q vectors
                    qwen3State.workspace.wrapK, // output: K vectors
                    qwen3State.workspace.wrapV, // output: V vectors
                    weights.rms_att_weightLayered[layerIndex].asFloatArray(), // RMS weights
                    qwen3State.workspace.temp, // RMS scale factor from reduction
                    weights.wqLayered[layerIndex].asByteArray(), // Wq (Q8_0)
                    weights.wkLayered[layerIndex].asByteArray(), // Wk (Q8_0)
                    weights.wvLayered[layerIndex].asByteArray(), // Wv (Q8_0)
                    inputDim, // input dimension
                    qDim, // Q output dimension
                    kvDim, // K/V output dimension (GQA: reduced)
                    LOCAL_WORK_GROUP_SIZE_ALLOC);
        } else {
            unifiedLayer.task(
                    tp + "attn_rms_qkv_projection",
                    Qwen3Kernels::fusedRmsNormQKVMatmulQ8_0,
                    context,
                    qwen3State.workspace.wrapX, // input: raw hidden state (FP32)
                    qwen3State.workspace.wrapQ, // output: Q vectors
                    qwen3State.workspace.wrapK, // output: K vectors
                    qwen3State.workspace.wrapV, // output: V vectors
                    weights.rms_att_weightLayered[layerIndex].asFloatArray(), // RMS weights
                    qwen3State.workspace.temp, // RMS scale factor from reduction
                    weights.wqLayered[layerIndex].asByteArray(), // Wq (Q8_0)
                    weights.wkLayered[layerIndex].asByteArray(), // Wk (Q8_0)
                    weights.wvLayered[layerIndex].asByteArray(), // Wv (Q8_0)
                    inputDim, // input dimension
                    qDim, // Q output dimension
                    kvDim, // K/V output dimension (GQA: reduced)
                    LOCAL_WORK_GROUP_SIZE_ALLOC);
        }

        // Fused Q/K RMSNorm (Qwen3-specific)
        unifiedLayer.task(
                tp + "qk_rmsnorm",
                Qwen3Kernels::fusedQKRmsNorm,
                context,
                qwen3State.workspace.wrapQ, // Q vectors (in/out)
                qwen3State.workspace.wrapK, // K vectors (in/out)
                weights.rms_att_QNormLayered[layerIndex].asFloatArray(), // Q norm weights
                weights.rms_att_KNormLayered[layerIndex].asFloatArray(), // K norm weights
                config.numberOfHeads(), // nHeads (Q heads)
                config.numberOfKeyValueHeads(), // nHeadKv (K/V heads, GQA)
                nEmbdHead, // head dimension
                nEmbdHead, // local memory size
                config.rmsNormEps()); // epsilon

        // Fused RoPE Rotation + KV Cache Write. The cache kernels read FP32 activations, never
        // the weights, so an FP16 cache takes the kernels the FP16 weights use.
        if (useFp16KVCache()) {
            unifiedLayer.task(
                    tp + "rope_and_kv_cache",
                    Qwen3PagedKvKernels::ropeRotationWithCacheCopyFP16Paged,
                    context,
                    qwen3State.workspace.positionHolder, // current position
                    qwen3State.workspace.wrapQ, // Q vectors (in/out, rotated)
                    qwen3State.workspace.wrapK, // K vectors (in/out, rotated)
                    qwen3State.workspace.wrapV, // V vectors (in only)
                    qwen3State.workspace.wrapKeyCacheFP16, // key cache (out, FP16)
                    qwen3State.workspace.wrapValueCacheFP16, // value cache (out, FP16)
                    config.ropeTheta(),
                    config.numberOfKeyValueHeads(), // nHeadKv
                    nEmbdHead, // head dimension
                    nEmbdGqa, // kvDim
                    layerIndex, // layer index for cache offset
                    state.workspace.wrapBlockTable,
                    state.kvBlockCfg,
                    state.kvBlockStride); // max sequence length
        } else {
            unifiedLayer.task(
                    tp + "rope_and_kv_cache",
                    Qwen3PagedKvKernels::ropeRotationWithCacheCopyPaged,
                    context,
                    qwen3State.workspace.positionHolder, // current position
                    qwen3State.workspace.wrapQ, // Q vectors (in/out, rotated)
                    qwen3State.workspace.wrapK, // K vectors (in/out, rotated)
                    qwen3State.workspace.wrapV, // V vectors (in only)
                    qwen3State.workspace.wrapKeyCache, // key cache (out)
                    qwen3State.workspace.wrapValueCache, // value cache (out)
                    config.ropeTheta(),
                    config.numberOfKeyValueHeads(), // nHeadKv
                    nEmbdHead, // head dimension
                    nEmbdGqa, // kvDim
                    layerIndex, // layer index for cache offset
                    state.workspace.wrapBlockTable,
                    state.kvBlockCfg,
                    state.kvBlockStride); // max sequence length
        }

        if (singleWorkgroupAttention) {
            // Metal: single-workgroup-per-head online-softmax attention, writing directly to
            // wrapXb.
            // No combine phase needed (TornadoVM fails to JIT the multi-workgroup split-KV kernel
            // here).
            unifiedLayer.task(
                    tp + "attention",
                    TransformerPagedKvKernels::processHeadsFlashAttentionPaged,
                    context,
                    qwen3State.workspace.wrapQ, // query vectors
                    qwen3State.workspace.wrapKeyCache, // key cache
                    qwen3State.workspace.wrapValueCache, // value cache
                    qwen3State.workspace.wrapXb, // output: attention result
                    config.numberOfHeads(), // nHeads
                    nEmbdHead, // headSize
                    nEmbdGqa, // kvDim
                    gqa, // kvMul (nHeads / nHeadKv)
                    qwen3State.workspace.positionHolder, // position
                    layerIndex, // layer index
                    state.workspace.wrapBlockTable,
                    state.kvBlockCfg,
                    state.kvBlockStride); // context length
        } else {
            // Split-KV (flash-decoding) attention.
            // Phase 1: split each head's KV range across attentionSplits workgroups; partials ->
            // wrapAttSplit.
            if (useFp16KVCache()) {
                LaneAttentionPolicy.Kernel kernel =
                        laneAttention(nEmbdHead)
                                ? LaneAttentionPolicy.kernel(nEmbdHead)
                                : TransformerPagedKvKernels
                                        ::processHeadsFlashAttentionSplitKVFP16Paged;
                unifiedLayer.task(
                        tp + "attention",
                        kernel,
                        context,
                        qwen3State.workspace.wrapQ, // query vectors
                        qwen3State.workspace.wrapKeyCacheFP16, // key cache (FP16)
                        qwen3State.workspace.wrapValueCacheFP16, // value cache (FP16)
                        state.workspace
                                .wrapAttSplit, // scratch: per-head split partials (compact layout)
                        config.numberOfHeads(), // nHeads
                        nEmbdHead, // headSize
                        nEmbdGqa, // kvDim
                        gqa, // kvMul (nHeads / nHeadKv)
                        qwen3State.workspace.positionHolder, // position
                        layerIndex, // layer index
                        state.workspace.wrapBlockTable,
                        state.kvBlockCfg,
                        state.kvBlockStride, // context length
                        laneAttention(nEmbdHead)
                                ? LaneAttentionPolicy.splitsArgument(attentionSplits, nEmbdHead)
                                : attentionSplits); // number of KV splits per head
            } else {
                unifiedLayer.task(
                        tp + "attention",
                        fp32LaneAttention()
                                ? TransformerPagedKvKernels
                                        ::processHeadsFlashAttentionSplitKVPagedLaneHead128
                                : SplitKvAttentionPolicy.narrow()
                                        ? TransformerPagedKvKernels
                                                ::processHeadsFlashAttentionSplitKVPaged32
                                        : TransformerPagedKvKernels
                                                ::processHeadsFlashAttentionSplitKVPaged,
                        context,
                        qwen3State.workspace.wrapQ, // query vectors
                        qwen3State.workspace.wrapKeyCache, // key cache
                        qwen3State.workspace.wrapValueCache, // value cache
                        state.workspace
                                .wrapAttSplit, // scratch: per-head split partials (compact layout)
                        config.numberOfHeads(), // nHeads
                        nEmbdHead, // headSize
                        nEmbdGqa, // kvDim
                        gqa, // kvMul (nHeads / nHeadKv)
                        qwen3State.workspace.positionHolder, // position
                        layerIndex, // layer index
                        state.workspace.wrapBlockTable,
                        state.kvBlockCfg,
                        state.kvBlockStride, // context length
                        attentionSplits); // number of KV splits per head
            }
            // Phase 2: combine the per-head split partials into the final attention output ->
            // wrapXb.
            unifiedLayer.task(
                    tp + "attention_combine",
                    TransformerComputeKernelsLayered::combineSplitKVAttention,
                    context,
                    state.workspace
                            .wrapAttSplit, // scratch: per-head split partials (compact layout)
                    qwen3State.workspace.wrapXb, // output: attention result
                    config.numberOfHeads(), // nHeads
                    nEmbdHead, // headSize
                    attentionSplits); // number of KV splits per head
        }

        // Output Projection with Residual
        if (nativeLayer(layerIndex)) {
            projections.residualMatvec(
                    unifiedLayer,
                    tp + "attn_out_quantize",
                    tp + "attn_output_proj",
                    qwen3State.workspace.wrapXb,
                    weights.woLayered[layerIndex],
                    qDim,
                    config.dim());
        } else if (PackedActivationTasks.enabled()) {
            // The attention output is a new activation: quantized fresh for the projection.
            PackedActivationTasks.quantize(
                    unifiedLayer,
                    tp + "attn_out_quantize",
                    context,
                    qwen3State.workspace,
                    qwen3State.workspace.wrapXb);
            unifiedLayer.task(
                    tp + "attn_output_proj",
                    TransformerComputeKernelsQ8_0DP4A::matrixVectorGenericWithResidualQ8_0DP4A,
                    context,
                    qwen3State.workspace.wrapXbQuants,
                    qwen3State.workspace.wrapXbScales,
                    qwen3State.workspace.wrapX, // output: wrapX += Wo · wrapXb
                    weights.woLayered[layerIndex].asByteArray(),
                    qDim, // input dim
                    config.dim(), // output dim
                    OUTPUT_LOCAL);
        } else if (useWarpMatmul) {
            unifiedLayer.task(
                    tp + "attn_output_proj",
                    TransformerComputeKernelsLayered::matrixVectorGenericWithResidualQ8_0ByteSimd32,
                    context,
                    qwen3State.workspace.wrapXb, // input: attention output
                    qwen3State.workspace.wrapX, // output: wrapX += Wo · wrapXb
                    weights.woLayered[layerIndex].asByteArray(), // Wo [dim x qDim]
                    nEmbdHeadK * config.numberOfHeads(), // input dim (qDim)
                    config.dim()); // output dim
        } else {
            unifiedLayer.task(
                    tp + "attn_output_proj",
                    TransformerComputeKernelsLayered::matrixVectorGenericWithResidualQ8_0Byte,
                    context,
                    qwen3State.workspace.wrapXb, // input: attention output
                    qwen3State.workspace.wrapX, // output: wrapX += Wo · wrapXb
                    weights.woLayered[layerIndex].asByteArray(), // Wo [dim x qDim]
                    nEmbdHeadK * config.numberOfHeads(), // input dim (qDim)
                    config.dim(), // output dim
                    LOCAL_WORK_GROUP_SIZE_ALLOC);
        }

        // ═══════════════════════════════════════════════════════════════════════
        //                              FFN BLOCK
        // ═══════════════════════════════════════════════════════════════════════

        // RMS Normalization - compute scale factor
        unifiedLayer.task(
                tp + "ffn_rms_reduce",
                rmsReduceKernel(),
                context,
                qwen3State.workspace.tempFFN, // output: scale factor
                qwen3State.workspace.wrapX, // input: hidden state
                config.dim(), // dimension
                config.rmsNormEps(), // epsilon
                qwen3State.localSize); // local memory size

        // Final normalization (non-NVIDIA only)
        if (shouldUseFinalNormalization()) {
            unifiedLayer.task(
                    tp + "ffn_rms_finalize",
                    TransformerComputeKernelsLayered::reductionFinalNormalization,
                    context,
                    qwen3State.workspace.tempFFN, // scale factor (in/out)
                    config.dim(), // dimension
                    config.rmsNormEps()); // epsilon
        }

        // Fused RMS Apply + Gate/Up Projection + SiLU + GLU
        if (nativeLayer(layerIndex)) {
            projections.rmsApply(
                    unifiedLayer,
                    tp + "ffn_rms_apply",
                    weights.rms_ffn_weightLayered[layerIndex].asFloatArray(),
                    qwen3State.workspace.tempFFN);
            projections.gateUp(
                    unifiedLayer,
                    tp + "ffn_gate_up",
                    weights.w1Layered[layerIndex],
                    weights.w3Layered[layerIndex],
                    config.dim(),
                    config.hiddenDim());
        } else if (PackedActivationTasks.enabled()) {
            PackedActivationTasks.rmsApplyAndQuantize(
                    unifiedLayer,
                    tp + "ffn_rms_apply",
                    context,
                    qwen3State.workspace,
                    weights.rms_ffn_weightLayered[layerIndex].asFloatArray(),
                    qwen3State.workspace.tempFFN);
            unifiedLayer.task(
                    tp + "ffn_gate_up",
                    TransformerComputeKernelsQ8_0DP4A::fusedFFNGateUpSiLUQ8_0DP4A,
                    context,
                    qwen3State.workspace.wrapXbQuants,
                    qwen3State.workspace.wrapXbScales,
                    qwen3State.workspace.wrapHb, // output: SiLU(x·W1) ⊙ (x·W3)
                    weights.w1Layered[layerIndex].asByteArray(),
                    weights.w3Layered[layerIndex].asByteArray(),
                    config.dim(),
                    config.hiddenDim(),
                    GATE_UP_LOCAL);
        } else if (useWarpMatmul) {
            unifiedLayer.task(
                    tp + "rms_ffn_gate_up",
                    TransformerComputeKernelsLayered::fusedRmsNormFFNGateUpQ8_0Warp,
                    context,
                    qwen3State.workspace.wrapX, // input: raw hidden state (FP32)
                    qwen3State.workspace.wrapHb, // output: SiLU(x·W1) ⊙ (x·W3)
                    weights.rms_ffn_weightLayered[layerIndex].asFloatArray(), // RMS weights
                    qwen3State.workspace.tempFFN, // RMS scale factor
                    weights.w1Layered[layerIndex].asByteArray(), // W1 (gate) Q8_0
                    weights.w3Layered[layerIndex].asByteArray(), // W3 (up) Q8_0
                    config.dim(), // input dimension
                    config.hiddenDim(), // hidden dimension
                    LOCAL_WORK_GROUP_SIZE_ALLOC);
        } else {
            unifiedLayer.task(
                    tp + "rms_ffn_gate_up",
                    TransformerComputeKernelsLayered::fusedRmsNormFFNGateUpQ8_0,
                    context,
                    qwen3State.workspace.wrapX, // input: raw hidden state (FP32)
                    qwen3State.workspace.wrapHb, // output: SiLU(x·W1) ⊙ (x·W3)
                    weights.rms_ffn_weightLayered[layerIndex].asFloatArray(), // RMS weights
                    qwen3State.workspace.tempFFN, // RMS scale factor
                    weights.w1Layered[layerIndex].asByteArray(), // W1 (gate) Q8_0
                    weights.w3Layered[layerIndex].asByteArray(), // W3 (up) Q8_0
                    config.dim(), // input dimension
                    config.hiddenDim(), // hidden dimension
                    LOCAL_WORK_GROUP_SIZE_ALLOC);
        }

        // Down Projection with Residual
        if (nativeLayer(layerIndex)) {
            projections.residualMatvec(
                    unifiedLayer,
                    tp + "ffn_down_quantize",
                    tp + "ffn_down_proj",
                    qwen3State.workspace.wrapHb,
                    weights.w2Layered[layerIndex],
                    config.hiddenDim(),
                    config.dim());
        } else if (PackedActivationTasks.enabled()) {
            // SwiGLU's output, quantized fresh for the down projection.
            PackedActivationTasks.quantize(
                    unifiedLayer,
                    tp + "ffn_down_quantize",
                    context,
                    qwen3State.workspace,
                    qwen3State.workspace.wrapHb);
            unifiedLayer.task(
                    tp + "ffn_down_proj",
                    TransformerComputeKernelsQ8_0DP4A::matrixVectorGenericWithResidualQ8_0DP4A,
                    context,
                    qwen3State.workspace.wrapXbQuants,
                    qwen3State.workspace.wrapXbScales,
                    qwen3State.workspace.wrapX, // output: wrapX += W2 · wrapHb
                    weights.w2Layered[layerIndex].asByteArray(),
                    config.hiddenDim(),
                    config.dim(),
                    DOWN_LOCAL);
        } else if (useWarpMatmul) {
            unifiedLayer.task(
                    tp + "ffn_down_proj",
                    TransformerComputeKernelsLayered::matrixVectorGenericWithResidualQ8_0ByteSimd32,
                    context,
                    qwen3State.workspace.wrapHb, // input: FFN intermediate
                    qwen3State.workspace.wrapX, // output: wrapX += W2 · wrapHb
                    weights.w2Layered[layerIndex].asByteArray(), // W2 (down)
                    config.hiddenDim(), // input dim
                    config.dim()); // output dim
        } else {
            unifiedLayer.task(
                    tp + "ffn_down_proj",
                    TransformerComputeKernelsLayered::matrixVectorGenericWithResidualQ8_0Byte,
                    context,
                    qwen3State.workspace.wrapHb, // input: FFN intermediate
                    qwen3State.workspace.wrapX, // output: wrapX += W2 · wrapHb
                    weights.w2Layered[layerIndex].asByteArray(), // W2 (down)
                    config.hiddenDim(), // input dim
                    config.dim(), // output dim
                    LOCAL_WORK_GROUP_SIZE_ALLOC);
        }

        unifiedLayer.persistOnDevice(state.workspace.wrapX, keyCache(), valueCache());

        return unifiedLayer;
    }

    // @formatter:on

    /**
     * Whether a layer holds any projection in a representation other than Q8_0, as a Q4_K_M file's
     * do. Such a layer applies each norm once and projects one weight at a time, each through the
     * kernel for its own type ({@link QuantizedProjections}), as Devstral's layers do; an all-Q8_0
     * layer keeps its fused kernels.
     */
    private boolean nativeLayer(int layerIndex) {
        for (TornadoTensor w :
                new TornadoTensor[] {
                    weights.wqLayered[layerIndex],
                    weights.wkLayered[layerIndex],
                    weights.wvLayered[layerIndex],
                    weights.woLayered[layerIndex],
                    weights.w1Layered[layerIndex],
                    weights.w2Layered[layerIndex],
                    weights.w3Layered[layerIndex]
                }) {
            if (w.dataType() != DataType.Q8_0) {
                return true;
            }
        }
        return false;
    }

    /** Whether some layer runs its gate and up projections apart, which needs {@code wrapHb2}. */
    protected boolean splitsGateUp() {
        for (int i = 0; i < config.numberOfLayers(); i++) {
            if (nativeLayer(i)
                    && !projections.fusedGateUp(weights.w1Layered[i], weights.w3Layered[i])) {
                return true;
            }
        }
        return false;
    }

    /** The grids of a layer that projects one weight at a time: one workgroup per output row. */
    private void addNativeWorkerGrids(
            GridScheduler scheduler, String l, int layerIndex, int qDim, int kvDim) {
        WorkerGrid rmsApplyWorker = projections.rmsApplyWorker(config.dim());
        scheduler.addWorkerGrid(l + "attn_rms_apply", rmsApplyWorker);
        scheduler.addWorkerGrid(l + "q_proj", projections.worker(qDim));
        scheduler.addWorkerGrid(l + "k_proj", projections.worker(kvDim));
        scheduler.addWorkerGrid(l + "v_proj", projections.worker(kvDim));
        scheduler.addWorkerGrid(l + "attn_output_proj", projections.worker(config.dim()));
        scheduler.addWorkerGrid(l + "ffn_rms_apply", rmsApplyWorker);
        projections.addGateUpGrids(
                scheduler,
                l,
                "ffn_gate_up",
                weights.w1Layered[layerIndex],
                weights.w3Layered[layerIndex],
                config.hiddenDim());
        scheduler.addWorkerGrid(l + "ffn_down_proj", projections.worker(config.dim()));
        if (projections.packed()) {
            scheduler.addWorkerGrid(
                    l + "attn_out_quantize", PackedActivationTasks.quantizeWorker(qDim));
            scheduler.addWorkerGrid(
                    l + "ffn_down_quantize",
                    PackedActivationTasks.quantizeWorker(config.hiddenDim()));
        }
    }

    /**
     * Returns the explicit predecessor graph name for consumeFromDevice.
     *
     * <p>The single-token plan relays all persisted buffers (including the KV cache) from a named
     * predecessor graph: the activation graph for layer 0, the previous layer graph otherwise. The
     * no-arg consume form does not propagate the persisted KV cache in interpreter mode, so it is
     * re-allocated every decode token and exhausts the device memory pool (OOM) on long
     * generations. Decode subclasses override this.
     */
    protected String predecessorGraphName(int layerIndex) {
        return (layerIndex == 0) ? GraphNames.ACTIVATION_UPDATE : layerGraphName(layerIndex - 1);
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

    /** Configure data transfers for first and subsequent layers */
    protected TaskGraph configureLayerDataTransfers(TaskGraph unifiedLayer, int layerIndex) {
        if (layerIndex == 0) {
            // First layer: Transfer temporary buffers and QKV state every execution
            unifiedLayer.transferToDevice(
                    DataTransferMode.EVERY_EXECUTION,
                    qwen3State.workspace.positionHolder,
                    qwen3State.workspace.temp,
                    qwen3State.workspace.tempFFN);
            unifiedLayer.transferToDevice(
                    DataTransferMode.EVERY_EXECUTION,
                    qwen3State.workspace.tempQcur,
                    qwen3State.workspace.tempKcur);
            // First execution: allocate workspace buffers
            unifiedLayer.transferToDevice(
                    DataTransferMode.FIRST_EXECUTION,
                    context,
                    qwen3State.workspace.wrapXb,
                    qwen3State.workspace.wrapXb2,
                    qwen3State.workspace.wrapQ,
                    qwen3State.workspace.wrapK,
                    qwen3State.workspace.wrapV,
                    keyCache(),
                    valueCache(),
                    qwen3State.workspace.wrapAtt,
                    qwen3State.workspace.wrapHb);
            // EVERY_EXECUTION, not once: acquiring or releasing a lease rewrites the table,
            // and a stale block index is still a valid index, so a table uploaded once leaves
            // the kernels reading a mapping that no longer exists, silently.
            unifiedLayer.transferToDevice(
                    DataTransferMode.EVERY_EXECUTION, state.workspace.wrapBlockTable);
            unifiedLayer.transferToDevice(
                    DataTransferMode.FIRST_EXECUTION, state.workspace.wrapAttSplit);
            if (splitsGateUp()) {
                unifiedLayer.transferToDevice(
                        DataTransferMode.FIRST_EXECUTION, qwen3State.workspace.wrapHb2);
            }
        } else {
            // Subsequent layers: consume from the previous layer graph BY NAME. The no-arg
            // consume form does not propagate the persisted KV cache in interpreter mode, so
            // it would be re-allocated every decode token and exhaust the memory pool (OOM).
            String pred = layerGraphName(layerIndex - 1);
            unifiedLayer.consumeFromDevice(
                    pred,
                    context,
                    qwen3State.workspace.wrapXb,
                    qwen3State.workspace.wrapXb2,
                    qwen3State.workspace.wrapQ,
                    qwen3State.workspace.wrapK,
                    qwen3State.workspace.wrapV,
                    keyCache(),
                    valueCache(),
                    qwen3State.workspace.wrapAtt,
                    qwen3State.workspace.wrapHb,
                    qwen3State.workspace.positionHolder);
            unifiedLayer.consumeFromDevice(pred, state.workspace.wrapBlockTable);

            unifiedLayer.consumeFromDevice(
                    pred, qwen3State.workspace.tempQcur, qwen3State.workspace.tempKcur); //
            unifiedLayer.consumeFromDevice(pred, state.workspace.wrapAttSplit);
            if (splitsGateUp()) {
                unifiedLayer.consumeFromDevice(pred, qwen3State.workspace.wrapHb2);
            }
        }
        return unifiedLayer;
    }

    /**
     * Whether split-KV attention over the FP32 cache runs the lane-cooperative kernel; see {@link
     * LaneAttentionPolicy#laneCooperativeAttentionFp32Cache}. A method rather than a field because
     * the head width is set in the constructor, after field initializers run.
     */
    private boolean fp32LaneAttention() {
        return !singleWorkgroupAttention
                && !useFp16KVCache()
                && LaneAttentionPolicy.laneCooperativeAttentionFp32Cache(nEmbdHead);
    }

    /** Without a separate finalize task on Metal; see {@link RmsReductionPolicy}. */
    @Override
    protected boolean shouldUseFinalNormalization() {
        return super.shouldUseFinalNormalization() && !RmsReductionPolicy.singleWorkgroup();
    }
}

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
import org.beehive.jitllm.backend.tornado.kernels.Qwen3Kernels;
import org.beehive.jitllm.backend.tornado.kernels.Qwen3PagedKvKernels;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsLayered;
import org.beehive.jitllm.backend.tornado.kernels.TransformerPagedKvKernels;
import org.beehive.jitllm.backend.tornado.layers.AbstractTransformerLayerTaskGraphs;
import org.beehive.jitllm.backend.tornado.layers.GraphNames;
import org.beehive.jitllm.backend.tornado.layers.type.fp16.decode.Qwen3FP16FFNLayersDecode;
import org.beehive.jitllm.backend.tornado.scheduling.Fp16GemvReductionPolicy;
import org.beehive.jitllm.backend.tornado.scheduling.Fp16GemvUnrollPolicy;
import org.beehive.jitllm.backend.tornado.scheduling.LaneAttentionPolicy;
import org.beehive.jitllm.backend.tornado.scheduling.RmsReductionPolicy;
import org.beehive.jitllm.backend.tornado.scheduling.SchedulerDetectionService;
import org.beehive.jitllm.backend.tornado.scheduling.SchedulerType;
import org.beehive.jitllm.backend.tornado.scheduling.SplitKvAttentionPolicy;
import org.beehive.jitllm.backend.tornado.scheduling.WorkerGridFactory;
import org.beehive.jitllm.inference.state.Qwen3State;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.inference.weights.tornado.Qwen3TornadoWeights;
import org.beehive.jitllm.model.qwen3.Qwen3Configuration;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.WorkerGrid;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;

/**
 * Qwen3FP16FFNLayers: FP16 transformer-layer TaskGraphs for Qwen3 with Group Query Attention (GQA)
 * support.
 *
 * <p>Key Differences from Llama: - Supports GQA with separate KV heads (nHeadKv) - Uses
 * Qwen3Kernels for RMSNorm with parallel offset - Custom RoPE rotation for Qwen3 - Different
 * attention computation due to GQA structure
 *
 * <p>Works directly with Qwen3State to access and mutate Qwen3-specific state fields like tempQcur
 * and tempKcur.
 */
public class Qwen3FP16FFNLayers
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
    //
    // Metal is included via SUBGROUP_SHUFFLE_32 — a correctness fix, not an optimisation. The
    // shared-memory-tree branch below produces numerically wrong output on Metal —
    // fluent-looking token salad at a normal throughput, which is why it must be gated by
    // capability and not left to a backend-name test.
    // Three of the four kernels this selects are the same ones LlamaFP16FFNLayers already runs
    // correctly on Metal under its own isSubgroupShuffle32Supported() gate
    // (matrixVectorGenericWithResidualSimd32 twice, fusedRmsNormFFNGateUpWarp); the fourth,
    // fusedRmsNormQKVMatmulWarp, is Qwen3's own and has the same 32-lane butterfly shape as the
    // verified fusedQKVMatmulXSimd32. All four run on the existing 32-wide worker grid
    // (LOCAL_WORK_GROUP_SIZE_ALLOC == 32), so no grid-scheduler change is needed.
    //
    // SUBGROUP_SHUFFLE_32 is granted to Metal only (TornadoDevices.capabilitiesOf), so CUDA and
    // OpenCL selection is byte-for-byte unchanged.
    private final boolean useWarpMatmul =
            SchedulerDetectionService.isWarpShuffleSupported()
                    || SchedulerDetectionService.isSubgroupShuffle32Supported()
                    // The decode-shaped preference, which is a workload question and not a
                    // capability: see Fp16GemvReductionPolicy for the scope it covers and for what
                    // the evidence behind it is and is not.
                    || Fp16GemvReductionPolicy.preferShuffleReduction();

    /**
     * Lanes per row of {@link Fp16WideGemvKernels}, or 0 where the 32-lane kernels stay (every
     * backend but HIP). See {@link #wideGemv}.
     */
    private final int wideGemvLocal = Fp16WideGemvKernels.localSize();

    // @formatter:off
    /**
     * Whether split-KV decode attention runs the lane-cooperative kernel. A precondition on the
     * head width and a support claim about the warp shuffle, not a tuning knob: see {@link
     * LaneAttentionPolicy}. False leaves every attention task exactly as it was.
     *
     * <p>Resolved once here rather than at each use site because the head width cannot change
     * within a plan, and because the task name and its worker grid must agree — a 32-lane kernel on
     * the 64-wide grid the per-key kernel uses would compute a wrong answer without failing.
     */
    // @formatter:on
    private final boolean laneAttention;

    public Qwen3FP16FFNLayers(
            Qwen3State state,
            Qwen3TornadoWeights weights,
            Qwen3Configuration config,
            SchedulerType schedulerType) {
        super(state, weights, config, schedulerType);
        this.qwen3State = state;

        // Initialize GQA parameters from Qwen3Config
        this.nHeadKv = config.numberOfKeyValueHeads();
        this.nEmbdHeadK = config.numberOfHeadsKey();
        this.nEmbdHeadV = config.numberOfHeadsValue();
        this.nEmbdVGqa = nEmbdHeadV * nHeadKv;
        this.nEmbdHead = nEmbdHeadV;
        this.nEmbdGqa = nEmbdVGqa;
        this.gqa = config.numberOfHeads() / config.numberOfKeyValueHeads();
        // FP16 paged split-KV only; the packed-half2 variant and the FP32 cache keep their kernels.
        // Metal has no room for the packed variant's 64-thread local arrays, so it keeps the lane
        // kernel whatever the packed-half2 setting.
        this.laneAttention =
                !singleWorkgroupAttention
                        && (useFp16KVCache()
                                ? (!packedHalf2Attention || metalBackend())
                                        && LaneAttentionPolicy.laneCooperativeAttention(nEmbdHead)
                                : LaneAttentionPolicy.laneCooperativeAttentionFp32Cache(nEmbdHead));
        setupFFNLayers();
    }

    // @formatter:off
    /**
     * The attention task's name, suffixed when the lane-cooperative kernel is the one installed.
     *
     * <p>Same reason as {@link #reductionVariant}: two kernels that share a task name are two
     * kernels a built plan cannot tell apart, and this pair does not even share a worker grid, so a
     * silent mismatch between them would be wrong rather than merely slow.
     */
    // @formatter:on
    protected final String attentionTaskName() {
        return laneAttention ? "attention_lane" : "attention";
    }

    // @formatter:off
    /**
     * The task name for one of the four matrix-vector kernels this family selects by reduction
     * strategy, suffixed when the shuffle-reducing variant is the one installed.
     *
     * <p>The two variants used to share a task name and a worker grid, which made the selection
     * invisible: nothing in a built plan, a profile or a grid scheduler could say which kernel a
     * run had installed, so a build that quietly stopped selecting the shuffle went on reporting
     * the same evidence while being a fifth slower. The suffix is what makes the selection a fact
     * about the plan rather than a re-derivation of the policy that chose it, and it is why {@code
     * Qwen3DecodeDispatchAccelTest} can assert on the kernels themselves.
     */
    // @formatter:on
    protected final String reductionVariant(String taskName) {
        return useWarpMatmul ? taskName + "_warp" : taskName;
    }

    /**
     * Whether the four projections run {@link Fp16WideGemvKernels}: on HIP, where the shuffle is
     * supported, and only for row lengths its four-weight loads divide.
     */
    private boolean wideGemv() {
        int qDim = nEmbdHeadK * config.numberOfHeads();
        return wideGemvLocal > 0
                && useWarpMatmul
                && config.dim() % 4 == 0
                && config.hiddenDim() % 4 == 0
                && qDim % 4 == 0;
    }

    /** The projection task's name: {@link #reductionVariant}, or suffixed for the wide kernels. */
    private String gemvTask(String taskName) {
        return wideGemv() ? taskName + "_wide" : reductionVariant(taskName);
    }

    /** Lanes per row of the projection tasks. */
    private int gemvLocal() {
        return wideGemv() ? wideGemvLocal : LOCAL_WORK_GROUP_SIZE_ALLOC;
    }

    @Override
    public GridScheduler updateGridScheduler(GridScheduler gridScheduler) {
        WorkerGrid rmsNormWorker =
                WorkerGridFactory.createRmsNormWorker(config.dim(), state.localSize);
        // Race-free single-workgroup reduction on the NVIDIA path; see rmsReduceKernel().
        WorkerGrid rmsReduceWorker = rmsReduceWorker(rmsNormWorker);
        WorkerGrid ropeWorker =
                WorkerGridFactory.createRoPEWorker(config.numberOfHeads(), nEmbdHead);
        // Split-KV attention launches nHeads*nSplits workgroups (one per head-split) followed by a
        // combine pass over nHeads workgroups.
        // The FP32 split-KV kernel's local arrays grow with its workgroup; where 64 threads do
        // not fit (Metal), the 32-thread kernel runs on 32-thread workgroups.
        WorkerGrid parallelAttentionWorker =
                SplitKvAttentionPolicy.narrow() && !useFp16KVCache()
                        ? WorkerGridFactory.genericWorker(
                                config.numberOfHeads()
                                        * attentionSplits
                                        * SplitKvAttentionPolicy.NARROW_GROUP,
                                SplitKvAttentionPolicy.NARROW_GROUP)
                        : WorkerGridFactory.createAttentionWorker(
                                config.numberOfHeads() * attentionSplits, nEmbdHead);
        WorkerGrid attentionCombineWorker =
                WorkerGridFactory.createAttentionWorker(config.numberOfHeads(), nEmbdHead);
        // One warp per (head, split) for the lane-cooperative kernel; unused when it is not
        // selected, and deliberately a different shape from parallelAttentionWorker above.
        WorkerGrid laneAttentionWorker =
                LaneAttentionPolicy.worker(config.numberOfHeads() * attentionSplits, nEmbdHead);
        // attn_output_proj worker (output projection)
        int gemvLocal = gemvLocal();
        int matmul1Global = config.dim() * gemvLocal;
        WorkerGrid matmul1Worker = WorkerGridFactory.genericWorker(matmul1Global, gemvLocal);
        // FFN workers
        int fusedFFNW1W3Global = config.hiddenDim() * gemvLocal;
        WorkerGrid fusedFFNW1W3Worker =
                WorkerGridFactory.genericWorker(fusedFFNW1W3Global, gemvLocal);

        int projectionTwoGlobal = config.dim() * gemvLocal;
        WorkerGrid projectionTwoWorker =
                WorkerGridFactory.genericWorker(projectionTwoGlobal, gemvLocal);
        int qkRmsNormGroups = config.numberOfHeads() + config.numberOfKeyValueHeads();
        WorkerGrid qkRmsNormWorker =
                WorkerGridFactory.genericWorker(qkRmsNormGroups * nEmbdHead, nEmbdHead);

        int qDim0 = nEmbdHeadK * config.numberOfHeads();
        int kvDim0 = nEmbdGqa;
        int fusedQKVRows = qDim0 + 2 * kvDim0; // Q rows + K rows + V rows
        int fusedQKVGlobal = fusedQKVRows * gemvLocal;
        WorkerGrid fusedQKVWorker = WorkerGridFactory.genericWorker(fusedQKVGlobal, gemvLocal);

        // Map workers to tasks for each layer (in task execution order)
        for (int i = 0; i < config.numberOfLayers(); i++) {
            String p = layerGraphName(i) + "." + layerTaskPrefix(i);
            // === Attention Block ===
            gridScheduler.addWorkerGrid(p + "attn_rms_reduce", rmsReduceWorker);
            gridScheduler.addWorkerGrid(
                    p + gemvTask("attn_rms_qkv_projection"), fusedQKVWorker);
            gridScheduler.addWorkerGrid(p + "qk_rmsnorm", qkRmsNormWorker);
            gridScheduler.addWorkerGrid(p + "rope_and_kv_cache", ropeWorker);
            gridScheduler.addWorkerGrid(
                    p + attentionTaskName(),
                    laneAttention
                            ? laneAttentionWorker
                            : singleWorkgroupAttention
                                    ? attentionCombineWorker
                                    : parallelAttentionWorker);
            if (!singleWorkgroupAttention) {
                gridScheduler.addWorkerGrid(p + "attention_combine", attentionCombineWorker);
            }
            gridScheduler.addWorkerGrid(p + gemvTask("attn_output_proj"), matmul1Worker);
            // === FFN Block ===
            gridScheduler.addWorkerGrid(p + "ffn_rms_reduce", rmsReduceWorker);
            addRmsFinalizeWorkers(gridScheduler, p);
            gridScheduler.addWorkerGrid(
                    p + gemvTask("rms_ffn_gate_up"), fusedFFNW1W3Worker);
            gridScheduler.addWorkerGrid(p + gemvTask("ffn_down_proj"), projectionTwoWorker);
        }
        return gridScheduler;
    }

    // @formatter:off
    /**
     * Transformer Layer Task Flow (Qwen3FP16FFNLayers)
     *
     * <p>══════════════════════════════════════════════════════════════════════════════ ATTENTION
     * BLOCK ══════════════════════════════════════════════════════════════════════════════
     *
     * <p>wrapX (FP32) │ ▼ ┌─────────────────┐ │ attn_rms_reduce │──▶ temp (scale factor for
     * RMSNorm) └────────┬────────┘ │ ▼ ┌─────────────────────────┐ │ attn_rms_qkv_projection │──▶
     * wrapQ, wrapK, wrapV (FP32) └───────────┬─────────────┘ (fused: RMS apply + Q/K/V matmuls) │ ▼
     * ┌─────────────┐ │ qk_rmsnorm │──▶ wrapQ, wrapK normalized in-place └──────┬──────┘ (fused: Q
     * + K RMSNorm reduction + apply) │ ▼ ┌───────────────────┐
     * ┌─────────────────────────────────────┐ │ rope_and_kv_cache │───▶│ Q,K rotated + KeyCache,
     * ValueCache │ └─────────┬─────────┘ └─────────────────────────────────────┘ │ (fused: RoPE
     * rotation + cache write) ▼ ┌───────────┐ │ attention │──▶ wrapXb (attention output)
     * └─────┬─────┘ │ ▼ ┌──────────────────┐ │ attn_output_proj │──▶ wrapX += Wo · wrapXb (residual
     * connection) └────────┬─────────┘ │
     * ══════════╪═══════════════════════════════════════════════════════════════════ │ FFN BLOCK
     * ══════════╪═══════════════════════════════════════════════════════════════════ │ ▼
     * ┌────────────────┐ │ ffn_rms_reduce │──▶ tempFFN (scale factor) └───────┬────────┘ │ ▼
     * (optional: NON_NVIDIA only) ┌──────────────────┐ │ ffn_rms_finalize │──▶ tempFFN (final
     * scale) └────────┬─────────┘ │ ▼ ┌─────────────────┐ │ rms_ffn_gate_up │──▶ wrapHb =
     * SiLU(RMSNorm(x)·W1) ⊙ (RMSNorm(x)·W3) └────────┬────────┘ (fused: RMS apply + W1/W3 matmuls +
     * SiLU + GLU) │ ▼ ┌──────────────┐ │ ffn_down_proj│──▶ wrapX += W2 · wrapHb (residual
     * connection) └──────┬───────┘ │ ▼ wrapX (FP32) ──▶ [next layer or logits]
     *
     * <p>══════════════════════════════════════════════════════════════════════════════
     *
     * <p>Task Count: 9 tasks (NVIDIA) / 10 tasks (non-NVIDIA)
     *
     * <p>Data Flow Summary: Input: wrapX (FP32) - hidden state from previous layer Output: wrapX
     * (FP32) - updated hidden state with residual connections
     *
     * <p>Key Fusion Points (vs baseline 18 tasks): • attn_rms_qkv_projection: Fused RMS apply +
     * Q/K/V matmuls (4→1 kernel) • qk_rmsnorm: Fused Q + K RMSNorm (4→1 kernel) •
     * rope_and_kv_cache: Fused RoPE rotation + cache write (2→1 kernel) • rms_ffn_gate_up: Fused
     * RMS apply + W1/W3 matmuls + SiLU + GLU (4→1 kernel)
     *
     * <p>Qwen3-Specific: • GQA: nHeads (Q) != nHeadKv (K/V), with gqa = nHeads / nHeadKv • Q/K
     * RMSNorm: Additional normalization after QKV projection (qk_rmsnorm) • RoPE theta: 1,000,000
     * (vs Llama's 10,000 or 50,000)
     */
    @Override
    protected TaskGraph createFFNLayerTaskGraph(int layerIndex) {
        return appendFFNLayer(null, layerIndex);
    }

    // @formatter:off
    /**
     * Builds this layer's graph, or appends this layer to {@code existing}.
     *
     * <p>{@code existing == null} means this layer starts a graph: it names the graph, and it is
     * the layer that consumes the hidden state from whatever graph ran before. A layer appended to
     * a graph already holding earlier layers must do neither — the buffer is live in this graph
     * already, and consuming from the graph one is building is not a thing. Everything else, the
     * per-layer weights included, is identical either way.
     */
    // @formatter:on
    @Override
    protected TaskGraph appendFFNLayer(TaskGraph existing, int layerIndex) {
        boolean firstInGraph = existing == null;
        var taskGraphName = layerGraphName(layerIndex);
        String tp = layerTaskPrefix(layerIndex);

        // === Dimension Parameters ===
        int qDim = nEmbdHeadK * config.numberOfHeads(); // Q output size (full heads)
        int kvDim = nEmbdGqa; // K/V output size (reduced for GQA)
        int inputDim = config.dim(); // Model dimension

        var unifiedLayer = firstInGraph ? new TaskGraph(taskGraphName) : existing;

        // === Data Setup ===
        if (firstInGraph) {
            String wrapXSrc = predecessorGraphName(layerIndex);
            if (wrapXSrc != null) {
                unifiedLayer.consumeFromDevice(wrapXSrc, state.workspace.wrapX);
            } else {
                unifiedLayer.consumeFromDevice(state.workspace.wrapX);
            }
        }
        Object[] layerWeights = {
            // Attention weights
            weights.rms_att_weightLayered[layerIndex].asFloatArray(), // RMS norm weights
            weights.wqLayered[layerIndex].asHalfFloatArray(), // Q projection
            weights.wkLayered[layerIndex].asHalfFloatArray(), // K projection
            weights.wvLayered[layerIndex].asHalfFloatArray(), // V projection
            weights.woLayered[layerIndex].asHalfFloatArray(), // Output projection
            // Qwen3-specific Q/K norm weights
            weights.rms_att_KNormLayered[layerIndex].asFloatArray(), // K RMSNorm weights
            weights.rms_att_QNormLayered[layerIndex].asFloatArray(), // Q RMSNorm weights
            // FFN weights
            weights.rms_ffn_weightLayered[layerIndex].asFloatArray(), // FFN RMS norm weights
            weights.w1Layered[layerIndex].asHalfFloatArray(), // FFN gate
            weights.w2Layered[layerIndex].asHalfFloatArray(), // FFN down
            weights.w3Layered[layerIndex].asHalfFloatArray() // FFN up
        };
        bindLayerWeights(unifiedLayer, weightSourceGraphName(layerIndex), layerIndex, layerWeights);
        if (firstInGraph) {
            unifiedLayer = configureLayerDataTransfers(unifiedLayer, layerIndex);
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
        if (wideGemv()) {
            unifiedLayer.task(
                    tp + gemvTask("attn_rms_qkv_projection"),
                    Fp16WideGemvKernels::fusedRmsNormQKVMatmul,
                    context,
                    qwen3State.workspace.wrapX,
                    qwen3State.workspace.wrapQ,
                    qwen3State.workspace.wrapK,
                    qwen3State.workspace.wrapV,
                    weights.rms_att_weightLayered[layerIndex].asFloatArray(),
                    qwen3State.workspace.temp,
                    weights.wqLayered[layerIndex].asHalfFloatArray(),
                    weights.wkLayered[layerIndex].asHalfFloatArray(),
                    weights.wvLayered[layerIndex].asHalfFloatArray(),
                    inputDim,
                    qDim,
                    kvDim,
                    wideGemvLocal);
        } else if (useWarpMatmul) {
            unifiedLayer.task(
                    tp + gemvTask("attn_rms_qkv_projection"),
                    (Fp16GemvUnrollPolicy.unrolled()
                            ? Qwen3Kernels::fusedRmsNormQKVMatmulWarpUnrolled
                            : Qwen3Kernels::fusedRmsNormQKVMatmulWarp),
                    context,
                    qwen3State.workspace.wrapX,
                    qwen3State.workspace.wrapQ,
                    qwen3State.workspace.wrapK,
                    qwen3State.workspace.wrapV,
                    weights.rms_att_weightLayered[layerIndex].asFloatArray(),
                    qwen3State.workspace.temp,
                    weights.wqLayered[layerIndex].asHalfFloatArray(),
                    weights.wkLayered[layerIndex].asHalfFloatArray(),
                    weights.wvLayered[layerIndex].asHalfFloatArray(),
                    inputDim,
                    qDim,
                    kvDim,
                    LOCAL_WORK_GROUP_SIZE_ALLOC);
        } else {
            unifiedLayer.task(
                    tp + "attn_rms_qkv_projection",
                    Qwen3Kernels::fusedRmsNormQKVMatmul,
                    context,
                    qwen3State.workspace.wrapX, // input: raw hidden state (FP32)
                    qwen3State.workspace.wrapQ, // output: Q vectors
                    qwen3State.workspace.wrapK, // output: K vectors
                    qwen3State.workspace.wrapV, // output: V vectors
                    weights.rms_att_weightLayered[layerIndex].asFloatArray(), // RMS weights
                    qwen3State.workspace.temp, // RMS scale factor from reduction
                    weights.wqLayered[layerIndex].asHalfFloatArray(), // Wq [qDim x inputDim]
                    weights.wkLayered[layerIndex].asHalfFloatArray(), // Wk [kvDim x inputDim]
                    weights.wvLayered[layerIndex].asHalfFloatArray(), // Wv [kvDim x inputDim]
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

        // Fused RoPE Rotation + KV Cache Write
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
            // Without split-KV, use the single-workgroup-per-head online-softmax kernel, which
            // writes wrapXb directly and needs no combine phase. It reads the FP32 KV cache, so
            // it is not compatible with the FP16 KV cache; useFp16KVCache() below is therefore
            // only consulted on the split-KV path.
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
                        laneAttention
                                ? LaneAttentionPolicy.kernel(nEmbdHead)
                                : packedHalf2Attention
                                        ? TransformerPagedKvKernels
                                                ::processHeadsFlashAttentionSplitKVFP16PackedPaged
                                        : TransformerPagedKvKernels
                                                ::processHeadsFlashAttentionSplitKVFP16Paged;
                unifiedLayer.task(
                        tp + attentionTaskName(),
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
                        laneAttention ? LaneAttentionPolicy.splitsArgument(attentionSplits, nEmbdHead) : attentionSplits); // number of KV splits per head
            } else {
                unifiedLayer.task(
                        tp + attentionTaskName(),
                        laneAttention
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
        if (wideGemv()) {
            unifiedLayer.task(
                    tp + gemvTask("attn_output_proj"),
                    Fp16WideGemvKernels::matrixVectorWithResidual,
                    context,
                    qwen3State.workspace.wrapXb,
                    qwen3State.workspace.wrapX,
                    weights.woLayered[layerIndex].asHalfFloatArray(),
                    nEmbdHeadK * config.numberOfHeads(),
                    config.dim(),
                    wideGemvLocal);
        } else if (useWarpMatmul) {
            unifiedLayer.task(
                    tp + gemvTask("attn_output_proj"),
                    (Fp16GemvUnrollPolicy.unrolled()
                            ? TransformerComputeKernelsLayered
                                    ::matrixVectorGenericWithResidualSimd32Unrolled
                            : TransformerComputeKernelsLayered
                                    ::matrixVectorGenericWithResidualSimd32),
                    context,
                    qwen3State.workspace.wrapXb,
                    qwen3State.workspace.wrapX,
                    weights.woLayered[layerIndex].asHalfFloatArray(),
                    nEmbdHeadK * config.numberOfHeads(),
                    config.dim());
        } else {
            unifiedLayer.task(
                    tp + "attn_output_proj",
                    TransformerComputeKernelsLayered::matrixVectorGenericWithResidual,
                    context,
                    qwen3State.workspace.wrapXb, // input: attention output
                    qwen3State.workspace.wrapX, // output: wrapX += Wo · wrapXb
                    weights.woLayered[layerIndex].asHalfFloatArray(), // Wo [dim x qDim]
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
        if (wideGemv()) {
            unifiedLayer.task(
                    tp + gemvTask("rms_ffn_gate_up"),
                    Fp16WideGemvKernels::fusedRmsNormFFNGateUp,
                    context,
                    qwen3State.workspace.wrapX,
                    qwen3State.workspace.wrapHb,
                    weights.rms_ffn_weightLayered[layerIndex].asFloatArray(),
                    qwen3State.workspace.tempFFN,
                    weights.w1Layered[layerIndex].asHalfFloatArray(),
                    weights.w3Layered[layerIndex].asHalfFloatArray(),
                    config.dim(),
                    config.hiddenDim(),
                    wideGemvLocal);
        } else if (useWarpMatmul) {
            unifiedLayer.task(
                    tp + gemvTask("rms_ffn_gate_up"),
                    (Fp16GemvUnrollPolicy.unrolled()
                            ? TransformerComputeKernelsLayered::fusedRmsNormFFNGateUpWarpUnrolled
                            : TransformerComputeKernelsLayered::fusedRmsNormFFNGateUpWarp),
                    context,
                    qwen3State.workspace.wrapX,
                    qwen3State.workspace.wrapHb,
                    weights.rms_ffn_weightLayered[layerIndex].asFloatArray(),
                    qwen3State.workspace.tempFFN,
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
                    qwen3State.workspace.wrapX, // input: raw hidden state (FP32)
                    qwen3State.workspace.wrapHb, // output: SiLU(x·W1) ⊙ (x·W3)
                    weights.rms_ffn_weightLayered[layerIndex].asFloatArray(), // RMS weights
                    qwen3State.workspace.tempFFN, // RMS scale factor
                    weights.w1Layered[layerIndex].asHalfFloatArray(), // W1 (gate)
                    weights.w3Layered[layerIndex].asHalfFloatArray(), // W3 (up)
                    config.dim(), // input dimension
                    config.hiddenDim(), // hidden dimension
                    LOCAL_WORK_GROUP_SIZE_ALLOC);
        }

        // Down Projection with Residual
        if (wideGemv()) {
            unifiedLayer.task(
                    tp + gemvTask("ffn_down_proj"),
                    Fp16WideGemvKernels::matrixVectorWithResidual,
                    context,
                    qwen3State.workspace.wrapHb,
                    qwen3State.workspace.wrapX,
                    weights.w2Layered[layerIndex].asHalfFloatArray(),
                    config.hiddenDim(),
                    config.dim(),
                    wideGemvLocal);
        } else if (useWarpMatmul) {
            unifiedLayer.task(
                    tp + gemvTask("ffn_down_proj"),
                    (Fp16GemvUnrollPolicy.unrolled()
                            ? TransformerComputeKernelsLayered
                                    ::matrixVectorGenericWithResidualSimd32Unrolled
                            : TransformerComputeKernelsLayered
                                    ::matrixVectorGenericWithResidualSimd32),
                    context,
                    qwen3State.workspace.wrapHb,
                    qwen3State.workspace.wrapX,
                    weights.w2Layered[layerIndex].asHalfFloatArray(),
                    config.hiddenDim(),
                    config.dim());
        } else {
            unifiedLayer.task(
                    tp + "ffn_down_proj",
                    TransformerComputeKernelsLayered::matrixVectorGenericWithResidual,
                    context,
                    qwen3State.workspace.wrapHb, // input: FFN intermediate
                    qwen3State.workspace.wrapX, // output: wrapX += W2 · wrapHb
                    weights.w2Layered[layerIndex].asHalfFloatArray(), // W2 (down)
                    config.hiddenDim(), // input dim
                    config.dim(), // output dim
                    LOCAL_WORK_GROUP_SIZE_ALLOC);
        }
        persistLayerOutputs(unifiedLayer);

        return unifiedLayer;
    }

    /** What a layer graph hands to the next one: the hidden state and the key/value cache. */
    private void persistLayerOutputs(TaskGraph layer) {
        if (useFp16KVCache()) {
            layer.persistOnDevice(
                    qwen3State.workspace.wrapX,
                    qwen3State.workspace.wrapKeyCacheFP16,
                    qwen3State.workspace.wrapValueCacheFP16);
        } else {
            layer.persistOnDevice(
                    qwen3State.workspace.wrapX,
                    qwen3State.workspace.wrapKeyCache,
                    qwen3State.workspace.wrapValueCache);
        }
    }

    // @formatter:on

    /**
     * Layers per graph, single-token and batched decode alike: the count measured for the decode
     * graphs, {@link Qwen3FP16FFNLayersDecode#LAYERS_PER_GRAPH}.
     */
    @Override
    protected int layersPerGraph() {
        return Qwen3FP16FFNLayersDecode.LAYERS_PER_GRAPH;
    }

    /**
     * Returns the explicit predecessor graph name for consumeFromDevice.
     *
     * <p>The single-token plan receives {@code wrapX} (and relays all persisted buffers, including
     * the KV cache) from a named predecessor graph: the activation graph for layer 0, the previous
     * layer graph otherwise. The no-arg consume form looks up the <em>current</em> graph's name as
     * the source key, which never matches in interpreter mode, so the persisted KV-cache buffer is
     * not propagated and gets re-allocated every decode token — exhausting the device-memory pool
     * (OOM) on long generations. Decode subclasses override this with their own predecessor names.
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
        Object keyCache =
                useFp16KVCache()
                        ? qwen3State.workspace.wrapKeyCacheFP16
                        : qwen3State.workspace.wrapKeyCache;
        Object valueCache =
                useFp16KVCache()
                        ? qwen3State.workspace.wrapValueCacheFP16
                        : qwen3State.workspace.wrapValueCache;
        if (layerIndex == 0) {
            // First layer: Transfer temporary buffers and QKV state every execution
            unifiedLayer.transferToDevice(
                    DataTransferMode.EVERY_EXECUTION, qwen3State.workspace.positionHolder);
            unifiedLayer.transferToDevice(
                    DataTransferMode.EVERY_EXECUTION,
                    qwen3State.workspace.temp,
                    qwen3State.workspace.tempFFN);
            // First execution: allocate workspace buffers
            unifiedLayer.transferToDevice(
                    DataTransferMode.FIRST_EXECUTION, //
                    context,
                    qwen3State.workspace.wrapXb,
                    qwen3State.workspace.wrapXb2, //
                    qwen3State.workspace.wrapQ,
                    qwen3State.workspace.wrapK,
                    qwen3State.workspace.wrapV, //
                    keyCache,
                    valueCache, //
                    qwen3State.workspace.wrapAtt,
                    qwen3State.workspace.wrapHb);
            // EVERY_EXECUTION, not once: acquiring or releasing a lease rewrites the table,
            // and a stale block index is still a valid index, so a table uploaded once leaves
            // the kernels reading a mapping that no longer exists, silently.
            unifiedLayer.transferToDevice(
                    DataTransferMode.EVERY_EXECUTION, state.workspace.wrapBlockTable);
            unifiedLayer.transferToDevice(
                    DataTransferMode.FIRST_EXECUTION, state.workspace.wrapAttSplit);
        } else {
            // Subsequent layers: consume from the previous layer graph BY NAME.
            // The no-arg consumeFromDevice form uses the current graph's own name as the
            // source key, which never matches the predecessor in interpreter mode, so the
            // persisted KV cache is not propagated and is re-allocated every token (OOM).
            String pred = layerGraphName(layerIndex - 1);
            unifiedLayer.consumeFromDevice(
                    pred,
                    context,
                    qwen3State.workspace.wrapXb,
                    qwen3State.workspace.wrapXb2, //
                    qwen3State.workspace.wrapQ,
                    qwen3State.workspace.wrapK, //
                    qwen3State.workspace.wrapV,
                    keyCache, //
                    valueCache,
                    qwen3State.workspace.wrapAtt, //
                    qwen3State.workspace.wrapHb,
                    qwen3State.workspace.positionHolder); //
            unifiedLayer.consumeFromDevice(pred, state.workspace.wrapBlockTable);
            unifiedLayer.consumeFromDevice(pred, state.workspace.wrapAttSplit);
        }
        return unifiedLayer;
    }

    // @formatter:on

    /**
     * The graph that has already uploaded this layer's weights, or {@code null} to upload them
     * here.
     *
     * <p>A weight array bound with {@code transferToDevice} in two task graphs of one execution
     * plan gets a device buffer in each, so the pool has to hold the whole model twice. See {@code
     * LlamaFP16FFNLayers.weightSourceGraphName} for the full note.
     */
    protected String weightSourceGraphName(int layerIndex) {
        return null;
    }

    /** Without a separate finalize task on Metal; see {@link RmsReductionPolicy}. */
    @Override
    protected boolean shouldUseFinalNormalization() {
        return super.shouldUseFinalNormalization() && !RmsReductionPolicy.singleWorkgroup();
    }
}

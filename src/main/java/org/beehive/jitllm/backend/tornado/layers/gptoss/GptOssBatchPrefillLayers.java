package org.beehive.jitllm.backend.tornado.layers.gptoss;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.beehive.jitllm.backend.tornado.TensorCoreSupport;
import org.beehive.jitllm.backend.tornado.kernels.FragmentAttentionKernels;
import org.beehive.jitllm.backend.tornado.kernels.FragmentExpertKernels;
import org.beehive.jitllm.backend.tornado.kernels.GptOssBatchKernels;
import org.beehive.jitllm.backend.tornado.kernels.GptOssKernels;
import org.beehive.jitllm.backend.tornado.kernels.Int8GemmKernels;
import org.beehive.jitllm.backend.tornado.kernels.Qwen35MoeBatchKernels;
import org.beehive.jitllm.backend.tornado.kernels.TensorCoreAttentionKernels;
import org.beehive.jitllm.backend.tornado.layers.BatchPrefillTransformerLayerTaskGraphs;
import org.beehive.jitllm.backend.tornado.layers.GraphNames;
import org.beehive.jitllm.backend.tornado.layers.PrefillFamily;
import org.beehive.jitllm.backend.tornado.layers.PrefillFragments;
import org.beehive.jitllm.backend.tornado.plan.UnifiedMemoryWeights;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.inference.state.GptOssState;
import org.beehive.jitllm.inference.weights.GptOssLayerWeights;
import org.beehive.jitllm.inference.weights.tornado.GptOssTornadoWeights;
import org.beehive.jitllm.model.gptoss.GptOssConfiguration;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.ImmutableTaskGraph;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.WorkerGrid;
import uk.ac.manchester.tornado.api.WorkerGrid2D;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

/**
 * gpt-oss's batched prefill, every layer in one graph. A chunk is normed and quantized to int8
 * blocks once per projection input; Q, K, V and the attention output run as int8 tensor-core GEMMs
 * on the Q8_0 weights ({@link Int8GemmKernels#gemmInt8Q8_0}), with the output rows past the last
 * whole 128-column tile (64 of gpt-oss's 2880) and the output bias in a warp-per-row tail. The
 * experts are sorted by expert and run as grouped int8 GEMMs over MXFP4 ({@link
 * GptOssBatchKernels}); the attention is the decode kernel's online softmax with sinks, one
 * work-group per (row, head).
 *
 * <p>Where the prefill GEMMs run on matrix fragments ({@link PrefillFragments}), every projection
 * multiplies FP16 activations on them instead ({@link FragmentExpertKernels}): the attention
 * projections over the chunk as 64-row tiles of one Q8_0 weight, the experts over MXFP4 with the
 * biases and the SwiGLU in the store.
 */
public class GptOssBatchPrefillLayers implements BatchPrefillTransformerLayerTaskGraphs {

    private final GptOssState state;
    private final GptOssTornadoWeights weights;
    private final GptOssLayerWeights<TornadoTensor> w;
    private final GptOssConfiguration config;
    private final KernelContext context;
    private final PrefillFamily family;
    private final int batch;
    private final Map<String, WorkerGrid> grids = new LinkedHashMap<>();
    private final List<ImmutableTaskGraph> graphs = new ArrayList<>();
    private final String graphName = GraphNames.batchPrefillLayer(0);
    private final String lastGraph;

    /** The tensor-core attention's FP16 staging: queries, gathered keys and values. */
    private final boolean tensorCoreAttention;

    private final int paddedPositions;
    private final HalfFloatArray queries;

    /**
     * The fragment path's buffers ({@link PrefillFragments}): the projection input in FP16, the
     * chunk as 64-row tiles, the experts' gate products and their hidden rows in FP16; null
     * otherwise.
     */
    private final boolean fragments;

    private final HalfFloatArray input16;
    private final IntArray denseTiles;
    private final FloatArray gateBatch;
    private final HalfFloatArray hidden16;

    /**
     * Whether the attention runs on matrix fragments ({@link
     * FragmentAttentionKernels#flashHead64Window}): with the fragment projections and an FP16
     * cache. Its key shares, their partial outputs, and their maxima and sums.
     */
    private final boolean fragmentAttention;

    private final int splits;
    private final FloatArray partialO;
    private final FloatArray partialML;

    /** The work-groups the fragment attention aims for, before splitting along the keys. */
    private static final int TARGET_GROUPS = 512;

    private static final int MAX_SPLITS = 16;
    private final HalfFloatArray keys;
    private final HalfFloatArray values;

    public GptOssBatchPrefillLayers(
            GptOssState state,
            GptOssTornadoWeights weights,
            GptOssConfiguration config,
            int batchSize) {
        this.fragments = PrefillFragments.enabled();
        if (batchSize % (fragments ? Qwen35MoeBatchKernels.TILE_ROWS : Int8GemmKernels.I8_BM)
                != 0) {
            throw new UnsupportedOperationException(
                    "the gpt-oss batched prefill needs a chunk width that is a multiple of "
                            + (fragments
                                    ? Qwen35MoeBatchKernels.TILE_ROWS
                                    : Int8GemmKernels.I8_BM)
                            + ", not "
                            + batchSize);
        }
        this.state = state;
        this.family = PrefillFamily.of(state);
        GptOssBatchPrefillLayers primary = family.primary(GptOssBatchPrefillLayers.class);
        this.context = primary != null ? primary.context : new KernelContext();
        this.weights = weights;
        this.w = weights.layers();
        this.config = config;
        this.batch = batchSize;
        this.fragmentAttention =
                fragments
                        && state.usesFp16KeyValueCache()
                        && config.headSize() == 64
                        && !"false"
                                .equalsIgnoreCase(
                                        System.getProperty("jitllm.prefill.fragmentAttention"));
        this.tensorCoreAttention =
                fragmentAttention
                        || state.usesFp16KeyValueCache()
                                && TensorCoreSupport.isTensorCoreCapableBackend();
        this.splits = fragmentAttention ? splits(batchSize, config.numberOfHeads()) : 0;
        this.paddedPositions = (config.contextLength() + 127) / 128 * 128;
        if (primary != null) {
            this.queries = primary.queries;
            this.keys = primary.keys;
            this.values = primary.values;
        } else if (tensorCoreAttention) {
            this.queries = new HalfFloatArray(batchSize * config.queryDim());
            this.keys = new HalfFloatArray(config.kvDim() * paddedPositions);
            this.values = new HalfFloatArray(config.kvDim() * paddedPositions);
        } else {
            this.queries = null;
            this.keys = null;
            this.values = null;
        }
        int assignments = batchSize * config.numberOfExpertsUsed();
        if (!fragments) {
            this.input16 = null;
            this.gateBatch = null;
            this.hidden16 = null;
            this.denseTiles = null;
        } else {
            // The narrow family's chunk has its own rows, so its own tiles.
            this.denseTiles = family.own(denseTiles(batchSize));
            if (primary != null) {
                this.input16 = primary.input16;
                this.gateBatch = primary.gateBatch;
                this.hidden16 = primary.hidden16;
            } else {
                this.input16 =
                        new HalfFloatArray(batchSize * Math.max(config.dim(), config.queryDim()));
                this.gateBatch = new FloatArray(assignments * config.expertHiddenDim());
                this.hidden16 = new HalfFloatArray(assignments * config.expertHiddenDim());
            }
        }
        if (!fragmentAttention) {
            this.partialO = null;
            this.partialML = null;
        } else if (primary != null) {
            this.partialO = primary.partialO;
            this.partialML = primary.partialML;
        } else {
            long partialRows = partialRows(batchSize, config.numberOfHeads());
            this.partialO = new FloatArray(Math.toIntExact(partialRows * config.queryDim()));
            this.partialML =
                    new FloatArray(Math.toIntExact(partialRows * config.numberOfHeads() * 2));
        }
        TaskGraph g = family.taskGraph(graphName);
        for (int l = 0; l < config.numberOfLayers(); l++) {
            appendLayer(g, l);
        }
        this.lastGraph = g.getTaskGraphName();
        graphs.add(g.snapshot());
    }

    /** The graph every layer's weights are uploaded in: what the decode graphs consume from. */
    public String graphName(int layer) {
        return graphName;
    }

    @Override
    public String describeProjections() {
        return fragments
                ? "FP16 matrix-fragment GEMMs on Q8_0 attention and MXFP4 experts"
                : "int8 tensor-core GEMMs on Q8_0 attention and MXFP4 experts";
    }

    /** The key shares of each 64-row block of the fragment attention over {@code rows}. */
    private static int splits(int rows, int heads) {
        int groups = rows / FragmentAttentionKernels.ROWS * heads;
        return Math.max(1, Math.min(MAX_SPLITS, (TARGET_GROUPS + groups - 1) / groups));
    }

    /** The partial rows the fragment attention needs at {@code rows} or any narrower chunk. */
    private static long partialRows(int rows, int heads) {
        long most = 0;
        for (int r = FragmentAttentionKernels.ROWS; r <= rows; r += FragmentAttentionKernels.ROWS) {
            most = Math.max(most, (long) splits(r, heads) * r);
        }
        return most;
    }

    /** The chunk as 64-row tiles of expert 0: {@code count, (0, first, 64)...}. */
    private static IntArray denseTiles(int rows) {
        int count = rows / Qwen35MoeBatchKernels.TILE_ROWS;
        IntArray tiles = new IntArray(1 + 3 * count);
        tiles.set(0, count);
        for (int t = 0; t < count; t++) {
            tiles.set(1 + 3 * t, 0);
            tiles.set(2 + 3 * t, t * Qwen35MoeBatchKernels.TILE_ROWS);
            tiles.set(3 + 3 * t, Qwen35MoeBatchKernels.TILE_ROWS);
        }
        return tiles;
    }

    /** The arrays of layer {@code l} the decode graphs share with this one. */
    public static Object[] layerWeights(GptOssTornadoWeights weights, int l) {
        GptOssLayerWeights<TornadoTensor> w = weights.layers();
        return new Object[] {
            weights.rms_att_weightLayered[l].asFloatArray(),
            weights.wqLayered[l].deviceArray(),
            weights.wkLayered[l].deviceArray(),
            weights.wvLayered[l].deviceArray(),
            weights.woLayered[l].deviceArray(),
            w.queryBias()[l].asFloatArray(),
            w.keyBias()[l].asFloatArray(),
            w.valueBias()[l].asFloatArray(),
            w.outputBias()[l].asFloatArray(),
            w.sinks()[l].asFloatArray(),
            weights.rms_ffn_weightLayered[l].asFloatArray(),
            w.router()[l].asFloatArray(),
            w.routerBias()[l].asFloatArray(),
            GptOssLayers.experts(w.gateExperts()[l]),
            w.gateExpertsBias()[l].asFloatArray(),
            GptOssLayers.experts(w.upExperts()[l]),
            w.upExpertsBias()[l].asFloatArray(),
            GptOssLayers.experts(w.downExperts()[l]),
            w.downExpertsBias()[l].asFloatArray()
        };
    }

    private Object[] scratch() {
        var ws = state.workspace;
        return new Object[] {
            context,
            ws.wrapNormedBatch,
            ws.wrapQBatch,
            ws.wrapKBatch,
            ws.wrapVBatch,
            ws.wrapXbBatch,
            ws.wrapQ8ActBatch,
            ws.wrapQ8ActScales,
            ws.wrapMoeLogitsBatch,
            ws.wrapMoeIdsBatch,
            ws.wrapMoeWeightsBatch,
            ws.wrapMoeSortedToken,
            ws.wrapMoePosition,
            ws.wrapMoeTiles,
            ws.wrapMoeHiddenBatch,
            ws.wrapMoeHiddenQ8,
            ws.wrapMoeHiddenScales,
            ws.wrapMoeOutBatch,
            keyCache(),
            valueCache(),
            weights.freq_cis_realFlat.asFloatArray(),
            weights.freq_cis_imagFlat.asFloatArray()
        };
    }

    private Object[] attentionScratch() {
        return tensorCoreAttention ? new Object[] {queries, keys, values} : new Object[0];
    }

    private void appendLayer(TaskGraph g, int l) {
        var ws = state.workspace;
        int dim = config.dim();
        int qDim = config.queryDim();
        int kvDim = config.kvDim();
        int heads = config.numberOfHeads();
        int experts = config.numberOfExperts();
        int used = config.numberOfExpertsUsed();
        int hidden = config.expertHiddenDim();
        int assignments = batch * used;
        int maxTiles = Qwen35MoeBatchKernels.maxTiles(assignments, experts);
        float eps = config.rmsNormEps();
        String p = "l" + l + "_";
        if (l == 0) {
            g.consumeFromDevice(GraphNames.PREFILL_ACTIVATION, ws.wrapXBatch);
            g.transferToDevice(DataTransferMode.EVERY_EXECUTION, ws.batchStartPosHolder);
            g.transferToDevice(DataTransferMode.FIRST_EXECUTION, scratch());
            if (tensorCoreAttention) {
                g.transferToDevice(DataTransferMode.FIRST_EXECUTION, attentionScratch());
            }
            if (fragments) {
                g.transferToDevice(
                        DataTransferMode.FIRST_EXECUTION,
                        input16,
                        denseTiles,
                        gateBatch,
                        hidden16);
            }
            if (fragmentAttention) {
                g.transferToDevice(DataTransferMode.FIRST_EXECUTION, partialO, partialML);
            }
            g.transferToDevice(DataTransferMode.EVERY_EXECUTION, ws.wrapBlockTable);
        }
        UnifiedMemoryWeights.upload(g, ws, layerWeights(weights, l));

        // ── attention ──
        task(g, p + "attn_norm", rowsGrid(batch, 256));
        g.task(
                p + "attn_norm",
                GptOssBatchKernels::rmsNormRows,
                context,
                ws.wrapNormedBatch,
                ws.wrapXBatch,
                weights.rms_att_weightLayered[l].asFloatArray(),
                ws.batchStartPosHolder,
                dim,
                eps);
        if (fragments) {
            toHalf(g, p + "attn_f16", ws.wrapNormedBatch, input16, dim, batch);
            dense(g, p + "q", weights.wqLayered[l].asByteArray(), ws.wrapQBatch, dim, qDim, 0);
            dense(g, p + "k", weights.wkLayered[l].asByteArray(), ws.wrapKBatch, dim, kvDim, 0);
            dense(g, p + "v", weights.wvLayered[l].asByteArray(), ws.wrapVBatch, dim, kvDim, 0);
        } else {
            quantize(g, p + "attn_q8", ws.wrapNormedBatch, dim);
            gemm(
                    g,
                    p + "q",
                    weights.wqLayered[l].asByteArray(),
                    ws.wrapQBatch,
                    qDim,
                    qDim,
                    dim,
                    Int8GemmKernels.EPILOGUE_STORE);
            gemm(
                    g,
                    p + "k",
                    weights.wkLayered[l].asByteArray(),
                    ws.wrapKBatch,
                    kvDim,
                    kvDim,
                    dim,
                    Int8GemmKernels.EPILOGUE_STORE);
            gemm(
                    g,
                    p + "v",
                    weights.wvLayered[l].asByteArray(),
                    ws.wrapVBatch,
                    kvDim,
                    kvDim,
                    dim,
                    Int8GemmKernels.EPILOGUE_STORE);
        }
        if (fragmentAttention) {
            fragmentAttention(g, p, l);
        } else if (tensorCoreAttention) {
            task(g, p + "rope", elements(batch * heads * config.headSize() / 2, 128));
            g.task(
                    p + "rope",
                    GptOssBatchKernels::biasRopeCacheFP16,
                    context,
                    ws.batchStartPosHolder,
                    ws.wrapQBatch,
                    ws.wrapKBatch,
                    ws.wrapVBatch,
                    w.queryBias()[l].asFloatArray(),
                    w.keyBias()[l].asFloatArray(),
                    w.valueBias()[l].asFloatArray(),
                    weights.freq_cis_realFlat.asFloatArray(),
                    weights.freq_cis_imagFlat.asFloatArray(),
                    ws.wrapKeyCacheFP16,
                    ws.wrapValueCacheFP16,
                    heads,
                    config.numberOfKeyValueHeads(),
                    kvDim,
                    l,
                    ws.wrapBlockTable,
                    state.kvBlockCfg,
                    state.kvBlockStride);
            task(g, p + "attention_gather", elements(paddedPositions * kvDim, 256));
            g.task(
                    p + "attention_gather",
                    TensorCoreAttentionKernels::gatherPagedKeysTransposed,
                    context,
                    ws.batchStartPosHolder,
                    ws.wrapKeyCacheFP16,
                    ws.wrapValueCacheFP16,
                    keys,
                    values,
                    l,
                    kvDim,
                    config.headSize(),
                    ws.wrapBlockTable,
                    state.kvBlockCfg,
                    state.kvBlockStride,
                    paddedPositions);
            task(g, p + "attention_q16", elements(batch * qDim, 256));
            g.task(
                    p + "attention_q16",
                    TensorCoreAttentionKernels::queriesToHalf,
                    context,
                    ws.wrapQBatch,
                    queries,
                    qDim,
                    qDim,
                    batch * qDim);
            task(
                    g,
                    p + "attention",
                    rowsGrid(
                            batch / TensorCoreAttentionKernels.FLASH_ROWS * heads,
                            TensorCoreAttentionKernels.FLASH_THREADS));
            g.task(
                    p + "attention",
                    GptOssBatchKernels::flashAttentionSinks64,
                    context,
                    ws.batchStartPosHolder,
                    queries,
                    keys,
                    values,
                    ws.wrapXbBatch,
                    heads,
                    config.kvMul(),
                    qDim,
                    batch / TensorCoreAttentionKernels.FLASH_ROWS,
                    paddedPositions,
                    (float) (1.0 / Math.sqrt(config.headSize())),
                    w.sinks()[l].asFloatArray(),
                    config.isSlidingWindowLayer(l) ? config.slidingWindow() : 0);
        } else if (state.usesFp16KeyValueCache()) {
            task(g, p + "rope", elements(batch * heads * config.headSize() / 2, 128));
            g.task(
                    p + "rope",
                    GptOssBatchKernels::biasRopeCacheFP16,
                    context,
                    ws.batchStartPosHolder,
                    ws.wrapQBatch,
                    ws.wrapKBatch,
                    ws.wrapVBatch,
                    w.queryBias()[l].asFloatArray(),
                    w.keyBias()[l].asFloatArray(),
                    w.valueBias()[l].asFloatArray(),
                    weights.freq_cis_realFlat.asFloatArray(),
                    weights.freq_cis_imagFlat.asFloatArray(),
                    ws.wrapKeyCacheFP16,
                    ws.wrapValueCacheFP16,
                    heads,
                    config.numberOfKeyValueHeads(),
                    kvDim,
                    l,
                    ws.wrapBlockTable,
                    state.kvBlockCfg,
                    state.kvBlockStride);
            task(g, p + "attention", rowsGrid(batch * heads, GptOssKernels.HEAD));
            g.task(
                    p + "attention",
                    GptOssBatchKernels::attentionFP16,
                    context,
                    ws.batchStartPosHolder,
                    ws.wrapQBatch,
                    ws.wrapKeyCacheFP16,
                    ws.wrapValueCacheFP16,
                    w.sinks()[l].asFloatArray(),
                    ws.wrapXbBatch,
                    heads,
                    kvDim,
                    config.kvMul(),
                    config.isSlidingWindowLayer(l) ? config.slidingWindow() : 0,
                    l,
                    ws.wrapBlockTable,
                    state.kvBlockCfg,
                    state.kvBlockStride);
        } else {
            task(g, p + "rope", elements(batch * heads * config.headSize() / 2, 128));
            g.task(
                    p + "rope",
                    GptOssBatchKernels::biasRopeCache,
                    context,
                    ws.batchStartPosHolder,
                    ws.wrapQBatch,
                    ws.wrapKBatch,
                    ws.wrapVBatch,
                    w.queryBias()[l].asFloatArray(),
                    w.keyBias()[l].asFloatArray(),
                    w.valueBias()[l].asFloatArray(),
                    weights.freq_cis_realFlat.asFloatArray(),
                    weights.freq_cis_imagFlat.asFloatArray(),
                    ws.wrapKeyCache,
                    ws.wrapValueCache,
                    heads,
                    config.numberOfKeyValueHeads(),
                    kvDim,
                    l,
                    ws.wrapBlockTable,
                    state.kvBlockCfg,
                    state.kvBlockStride);
            task(g, p + "attention", rowsGrid(batch * heads, GptOssKernels.HEAD));
            g.task(
                    p + "attention",
                    GptOssBatchKernels::attention,
                    context,
                    ws.batchStartPosHolder,
                    ws.wrapQBatch,
                    ws.wrapKeyCache,
                    ws.wrapValueCache,
                    w.sinks()[l].asFloatArray(),
                    ws.wrapXbBatch,
                    heads,
                    kvDim,
                    config.kvMul(),
                    config.isSlidingWindowLayer(l) ? config.slidingWindow() : 0,
                    l,
                    ws.wrapBlockTable,
                    state.kvBlockCfg,
                    state.kvBlockStride);
        }
        if (fragments) {
            if (!fragmentAttention) {
                toHalf(g, p + "attn_out_f16", ws.wrapXbBatch, input16, qDim, batch);
            }
            dense(g, p + "wo", weights.woLayered[l].asByteArray(), ws.wrapXBatch, qDim, dim, 1);
        } else {
            attentionOutput(g, p, l);
        }
        task(g, p + "wo_bias", elements(batch * dim, 256));
        g.task(
                p + "wo_bias",
                GptOssBatchKernels::biasRows,
                context,
                ws.batchStartPosHolder,
                w.outputBias()[l].asFloatArray(),
                ws.wrapXBatch,
                dim);

        // ── experts ──
        task(g, p + "ffn_norm", rowsGrid(batch, 256));
        g.task(
                p + "ffn_norm",
                GptOssBatchKernels::rmsNormRows,
                context,
                ws.wrapNormedBatch,
                ws.wrapXBatch,
                weights.rms_ffn_weightLayered[l].asFloatArray(),
                ws.batchStartPosHolder,
                dim,
                eps);
        task(g, p + "router", elements(batch * experts * 32, 256));
        g.task(
                p + "router",
                GptOssBatchKernels::router,
                context,
                ws.batchStartPosHolder,
                ws.wrapNormedBatch,
                w.router()[l].asFloatArray(),
                w.routerBias()[l].asFloatArray(),
                ws.wrapMoeLogitsBatch,
                experts,
                dim);
        task(g, p + "topk", elements(batch, 128));
        g.task(
                p + "topk",
                GptOssBatchKernels::topKSoftmax,
                context,
                ws.batchStartPosHolder,
                ws.wrapMoeLogitsBatch,
                ws.wrapMoeIdsBatch,
                ws.wrapMoeWeightsBatch,
                experts,
                used);
        if (fragments) {
            toHalf(g, p + "ffn_f16", ws.wrapNormedBatch, input16, dim, batch);
        } else {
            quantize(g, p + "ffn_q8", ws.wrapNormedBatch, dim);
        }
        task(g, p + "group", rowsGrid(1, Qwen35MoeBatchKernels.GROUP_THREADS));
        g.task(
                p + "group",
                Qwen35MoeBatchKernels::groupByExpert,
                context,
                ws.wrapMoeIdsBatch,
                ws.batchStartPosHolder,
                ws.wrapMoeSortedToken,
                ws.wrapMoePosition,
                ws.wrapMoeTiles,
                experts,
                used,
                batch);
        if (fragments) {
            fragmentExperts(g, p, l, dim, hidden, maxTiles, assignments);
        } else {
            int8Experts(g, p, l, dim, hidden, maxTiles, assignments);
        }
        task(g, p + "combine", elements(batch * dim, 256));
        g.task(
                p + "combine",
                GptOssBatchKernels::combine,
                context,
                ws.wrapMoeOutBatch,
                ws.wrapMoePosition,
                ws.wrapMoeWeightsBatch,
                ws.wrapXBatch,
                ws.batchStartPosHolder,
                dim,
                used);

        if (l == config.numberOfLayers() - 1) {
            g.persistOnDevice(
                    ws.wrapXBatch,
                    keyCache(),
                    valueCache(),
                    ws.wrapBlockTable,
                    weights.freq_cis_realFlat.asFloatArray(),
                    weights.freq_cis_imagFlat.asFloatArray());
        }
    }

    /** The experts as grouped int8 tensor-core GEMMs over MXFP4 ({@link GptOssBatchKernels}). */
    private void int8Experts(
            TaskGraph g, String p, int l, int dim, int hidden, int maxTiles, int assignments) {
        var ws = state.workspace;
        task(g, p + "gate_up", groupedGrid(hidden, maxTiles));
        g.task(
                p + "gate_up",
                GptOssBatchKernels::groupedGateUpMXFP4,
                context,
                ws.wrapQ8ActBatch,
                ws.wrapQ8ActScales,
                ws.wrapMoeSortedToken,
                ws.wrapMoeTiles,
                GptOssLayers.experts(w.gateExperts()[l]),
                GptOssLayers.experts(w.upExperts()[l]),
                w.gateExpertsBias()[l].asFloatArray(),
                w.upExpertsBias()[l].asFloatArray(),
                ws.wrapMoeHiddenBatch,
                dim,
                hidden);
        task(g, p + "hidden_q8", elements(assignments * hidden, 256));
        g.task(
                p + "hidden_q8",
                Int8GemmKernels::quantizeActivationsQ8Warp,
                context,
                ws.wrapMoeHiddenBatch,
                ws.wrapMoeHiddenQ8,
                ws.wrapMoeHiddenScales,
                hidden);
        task(g, p + "down", groupedGrid(dim, maxTiles));
        g.task(
                p + "down",
                GptOssBatchKernels::groupedDownMXFP4,
                context,
                ws.wrapMoeHiddenQ8,
                ws.wrapMoeHiddenScales,
                ws.wrapMoeTiles,
                GptOssLayers.experts(w.downExperts()[l]),
                w.downExpertsBias()[l].asFloatArray(),
                ws.wrapMoeOutBatch,
                dim,
                hidden);
    }

    /**
     * The experts on matrix fragments over MXFP4 ({@link FragmentExpertKernels#groupedMXFP4}): the
     * gate products, then the up products with the SwiGLU of both, then the down products over
     * those rows in FP16.
     */
    private void fragmentExperts(
            TaskGraph g, String p, int l, int dim, int hidden, int maxTiles, int assignments) {
        var ws = state.workspace;
        expertTask(g, p + "gate", maxTiles, hidden);
        g.task(
                p + "gate",
                FragmentExpertKernels::groupedMXFP4,
                context,
                input16,
                gateBatch,
                GptOssLayers.experts(w.gateExperts()[l]),
                w.gateExpertsBias()[l].asFloatArray(),
                ws.wrapMoeTiles,
                ws.wrapMoeSortedToken,
                1,
                dim,
                hidden,
                gateBatch,
                0);
        expertTask(g, p + "up", maxTiles, hidden);
        g.task(
                p + "up",
                FragmentExpertKernels::groupedMXFP4,
                context,
                input16,
                ws.wrapMoeHiddenBatch,
                GptOssLayers.experts(w.upExperts()[l]),
                w.upExpertsBias()[l].asFloatArray(),
                ws.wrapMoeTiles,
                ws.wrapMoeSortedToken,
                1,
                dim,
                hidden,
                gateBatch,
                1);
        toHalf(g, p + "hidden_f16", ws.wrapMoeHiddenBatch, hidden16, hidden, assignments);
        expertTask(g, p + "down", maxTiles, dim);
        g.task(
                p + "down",
                FragmentExpertKernels::groupedMXFP4,
                context,
                hidden16,
                ws.wrapMoeOutBatch,
                GptOssLayers.experts(w.downExperts()[l]),
                w.downExpertsBias()[l].asFloatArray(),
                ws.wrapMoeTiles,
                ws.wrapMoeSortedToken,
                0,
                hidden,
                dim,
                gateBatch,
                0);
    }

    /**
     * {@code out[r][c] (+)= w[c] . input16[r]} over the chunk's rows on matrix fragments, the Q8_0
     * weight {@code [d][n]} as expert 0 of {@link FragmentExpertKernels#groupedQ8}.
     */
    private void dense(
            TaskGraph g, String name, ByteArray weight, FloatArray out, int n, int d, int accumulate) {
        expertTask(g, name, batch / Qwen35MoeBatchKernels.TILE_ROWS, d);
        g.task(
                name,
                FragmentExpertKernels::groupedQ8,
                context,
                input16,
                out,
                weight,
                denseTiles,
                state.workspace.wrapMoeSortedToken,
                0,
                n,
                d,
                accumulate);
    }

    private void expertTask(TaskGraph g, String name, int tiles, int d) {
        task(
                g,
                name,
                elements(
                        FragmentExpertKernels.workgroups(tiles, d) * FragmentExpertKernels.LOCAL,
                        FragmentExpertKernels.LOCAL));
    }

    /** The first {@code rows} rows of {@code in}, {@code k} wide, as halves into {@code out}. */
    private void toHalf(TaskGraph g, String name, FloatArray in, HalfFloatArray out, int k, int rows) {
        task(g, name, elements(rows * k, 256));
        g.task(name, TensorCoreAttentionKernels::queriesToHalf, context, in, out, k, k, rows * k);
    }

    /**
     * The attention on matrix fragments: bias, RoPE and the cache write, then the layer's cache
     * gathered into rows, the queries in FP16, the key shares of each 64-row block with the
     * layer's window, and their merge with the head's sink into the output projection's input.
     */
    private void fragmentAttention(TaskGraph g, String p, int l) {
        var ws = state.workspace;
        int heads = config.numberOfHeads();
        int qDim = config.queryDim();
        int kvDim = config.kvDim();
        task(g, p + "rope", elements(batch * heads * config.headSize() / 2, 128));
        g.task(
                p + "rope",
                GptOssBatchKernels::biasRopeCacheFP16,
                context,
                ws.batchStartPosHolder,
                ws.wrapQBatch,
                ws.wrapKBatch,
                ws.wrapVBatch,
                w.queryBias()[l].asFloatArray(),
                w.keyBias()[l].asFloatArray(),
                w.valueBias()[l].asFloatArray(),
                weights.freq_cis_realFlat.asFloatArray(),
                weights.freq_cis_imagFlat.asFloatArray(),
                ws.wrapKeyCacheFP16,
                ws.wrapValueCacheFP16,
                heads,
                config.numberOfKeyValueHeads(),
                kvDim,
                l,
                ws.wrapBlockTable,
                state.kvBlockCfg,
                state.kvBlockStride);
        task(g, p + "attention_gather", elements(paddedPositions * kvDim, 256));
        g.task(
                p + "attention_gather",
                FragmentAttentionKernels::gatherPagedKeyValues,
                context,
                ws.batchStartPosHolder,
                ws.wrapKeyCacheFP16,
                ws.wrapValueCacheFP16,
                keys,
                values,
                l,
                kvDim,
                config.headSize(),
                ws.wrapBlockTable,
                state.kvBlockCfg,
                state.kvBlockStride,
                paddedPositions);
        task(g, p + "attention_q16", elements(batch * qDim, 256));
        g.task(
                p + "attention_q16",
                TensorCoreAttentionKernels::queriesToHalf,
                context,
                ws.wrapQBatch,
                queries,
                qDim,
                qDim,
                batch * qDim);
        int rowBlocks = batch / FragmentAttentionKernels.ROWS;
        task(
                g,
                p + "attention",
                elements(
                        rowBlocks * heads * splits * FragmentAttentionKernels.THREADS,
                        FragmentAttentionKernels.THREADS));
        g.task(
                p + "attention",
                FragmentAttentionKernels::flashHead64Window,
                context,
                ws.batchStartPosHolder,
                queries,
                keys,
                values,
                partialO,
                partialML,
                heads,
                config.kvMul(),
                qDim,
                rowBlocks,
                paddedPositions,
                splits,
                (float) (1.0 / Math.sqrt(config.headSize())),
                config.isSlidingWindowLayer(l) ? config.slidingWindow() : 0);
        task(g, p + "attention_combine", elements(batch * qDim, 256));
        g.task(
                p + "attention_combine",
                FragmentAttentionKernels::combineSinks,
                context,
                ws.batchStartPosHolder,
                partialO,
                partialML,
                w.sinks()[l].asFloatArray(),
                input16,
                heads,
                qDim,
                batch,
                splits,
                config.headSize());
    }

    /** The attention output as an int8 tensor-core GEMM, with a warp-per-row tail past its tiles. */
    private void attentionOutput(TaskGraph g, String p, int l) {
        var ws = state.workspace;
        int dim = config.dim();
        int qDim = config.queryDim();
        quantize(g, p + "attn_out_q8", ws.wrapXbBatch, qDim);
        int covered = dim / Int8GemmKernels.I8_BN * Int8GemmKernels.I8_BN;
        gemm(
                g,
                p + "wo",
                weights.woLayered[l].asByteArray(),
                ws.wrapXBatch,
                covered,
                dim,
                qDim,
                Int8GemmKernels.EPILOGUE_RESIDUAL);
        if (covered < dim) {
            task(g, p + "wo_tail", elements(batch * (dim - covered) * 32, 256));
            g.task(
                    p + "wo_tail",
                    GptOssBatchKernels::tailResidualQ8_0,
                    context,
                    ws.batchStartPosHolder,
                    ws.wrapXbBatch,
                    weights.woLayered[l].asByteArray(),
                    ws.wrapXBatch,
                    dim,
                    qDim,
                    covered);
        }
    }

    private void quantize(TaskGraph g, String name, FloatArray in, int k) {
        task(g, name, elements(batch * k, 256));
        g.task(
                name,
                Int8GemmKernels::quantizeActivationsQ8Warp,
                context,
                in,
                state.workspace.wrapQ8ActBatch,
                state.workspace.wrapQ8ActScales,
                k);
    }

    /** {@code out[r * ldo + c] (+)= W[c]·a[r]} for the first {@code n} output columns. */
    private void gemm(
            TaskGraph g,
            String name,
            ByteArray weight,
            FloatArray out,
            int n,
            int ldo,
            int k,
            int epilogue) {
        WorkerGrid2D grid =
                new WorkerGrid2D(
                        (batch / Int8GemmKernels.I8_BM) * Int8GemmKernels.Q8_GEMM_THREADS,
                        n / Int8GemmKernels.I8_BN);
        grid.setLocalWork(Int8GemmKernels.Q8_GEMM_THREADS, 1, 1);
        task(g, name, grid);
        g.task(
                name,
                Int8GemmKernels::gemmInt8Q8_0,
                context,
                state.workspace.wrapQ8ActBatch,
                state.workspace.wrapQ8ActScales,
                weight,
                out,
                out,
                batch,
                n,
                k,
                epilogue,
                out,
                1,
                state.workspace.batchStartPosHolder,
                ldo,
                0);
    }

    private static WorkerGrid groupedGrid(int columns, int tiles) {
        int blocks = (columns + GptOssBatchKernels.TILE_COLS - 1) / GptOssBatchKernels.TILE_COLS;
        WorkerGrid2D grid = new WorkerGrid2D(blocks * GptOssBatchKernels.GEMM_THREADS, tiles);
        grid.setLocalWork(GptOssBatchKernels.GEMM_THREADS, 1, 1);
        return grid;
    }

    private static WorkerGrid rowsGrid(int groups, int local) {
        return GptOssLayers.elements(groups * local, local);
    }

    private static WorkerGrid elements(int n, int local) {
        return GptOssLayers.elements(n, local);
    }

    private void task(TaskGraph g, String name, WorkerGrid grid) {
        grids.put(g.getTaskGraphName() + "." + name, grid);
    }

    @Override
    public List<ImmutableTaskGraph> getLayerImmutableTaskGraphs() {
        return graphs;
    }

    @Override
    public void updateGridScheduler(GridScheduler scheduler) {
        grids.forEach(scheduler::addWorkerGrid);
    }

    @Override
    public String getLastLayerTaskGraphID() {
        return lastGraph;
    }

    private Object keyCache() {
        return state.usesFp16KeyValueCache()
                ? state.workspace.wrapKeyCacheFP16
                : state.workspace.wrapKeyCache;
    }

    private Object valueCache() {
        return state.usesFp16KeyValueCache()
                ? state.workspace.wrapValueCacheFP16
                : state.workspace.wrapValueCache;
    }
}

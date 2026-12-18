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
import java.util.List;
import java.util.function.UnaryOperator;
import org.beehive.jitllm.backend.tornado.kernels.Glm5NextBatchKernels;
import org.beehive.jitllm.backend.tornado.kernels.Glm5NextKernels;
import org.beehive.jitllm.backend.tornado.kernels.Qwen4ExpIndexerKernels;
import org.beehive.jitllm.backend.tornado.kernels.Qwen4ExpKernels;
import org.beehive.jitllm.backend.tornado.scheduling.WorkerGridFactory;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.backend.tornado.workspace.TornadoWorkspace;
import org.beehive.jitllm.inference.weights.tornado.Qwen4ExpTornadoWeights;
import org.beehive.jitllm.inference.weights.tornado.Qwen4ExpTornadoWeights.HyperConnection;
import org.beehive.jitllm.model.qwen35.Qwen35Configuration;
import org.beehive.jitllm.model.qwen4exp.Qwen4ExpHyperparameters;
import org.beehive.jitllm.runtime.tensor.DataType;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

// @formatter:off
/**
 * The {@code qwen4exp} frame around each {@code qwen35} block: the hyper-connection mixer in place
 * of the pre-norm, the hyper-connection combine in place of the residual add, and the PLE module
 * before its layer's mixer. One token, or a chunk of rows ({@link #batch}).
 *
 * <p>Layer 0's mixer input starts the wide residual as {@code hc} copies of the embedding the
 * activation graph left in {@code wrapX}. Every block input then collapses the residual into the
 * block's input and zeroes {@code wrapX}; the block folds its output into {@code wrapX}; the block
 * output adds it into each stream with that stream's injection weight. Mirrors {@code
 * Qwen4ExpForward.hcMix}, {@code hcCombine} and {@code ple}.
 */
// @formatter:on
public final class Qwen4ExpFrame implements Qwen35LayerFrame {

    private final Qwen4ExpTornadoWeights weights;
    private final Qwen4ExpHyperparameters hp;
    private final int dim;
    private final float eps;
    private final boolean batch;

    /**
     * Whether the feed-forward's combine runs in another graph than the rest of the layer, whose
     * grid that graph registers ({@link #addFeedForwardCombineGrid}).
     */
    private java.util.function.IntPredicate feedForwardCombineElsewhere = layer -> false;

    /** Padded rows: the plan's chunk width, or one. */
    private final int rows;

    private final IntArray info;
    private final FloatArray x;
    private final FloatArray blockInput;
    private final FloatArray residual;
    private final FloatArray normed;
    private final FloatArray low;
    private final FloatArray gate;
    private final FloatArray inject;
    private final FloatArray pleEmbedding;
    private final FloatArray pleKey;
    private final FloatArray pleValue;
    private final FloatArray pleQuery;
    private final FloatArray pleGated;
    private final FloatArray pleNormalized;
    private final FloatArray pleHistory;

    private final Qwen35Configuration config;

    /** Holds the sparse attention's arrays, {@code wrapIndex*}; null in a dense plan. */
    private final TornadoWorkspace ws;

    /** Each layer's place among the sparse ones, or -1. */
    private final int[] sparseIndex;

    /** Blocks a layer's index keys have room for; 0 in a dense plan. */
    private final int indexBlocks;

    /** The single-token frame. */
    public static Qwen4ExpFrame token(
            TornadoWorkspace ws,
            Qwen4ExpTornadoWeights weights,
            Qwen35Configuration config,
            Qwen4ExpHyperparameters hp) {
        return new Qwen4ExpFrame(
                weights,
                config,
                hp,
                false,
                1,
                ws.wrapQwen4TokenInfo,
                ws.wrapX,
                ws.wrapXb,
                ws.wrapHcResidual,
                ws.wrapHcNormed,
                ws.wrapHcLow,
                ws.wrapHcGate,
                ws.wrapHcInject,
                ws.wrapPleEmbedding,
                ws.wrapPleKey,
                ws.wrapPleValue,
                ws.wrapPleQuery,
                ws.wrapPleGated,
                ws.wrapPleNormalized,
                ws.wrapPleHistory,
                ws);
    }

    /** The frame of a chunk {@code rows} wide. */
    public static Qwen4ExpFrame chunk(
            TornadoWorkspace ws,
            Qwen4ExpTornadoWeights weights,
            Qwen35Configuration config,
            Qwen4ExpHyperparameters hp,
            int rows) {
        return new Qwen4ExpFrame(
                weights,
                config,
                hp,
                true,
                rows,
                ws.batchStartPosHolder,
                ws.wrapXBatch,
                ws.wrapNormedBatch,
                ws.wrapHcResidualBatch,
                ws.wrapHcNormedBatch,
                ws.wrapHcLowBatch,
                ws.wrapHcGateBatch,
                ws.wrapHcInjectBatch,
                ws.wrapPleEmbeddingBatch,
                ws.wrapPleKeyBatch,
                ws.wrapPleValueBatch,
                ws.wrapPleQueryBatch,
                ws.wrapPleGatedBatch,
                ws.wrapPleNormalizedBatch,
                ws.wrapPleHistory,
                ws);
    }

    private Qwen4ExpFrame(
            Qwen4ExpTornadoWeights weights,
            Qwen35Configuration config,
            Qwen4ExpHyperparameters hp,
            boolean batch,
            int rows,
            IntArray info,
            FloatArray x,
            FloatArray blockInput,
            FloatArray residual,
            FloatArray normed,
            FloatArray low,
            FloatArray gate,
            FloatArray inject,
            FloatArray pleEmbedding,
            FloatArray pleKey,
            FloatArray pleValue,
            FloatArray pleQuery,
            FloatArray pleGated,
            FloatArray pleNormalized,
            FloatArray pleHistory,
            TornadoWorkspace ws) {
        if (residual == null || (batch && blockInput == null)) {
            throw new IllegalStateException("qwen4exp device scratch was not allocated");
        }
        this.weights = weights;
        this.hp = hp;
        this.dim = config.dim();
        this.eps = config.rmsNormEps();
        this.batch = batch;
        this.rows = rows;
        this.info = info;
        this.x = x;
        this.blockInput = blockInput;
        this.residual = residual;
        this.normed = normed;
        this.low = low;
        this.gate = gate;
        this.inject = inject;
        this.pleEmbedding = pleEmbedding;
        this.pleKey = pleKey;
        this.pleValue = pleValue;
        this.pleQuery = pleQuery;
        this.pleGated = pleGated;
        this.pleNormalized = pleNormalized;
        this.pleHistory = pleHistory;
        this.config = config;
        this.ws = ws;
        int[] dense = new int[config.numberOfLayers()];
        int next = 0;
        for (int l = 0; l < dense.length; l++) {
            dense[l] = hp.isSparseAttention(l) ? next++ : -1;
        }
        this.sparseIndex = dense;
        this.indexBlocks = ws.wrapIndexScores == null ? 0 : ws.wrapIndexScores.getSize();
    }

    private int hc() {
        return hp.hcCount();
    }

    private int hcDim() {
        return hp.hcDim(dim);
    }

    /** The batched-prefill layer graph's projector; null for the single-token frame. */
    private BatchProjector projector;

    @Override
    public void batchProjector(BatchProjector projector) {
        if (batch) {
            this.projector = projector;
        }
    }

    private boolean pleAt(int layerIndex) {
        return weights.ple != null && layerIndex == hp.pleLayer();
    }

    private void project(
            TaskGraph graph,
            String name,
            KernelContext context,
            TornadoTensor w,
            FloatArray in,
            FloatArray out,
            int n,
            int d) {
        if (projector != null) {
            projector.project(graph, name, w, in, out, n, d);
        } else if (batch) {
            Qwen4ExpTasks.matVecBatch(graph, name, context, w, in, out, n, d, info);
        } else {
            Qwen4ExpTasks.matVec(graph, name, context, w, in, out, n, d);
        }
    }

    private void groupedNorm(
            TaskGraph graph,
            String name,
            KernelContext context,
            FloatArray in,
            TornadoTensor gamma,
            FloatArray out) {
        graph.task(
                name,
                Qwen4ExpKernels::groupedRmsNorm,
                context,
                in,
                gamma.asFloatArray(),
                out,
                dim,
                hc(),
                eps,
                info,
                Qwen4ExpTasks.normLocal(batch));
    }

    /** Whether layer {@code layerIndex} chooses the positions it attends to. */
    private boolean selects(int layerIndex) {
        return weights.indexer[layerIndex] != null;
    }

    @Override
    public KeyValuePages appendSelection(
            TaskGraph layer,
            KernelContext context,
            int layerIndex,
            KeyValuePages cache,
            UnaryOperator<String> tn) {
        if (batch || !selects(layerIndex)) {
            return cache;
        }
        Qwen4ExpTornadoWeights.Indexer w = weights.indexer[layerIndex];
        int headDim = hp.indexerHeadDim();
        int heads = hp.indexerHeads();
        int ratio = hp.compressRatio(layerIndex);
        int budget = hp.indexerTopK() / ratio;
        int kvDim = config.kvDim();
        int keyOffset = indexKeyOffset(layerIndex);
        int ringOffset = indexRingOffset(layerIndex);
        FloatArray re = weights.freq_cis_realFlat.asFloatArray();
        FloatArray im = weights.freq_cis_imagFlat.asFloatArray();
        layer.task(
                tn.apply("index_key_proj"),
                Glm5NextKernels::projectF32,
                context,
                blockInput,
                w.key().asFloatArray(),
                ws.wrapIndexKey,
                dim,
                headDim);
        layer.task(
                tn.apply("index_block_key"),
                Qwen4ExpIndexerKernels::blockKey,
                context,
                ws.wrapIndexKey,
                ws.wrapIndexRing,
                w.keyNorm().asFloatArray(),
                re,
                im,
                ws.wrapIndexBlockKeys,
                cache.positionHolder(),
                headDim,
                ratio,
                config.ropeDimensionCount(),
                ringOffset,
                keyOffset,
                eps);
        layer.task(
                tn.apply("index_query_proj"),
                Glm5NextKernels::projectF32,
                context,
                blockInput,
                w.query().asFloatArray(),
                ws.wrapIndexQuery,
                dim,
                heads * headDim);
        layer.task(
                tn.apply("index_query"),
                Qwen4ExpIndexerKernels::query,
                context,
                ws.wrapIndexQuery,
                w.queryNorm().asFloatArray(),
                re,
                im,
                cache.positionHolder(),
                heads,
                headDim,
                config.ropeDimensionCount(),
                eps);
        layer.task(
                tn.apply("index_scores"),
                Qwen4ExpIndexerKernels::scores,
                context,
                ws.wrapIndexQuery,
                ws.wrapIndexBlockKeys,
                ws.wrapIndexScores,
                cache.positionHolder(),
                heads,
                headDim,
                ratio,
                budget,
                keyOffset);
        layer.task(
                tn.apply("index_select"),
                Qwen4ExpIndexerKernels::select,
                context,
                ws.wrapIndexScores,
                cache.positionHolder(),
                cache.blockTable(),
                ws.wrapIndexTable,
                ws.wrapIndexSelected,
                ratio,
                budget,
                cache.layer(),
                kvDim,
                cache.blockCfg(),
                cache.blockStride());
        return new KeyValuePages(
                ws.wrapIndexSelected,
                ws.wrapIndexTable,
                0,
                ratio | ((budget + 1) << 16),
                ratio * kvDim);
    }

    @Override
    public IntArray denseRows(int layerIndex, IntArray chunk) {
        return selects(layerIndex) ? ws.wrapIndexDenseRows : chunk;
    }

    @Override
    public void appendSparseAttention(
            TaskGraph layer, KernelContext context, int layerIndex, KeyValuePages cache) {
        if (!selects(layerIndex)) {
            return;
        }
        if (ws.wrapKeyCacheFP16 == null || config.headSize() != 256) {
            throw new UnsupportedOperationException(
                    "qwen4exp's batched prefill over "
                            + hp.indexerTopK()
                            + " tokens needs the FP16 key/value cache; drop --fp32-kv-cache, or use"
                            + " --no-batch-prefill");
        }
        Qwen4ExpTornadoWeights.Indexer w = weights.indexer[layerIndex];
        int headDim = hp.indexerHeadDim();
        int heads = hp.indexerHeads();
        int ratio = hp.compressRatio(layerIndex);
        int budget = hp.indexerTopK() / ratio;
        int keyOffset = indexKeyOffset(layerIndex);
        int ringOffset = indexRingOffset(layerIndex);
        IntArray chunk = cache.positionHolder();
        FloatArray re = weights.freq_cis_realFlat.asFloatArray();
        FloatArray im = weights.freq_cis_imagFlat.asFloatArray();
        layer.task(
                "index_key_proj",
                Glm5NextBatchKernels::projectF32,
                context,
                blockInput,
                w.key().asFloatArray(),
                ws.wrapIndexKeyBatch,
                dim,
                headDim,
                rows);
        layer.task(
                "index_block_key",
                Qwen4ExpIndexerKernels::blockKeysBatch,
                context,
                ws.wrapIndexKeyBatch,
                ws.wrapIndexRing,
                w.keyNorm().asFloatArray(),
                re,
                im,
                ws.wrapIndexBlockKeys,
                chunk,
                headDim,
                ratio,
                config.ropeDimensionCount(),
                ringOffset,
                keyOffset,
                eps);
        layer.task(
                "index_ring",
                Qwen4ExpIndexerKernels::ringBatch,
                context,
                ws.wrapIndexKeyBatch,
                ws.wrapIndexRing,
                chunk,
                headDim,
                ratio,
                ringOffset);
        layer.task(
                "index_query_proj",
                Glm5NextBatchKernels::projectF32,
                context,
                blockInput,
                w.query().asFloatArray(),
                ws.wrapIndexQueryBatch,
                dim,
                heads * headDim,
                rows);
        layer.task(
                "index_query",
                Qwen4ExpIndexerKernels::queryBatch,
                context,
                ws.wrapIndexQueryBatch,
                w.queryNorm().asFloatArray(),
                re,
                im,
                chunk,
                ws.wrapIndexDenseRows,
                heads,
                headDim,
                config.ropeDimensionCount(),
                eps);
        layer.task(
                "index_scores",
                Qwen4ExpIndexerKernels::scoresBatch,
                context,
                ws.wrapIndexQueryBatch,
                ws.wrapIndexBlockKeys,
                ws.wrapIndexScoresBatch,
                chunk,
                ws.wrapIndexDenseRows,
                heads,
                headDim,
                ratio,
                budget,
                indexBlocks,
                keyOffset);
        layer.task(
                "index_select",
                Qwen4ExpIndexerKernels::selectBatch,
                context,
                ws.wrapIndexScoresBatch,
                chunk,
                ws.wrapIndexDenseRows,
                cache.blockTable(),
                ws.wrapIndexTableBatch,
                ws.wrapIndexSelectedBatch,
                ratio,
                budget,
                indexBlocks,
                cache.layer(),
                config.kvDim(),
                cache.blockCfg(),
                cache.blockStride());
        layer.task(
                "index_attention",
                Qwen4ExpIndexerKernels::attentionBatch,
                context,
                chunk,
                ws.wrapIndexDenseRows,
                ws.wrapAttnQBatch,
                ws.wrapKeyCacheFP16,
                ws.wrapValueCacheFP16,
                ws.wrapIndexTableBatch,
                ws.wrapIndexSelectedBatch,
                ws.wrapXbBatch,
                config.numberOfHeads(),
                config.headSize(),
                config.kvDim(),
                config.kvMul(),
                ratio,
                budget);
    }

    private int indexKeyOffset(int layerIndex) {
        return sparseIndex[layerIndex] * indexBlocks * hp.indexerHeadDim();
    }

    private int indexRingOffset(int layerIndex) {
        return sparseIndex[layerIndex] * (ws.wrapIndexRing.getSize() / sparseLayers());
    }

    private int sparseLayers() {
        int count = 0;
        for (int index : sparseIndex) {
            count = Math.max(count, index + 1);
        }
        return count;
    }

    @Override
    public void appendBlockInput(
            TaskGraph layer,
            KernelContext context,
            int layerIndex,
            boolean feedForward,
            UnaryOperator<String> tn) {
        if (!feedForward && layerIndex == 0) {
            if (batch) {
                layer.task(
                        tn.apply("hc_init"),
                        Qwen4ExpKernels::hcInitBatch,
                        context,
                        x,
                        residual,
                        dim,
                        hc(),
                        info);
            } else {
                layer.task(
                        tn.apply("hc_init"),
                        Qwen4ExpKernels::hcInit,
                        context,
                        x,
                        residual,
                        dim,
                        hcDim());
            }
        }
        if (!feedForward && pleAt(layerIndex)) {
            appendPle(layer, context, tn);
        }

        HyperConnection w = feedForward ? weights.hcFfn[layerIndex] : weights.hcAttn[layerIndex];
        String p = feedForward ? "ffn_hc_" : "attn_hc_";
        groupedNorm(layer, tn.apply(p + "norm"), context, residual, w.norm(), normed);
        boolean pair = pairedDownInject(w);
        if (pair) {
            layer.task(
                    tn.apply(p + "down_inject"),
                    Qwen4ExpKernels::matVecQ8_0Pair,
                    context,
                    normed,
                    low,
                    w.down().asByteArray(),
                    hp.hcLowRank(),
                    inject,
                    w.inject().asByteArray(),
                    hc(),
                    hcDim(),
                    Qwen4ExpTasks.LOCAL);
        } else {
            project(
                    layer,
                    tn.apply(p + "down"),
                    context,
                    w.down(),
                    normed,
                    low,
                    hcDim(),
                    hp.hcLowRank());
        }
        layer.task(
                tn.apply(p + "act"),
                Qwen4ExpKernels::lowActivate,
                context,
                low,
                hp.hcLowRank(),
                1f / hc(),
                info);
        project(layer, tn.apply(p + "up"), context, w.up(), low, gate, hp.hcLowRank(), hcDim());
        layer.task(
                tn.apply(p + "collapse"),
                Qwen4ExpKernels::collapse,
                context,
                normed,
                gate,
                blockInput,
                x,
                dim,
                hc(),
                info);
        if (!pair) {
            project(
                    layer,
                    tn.apply(p + "inject"),
                    context,
                    w.inject(),
                    normed,
                    inject,
                    hcDim(),
                    hc());
        }
    }

    /**
     * Whether a single-token frame computes the down and inject projections in one dispatch ({@code
     * Qwen4ExpKernels.matVecQ8_0Pair}): both read the normed residual, and the inject's {@code hc}
     * rows alone leave the device nearly empty. Q8_0 rows longer than a warp's.
     */
    private boolean pairedDownInject(HyperConnection w) {
        return !batch
                && projector == null
                && w.down().dataType() == DataType.Q8_0
                && w.inject().dataType() == DataType.Q8_0
                && hcDim() > Qwen4ExpTasks.WARP_ROW_MAX;
    }

    private void appendPle(TaskGraph layer, KernelContext context, UnaryOperator<String> tn) {
        Qwen4ExpTornadoWeights.Ple ple = weights.ple;
        int embDim = hp.pleEmbeddingDim();
        project(
                layer,
                tn.apply("ple_key"),
                context,
                ple.key(),
                pleEmbedding,
                pleKey,
                embDim,
                hcDim());
        project(
                layer,
                tn.apply("ple_value"),
                context,
                ple.value(),
                pleEmbedding,
                pleValue,
                embDim,
                dim);
        groupedNorm(layer, tn.apply("ple_norm_key"), context, pleKey, ple.normKey(), pleKey);
        groupedNorm(
                layer, tn.apply("ple_norm_query"), context, residual, ple.normQuery(), pleQuery);
        layer.task(
                tn.apply("ple_gate"),
                Qwen4ExpKernels::pleGate,
                context,
                pleKey,
                pleQuery,
                pleValue,
                pleGated,
                dim,
                hc(),
                (float) (1.0 / Math.sqrt(dim)),
                info,
                Qwen4ExpTasks.LOCAL);
        groupedNorm(
                layer, tn.apply("ple_norm_conv"), context, pleGated, ple.normConv(), pleNormalized);
        layer.task(
                tn.apply("ple_conv"),
                Qwen4ExpKernels::pleConvResidual,
                context,
                residual,
                pleGated,
                pleNormalized,
                pleHistory,
                ple.conv1d().asFloatArray(),
                hcDim(),
                hp.pleConvKernel(),
                hp.pleNgramSize(),
                hp.pleConvHistory(),
                info);
    }

    @Override
    public void appendBlockOutput(
            TaskGraph layer,
            KernelContext context,
            int layerIndex,
            boolean feedForward,
            UnaryOperator<String> tn) {
        layer.task(
                tn.apply(feedForward ? "ffn_hc_combine" : "attn_hc_combine"),
                Qwen4ExpKernels::combine,
                context,
                residual,
                x,
                inject,
                dim,
                hc(),
                info);
    }

    @Override
    public List<Object> layerWeights(int layerIndex) {
        List<Object> tensors = new ArrayList<>();
        for (HyperConnection w :
                new HyperConnection[] {weights.hcAttn[layerIndex], weights.hcFfn[layerIndex]}) {
            tensors.add(w.norm().asFloatArray());
            tensors.add(w.down());
            tensors.add(w.up());
            tensors.add(w.inject());
        }
        if (selects(layerIndex)) {
            Qwen4ExpTornadoWeights.Indexer index = weights.indexer[layerIndex];
            tensors.add(index.query().asFloatArray());
            tensors.add(index.key().asFloatArray());
            tensors.add(index.queryNorm().asFloatArray());
            tensors.add(index.keyNorm().asFloatArray());
        }
        if (pleAt(layerIndex)) {
            Qwen4ExpTornadoWeights.Ple ple = weights.ple;
            tensors.add(ple.key());
            tensors.add(ple.value());
            tensors.add(ple.normKey().asFloatArray());
            tensors.add(ple.normQuery().asFloatArray());
            tensors.add(ple.normConv().asFloatArray());
            tensors.add(ple.conv1d().asFloatArray());
        }
        return tensors;
    }

    @Override
    public Object[] scratch() {
        Object[] frame = {
            residual,
            normed,
            low,
            gate,
            inject,
            pleKey,
            pleValue,
            pleQuery,
            pleGated,
            pleNormalized,
            pleHistory
        };
        if (indexBlocks == 0) {
            return frame;
        }
        Object[] index =
                batch
                        ? new Object[] {
                            ws.wrapIndexQueryBatch,
                            ws.wrapIndexKeyBatch,
                            ws.wrapIndexRing,
                            ws.wrapIndexBlockKeys,
                            ws.wrapIndexScoresBatch,
                            ws.wrapIndexTableBatch,
                            ws.wrapIndexSelectedBatch
                        }
                        : new Object[] {
                            ws.wrapIndexQuery,
                            ws.wrapIndexKey,
                            ws.wrapIndexRing,
                            ws.wrapIndexBlockKeys,
                            ws.wrapIndexScores,
                            ws.wrapIndexTable,
                            ws.wrapIndexSelected
                        };
        Object[] all = java.util.Arrays.copyOf(frame, frame.length + index.length);
        System.arraycopy(index, 0, all, frame.length, index.length);
        return all;
    }

    @Override
    public Object[] perExecution() {
        // The chunk's position and width already travel in batchStartPosHolder.
        if (batch) {
            return indexBlocks > 0
                    ? new Object[] {pleEmbedding, ws.wrapIndexDenseRows}
                    : new Object[] {pleEmbedding};
        }
        return new Object[] {pleEmbedding, info};
    }

    @Override
    public Object[] recurrent() {
        if (indexBlocks > 0) {
            return new Object[] {pleHistory, ws.wrapIndexRing, ws.wrapIndexBlockKeys};
        }
        return new Object[] {pleHistory};
    }

    @Override
    public Object[] persisted() {
        if (indexBlocks > 0) {
            return new Object[] {residual, pleHistory, ws.wrapIndexRing, ws.wrapIndexBlockKeys};
        }
        return new Object[] {residual, pleHistory};
    }

    @Override
    public boolean logisticDeltaNetGate() {
        return true;
    }

    /**
     * For {@code layers}, the feed-forward's combine runs in the second graph, which registers its
     * grid.
     */
    void combinesFeedForwardElsewhere(java.util.function.IntPredicate layers) {
        this.feedForwardCombineElsewhere = layers;
    }

    /**
     * The grid of the feed-forward's combine, in the graph whose tasks start with {@code prefix}.
     */
    void addFeedForwardCombineGrid(GridScheduler scheduler, String prefix) {
        scheduler.addWorkerGrid(
                prefix + "ffn_hc_combine", Qwen4ExpTasks.elementwise(rows * hcDim()));
    }

    @Override
    public void addWorkerGrids(GridScheduler scheduler, String prefix, int layerIndex) {
        int hc = hc();
        int lowRank = hp.hcLowRank();
        if (layerIndex == 0) {
            scheduler.addWorkerGrid(prefix + "hc_init", Qwen4ExpTasks.elementwise(rows * hcDim()));
        }
        for (String p : new String[] {"attn_hc_", "ffn_hc_"}) {
            HyperConnection w =
                    p.equals("ffn_hc_") ? weights.hcFfn[layerIndex] : weights.hcAttn[layerIndex];
            scheduler.addWorkerGrid(
                    prefix + p + "norm",
                    Qwen4ExpTasks.normGroups(rows * hc, Qwen4ExpTasks.normLocal(batch)));
            if (pairedDownInject(w)) {
                scheduler.addWorkerGrid(
                        prefix + p + "down_inject", Qwen4ExpTasks.groups(lowRank + hc));
            } else {
                projectionGrid(scheduler, prefix + p + "down", w.down(), hcDim(), lowRank);
                projectionGrid(scheduler, prefix + p + "inject", w.inject(), hcDim(), hc);
            }
            scheduler.addWorkerGrid(prefix + p + "act", Qwen4ExpTasks.elementwise(rows * lowRank));
            projectionGrid(scheduler, prefix + p + "up", w.up(), lowRank, hcDim());
            scheduler.addWorkerGrid(prefix + p + "collapse", Qwen4ExpTasks.elementwise(rows * dim));
            if (!(p.equals("ffn_hc_") && feedForwardCombineElsewhere.test(layerIndex))) {
                scheduler.addWorkerGrid(
                        prefix + p + "combine", Qwen4ExpTasks.elementwise(rows * hcDim()));
            }
        }
        if (selects(layerIndex)) {
            // One row for a token, the padded chunk otherwise.
            int local = Qwen4ExpIndexerKernels.LOCAL;
            int heads = rows * hp.indexerHeads();
            if (batch) {
                int ratio = hp.compressRatio(layerIndex);
                scheduler.addWorkerGrid(
                        prefix + "index_ring",
                        Qwen4ExpTasks.elementwise(ratio * hp.indexerHeadDim()));
                scheduler.addWorkerGrid(
                        prefix + "index_attention",
                        WorkerGridFactory.genericWorker(rows * config.numberOfHeads() * 32, 32));
            }
            scheduler.addWorkerGrid(
                    prefix + "index_key_proj",
                    WorkerGridFactory.genericWorker(rows * hp.indexerHeadDim() * 32, 32));
            scheduler.addWorkerGrid(
                    prefix + "index_query_proj",
                    WorkerGridFactory.genericWorker(heads * hp.indexerHeadDim() * 32, 32));
            scheduler.addWorkerGrid(
                    prefix + "index_block_key",
                    WorkerGridFactory.genericWorker(
                            (batch ? rows / hp.compressRatio(layerIndex) + 1 : 1) * local, local));
            scheduler.addWorkerGrid(
                    prefix + "index_query", WorkerGridFactory.genericWorker(heads * local, local));
            scheduler.addWorkerGrid(
                    prefix + "index_scores", Qwen4ExpTasks.elementwise(rows * indexBlocks));
            scheduler.addWorkerGrid(
                    prefix + "index_select", WorkerGridFactory.genericWorker(rows * local, local));
        }
        if (pleAt(layerIndex)) {
            projectionGrid(
                    scheduler,
                    prefix + "ple_key",
                    weights.ple.key(),
                    hp.pleEmbeddingDim(),
                    hcDim());
            projectionGrid(
                    scheduler,
                    prefix + "ple_value",
                    weights.ple.value(),
                    hp.pleEmbeddingDim(),
                    dim);
            scheduler.addWorkerGrid(
                    prefix + "ple_norm_key",
                    Qwen4ExpTasks.normGroups(rows * hc, Qwen4ExpTasks.normLocal(batch)));
            scheduler.addWorkerGrid(
                    prefix + "ple_norm_query",
                    Qwen4ExpTasks.normGroups(rows * hc, Qwen4ExpTasks.normLocal(batch)));
            scheduler.addWorkerGrid(prefix + "ple_gate", Qwen4ExpTasks.groups(rows * hc));
            scheduler.addWorkerGrid(
                    prefix + "ple_norm_conv",
                    Qwen4ExpTasks.normGroups(rows * hc, Qwen4ExpTasks.normLocal(batch)));
            scheduler.addWorkerGrid(prefix + "ple_conv", Qwen4ExpTasks.elementwise(hcDim()));
        }
    }

    /** Registers a projection's grid, unless the layer graph's projector scheduled it. */
    private void projectionGrid(
            GridScheduler scheduler, String name, TornadoTensor w, int n, int d) {
        if (projector == null) {
            scheduler.addWorkerGrid(
                    name,
                    batch ? Qwen4ExpTasks.batchRows(d, rows) : Qwen4ExpTasks.matVecGrid(w, n, d));
        }
    }
}

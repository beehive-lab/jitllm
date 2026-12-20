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
package org.beehive.jitllm.backend.tornado.layers.museglimmer;

import java.util.List;
import java.util.stream.IntStream;
import org.beehive.jitllm.backend.tornado.kernels.GptOssBatchKernels;
import org.beehive.jitllm.backend.tornado.kernels.MuseGlimmerKernels;
import org.beehive.jitllm.backend.tornado.kernels.TransformerBatchPrefillKernels;
import org.beehive.jitllm.backend.tornado.kernels.TransformerPagedKvBatchPrefillSimdgroupFP16Kernels;
import org.beehive.jitllm.backend.tornado.kernels.WindowAttentionKernels;
import org.beehive.jitllm.backend.tornado.layers.BatchPrefillTransformerLayerTaskGraphs;
import org.beehive.jitllm.backend.tornado.layers.GraphNames;
import org.beehive.jitllm.backend.tornado.layers.PrefillFamily;
import org.beehive.jitllm.backend.tornado.layers.QuantizedBatchProjections;
import org.beehive.jitllm.backend.tornado.plan.UnifiedMemoryWeights;
import org.beehive.jitllm.backend.tornado.scheduling.WorkerGridFactory;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.inference.state.MuseGlimmerState;
import org.beehive.jitllm.inference.weights.MuseGlimmerLayerWeights;
import org.beehive.jitllm.inference.weights.tornado.MuseGlimmerTornadoWeights;
import org.beehive.jitllm.model.museglimmer.MuseGlimmerConfiguration;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.ImmutableTaskGraph;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.WorkerGrid;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;

// @formatter:off
/**
 * Muse Glimmer's batched prefill on SIMD-group matrices (Metal): every projection read in the
 * file's representation, and the attention over the paged FP16 cache with 8 queries to a
 * work-group, inside the window on the sliding-window layers.
 */
// @formatter:on
public final class MuseGlimmerLayersBatchPrefill implements BatchPrefillTransformerLayerTaskGraphs {

    private final MuseGlimmerState state;
    private final MuseGlimmerTornadoWeights weights;
    private final MuseGlimmerLayerWeights<TornadoTensor> extra;
    private final MuseGlimmerConfiguration config;
    private final int batchSize;
    private final PrefillFamily family;
    private final KernelContext context;
    private final QuantizedBatchProjections projections;
    private final List<ImmutableTaskGraph> graphs;

    public MuseGlimmerLayersBatchPrefill(
            MuseGlimmerState state,
            MuseGlimmerTornadoWeights weights,
            MuseGlimmerConfiguration config,
            int batchSize) {
        MuseGlimmerLayers.requireAttention(state, config);
        this.state = state;
        this.weights = weights;
        this.extra = weights.layers();
        this.config = config;
        this.batchSize = batchSize;
        this.family = PrefillFamily.of(state);
        MuseGlimmerLayersBatchPrefill primary = family.primary(MuseGlimmerLayersBatchPrefill.class);
        this.context = primary != null ? primary.context : new KernelContext();
        this.projections =
                new QuantizedBatchProjections(
                        context,
                        state.workspace,
                        batchSize,
                        true,
                        false,
                        MuseGlimmerLayers.FLOAT_LOCAL);
        this.graphs =
                IntStream.range(0, config.numberOfLayers())
                        .mapToObj(this::layer)
                        .map(TaskGraph::snapshot)
                        .toList();
    }

    private Object[] scratch() {
        var ws = state.workspace;
        return new Object[] {
            context,
            ws.ffnScaleBatch,
            ws.wrapNormedBatch,
            ws.wrapXbBatch,
            ws.wrapQBatch,
            ws.wrapKBatch,
            ws.wrapVBatch,
            ws.wrapAttnGateBatch,
            ws.wrapHbBatch,
            ws.woOut,
            ws.w2Out,
            ws.wrapKeyCacheFP16,
            ws.wrapValueCacheFP16,
            weights.freq_cis_realFlat.asFloatArray(),
            weights.freq_cis_imagFlat.asFloatArray()
        };
    }

    private boolean splitsGateUp(int l) {
        return !projections.fusedGateUp(weights.w1Layered[l], weights.w3Layered[l]);
    }

    private TaskGraph layer(int l) {
        var ws = state.workspace;
        TaskGraph graph = family.taskGraph(GraphNames.batchPrefillLayer(l));
        if (l == 0) {
            graph.transferToDevice(
                    DataTransferMode.EVERY_EXECUTION, ws.batchStartPosHolder, ws.wrapBlockTable);
            graph.transferToDevice(DataTransferMode.FIRST_EXECUTION, scratch());
            graph.transferToDevice(DataTransferMode.FIRST_EXECUTION, ws.ffnUpResult);
            graph.consumeFromDevice(GraphNames.PREFILL_ACTIVATION, ws.wrapXBatch);
        } else {
            String previous = family.batchPrefillLayer(l - 1);
            graph.consumeFromDevice(previous, scratch());
            graph.consumeFromDevice(
                    previous,
                    ws.ffnUpResult,
                    ws.wrapXBatch,
                    ws.batchStartPosHolder,
                    ws.wrapBlockTable);
        }
        UnifiedMemoryWeights.upload(graph, ws, MuseGlimmerLayers.layerWeights(weights, l));
        if (l == 0) {
            graph.task(
                    "batch_embedding_norm",
                    MuseGlimmerKernels::normalizeEmbedding,
                    context,
                    ws.wrapXBatch,
                    batchSize,
                    config.dim(),
                    config.rmsNormEps());
        }
        attention(graph, l);
        feedForward(graph, l);
        graph.persistOnDevice(ws.wrapXBatch, ws.wrapKeyCacheFP16, ws.wrapValueCacheFP16);
        return graph;
    }

    private void attention(TaskGraph graph, int l) {
        var ws = state.workspace;
        int dim = config.dim();
        int qDim = config.queryDim();
        int kvDim = config.kvDim();
        boolean sliding = config.isSlidingWindowLayer(l);
        graph.task(
                "batch_attn_norm",
                GptOssBatchKernels::rmsNormRows,
                context,
                ws.wrapNormedBatch,
                ws.wrapXBatch,
                weights.rms_att_weightLayered[l].asFloatArray(),
                ws.batchStartPosHolder,
                dim,
                config.rmsNormEps());
        projections.projection(
                graph,
                "batch_q",
                ws.wrapNormedBatch,
                ws.wrapQBatch,
                weights.wqLayered[l],
                dim,
                qDim,
                false);
        projections.projection(
                graph,
                "batch_k",
                ws.wrapNormedBatch,
                ws.wrapKBatch,
                weights.wkLayered[l],
                dim,
                kvDim,
                false);
        projections.projection(
                graph,
                "batch_v",
                ws.wrapNormedBatch,
                ws.wrapVBatch,
                weights.wvLayered[l],
                dim,
                kvDim,
                false);
        projections.projection(
                graph,
                "batch_gate",
                ws.wrapNormedBatch,
                ws.wrapAttnGateBatch,
                extra.outputGate()[l],
                dim,
                qDim,
                false);
        graph.task(
                "batch_rope_kv",
                MuseGlimmerKernels::normRotateCacheRows,
                context,
                ws.batchStartPosHolder,
                ws.wrapQBatch,
                ws.wrapKBatch,
                ws.wrapVBatch,
                extra.queryNorm()[l].asFloatArray(),
                extra.keyNorm()[l].asFloatArray(),
                weights.freq_cis_realFlat.asFloatArray(),
                weights.freq_cis_imagFlat.asFloatArray(),
                ws.wrapKeyCacheFP16,
                ws.wrapValueCacheFP16,
                config.numberOfHeads() | config.numberOfKeyValueHeads() << 16,
                config.headSize(),
                0,
                config.rmsNormEps(),
                sliding ? 1 : 0,
                l,
                ws.wrapBlockTable,
                state.kvBlockCfg,
                state.kvBlockStride);
        if (sliding) {
            graph.task(
                    "batch_attention",
                    WindowAttentionKernels::prefillSimdgroupHead128Window,
                    context,
                    ws.batchStartPosHolder,
                    ws.wrapQBatch,
                    ws.wrapKeyCacheFP16,
                    ws.wrapValueCacheFP16,
                    ws.wrapXbBatch,
                    config.numberOfHeads(),
                    config.headSize(),
                    kvDim,
                    config.kvMul(),
                    l,
                    ws.wrapBlockTable,
                    state.kvBlockCfg,
                    state.kvBlockStride,
                    qDim,
                    config.slidingWindow());
        } else {
            graph.task(
                    "batch_attention",
                    TransformerPagedKvBatchPrefillSimdgroupFP16Kernels
                            ::batchedFlashAttentionKVFP16PagedHead128Rows8,
                    context,
                    ws.batchStartPosHolder,
                    ws.wrapQBatch,
                    ws.wrapKeyCacheFP16,
                    ws.wrapValueCacheFP16,
                    ws.wrapXbBatch,
                    config.numberOfHeads(),
                    config.headSize(),
                    kvDim,
                    config.kvMul(),
                    l,
                    ws.wrapBlockTable,
                    state.kvBlockCfg,
                    state.kvBlockStride,
                    qDim);
        }
        graph.task(
                "batch_attn_gated",
                MuseGlimmerKernels::gateRows,
                context,
                ws.wrapXbBatch,
                ws.wrapAttnGateBatch,
                batchSize * qDim);
        projections.projection(
                graph,
                "batch_attn_out",
                ws.wrapXbBatch,
                ws.woOut,
                weights.woLayered[l],
                qDim,
                dim,
                false);
        graph.task(
                "batch_attn_post_norm",
                MuseGlimmerKernels::normalizeBranchRows,
                context,
                ws.batchStartPosHolder,
                ws.woOut,
                ws.wrapXBatch,
                extra.postAttentionNorm()[l].asFloatArray(),
                dim,
                MuseGlimmerConfiguration.POST_NORM_EPS,
                1);
    }

    private void feedForward(TaskGraph graph, int l) {
        var ws = state.workspace;
        int dim = config.dim();
        int hidden = config.hiddenDim();
        graph.task(
                "batch_ffn_rms",
                TransformerBatchPrefillKernels::batchedFFNRmsReduce,
                context,
                ws.wrapXBatch,
                ws.ffnScaleBatch,
                dim,
                config.rmsNormEps());
        projections.gateUp(
                graph,
                weights.w1Layered[l],
                weights.w3Layered[l],
                weights.rms_ffn_weightLayered[l].asFloatArray(),
                dim,
                hidden);
        projections.projection(
                graph,
                "batch_ffn_down",
                ws.wrapHbBatch,
                ws.w2Out,
                weights.w2Layered[l],
                hidden,
                dim,
                false);
        graph.task(
                "batch_ffn_post_norm",
                MuseGlimmerKernels::normalizeBranchRows,
                context,
                ws.batchStartPosHolder,
                ws.w2Out,
                ws.wrapXBatch,
                extra.postFeedForwardNorm()[l].asFloatArray(),
                dim,
                MuseGlimmerConfiguration.POST_NORM_EPS,
                1);
    }

    @Override
    public void updateGridScheduler(GridScheduler scheduler) {
        int dim = config.dim();
        int qDim = config.queryDim();
        int kvDim = config.kvDim();
        int heads = config.numberOfHeads();
        int norm = MuseGlimmerKernels.NORM_LOCAL;
        int head = MuseGlimmerKernels.HEAD_LOCAL;
        int threads = TransformerPagedKvBatchPrefillSimdgroupFP16Kernels.THREADS;
        int tile = TransformerPagedKvBatchPrefillSimdgroupFP16Kernels.ROWS8_QUERY_TILE;
        WorkerGrid rows = WorkerGridFactory.genericWorker(batchSize * norm, norm);
        for (int l = 0; l < config.numberOfLayers(); l++) {
            String p = family.batchPrefillLayer(l) + ".";
            if (l == 0) {
                scheduler.addWorkerGrid(p + "batch_embedding_norm", rows);
            }
            scheduler.addWorkerGrid(p + "batch_attn_norm", rows);
            scheduler.addWorkerGrid(p + "batch_q", projections.worker(weights.wqLayered[l], qDim));
            scheduler.addWorkerGrid(p + "batch_k", projections.worker(weights.wkLayered[l], kvDim));
            scheduler.addWorkerGrid(p + "batch_v", projections.worker(weights.wvLayered[l], kvDim));
            scheduler.addWorkerGrid(
                    p + "batch_gate", projections.worker(extra.outputGate()[l], qDim));
            scheduler.addWorkerGrid(
                    p + "batch_rope_kv",
                    WorkerGridFactory.genericWorker(
                            batchSize * (heads + config.numberOfKeyValueHeads()) * head, head));
            scheduler.addWorkerGrid(
                    p + "batch_attention",
                    WorkerGridFactory.genericWorker(
                            (batchSize + tile - 1) / tile * heads * threads, threads));
            scheduler.addWorkerGrid(
                    p + "batch_attn_gated",
                    WorkerGridFactory.genericWorker(batchSize * qDim, norm));
            scheduler.addWorkerGrid(
                    p + "batch_attn_out", projections.worker(weights.woLayered[l], dim));
            scheduler.addWorkerGrid(p + "batch_attn_post_norm", rows);
            scheduler.addWorkerGrid(
                    p + "batch_ffn_rms", WorkerGridFactory.genericWorker(batchSize, 1));
            gateUpGrids(scheduler, p, l);
            scheduler.addWorkerGrid(
                    p + "batch_ffn_down", projections.worker(weights.w2Layered[l], dim));
            scheduler.addWorkerGrid(p + "batch_ffn_post_norm", rows);
        }
    }

    private void gateUpGrids(GridScheduler scheduler, String p, int l) {
        int hidden = config.hiddenDim();
        if (!splitsGateUp(l)) {
            scheduler.addWorkerGrid(
                    p + "batch_ffn_gate_up",
                    projections.gateUpWorker(weights.w1Layered[l], hidden));
            return;
        }
        scheduler.addWorkerGrid(
                p + "batch_ffn_rms_apply",
                WorkerGridFactory.genericWorker(batchSize * config.dim(), 256));
        scheduler.addWorkerGrid(
                p + "batch_ffn_gate", projections.worker(weights.w1Layered[l], hidden));
        scheduler.addWorkerGrid(
                p + "batch_ffn_up", projections.worker(weights.w3Layered[l], hidden));
        scheduler.addWorkerGrid(
                p + "batch_ffn_gate_up", WorkerGridFactory.genericWorker(batchSize * hidden, 256));
    }

    @Override
    public List<ImmutableTaskGraph> getLayerImmutableTaskGraphs() {
        return graphs;
    }

    @Override
    public String getLastLayerTaskGraphID() {
        return GraphNames.batchPrefillLayer(config.numberOfLayers() - 1);
    }
}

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

import java.util.ArrayList;
import java.util.List;
import org.beehive.jitllm.backend.tornado.device.TornadoDevices;
import org.beehive.jitllm.backend.tornado.kernels.MuseGlimmerKernels;
import org.beehive.jitllm.backend.tornado.kernels.WindowAttentionKernels;
import org.beehive.jitllm.backend.tornado.layers.AbstractTransformerLayerTaskGraphs;
import org.beehive.jitllm.backend.tornado.layers.GraphNames;
import org.beehive.jitllm.backend.tornado.layers.PackedActivationTasks;
import org.beehive.jitllm.backend.tornado.layers.QuantizedProjections;
import org.beehive.jitllm.backend.tornado.plan.UnifiedMemoryWeights;
import org.beehive.jitllm.backend.tornado.scheduling.LaneAttentionPolicy;
import org.beehive.jitllm.backend.tornado.scheduling.SchedulerType;
import org.beehive.jitllm.backend.tornado.scheduling.SplitKvAttentionPolicy;
import org.beehive.jitllm.backend.tornado.scheduling.WorkerGridFactory;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.inference.state.MuseGlimmerState;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.inference.weights.MuseGlimmerLayerWeights;
import org.beehive.jitllm.inference.weights.tornado.MuseGlimmerTornadoWeights;
import org.beehive.jitllm.model.museglimmer.MuseGlimmerConfiguration;
import org.beehive.jitllm.runtime.backend.BackendId;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.WorkerGrid;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;

// @formatter:off
/**
 * Muse Glimmer's single-token layers, several to a task graph.
 *
 * <p>Each sub-layer normalizes its input and its output. Attention normalizes every query and key
 * head, rotates them on the sliding-window layers only, attends to the last {@code slidingWindow}
 * positions there and to the whole context on the global layers, and multiplies its result by a
 * sigmoid gate projected from the same input. Projections are read in the file's representation
 * through {@link QuantizedProjections}; the key/value cache is FP16.
 */
// @formatter:on
public class MuseGlimmerLayers
        extends AbstractTransformerLayerTaskGraphs<
                MuseGlimmerTornadoWeights, MuseGlimmerConfiguration> {

    /** Lanes per output row of the floating-point projections. */
    static final int FLOAT_LOCAL = 32;

    /**
     * Lanes per output row of the packed projections. Measured with 32, 64 and 128 lanes: an A100
     * decodes fastest with 128, a Radeon AI PRO R9700 with 32.
     */
    private static final int PACKED_LOCAL = packedLocal();

    private static int packedLocal() {
        try {
            return BackendId.HIP.equals(TornadoDevices.target().backend()) ? 32 : 128;
        } catch (RuntimeException | LinkageError e) {
            return 128;
        }
    }

    /** Whether decode attention runs as 8x8 matrix products. */
    private static final boolean MATRIX_ATTENTION = isMetal();

    private static boolean isMetal() {
        try {
            return BackendId.METAL.equals(TornadoDevices.target().backend());
        } catch (RuntimeException | LinkageError e) {
            return false;
        }
    }

    /** Whether the query heads that share a key/value head fill the matrix kernel's groups. */
    private boolean matrixAttention() {
        return MATRIX_ATTENTION
                && config.kvMul() % WindowAttentionKernels.SIMDGROUP_SHARED_HEADS == 0;
    }

    /** Layers per graph: every graph submission ends in a device wait. */
    private static final int LAYERS_PER_GRAPH =
            Math.max(1, Integer.getInteger("jitllm.museglimmer.layersPerGraph", 13));

    private final QuantizedProjections projections;
    private final MuseGlimmerLayerWeights<TornadoTensor> extra;

    public MuseGlimmerLayers(
            MuseGlimmerState state,
            MuseGlimmerTornadoWeights weights,
            MuseGlimmerConfiguration config,
            SchedulerType schedulerType) {
        super(state, weights, config, schedulerType);
        requireAttention(state, config);
        this.extra = weights.layers();
        this.projections =
                new QuantizedProjections(context, state.workspace, FLOAT_LOCAL, PACKED_LOCAL)
                        .wide();
        setupFFNLayers();
    }

    /** Refuses a cache or head width these layers have no attention kernel for. */
    static void requireAttention(State state, MuseGlimmerConfiguration config) {
        if (!state.usesFp16KeyValueCache()) {
            throw new UnsupportedOperationException(
                    "the muse-glimmer layers read an FP16 key/value cache; drop"
                            + " -Djitllm.kvcache.fp16=false");
        }
        if (config.headSize() != LaneAttentionPolicy.SUPPORTED_HEAD_SIZE
                || !LaneAttentionPolicy.laneCooperativeAttention(config.headSize())) {
            throw new UnsupportedOperationException(
                    "the muse-glimmer attention needs 128-wide heads and 32-lane shuffles; this"
                            + " model has heads of "
                            + config.headSize());
        }
    }

    @Override
    protected int layersPerGraph() {
        return LAYERS_PER_GRAPH;
    }

    /** The graph the first layer reads its activation from. */
    protected String activationGraph() {
        return GraphNames.ACTIVATION_UPDATE;
    }

    private int splits() {
        return state.executionPolicy()
                .splitKvPartitions()
                .orElseGet(() -> SplitKvAttentionPolicy.splits(State.SPLIT_KV));
    }

    @Override
    protected TaskGraph createFFNLayerTaskGraph(int layerIndex) {
        return appendFFNLayer(null, layerIndex);
    }

    @Override
    protected TaskGraph appendFFNLayer(TaskGraph existing, int l) {
        TaskGraph graph = existing != null ? existing : new TaskGraph(layerGraphName(l));
        if (opensGraph(l)) {
            graph.consumeFromDevice(
                    l == firstLayer ? activationGraph() : layerGraphName(l - 1),
                    state.workspace.wrapX);
            bindShared(graph, l);
        }
        bindWeights(graph, l);
        String p = layerTaskPrefix(l);
        attention(graph, p, l);
        feedForward(graph, p, l);
        if (opensGraph(l + 1) || l == endLayer(config.numberOfLayers()) - 1) {
            graph.persistOnDevice(
                    state.workspace.wrapX,
                    state.workspace.wrapKeyCacheFP16,
                    state.workspace.wrapValueCacheFP16);
        }
        return graph;
    }

    /** Layer {@code l}'s arrays, in the order both the decode and the prefill graphs bind them. */
    static Object[] layerWeights(MuseGlimmerTornadoWeights weights, int l) {
        MuseGlimmerLayerWeights<TornadoTensor> extra = weights.layers();
        return new Object[] {
            weights.rms_att_weightLayered[l].asFloatArray(),
            weights.wqLayered[l].deviceArray(),
            weights.wkLayered[l].deviceArray(),
            weights.wvLayered[l].deviceArray(),
            extra.outputGate()[l].deviceArray(),
            extra.queryNorm()[l].asFloatArray(),
            extra.keyNorm()[l].asFloatArray(),
            weights.woLayered[l].deviceArray(),
            extra.postAttentionNorm()[l].asFloatArray(),
            weights.rms_ffn_weightLayered[l].asFloatArray(),
            weights.w1Layered[l].deviceArray(),
            weights.w2Layered[l].deviceArray(),
            weights.w3Layered[l].deviceArray(),
            extra.postFeedForwardNorm()[l].asFloatArray()
        };
    }

    protected void bindWeights(TaskGraph graph, int l) {
        UnifiedMemoryWeights.upload(graph, state.workspace, layerWeights(weights, l));
    }

    /** The scratch every layer shares. */
    protected Object[] scratch() {
        var ws = state.workspace;
        List<Object> all =
                new ArrayList<>(
                        List.of(
                                context,
                                ws.wrapXb,
                                ws.wrapXb2,
                                ws.wrapHb,
                                ws.wrapHb2,
                                ws.wrapQ,
                                ws.wrapK,
                                ws.wrapV,
                                ws.wrapAttnGate,
                                ws.wrapAttSplit));
        if (projections.packed()) {
            all.addAll(List.of(PackedActivationTasks.buffers(ws)));
        }
        return all.toArray();
    }

    /** The rotary tables, uploaded once and passed along the graphs. */
    protected Object[] frequencies() {
        return new Object[] {
            weights.freq_cis_realFlat.asFloatArray(), weights.freq_cis_imagFlat.asFloatArray()
        };
    }

    protected void bindShared(TaskGraph graph, int l) {
        var ws = state.workspace;
        if (l == firstLayer) {
            graph.transferToDevice(DataTransferMode.EVERY_EXECUTION, ws.positionHolder);
            graph.transferToDevice(DataTransferMode.FIRST_EXECUTION, scratch());
            graph.transferToDevice(DataTransferMode.FIRST_EXECUTION, frequencies());
            bindCache(graph);
        } else {
            String previous = layerGraphName(l - 1);
            graph.consumeFromDevice(previous, scratch());
            graph.consumeFromDevice(previous, frequencies());
            graph.consumeFromDevice(
                    previous,
                    ws.positionHolder,
                    ws.wrapKeyCacheFP16,
                    ws.wrapValueCacheFP16,
                    ws.wrapBlockTable);
        }
    }

    /** The key/value cache and its block table, as the first layer gets them. */
    protected void bindCache(TaskGraph graph) {
        var ws = state.workspace;
        graph.transferToDevice(
                DataTransferMode.FIRST_EXECUTION, ws.wrapKeyCacheFP16, ws.wrapValueCacheFP16);
        // Every execution: acquiring or releasing a lease rewrites the block table.
        graph.transferToDevice(DataTransferMode.EVERY_EXECUTION, ws.wrapBlockTable);
    }

    /** {@code out = w * x}, {@code x} quantized first where the projections read it so. */
    private void project(
            TaskGraph graph,
            String name,
            FloatArray x,
            FloatArray out,
            TornadoTensor w,
            int n,
            int d) {
        if (projections.packed()) {
            PackedActivationTasks.quantize(graph, name + "_quantize", context, state.workspace, x);
            projections.matvec(graph, name, out, w, n, d);
        } else {
            projections.floatMatvec(graph, name, x, out, w, n, d);
        }
    }

    private void attention(TaskGraph graph, String p, int l) {
        var ws = state.workspace;
        int dim = config.dim();
        int qDim = config.queryDim();
        int kvDim = config.kvDim();
        boolean sliding = config.isSlidingWindowLayer(l);
        graph.task(
                p + "attn_norm",
                MuseGlimmerKernels::normalize,
                context,
                ws.wrapXb,
                ws.wrapX,
                weights.rms_att_weightLayered[l].asFloatArray(),
                dim,
                config.rmsNormEps());
        if (projections.packed()) {
            PackedActivationTasks.quantize(graph, p + "attn_quantize", context, ws, ws.wrapXb);
        }
        projections.matvec(graph, p + "attn_q", ws.wrapQ, weights.wqLayered[l], dim, qDim);
        projections.matvec(graph, p + "attn_k", ws.wrapK, weights.wkLayered[l], dim, kvDim);
        projections.matvec(graph, p + "attn_v", ws.wrapV, weights.wvLayered[l], dim, kvDim);
        projections.matvec(
                graph, p + "attn_gate", ws.wrapAttnGate, extra.outputGate()[l], dim, qDim);
        graph.task(
                p + "qk_norm_cache",
                MuseGlimmerKernels::normRotateCache,
                context,
                ws.positionHolder,
                ws.wrapQ,
                ws.wrapK,
                ws.wrapV,
                extra.queryNorm()[l].asFloatArray(),
                extra.keyNorm()[l].asFloatArray(),
                weights.freq_cis_realFlat.asFloatArray(),
                weights.freq_cis_imagFlat.asFloatArray(),
                ws.wrapKeyCacheFP16,
                ws.wrapValueCacheFP16,
                config.numberOfHeads(),
                config.numberOfKeyValueHeads(),
                config.headSize(),
                config.rmsNormEps(),
                sliding ? 1 : 0,
                keyValueLayer(l),
                ws.wrapBlockTable,
                state.kvBlockCfg,
                state.kvBlockStride);
        int splits = splits();
        int window = sliding ? config.slidingWindow() : Integer.MAX_VALUE;
        if (matrixAttention()) {
            graph.task(
                    p + "attention",
                    WindowAttentionKernels::decodeSplitSimdgroupHeads128Window,
                    context,
                    ws.wrapQ,
                    ws.wrapKeyCacheFP16,
                    ws.wrapValueCacheFP16,
                    ws.wrapAttSplit,
                    config.numberOfHeads(),
                    config.headSize(),
                    kvDim,
                    config.kvMul(),
                    ws.positionHolder,
                    keyValueLayer(l),
                    ws.wrapBlockTable,
                    state.kvBlockCfg,
                    state.kvBlockStride,
                    splits,
                    window);
        } else {
            int splitsArgument = LaneAttentionPolicy.splitsArgument(splits, config.headSize());
            if (sliding) {
                graph.task(
                        p + "attention",
                        WindowAttentionKernels::decodeSplitHead128Window,
                        context,
                        ws.wrapQ,
                        ws.wrapKeyCacheFP16,
                        ws.wrapValueCacheFP16,
                        ws.wrapAttSplit,
                        config.numberOfHeads(),
                        config.headSize(),
                        kvDim,
                        config.kvMul(),
                        ws.positionHolder,
                        keyValueLayer(l),
                        ws.wrapBlockTable,
                        state.kvBlockCfg,
                        state.kvBlockStride,
                        splitsArgument,
                        config.slidingWindow());
            } else {
                graph.task(
                        p + "attention",
                        LaneAttentionPolicy.kernel(config.headSize()),
                        context,
                        ws.wrapQ,
                        ws.wrapKeyCacheFP16,
                        ws.wrapValueCacheFP16,
                        ws.wrapAttSplit,
                        config.numberOfHeads(),
                        config.headSize(),
                        kvDim,
                        config.kvMul(),
                        ws.positionHolder,
                        keyValueLayer(l),
                        ws.wrapBlockTable,
                        state.kvBlockCfg,
                        state.kvBlockStride,
                        splitsArgument);
            }
        }
        graph.task(
                p + "attention_combine",
                MuseGlimmerKernels::combineSplitsGated,
                context,
                ws.wrapAttSplit,
                ws.wrapAttnGate,
                ws.wrapXb,
                config.numberOfHeads(),
                config.headSize(),
                splits);
        project(graph, p + "attn_output", ws.wrapXb, ws.wrapXb2, weights.woLayered[l], qDim, dim);
    }

    private void feedForward(TaskGraph graph, String p, int l) {
        var ws = state.workspace;
        int dim = config.dim();
        graph.task(
                p + "ffn_norm",
                MuseGlimmerKernels::addNormalizedThenNormalize,
                context,
                ws.wrapXb2,
                ws.wrapX,
                ws.wrapXb,
                extra.postAttentionNorm()[l].asFloatArray(),
                weights.rms_ffn_weightLayered[l].asFloatArray(),
                dim,
                MuseGlimmerConfiguration.POST_NORM_EPS,
                config.rmsNormEps());
        if (projections.packed()) {
            PackedActivationTasks.quantize(graph, p + "ffn_quantize", context, ws, ws.wrapXb);
        }
        projections.gateUp(
                graph,
                p + "ffn_gate_up",
                weights.w1Layered[l],
                weights.w3Layered[l],
                dim,
                config.hiddenDim());
        project(
                graph,
                p + "ffn_down",
                ws.wrapHb,
                ws.wrapXb2,
                weights.w2Layered[l],
                config.hiddenDim(),
                dim);
        graph.task(
                p + "ffn_residual",
                MuseGlimmerKernels::addNormalized,
                context,
                ws.wrapXb2,
                ws.wrapX,
                extra.postFeedForwardNorm()[l].asFloatArray(),
                dim,
                MuseGlimmerConfiguration.POST_NORM_EPS);
    }

    @Override
    public GridScheduler updateGridScheduler(GridScheduler scheduler) {
        int dim = config.dim();
        int qDim = config.queryDim();
        int kvDim = config.kvDim();
        int hidden = config.hiddenDim();
        int heads = config.numberOfHeads();
        int vector = MuseGlimmerKernels.VECTOR_LOCAL;
        int head = MuseGlimmerKernels.HEAD_LOCAL;
        WorkerGrid oneGroup = WorkerGridFactory.genericWorker(vector, vector);
        for (int l = firstLayer; l < endLayer(config.numberOfLayers()); l++) {
            String p = layerGraphName(l) + "." + layerTaskPrefix(l);
            scheduler.addWorkerGrid(p + "attn_norm", oneGroup);
            scheduler.addWorkerGrid(p + "attn_q", projections.worker(qDim));
            scheduler.addWorkerGrid(p + "attn_k", projections.worker(kvDim));
            scheduler.addWorkerGrid(p + "attn_v", projections.worker(kvDim));
            scheduler.addWorkerGrid(p + "attn_gate", projections.worker(qDim));
            scheduler.addWorkerGrid(
                    p + "qk_norm_cache",
                    WorkerGridFactory.genericWorker(
                            (heads + config.numberOfKeyValueHeads()) * head, head));
            scheduler.addWorkerGrid(
                    p + "attention",
                    matrixAttention()
                            ? WorkerGridFactory.createLaneAttentionWorker(
                                    heads
                                            / WindowAttentionKernels.SIMDGROUP_SHARED_HEADS
                                            * splits(),
                                    4)
                            : LaneAttentionPolicy.worker(heads * splits(), config.headSize()));
            scheduler.addWorkerGrid(
                    p + "attention_combine",
                    WorkerGridFactory.createAttentionWorker(heads, config.headSize()));
            scheduler.addWorkerGrid(p + "attn_output", projections.worker(dim));
            scheduler.addWorkerGrid(p + "ffn_norm", oneGroup);
            projections.addGateUpGrids(
                    scheduler,
                    p,
                    "ffn_gate_up",
                    weights.w1Layered[l],
                    weights.w3Layered[l],
                    hidden);
            scheduler.addWorkerGrid(p + "ffn_down", projections.worker(dim));
            scheduler.addWorkerGrid(p + "ffn_residual", oneGroup);
            if (projections.packed()) {
                scheduler.addWorkerGrid(
                        p + "attn_quantize", PackedActivationTasks.quantizeWorker(dim));
                scheduler.addWorkerGrid(
                        p + "attn_output_quantize", PackedActivationTasks.quantizeWorker(qDim));
                scheduler.addWorkerGrid(
                        p + "ffn_quantize", PackedActivationTasks.quantizeWorker(dim));
                scheduler.addWorkerGrid(
                        p + "ffn_down_quantize", PackedActivationTasks.quantizeWorker(hidden));
            }
        }
        projections.addGrids(scheduler);
        return scheduler;
    }
}

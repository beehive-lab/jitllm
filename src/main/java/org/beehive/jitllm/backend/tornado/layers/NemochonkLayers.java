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
import org.beehive.jitllm.backend.tornado.kernels.DeepSeek2Kernels;
import org.beehive.jitllm.backend.tornado.kernels.Glm5NextKernels;
import org.beehive.jitllm.backend.tornado.kernels.KdaKernels;
import org.beehive.jitllm.backend.tornado.kernels.NemochonkKernels;
import org.beehive.jitllm.backend.tornado.kernels.Qwen35AttentionKernels;
import org.beehive.jitllm.backend.tornado.kernels.Qwen35DeltaNetKernels;
import org.beehive.jitllm.backend.tornado.kernels.RoutedExpertKernels;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsLayered;
import org.beehive.jitllm.backend.tornado.kernels.TransformerPagedKvKernels;
import org.beehive.jitllm.backend.tornado.scheduling.LaneAttentionPolicy;
import org.beehive.jitllm.backend.tornado.scheduling.SchedulerType;
import org.beehive.jitllm.backend.tornado.scheduling.WorkerGridFactory;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.backend.tornado.workspace.NemochonkDeviceArrays;
import org.beehive.jitllm.backend.tornado.workspace.TornadoWorkspace;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.inference.weights.NemochonkLayerWeights;
import org.beehive.jitllm.inference.weights.tornado.NemochonkTornadoWeights;
import org.beehive.jitllm.model.nemochonk.NemochonkConfiguration;
import org.beehive.jitllm.model.nemochonk.NemochonkConfiguration.FeedForward;
import org.beehive.jitllm.runtime.backend.BackendId;
import org.beehive.jitllm.runtime.backend.DeviceCapability;
import org.beehive.jitllm.runtime.tensor.DataType;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.WorkerGrid;
import uk.ac.manchester.tornado.api.WorkerGrid1D;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

// @formatter:off
/**
 * The {@code nemochonk} decode layers on CUDA, one token at a time, all in one task graph.
 *
 * <p>The block is the host reference's ({@code NemochonkForward}): each sub-layer reads its input
 * from the three residual streams, its mixer is a gated delta product or multi-query attention, its
 * feed-forward a dense squared-ReLU, a latent mixture of experts or nothing, and it writes its
 * output back into the streams. The last block reads the head's mix of the streams into the hidden
 * state, which the FP16 logits layer normalizes with {@code output_norm} and projects.
 *
 * <p>The projections are F16 (the file's BF16, narrowed when loaded), the routed experts MXFP4 as
 * stored, and the router, the norms and the stream weights F32. Any other representation is refused
 * when the layers are built.
 */
// @formatter:on
public class NemochonkLayers
        extends AbstractTransformerLayerTaskGraphs<
                NemochonkTornadoWeights, NemochonkConfiguration> {

    /** Lanes per projection row. */
    private static final int ROW_LOCAL = 128;

    /** Lanes per projection row over the widest inputs. */
    private static final int WIDE_ROW_LOCAL = 256;

    /** Lanes per workgroup of the element-wise kernels. */
    private static final int ELEMENTWISE_LOCAL = 128;

    /** Lanes of a warp: the FP16 split-KV kernel's workgroup. */
    private static final int WARP = 32;

    /** The head width the split-KV decode attention kernels are written for. */
    private static final int SPLIT_HEAD = 256;

    /** Lanes per workgroup of the L2 norm, a workgroup per head. */
    private static final int L2_LOCAL = 128;

    /** What llama.cpp adds under the root of a delta-product query or key head's norm. */
    private static final float L2_NORM_EPS = 1e-6f;

    private final State ns;
    private final NemochonkLayerWeights<TornadoTensor> w;
    private final String activationGraphName;
    private final boolean fp16Cache;

    /** In the batched plan, the prefill layers whose arrays these share; otherwise null. */
    private final NemochonkBatchPrefillLayers prefill;

    /** Every task's worker grid, by qualified name, recorded as the graph is built. */
    private final Map<String, WorkerGrid> grids = new LinkedHashMap<>();

    public NemochonkLayers(
            State state,
            NemochonkTornadoWeights weights,
            NemochonkConfiguration config,
            SchedulerType schedulerType,
            String activationGraphName) {
        this(state, weights, config, schedulerType, activationGraphName, null);
    }

    /**
     * The decode layers of the batched plan: the key/value cache, its table, the recurrent state
     * and every weight are taken from {@code prefill}'s graph, so the plan holds one copy of each.
     */
    public NemochonkLayers(
            State state,
            NemochonkTornadoWeights weights,
            NemochonkConfiguration config,
            SchedulerType schedulerType,
            String activationGraphName,
            NemochonkBatchPrefillLayers prefill) {
        super(state, weights, config, schedulerType);
        this.ns = state;
        this.w = weights.layers;
        this.activationGraphName = activationGraphName;
        this.fp16Cache = state.usesFp16KeyValueCache();
        this.prefill = prefill;
        requireSupported();
        setupFFNLayers();
    }

    private void requireSupported() {
        if (config.expertHiddenDim() > NemochonkKernels.MAX_EXPERT_HIDDEN
                || config.expertLatentDim() > NemochonkKernels.MAX_EXPERT_LATENT
                || config.expertLatentDim() % NemochonkKernels.EXPERT_ROWS != 0) {
            throw new UnsupportedOperationException(
                    "nemochonk on the accelerator stages expert vectors of at most "
                            + NemochonkKernels.MAX_EXPERT_HIDDEN
                            + " hidden and "
                            + NemochonkKernels.MAX_EXPERT_LATENT
                            + " latent values; this model's are "
                            + config.expertHiddenDim()
                            + " and "
                            + config.expertLatentDim());
        }
        for (int l = 0; l < config.numberOfLayers(); l++) {
            List<TornadoTensor> projections =
                    new ArrayList<>(List.of(w.q()[l], w.k()[l], w.v()[l], w.output()[l]));
            if (config.isRecurrent(l)) {
                var d = w.deltaProduct();
                projections.addAll(List.of(d.gate()[l], d.alpha()[l], d.beta()[l]));
            }
            FeedForward kind = config.feedForward(l);
            if (kind == FeedForward.DENSE) {
                projections.addAll(List.of(w.up()[l], w.down()[l]));
            } else if (kind == FeedForward.EXPERTS) {
                var e = w.experts();
                projections.addAll(
                        List.of(
                                e.latentDown()[l],
                                e.latentUp()[l],
                                e.sharedUp()[l],
                                e.sharedDown()[l]));
                require(l, e.router()[l], DataType.F32);
                require(l, e.up()[l], DataType.MXFP4);
                require(l, e.down()[l], DataType.MXFP4);
            }
            for (TornadoTensor t : projections) {
                require(l, t, DataType.F16);
            }
        }
    }

    private static void require(int layer, TornadoTensor t, DataType expected) {
        if (t.dataType() != expected) {
            throw new UnsupportedOperationException(
                    "nemochonk on the accelerator reads "
                            + expected
                            + " here; layer "
                            + layer
                            + " holds "
                            + t.dataType());
        }
    }

    // ── graph ─────────────────────────────────────────────────────────────────

    @Override
    protected void setupFFNLayers() {
        TaskGraph graph = new TaskGraph(layerGraphName(0));
        for (int l = 0; l < config.numberOfLayers(); l++) {
            appendLayer(graph, l);
        }
        lastFFNLayerTaskGraphID = graph.getTaskGraphName();
        ffnLayerITGs = List.of(graph.snapshot());
    }

    @Override
    protected TaskGraph createFFNLayerTaskGraph(int layerIndex) {
        throw new UnsupportedOperationException("the nemochonk layers are one task graph");
    }

    private void task(TaskGraph graph, int layer, String name, WorkerGrid grid, TaskAdder adder) {
        String task = "l" + layer + "_" + name;
        adder.add(task);
        grids.put(graph.getTaskGraphName() + "." + task, grid);
    }

    @FunctionalInterface
    private interface TaskAdder {
        void add(String taskName);
    }

    private Object keyCache() {
        return fp16Cache ? ns.workspace.wrapKeyCacheFP16 : ns.workspace.wrapKeyCache;
    }

    private Object valueCache() {
        return fp16Cache ? ns.workspace.wrapValueCacheFP16 : ns.workspace.wrapValueCache;
    }

    private void bindScratch(TaskGraph graph) {
        TornadoWorkspace ws = ns.workspace;
        NemochonkDeviceArrays d = ws.nemochonk;
        graph.transferToDevice(DataTransferMode.EVERY_EXECUTION, ws.positionHolder);
        graph.transferToDevice(
                DataTransferMode.FIRST_EXECUTION,
                context,
                ws.wrapXb,
                ws.wrapXb2,
                ws.wrapHb,
                ws.wrapQ,
                ws.wrapK,
                ws.wrapV,
                d.streams,
                d.streamsNext,
                d.shortcut,
                d.qkv,
                d.convOut,
                d.gate,
                d.decay,
                d.beta,
                d.recurrentOut,
                d.routerLogits,
                d.selectedExperts,
                d.routingWeights,
                d.latent,
                d.expertHidden,
                d.expertOut,
                d.latentSum,
                d.routedOut,
                weights.headRead.asFloatArray());
        if (attentionSplits() > 1) {
            graph.transferToDevice(DataTransferMode.FIRST_EXECUTION, ws.wrapAttSplit);
        }
        Object[] carried = {
            keyCache(), valueCache(), ws.wrapBlockTable, ws.wrapConvState, ws.wrapDeltaState
        };
        if (prefill != null) {
            graph.consumeFromDevice(NemochonkBatchPrefillLayers.GRAPH, carried);
        } else {
            graph.transferToDevice(DataTransferMode.FIRST_EXECUTION, carried);
        }
    }

    private void bindWeights(TaskGraph graph, int l) {
        Object[] arrays = layerArrays(w, config, l).toArray();
        if (prefill != null) {
            graph.consumeFromDevice(NemochonkBatchPrefillLayers.GRAPH, arrays);
        } else {
            graph.transferToDevice(DataTransferMode.FIRST_EXECUTION, arrays);
        }
    }

    /** Every device array layer {@code l} reads, in the order the graph binds them. */
    static List<Object> layerArrays(
            NemochonkLayerWeights<TornadoTensor> w, NemochonkConfiguration config, int l) {
        var mixer = w.attnConnection();
        List<TornadoTensor> tensors =
                new ArrayList<>(
                        List.of(
                                w.attnNorm()[l],
                                mixer.read()[l],
                                mixer.write()[l],
                                mixer.mix()[l],
                                w.q()[l],
                                w.k()[l],
                                w.v()[l],
                                w.output()[l]));
        if (config.isRecurrent(l)) {
            var d = w.deltaProduct();
            tensors.addAll(
                    List.of(
                            d.gate()[l],
                            d.conv()[l],
                            d.alpha()[l],
                            d.beta()[l],
                            d.a()[l],
                            d.dtBias()[l],
                            d.norm()[l]));
        }
        FeedForward kind = config.feedForward(l);
        if (kind != FeedForward.NONE) {
            var ffn = w.ffnConnection();
            tensors.addAll(List.of(w.ffnNorm()[l], ffn.read()[l], ffn.write()[l], ffn.mix()[l]));
        }
        if (kind == FeedForward.DENSE) {
            tensors.addAll(List.of(w.up()[l], w.down()[l]));
        } else if (kind == FeedForward.EXPERTS) {
            var e = w.experts();
            tensors.addAll(
                    List.of(
                            e.read()[l],
                            e.preNorm()[l],
                            e.router()[l],
                            e.selectionBias()[l],
                            e.latentDown()[l],
                            e.latentUp()[l],
                            e.routedNorm()[l],
                            e.up()[l],
                            e.down()[l],
                            e.sharedUp()[l],
                            e.sharedDown()[l]));
        }
        List<Object> arrays = new ArrayList<>();
        for (TornadoTensor t : tensors) {
            arrays.add(t.deviceArray());
        }
        return arrays;
    }

    // ── one block ─────────────────────────────────────────────────────────────

    private void appendLayer(TaskGraph g, int l) {
        TornadoWorkspace ws = ns.workspace;
        NemochonkDeviceArrays d = ws.nemochonk;
        final int dim = config.dim();
        final int streams = config.streams();

        if (l == 0) {
            g.consumeFromDevice(activationGraphName, ws.wrapX);
            bindScratch(g);
            // Every stream starts as the token's embedding.
            task(
                    g,
                    l,
                    "streams_init",
                    lanes(streams * dim, ELEMENTWISE_LOCAL),
                    t ->
                            g.task(
                                    t,
                                    Glm5NextKernels::hcBroadcast,
                                    context,
                                    ws.wrapX,
                                    d.streams,
                                    dim,
                                    streams));
        }
        bindWeights(g, l);

        var mixer = w.attnConnection();
        streamRead(g, l, "attn_read", mixer.read()[l], w.attnNorm()[l], ws.wrapX);
        if (config.feedForward(l) == FeedForward.EXPERTS) {
            // The router and the experts read the streams before the mixer writes to them.
            var e = w.experts();
            streamRead(g, l, "moe_read", e.read()[l], e.preNorm()[l], d.shortcut);
        }
        if (config.isRecurrent(l)) {
            deltaProduct(g, l);
        } else {
            attention(g, l);
        }
        streamWrite(g, l, "attn_write", mixer.write()[l], mixer.mix()[l]);

        FeedForward kind = config.feedForward(l);
        if (kind != FeedForward.NONE) {
            var ffn = w.ffnConnection();
            streamRead(g, l, "ffn_read", ffn.read()[l], w.ffnNorm()[l], ws.wrapX);
            if (kind == FeedForward.EXPERTS) {
                experts(g, l);
            } else {
                dense(g, l);
            }
            streamWrite(g, l, "ffn_write", ffn.write()[l], ffn.mix()[l]);
        }

        if (l == config.numberOfLayers() - 1) {
            // The head's read, unnormalized: the logits layer applies output_norm.
            task(
                    g,
                    l,
                    "head_read",
                    lanes(dim, ELEMENTWISE_LOCAL),
                    t ->
                            g.task(
                                    t,
                                    NemochonkKernels::streamSum,
                                    context,
                                    d.streams,
                                    weights.headRead.asFloatArray(),
                                    ws.wrapX,
                                    dim,
                                    streams));
            g.persistOnDevice(
                    ws.wrapX, keyCache(), valueCache(), ws.wrapConvState, ws.wrapDeltaState);
        }
    }

    private void streamRead(
            TaskGraph g,
            int l,
            String name,
            TornadoTensor read,
            TornadoTensor norm,
            FloatArray out) {
        NemochonkDeviceArrays d = ns.workspace.nemochonk;
        task(
                g,
                l,
                name,
                groups(1, NemochonkKernels.GROUP),
                t ->
                        g.task(
                                t,
                                NemochonkKernels::streamRead,
                                context,
                                d.streams,
                                read.asFloatArray(),
                                norm.asFloatArray(),
                                out,
                                config.dim(),
                                config.streams(),
                                config.rmsNormEps()));
    }

    private void streamWrite(
            TaskGraph g, int l, String name, TornadoTensor write, TornadoTensor mix) {
        NemochonkDeviceArrays d = ns.workspace.nemochonk;
        task(
                g,
                l,
                name,
                lanes(config.dim(), ELEMENTWISE_LOCAL),
                t ->
                        g.task(
                                t,
                                NemochonkKernels::streamWrite,
                                context,
                                d.streams,
                                d.streamsNext,
                                mix.asFloatArray(),
                                write.asFloatArray(),
                                ns.workspace.wrapXb2,
                                config.dim(),
                                config.streams()));
    }

    /** {@code out[offset..offset + rows) = weight · x}, a workgroup per row. */
    private void project(
            TaskGraph g,
            int l,
            String name,
            TornadoTensor weight,
            FloatArray x,
            FloatArray out,
            int cols,
            int rows,
            int offset) {
        int local = cols >= 8192 ? WIDE_ROW_LOCAL : ROW_LOCAL;
        HalfFloatArray matrix = weight.asHalfFloatArray();
        task(
                g,
                l,
                name,
                groups(rows, local),
                t ->
                        g.task(
                                t,
                                NemochonkKernels::matVec,
                                context,
                                x,
                                out,
                                matrix,
                                cols,
                                rows,
                                offset,
                                local));
    }

    private void squaredRelu(TaskGraph g, int l, String name, FloatArray values, int n) {
        task(
                g,
                l,
                name,
                lanes(n, ELEMENTWISE_LOCAL),
                t ->
                        g.task(
                                t,
                                NemochonkKernels::squaredRelu,
                                context,
                                values,
                                n,
                                config.reluClamp()));
    }

    // ── gated delta product ──────────────────────────────────────────────────

    private void deltaProduct(TaskGraph g, int l) {
        TornadoWorkspace ws = ns.workspace;
        NemochonkDeviceArrays d = ws.nemochonk;
        var p = w.deltaProduct();
        final int dim = config.dim();
        final int heads = config.recurrentHeads();
        final int keyDim = config.recurrentKeyDim();
        final int valueDim = config.recurrentValueDim();
        final int keyWidth = config.recurrentKeyWidth();
        final int valueWidth = config.recurrentValueWidth();
        final int steps = config.householderSteps();
        final int channels = config.recurrentConvChannels();
        final int index = config.recurrentIndex(l);

        // q, every step's keys and every step's values land in the concatenation the
        // convolution reads.
        project(g, l, "dp_q", w.q()[l], ws.wrapX, d.qkv, dim, keyWidth, 0);
        project(g, l, "dp_k", w.k()[l], ws.wrapX, d.qkv, dim, steps * keyWidth, keyWidth);
        project(
                g,
                l,
                "dp_v",
                w.v()[l],
                ws.wrapX,
                d.qkv,
                dim,
                steps * valueWidth,
                keyWidth * (1 + steps));
        project(g, l, "dp_gate", p.gate()[l], ws.wrapX, d.gate, dim, valueWidth, 0);
        project(g, l, "dp_beta", p.beta()[l], ws.wrapX, d.beta, dim, steps * heads, 0);
        project(g, l, "dp_alpha", p.alpha()[l], ws.wrapX, d.decay, dim, heads, 0);

        float decayMin = config.decayMin();
        int clamp = decayMin < 0f ? 1 : 0;
        task(
                g,
                l,
                "dp_decay",
                lanes(Math.max(heads, steps * heads), 32),
                t ->
                        g.task(
                                t,
                                NemochonkKernels::decayAndBeta,
                                context,
                                d.decay,
                                p.dtBias()[l].asFloatArray(),
                                p.a()[l].asFloatArray(),
                                d.beta,
                                heads,
                                steps * heads,
                                decayMin,
                                clamp));

        int window = config.convStateSize();
        task(
                g,
                l,
                "dp_conv",
                lanes(channels, ELEMENTWISE_LOCAL),
                t ->
                        g.task(
                                t,
                                Qwen35DeltaNetKernels::causalConv1d,
                                context,
                                d.qkv,
                                p.conv()[l].asFloatArray(),
                                ws.wrapConvState,
                                d.convOut,
                                channels,
                                config.convKernel(),
                                index * window));
        task(
                g,
                l,
                "dp_silu",
                lanes(channels, ELEMENTWISE_LOCAL),
                t -> g.task(t, Qwen35DeltaNetKernels::siluInPlace, context, d.convOut, channels));
        // The query and every step's keys are contiguous heads of keyDim: one norm over all of
        // them. The query's 1/sqrt(keyDim) is applied by the update's read-out.
        int normedHeads = (1 + steps) * heads;
        task(
                g,
                l,
                "dp_l2norm",
                groups(normedHeads, L2_LOCAL),
                t ->
                        g.task(
                                t,
                                KdaKernels::kdaL2Norm,
                                context,
                                d.convOut,
                                normedHeads,
                                keyDim,
                                1.0f,
                                L2_NORM_EPS));

        int columns = NemochonkKernels.DELTA_COLUMNS;
        int tiles = (valueDim + columns - 1) / columns;
        float queryScale = (float) (1.0 / Math.sqrt(keyDim));
        task(
                g,
                l,
                "dp_update",
                groups(
                        heads * tiles,
                        NemochonkKernels.DELTA_COLUMNS * NemochonkKernels.DELTA_CHUNKS),
                t ->
                        g.task(
                                t,
                                NemochonkKernels::deltaProduct,
                                context,
                                d.convOut,
                                d.decay,
                                d.beta,
                                ws.wrapDeltaState,
                                d.recurrentOut,
                                heads,
                                keyDim,
                                valueDim,
                                steps,
                                index * config.deltaStateSize(),
                                queryScale));
        task(
                g,
                l,
                "dp_norm",
                groups(heads, NemochonkKernels.GROUP),
                t ->
                        g.task(
                                t,
                                NemochonkKernels::gateThenNorm,
                                context,
                                d.recurrentOut,
                                d.gate,
                                p.norm()[l].asFloatArray(),
                                heads,
                                valueDim,
                                config.rmsNormEps()));
        project(g, l, "dp_out", w.output()[l], d.recurrentOut, ws.wrapXb2, valueWidth, dim, 0);
    }

    // ── attention ────────────────────────────────────────────────────────────

    private void attention(TaskGraph g, int l) {
        TornadoWorkspace ws = ns.workspace;
        final int dim = config.dim();
        final int queryDim = config.queryDim();
        final int kvDim = config.kvDim();
        // The cache is sized by the attention blocks and addressed by their dense index.
        final int kvLayer = config.attentionIndex(l);

        project(g, l, "attn_q", w.q()[l], ws.wrapX, ws.wrapQ, dim, queryDim, 0);
        project(g, l, "attn_k", w.k()[l], ws.wrapX, ws.wrapK, dim, kvDim, 0);
        project(g, l, "attn_v", w.v()[l], ws.wrapX, ws.wrapV, dim, kvDim, 0);

        if (fp16Cache) {
            task(
                    g,
                    l,
                    "attn_kv_append",
                    lanes(kvDim, ELEMENTWISE_LOCAL),
                    t ->
                            g.task(
                                    t,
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
                                    ns.kvBlockCfg,
                                    ns.kvBlockStride));
        } else {
            task(
                    g,
                    l,
                    "attn_kv_append",
                    lanes(kvDim, ELEMENTWISE_LOCAL),
                    t ->
                            g.task(
                                    t,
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
                                    ns.kvBlockCfg,
                                    ns.kvBlockStride));
        }
        attend(g, l, kvLayer);
        project(g, l, "attn_out", w.output()[l], ws.wrapXb, ws.wrapXb2, queryDim, dim, 0);
    }

    // @formatter:off
    /**
     * Decode attention of block {@code l} over the cached positions, into {@code wrapXb}.
     *
     * <p>Where {@link #attentionSplits} admits it, each query head's positions are cut into {@link
     * NemochonkConfiguration#DECODE_ATTENTION_SPLITS} contiguous slices, a workgroup per (head,
     * slice) writes its unnormalized partial with the slice's maximum and sum, and a combine merges
     * the slices: a warp per (head, slice) over the FP16 cache, eight warps per (head, slice) over
     * the FP32 one. Otherwise one workgroup per head walks every position, which leaves most of the
     * device idle: sixteen workgroups at this family's sixteen query heads.
     */
    // @formatter:on
    private void attend(TaskGraph g, int l, int kvLayer) {
        TornadoWorkspace ws = ns.workspace;
        final int heads = config.numberOfHeads();
        final int headDim = config.headSize();
        final int kvDim = config.kvDim();
        final int splits = attentionSplits();
        if (splits > 1) {
            task(
                    g,
                    l,
                    "attention",
                    fp16Cache
                            ? groups(heads * splits, WARP)
                            : LaneAttentionPolicy.head256Worker(heads * splits),
                    t -> {
                        if (fp16Cache) {
                            g.task(
                                    t,
                                    TransformerPagedKvKernels
                                            ::processHeadsFlashAttentionSplitKVFP16PagedWarp,
                                    context,
                                    ws.wrapQ,
                                    ws.wrapKeyCacheFP16,
                                    ws.wrapValueCacheFP16,
                                    ws.wrapAttSplit,
                                    heads,
                                    headDim,
                                    kvDim,
                                    config.kvMul(),
                                    ws.positionHolder,
                                    kvLayer,
                                    ws.wrapBlockTable,
                                    ns.kvBlockCfg,
                                    ns.kvBlockStride,
                                    splits);
                        } else {
                            g.task(
                                    t,
                                    TransformerPagedKvKernels
                                            ::processHeadsFlashAttentionSplitKVPagedLaneHead256,
                                    context,
                                    ws.wrapQ,
                                    ws.wrapKeyCache,
                                    ws.wrapValueCache,
                                    ws.wrapAttSplit,
                                    heads,
                                    headDim,
                                    kvDim,
                                    config.kvMul(),
                                    ws.positionHolder,
                                    kvLayer,
                                    ws.wrapBlockTable,
                                    ns.kvBlockCfg,
                                    ns.kvBlockStride,
                                    splits);
                        }
                    });
            task(
                    g,
                    l,
                    "attention_combine",
                    WorkerGridFactory.createAttentionWorker(heads, headDim),
                    t ->
                            g.task(
                                    t,
                                    TransformerComputeKernelsLayered::combineSplitKVAttention,
                                    context,
                                    ws.wrapAttSplit,
                                    ws.wrapXb,
                                    heads,
                                    headDim,
                                    splits));
        } else {
            task(
                    g,
                    l,
                    "attention",
                    WorkerGridFactory.createAttentionWorker(heads, headDim),
                    t -> {
                        if (fp16Cache) {
                            g.task(
                                    t,
                                    TransformerPagedKvKernels::processHeadsFlashAttentionFP16Paged,
                                    context,
                                    ws.wrapQ,
                                    ws.wrapKeyCacheFP16,
                                    ws.wrapValueCacheFP16,
                                    ws.wrapXb,
                                    heads,
                                    headDim,
                                    kvDim,
                                    config.kvMul(),
                                    ws.positionHolder,
                                    kvLayer,
                                    ws.wrapBlockTable,
                                    ns.kvBlockCfg,
                                    ns.kvBlockStride);
                        } else {
                            g.task(
                                    t,
                                    TransformerPagedKvKernels::processHeadsFlashAttentionPaged,
                                    context,
                                    ws.wrapQ,
                                    ws.wrapKeyCache,
                                    ws.wrapValueCache,
                                    ws.wrapXb,
                                    heads,
                                    headDim,
                                    kvDim,
                                    config.kvMul(),
                                    ws.positionHolder,
                                    kvLayer,
                                    ws.wrapBlockTable,
                                    ns.kvBlockCfg,
                                    ns.kvBlockStride);
                        }
                    });
        }
    }

    /**
     * The key/value splits of decode attention: {@link
     * NemochonkConfiguration#DECODE_ATTENTION_SPLITS} on CUDA, whose warp shuffles the split
     * kernels use, for the 256-wide head they are written for; one elsewhere.
     */
    private int attentionSplits() {
        var device = TornadoDevices.target();
        boolean eligible =
                config.headSize() == SPLIT_HEAD
                        && BackendId.CUDA.equals(device.backend())
                        && device.capabilities().supports(DeviceCapability.SPLIT_KV_ATTENTION);
        return eligible ? NemochonkConfiguration.DECODE_ATTENTION_SPLITS : 1;
    }

    // ── feed-forwards ────────────────────────────────────────────────────────

    private void dense(TaskGraph g, int l) {
        TornadoWorkspace ws = ns.workspace;
        final int dim = config.dim();
        final int hidden = config.denseHiddenDim();
        project(g, l, "ffn_up", w.up()[l], ws.wrapX, ws.wrapHb, dim, hidden, 0);
        squaredRelu(g, l, "ffn_relu", ws.wrapHb, hidden);
        project(g, l, "ffn_down", w.down()[l], ws.wrapHb, ws.wrapXb2, hidden, dim, 0);
    }

    private void experts(TaskGraph g, int l) {
        TornadoWorkspace ws = ns.workspace;
        NemochonkDeviceArrays d = ws.nemochonk;
        var e = w.experts();
        final int dim = config.dim();
        final int experts = config.numberOfExperts();
        final int used = config.numberOfExpertsUsed();
        final int hidden = config.expertHiddenDim();
        final int latentDim = config.expertLatentDim();

        task(
                g,
                l,
                "moe_router",
                lanes(experts * 32, NemochonkKernels.GROUP),
                t ->
                        g.task(
                                t,
                                DeepSeek2Kernels::routerLogits,
                                context,
                                d.shortcut,
                                e.router()[l].asFloatArray(),
                                d.routerLogits,
                                dim,
                                experts));
        task(
                g,
                l,
                "moe_select",
                groups(1, RoutedExpertKernels.GROUP),
                t ->
                        g.task(
                                t,
                                RoutedExpertKernels::routerTopKSigmoid,
                                context,
                                d.routerLogits,
                                e.selectionBias()[l].asFloatArray(),
                                d.selectedExperts,
                                d.routingWeights,
                                experts,
                                used,
                                config.expertWeightsNorm() ? 1 : 0,
                                config.expertWeightsScale()));
        project(
                g,
                l,
                "moe_latent_down",
                e.latentDown()[l],
                d.shortcut,
                d.latent,
                dim,
                latentDim,
                0);
        project(g, l, "moe_shared_up", e.sharedUp()[l], ws.wrapX, ws.wrapHb, dim, hidden, 0);
        squaredRelu(g, l, "moe_shared_relu", ws.wrapHb, hidden);

        IntArray up = (IntArray) e.up()[l].deviceArray();
        IntArray down = (IntArray) e.down()[l].deviceArray();
        int rows = NemochonkKernels.EXPERT_ROWS;
        task(
                g,
                l,
                "moe_experts_up",
                groups((used * hidden + rows - 1) / rows, NemochonkKernels.GROUP),
                t ->
                        g.task(
                                t,
                                NemochonkKernels::expertsUp,
                                context,
                                d.latent,
                                d.selectedExperts,
                                up,
                                d.expertHidden,
                                latentDim,
                                hidden,
                                used,
                                config.reluClamp()));
        task(
                g,
                l,
                "moe_experts_down",
                groups(used * latentDim / rows, NemochonkKernels.GROUP),
                t ->
                        g.task(
                                t,
                                NemochonkKernels::expertsDown,
                                context,
                                d.expertHidden,
                                d.selectedExperts,
                                down,
                                d.expertOut,
                                latentDim,
                                hidden,
                                used));
        task(
                g,
                l,
                "moe_combine",
                groups(1, NemochonkKernels.GROUP),
                t ->
                        g.task(
                                t,
                                NemochonkKernels::expertsCombineNorm,
                                context,
                                d.expertOut,
                                d.routingWeights,
                                e.routedNorm()[l].asFloatArray(),
                                d.latentSum,
                                latentDim,
                                used,
                                config.rmsNormEps()));
        project(
                g,
                l,
                "moe_latent_up",
                e.latentUp()[l],
                d.latentSum,
                d.routedOut,
                latentDim,
                dim,
                0);
        project(g, l, "moe_shared_down", e.sharedDown()[l], ws.wrapHb, ws.wrapXb2, hidden, dim, 0);
        task(
                g,
                l,
                "moe_add",
                lanes(dim, ELEMENTWISE_LOCAL),
                t ->
                        g.task(
                                t,
                                RoutedExpertKernels::addInto,
                                context,
                                ws.wrapXb2,
                                d.routedOut,
                                dim));
    }

    // ── grids ────────────────────────────────────────────────────────────────

    /** {@code count} lanes rounded up to whole workgroups of {@code local}. */
    private static WorkerGrid lanes(int count, int local) {
        int global = (count + local - 1) / local * local;
        WorkerGrid1D grid = new WorkerGrid1D(global);
        grid.setLocalWork(local, 1, 1);
        return grid;
    }

    /** {@code count} workgroups of {@code local} lanes. */
    private static WorkerGrid groups(int count, int local) {
        WorkerGrid1D grid = new WorkerGrid1D(count * local);
        grid.setLocalWork(local, 1, 1);
        return grid;
    }

    @Override
    public GridScheduler updateGridScheduler(GridScheduler scheduler) {
        grids.forEach(scheduler::addWorkerGrid);
        return scheduler;
    }
}

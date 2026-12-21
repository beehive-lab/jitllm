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
import org.beehive.jitllm.backend.tornado.kernels.BatchMmaKernels;
import org.beehive.jitllm.backend.tornado.kernels.GroupedExpertMmaKernels;
import org.beehive.jitllm.backend.tornado.kernels.NemochonkBatchKernels;
import org.beehive.jitllm.backend.tornado.kernels.Qwen35BatchKernels;
import org.beehive.jitllm.backend.tornado.kernels.Qwen35MoeBatchKernels;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.backend.tornado.workspace.NemochonkBatchArrays;
import org.beehive.jitllm.backend.tornado.workspace.TornadoWorkspace;
import org.beehive.jitllm.inference.state.NemochonkState;
import org.beehive.jitllm.inference.weights.NemochonkLayerWeights;
import org.beehive.jitllm.inference.weights.tornado.NemochonkTornadoWeights;
import org.beehive.jitllm.model.nemochonk.NemochonkConfiguration;
import org.beehive.jitllm.model.nemochonk.NemochonkConfiguration.FeedForward;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.ImmutableTaskGraph;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.WorkerGrid;
import uk.ac.manchester.tornado.api.WorkerGrid1D;
import uk.ac.manchester.tornado.api.WorkerGrid3D;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

// @formatter:off
/**
 * The batched prefill of {@code nemochonk} (Mistral 5 Nano) layers: a chunk of prompt tokens per
 * execution, every layer in one task graph, a row per token.
 *
 * <ul>
 *   <li>projections: FP16 tensor-core GEMMs over the F16 weights where they are, each landing at
 *       its column of the array it fills; the delta product's decay and beta projections, too
 *       narrow for a GEMM tile, and the F32 expert router run a warp per (row, output);
 *   <li>delta product: the convolution a lane per (row, channel) from the window the chunk started
 *       with, then every delta-rule update walking the chunk's rows in order inside one launch, a
 *       value column per sixteen lanes; the windows and state matrices are left where the decode
 *       resumes;
 *   <li>attention: each row's key and value appended to the paged cache, then causal attention:
 *       over the FP16 cache on the tensor cores, a workgroup per (32-query tile, head), over the
 *       FP32 cache a workgroup per (row, head);
 *   <li>experts: sigmoid routing, the chunk's assignments sorted by expert and cut into tiles of
 *       one expert, each tile's up and down projections a tensor-core GEMM over the expert's MXFP4
 *       weights with FP16 operands, and the shared expert and latent projections as GEMMs.
 * </ul>
 *
 * <p>The key/value cache, the block table and the recurrent state are the decode plan's own arrays;
 * the decode layers take them, and every weight this graph binds, from this graph by name, so the
 * plan holds one copy of each.
 */
// @formatter:on
public class NemochonkBatchPrefillLayers implements BatchPrefillTransformerLayerTaskGraphs {

    public static final String GRAPH = "nemochonkPrefill";

    /** The rows, outputs and columns of one tensor-core GEMM tile. */
    private static final int GEMM_TILE = 128;

    /** The inner dimension a GEMM steps through. */
    private static final int GEMM_STEP = 16;

    private static final int ELEMENTWISE_LOCAL = 128;

    /** The convolution taps the window update is written for. */
    private static final int CONV_TAPS = 4;

    /** Outputs a workgroup of the grouped expert GEMMs computes. */
    private static final int EXPERT_OUTPUTS = 256;

    /** What llama.cpp adds under the root of a delta-product query or key head's norm. */
    private static final float L2_NORM_EPS = 1e-6f;

    private final NemochonkState state;
    private final NemochonkTornadoWeights weights;
    private final NemochonkLayerWeights<TornadoTensor> w;
    private final NemochonkConfiguration config;
    private final NemochonkBatchArrays b;
    private final KernelContext context = new KernelContext();
    private final int rows;
    private final boolean fp16Cache;
    private final Map<String, WorkerGrid> grids = new LinkedHashMap<>();
    private final ImmutableTaskGraph graph;

    public NemochonkBatchPrefillLayers(
            NemochonkState state,
            NemochonkTornadoWeights weights,
            NemochonkConfiguration config,
            int batchSize) {
        if (state.workspace.nemochonkBatch == null) {
            throw new IllegalStateException(
                    "the nemochonk batched prefill needs a state built for batch " + batchSize);
        }
        PrefillFamily family = PrefillFamily.of(state);
        if (family.isNarrow()) {
            throw PrefillFamily.decline(
                    "the nemochonk batched prefill runs every chunk at the plan's width");
        }
        this.state = state;
        this.weights = weights;
        this.w = weights.layers;
        this.config = config;
        this.b = state.workspace.nemochonkBatch;
        this.rows = b.rows;
        this.fp16Cache = state.usesFp16KeyValueCache();
        requireSupported();
        TaskGraph g = family.taskGraph(GRAPH);
        bind(g);
        for (int l = 0; l < config.numberOfLayers(); l++) {
            appendLayer(g, l);
        }
        g.persistOnDevice(persistent());
        g.persistOnDevice(state.workspace.wrapXBatch);
        this.graph = g.snapshot();
    }

    // ── what the chunk's shapes need ─────────────────────────────────────────

    private void requireSupported() {
        int dim = config.dim();
        int steps = config.householderSteps();
        require("the model width", dim, GEMM_TILE);
        require("the query width", config.queryDim(), GEMM_TILE);
        require("the key/value width", config.kvDim(), GEMM_TILE);
        require("the delta product's key heads", config.recurrentKeyWidth(), GEMM_TILE);
        require("the delta product's value heads", config.recurrentValueWidth(), GEMM_TILE);
        require("the delta product's keys", steps * config.recurrentKeyWidth(), GEMM_TILE);
        require("the delta product's values", steps * config.recurrentValueWidth(), GEMM_TILE);
        require("the dense hidden width", config.denseHiddenDim(), GEMM_TILE);
        require("the expert hidden width", config.expertHiddenDim(), GEMM_TILE);
        require("the expert latent width", config.expertLatentDim(), GEMM_TILE);
        // The grouped expert GEMMs take 256 outputs a workgroup, each the other's depth.
        require("the expert hidden width", config.expertHiddenDim(), EXPERT_OUTPUTS);
        require("the expert latent width", config.expertLatentDim(), EXPERT_OUTPUTS);
        if (fp16Cache
                && !Qwen35BatchKernels.attentionTensorCoreEligible(
                        config.headSize(),
                        Qwen35BatchKernels.ATTENTION_STAGE_LANES,
                        rows,
                        config.contextLength())) {
            throw new UnsupportedOperationException(
                    "the nemochonk batched prefill attends over the FP16 cache on the tensor cores,"
                            + " which take a 256-wide head and a context of whole 8-key tiles;"
                            + " this model's head is "
                            + config.headSize()
                            + " wide and its context "
                            + config.contextLength());
        }
        if (config.recurrentKeyDim() != NemochonkBatchKernels.SCAN_KEY_DIM
                || config.recurrentValueDim() % NemochonkBatchKernels.SCAN_COLUMNS != 0
                || config.householderSteps() < 1
                || config.householderSteps() > NemochonkBatchKernels.SCAN_MAX_STEPS) {
            throw new UnsupportedOperationException(
                    "the nemochonk batched prefill scans delta-product key heads of "
                            + NemochonkBatchKernels.SCAN_KEY_DIM
                            + ", value heads of whole "
                            + NemochonkBatchKernels.SCAN_COLUMNS
                            + "-column tiles and at most "
                            + NemochonkBatchKernels.SCAN_MAX_STEPS
                            + " updates a token; this model has "
                            + config.recurrentKeyDim()
                            + ", "
                            + config.recurrentValueDim()
                            + " and "
                            + config.householderSteps());
        }
        if (config.convKernel() != CONV_TAPS) {
            throw new UnsupportedOperationException(
                    "the nemochonk batched prefill convolves over "
                            + CONV_TAPS
                            + " taps; this model has "
                            + config.convKernel());
        }
        if (config.numberOfExperts() > NemochonkBatchKernels.MAX_EXPERTS
                || config.numberOfExperts() % NemochonkBatchKernels.ROUTER_OUTPUTS != 0
                || config.dim() % NemochonkBatchKernels.ROUTER_CHUNK != 0) {
            throw new UnsupportedOperationException(
                    "the nemochonk batched prefill routes among at most "
                            + NemochonkBatchKernels.MAX_EXPERTS
                            + " experts, in tiles of "
                            + NemochonkBatchKernels.ROUTER_OUTPUTS
                            + ", over a width of whole "
                            + NemochonkBatchKernels.ROUTER_CHUNK
                            + "-column chunks; this model has "
                            + config.numberOfExperts()
                            + " experts and a width of "
                            + config.dim());
        }
    }

    /** Refuses a width the tensor-core GEMM or an expert kernel does not tile whole. */
    private static void require(String what, int width, int multiple) {
        if (width % multiple != 0 || width % GEMM_STEP != 0) {
            throw new UnsupportedOperationException(
                    "the nemochonk batched prefill tiles "
                            + what
                            + " in multiples of "
                            + multiple
                            + "; this model's is "
                            + width);
        }
    }

    // ── bindings ─────────────────────────────────────────────────────────────

    private Object keyCache() {
        return fp16Cache ? state.workspace.wrapKeyCacheFP16 : state.workspace.wrapKeyCache;
    }

    private Object valueCache() {
        return fp16Cache ? state.workspace.wrapValueCacheFP16 : state.workspace.wrapValueCache;
    }

    /** What the decode layers continue from: the caches, their table and the recurrent state. */
    public Object[] persistent() {
        TornadoWorkspace ws = state.workspace;
        return new Object[] {
            keyCache(), valueCache(), ws.wrapBlockTable, ws.wrapConvState, ws.wrapDeltaState
        };
    }

    private void bind(TaskGraph g) {
        TornadoWorkspace ws = state.workspace;
        g.consumeFromDevice(GraphNames.PREFILL_ACTIVATION, ws.wrapXBatch);
        g.transferToDevice(
                DataTransferMode.EVERY_EXECUTION, ws.batchStartPosHolder, ws.wrapBlockTable);
        g.transferToDevice(DataTransferMode.FIRST_EXECUTION, context);
        g.transferToDevice(DataTransferMode.FIRST_EXECUTION, b.all());
        g.transferToDevice(
                DataTransferMode.FIRST_EXECUTION,
                keyCache(),
                valueCache(),
                ws.wrapConvState,
                ws.wrapDeltaState);
        List<Object> layerWeights = new ArrayList<>();
        for (int l = 0; l < config.numberOfLayers(); l++) {
            layerWeights.addAll(NemochonkLayers.layerArrays(w, config, l));
        }
        g.transferToDevice(DataTransferMode.FIRST_EXECUTION, layerWeights.toArray());
    }

    // ── tasks ────────────────────────────────────────────────────────────────

    private void task(TaskGraph graph, int layer, String name, WorkerGrid grid, TaskAdder adder) {
        String task = "l" + layer + "_" + name;
        adder.add(task);
        grids.put(graph.getTaskGraphName() + "." + task, grid);
    }

    @FunctionalInterface
    private interface TaskAdder {
        void add(String taskName);
    }

    private IntArray batchInfo() {
        return state.workspace.batchStartPosHolder;
    }

    // @formatter:off
    /**
     * {@code c[r][column + o] = weight[o] . a[r]} for every padded row, a tensor-core GEMM over the
     * F16 weights where they are: {@code outputs} by {@code inputs}, {@code c}'s rows {@code ldc}
     * apart.
     */
    // @formatter:on
    private void gemm(
            TaskGraph g,
            int l,
            String name,
            HalfFloatArray a,
            TornadoTensor weight,
            FloatArray c,
            int outputs,
            int inputs,
            int ldc,
            int column) {
        HalfFloatArray matrix = weight.asHalfFloatArray();
        WorkerGrid3D grid = new WorkerGrid3D((rows / GEMM_TILE) * 256, outputs / GEMM_TILE, 1);
        grid.setLocalWork(256, 1, 1);
        // One problem: its column offset is (0 + zOffsetC) * cBatchCols = column. The row tiles
        // past the chunk's rows are skipped; nothing reads those rows.
        task(
                g,
                l,
                name,
                grid,
                t ->
                        g.task(
                                t,
                                BatchMmaKernels::gemmMMAStrided,
                                context,
                                a,
                                matrix,
                                c,
                                rows,
                                outputs,
                                inputs,
                                inputs,
                                inputs,
                                ldc,
                                0,
                                0,
                                column,
                                batchInfo(),
                                BatchMmaKernels.BOUND_ROWS,
                                0,
                                0,
                                0,
                                1,
                                1));
    }

    /** {@link #gemm} into an array of exactly {@code outputs} columns. */
    private void gemm(
            TaskGraph g,
            int l,
            String name,
            HalfFloatArray a,
            TornadoTensor weight,
            FloatArray c,
            int outputs,
            int inputs) {
        gemm(g, l, name, a, weight, c, outputs, inputs, outputs, 0);
    }

    private void streamRead(
            TaskGraph g,
            int l,
            String name,
            TornadoTensor read,
            TornadoTensor norm,
            FloatArray out,
            HalfFloatArray outHalf) {
        task(
                g,
                l,
                name,
                groups(rows, NemochonkBatchKernels.GROUP),
                t ->
                        g.task(
                                t,
                                NemochonkBatchKernels::streamReadRows,
                                context,
                                b.streams,
                                read.asFloatArray(),
                                norm.asFloatArray(),
                                out,
                                outHalf,
                                batchInfo(),
                                config.dim(),
                                config.streams(),
                                config.rmsNormEps()));
    }

    private void streamWrite(
            TaskGraph g, int l, String name, TornadoTensor write, TornadoTensor mix) {
        task(
                g,
                l,
                name,
                lanes(rows * config.dim(), ELEMENTWISE_LOCAL),
                t ->
                        g.task(
                                t,
                                NemochonkBatchKernels::streamWriteRows,
                                context,
                                b.streams,
                                b.streamsNext,
                                mix.asFloatArray(),
                                write.asFloatArray(),
                                b.out,
                                batchInfo(),
                                config.dim(),
                                config.streams()));
    }

    /** {@code out[r][o] = weight[o] . x[r]} for a projection narrower than a GEMM tile. */
    private void narrowProjection(
            TaskGraph g,
            int l,
            String name,
            TornadoTensor weight,
            FloatArray x,
            FloatArray out,
            int outputs) {
        HalfFloatArray matrix = weight.asHalfFloatArray();
        task(
                g,
                l,
                name,
                lanes(rows * outputs * 32, NemochonkBatchKernels.GROUP),
                t ->
                        g.task(
                                t,
                                NemochonkBatchKernels::matVecRows,
                                context,
                                x,
                                matrix,
                                out,
                                batchInfo(),
                                config.dim(),
                                outputs));
    }

    private void toHalf(TaskGraph g, int l, String name, FloatArray in, int width) {
        task(
                g,
                l,
                name,
                lanes(rows * width, ELEMENTWISE_LOCAL),
                t ->
                        g.task(
                                t,
                                NemochonkBatchKernels::toHalfRows,
                                context,
                                in,
                                b.wideHalf,
                                batchInfo(),
                                width));
    }

    private void squaredRelu(TaskGraph g, int l, String name, int width) {
        task(
                g,
                l,
                name,
                lanes(rows * width, ELEMENTWISE_LOCAL),
                t ->
                        g.task(
                                t,
                                NemochonkBatchKernels::squaredReluToHalf,
                                context,
                                b.hidden,
                                b.wideHalf,
                                batchInfo(),
                                width,
                                config.reluClamp()));
    }

    // ── one block ─────────────────────────────────────────────────────────────

    private void appendLayer(TaskGraph g, int l) {
        TornadoWorkspace ws = state.workspace;
        final int dim = config.dim();
        final int streams = config.streams();
        if (l == 0) {
            // Every stream of a row starts as its token's embedding.
            task(
                    g,
                    l,
                    "streams_init",
                    lanes(rows * dim, ELEMENTWISE_LOCAL),
                    t ->
                            g.task(
                                    t,
                                    NemochonkBatchKernels::streamsInit,
                                    context,
                                    ws.wrapXBatch,
                                    b.streams,
                                    batchInfo(),
                                    dim,
                                    streams));
        }
        var mixer = w.attnConnection();
        streamRead(g, l, "attn_read", mixer.read()[l], w.attnNorm()[l], b.normed, b.normedHalf);
        if (config.feedForward(l) == FeedForward.EXPERTS) {
            // The router and the experts read the streams before the mixer writes to them.
            var e = w.experts();
            streamRead(g, l, "moe_read", e.read()[l], e.preNorm()[l], b.shortcut, b.shortcutHalf);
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
            streamRead(g, l, "ffn_read", ffn.read()[l], w.ffnNorm()[l], b.normed, b.normedHalf);
            if (kind == FeedForward.EXPERTS) {
                experts(g, l);
            } else {
                dense(g, l);
            }
            streamWrite(g, l, "ffn_write", ffn.write()[l], ffn.mix()[l]);
        }
    }

    // ── gated delta product ──────────────────────────────────────────────────

    private void deltaProduct(TaskGraph g, int l) {
        TornadoWorkspace ws = state.workspace;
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
        // q, every step's keys and every step's values land in the concatenation the convolution
        // reads, each at its own columns of the row.
        gemm(g, l, "dp_q", b.normedHalf, w.q()[l], b.qkv, keyWidth, dim, channels, 0);
        gemm(
                g,
                l,
                "dp_k",
                b.normedHalf,
                w.k()[l],
                b.qkv,
                steps * keyWidth,
                dim,
                channels,
                keyWidth);
        gemm(
                g,
                l,
                "dp_v",
                b.normedHalf,
                w.v()[l],
                b.qkv,
                steps * valueWidth,
                dim,
                channels,
                keyWidth * (1 + steps));
        gemm(g, l, "dp_gate", b.normedHalf, p.gate()[l], b.gate, valueWidth, dim);
        narrowProjection(g, l, "dp_beta", p.beta()[l], b.normed, b.beta, steps * heads);
        narrowProjection(g, l, "dp_alpha", p.alpha()[l], b.normed, b.decay, heads);
        float decayMin = config.decayMin();
        int clamp = decayMin < 0f ? 1 : 0;
        int span = Math.max(heads, steps * heads);
        task(
                g,
                l,
                "dp_decay",
                lanes(rows * span, ELEMENTWISE_LOCAL),
                t ->
                        g.task(
                                t,
                                NemochonkBatchKernels::decayAndBetaRows,
                                context,
                                b.decay,
                                p.dtBias()[l].asFloatArray(),
                                p.a()[l].asFloatArray(),
                                b.beta,
                                batchInfo(),
                                heads,
                                steps * heads,
                                span,
                                decayMin,
                                clamp));
        int window = config.convStateSize();
        // A lane per (row, channel), the rows independent given the window the chunk started with,
        // the SiLU folded into the store; then the chunk's last inputs become the window, after
        // every row has read the old one. Bit-equal to walking the rows in order.
        task(
                g,
                l,
                "dp_conv",
                lanes(rows * channels, ELEMENTWISE_LOCAL),
                t ->
                        g.task(
                                t,
                                Qwen35BatchKernels::causalConv1dSiluSplitBatch,
                                context,
                                b.qkv,
                                p.conv()[l].asFloatArray(),
                                ws.wrapConvState,
                                b.convOut,
                                b.convOut,
                                b.convOut,
                                channels,
                                0,
                                0,
                                config.convKernel(),
                                index * window,
                                batchInfo()));
        task(
                g,
                l,
                "dp_conv_window",
                lanes(channels, ELEMENTWISE_LOCAL),
                t ->
                        g.task(
                                t,
                                Qwen35BatchKernels::causalConv1dWindowUpdate,
                                context,
                                b.qkv,
                                ws.wrapConvState,
                                channels,
                                config.convKernel(),
                                index * window,
                                batchInfo()));
        // The query and every step's keys are contiguous heads of keyDim at the start of each
        // row. The query's 1/sqrt(keyDim) is applied by the update's read-out.
        int normedHeads = (1 + steps) * heads;
        task(
                g,
                l,
                "dp_l2norm",
                lanes(rows * normedHeads * 32, NemochonkBatchKernels.GROUP),
                t ->
                        g.task(
                                t,
                                NemochonkBatchKernels::l2NormRows,
                                context,
                                b.convOut,
                                batchInfo(),
                                normedHeads,
                                keyDim,
                                channels,
                                L2_NORM_EPS));
        float queryScale = (float) (1.0 / Math.sqrt(keyDim));
        task(
                g,
                l,
                "dp_update",
                groups(
                        NemochonkBatchKernels.scanWorkgroups(heads, valueDim),
                        NemochonkBatchKernels.SCAN_LANES),
                t ->
                        g.task(
                                t,
                                NemochonkBatchKernels::deltaProductScan,
                                context,
                                b.convOut,
                                b.decay,
                                b.beta,
                                ws.wrapDeltaState,
                                b.recurrentOut,
                                batchInfo(),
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
                lanes(rows * heads * 32, NemochonkBatchKernels.GROUP),
                t ->
                        g.task(
                                t,
                                NemochonkBatchKernels::gateNormRows,
                                context,
                                b.recurrentOut,
                                b.gate,
                                p.norm()[l].asFloatArray(),
                                b.wideHalf,
                                batchInfo(),
                                heads,
                                valueDim,
                                config.rmsNormEps()));
        gemm(g, l, "dp_out", b.wideHalf, w.output()[l], b.out, dim, valueWidth);
    }

    // ── attention ────────────────────────────────────────────────────────────

    private void attention(TaskGraph g, int l) {
        TornadoWorkspace ws = state.workspace;
        final int dim = config.dim();
        final int queryDim = config.queryDim();
        final int kvDim = config.kvDim();
        final int headDim = config.headSize();
        final int heads = config.numberOfHeads();
        // The cache is sized by the attention blocks and addressed by their dense index.
        final int kvLayer = config.attentionIndex(l);
        gemm(g, l, "attn_q", b.normedHalf, w.q()[l], b.query, queryDim, dim);
        gemm(g, l, "attn_k", b.normedHalf, w.k()[l], b.key, kvDim, dim);
        gemm(g, l, "attn_v", b.normedHalf, w.v()[l], b.value, kvDim, dim);
        WorkerGrid append = lanes(rows * kvDim, ELEMENTWISE_LOCAL);
        if (fp16Cache) {
            task(
                    g,
                    l,
                    "attn_kv_append",
                    append,
                    t ->
                            g.task(
                                    t,
                                    Qwen35BatchKernels::appendKeyValueBatchFP16Paged,
                                    context,
                                    batchInfo(),
                                    b.key,
                                    b.value,
                                    ws.wrapKeyCacheFP16,
                                    ws.wrapValueCacheFP16,
                                    ws.wrapBlockTable,
                                    kvDim,
                                    kvLayer,
                                    state.kvBlockCfg,
                                    state.kvBlockStride));
            // K Q^T and P V on the tensor cores, a workgroup of eight warps per (32-query tile,
            // head), the scores through the chunk's score regions.
            int local = Qwen35BatchKernels.TC32_LANES;
            task(
                    g,
                    l,
                    "attention",
                    groups(rows / Qwen35BatchKernels.TC32_QUERIES * heads, local),
                    t ->
                            g.task(
                                    t,
                                    Qwen35BatchKernels::attentionBatchFP16PagedTensorCoreT32,
                                    context,
                                    batchInfo(),
                                    b.query,
                                    ws.wrapKeyCacheFP16,
                                    ws.wrapValueCacheFP16,
                                    b.attention,
                                    heads,
                                    headDim,
                                    kvDim,
                                    config.kvMul(),
                                    kvLayer,
                                    ws.wrapBlockTable,
                                    state.kvBlockCfg,
                                    state.kvBlockStride,
                                    local,
                                    b.scores,
                                    config.contextLength(),
                                    b.attentionStage));
        } else {
            int local = Qwen35BatchKernels.ATTENTION_STAGE_LANES;
            task(
                    g,
                    l,
                    "attn_kv_append",
                    append,
                    t ->
                            g.task(
                                    t,
                                    Qwen35BatchKernels::appendKeyValueBatchPaged,
                                    context,
                                    batchInfo(),
                                    b.key,
                                    b.value,
                                    ws.wrapKeyCache,
                                    ws.wrapValueCache,
                                    ws.wrapBlockTable,
                                    kvDim,
                                    kvLayer,
                                    state.kvBlockCfg,
                                    state.kvBlockStride));
            task(
                    g,
                    l,
                    "attention",
                    groups(rows * heads, local),
                    t ->
                            g.task(
                                    t,
                                    Qwen35BatchKernels::attentionBatchPaged,
                                    context,
                                    batchInfo(),
                                    b.query,
                                    ws.wrapKeyCache,
                                    ws.wrapValueCache,
                                    b.attention,
                                    heads,
                                    headDim,
                                    kvDim,
                                    config.kvMul(),
                                    kvLayer,
                                    ws.wrapBlockTable,
                                    state.kvBlockCfg,
                                    state.kvBlockStride,
                                    local));
        }
        toHalf(g, l, "attn_half", b.attention, queryDim);
        gemm(g, l, "attn_out", b.wideHalf, w.output()[l], b.out, dim, queryDim);
    }

    // ── feed-forwards ────────────────────────────────────────────────────────

    private void dense(TaskGraph g, int l) {
        final int dim = config.dim();
        final int hidden = config.denseHiddenDim();
        gemm(g, l, "ffn_up", b.normedHalf, w.up()[l], b.hidden, hidden, dim);
        squaredRelu(g, l, "ffn_relu", hidden);
        gemm(g, l, "ffn_down", b.wideHalf, w.down()[l], b.out, dim, hidden);
    }

    private void experts(TaskGraph g, int l) {
        var e = w.experts();
        final int dim = config.dim();
        final int experts = config.numberOfExperts();
        final int used = config.numberOfExpertsUsed();
        final int hidden = config.expertHiddenDim();
        final int latentDim = config.expertLatentDim();
        // The shared expert first: the scratch its activation uses is free again after it.
        gemm(g, l, "moe_shared_up", b.normedHalf, e.sharedUp()[l], b.hidden, hidden, dim);
        squaredRelu(g, l, "moe_shared_relu", hidden);
        gemm(g, l, "moe_shared_down", b.wideHalf, e.sharedDown()[l], b.out, dim, hidden);
        FloatArray router = e.router()[l].asFloatArray();
        task(
                g,
                l,
                "moe_router",
                groups(
                        rows
                                / NemochonkBatchKernels.ROUTER_ROWS
                                * (experts / NemochonkBatchKernels.ROUTER_OUTPUTS),
                        NemochonkBatchKernels.GROUP),
                t ->
                        g.task(
                                t,
                                NemochonkBatchKernels::matVecRowsF32,
                                context,
                                b.shortcut,
                                router,
                                b.routerLogits,
                                batchInfo(),
                                dim,
                                experts));
        task(
                g,
                l,
                "moe_select",
                groups(rows, NemochonkBatchKernels.GROUP),
                t ->
                        g.task(
                                t,
                                NemochonkBatchKernels::routerTopKSigmoidRows,
                                context,
                                b.routerLogits,
                                e.selectionBias()[l].asFloatArray(),
                                b.selectedExperts,
                                b.routingWeights,
                                batchInfo(),
                                experts,
                                used,
                                config.expertWeightsNorm() ? 1 : 0,
                                config.expertWeightsScale()));
        int maxTiles = Qwen35MoeBatchKernels.maxTiles(rows * used, experts);
        task(
                g,
                l,
                "moe_group",
                groups(1, Qwen35MoeBatchKernels.GROUP_THREADS),
                t ->
                        g.task(
                                t,
                                Qwen35MoeBatchKernels::groupByExpert,
                                context,
                                b.selectedExperts,
                                batchInfo(),
                                b.sortedToken,
                                b.position,
                                b.tiles,
                                experts,
                                used,
                                rows));
        gemm(g, l, "moe_latent_down", b.shortcutHalf, e.latentDown()[l], b.latent, latentDim, dim);
        task(
                g,
                l,
                "moe_latent_half",
                lanes(rows * latentDim, ELEMENTWISE_LOCAL),
                t ->
                        g.task(
                                t,
                                NemochonkBatchKernels::toHalfRows,
                                context,
                                b.latent,
                                b.latentHalf,
                                batchInfo(),
                                latentDim));
        IntArray up = (IntArray) e.up()[l].deviceArray();
        IntArray down = (IntArray) e.down()[l].deviceArray();
        // Each expert's rows a tile at a time on tensor cores, the rows in expert-sorted order:
        // up from the tokens' latent rows, the activation, then down from the hidden rows.
        task(
                g,
                l,
                "moe_experts_up",
                groups(
                        GroupedExpertMmaKernels.splitWorkgroups(maxTiles, hidden),
                        GroupedExpertMmaKernels.THREADS),
                t ->
                        g.task(
                                t,
                                GroupedExpertMmaKernels::groupedExpertMmaMXFP4,
                                context,
                                b.latentHalf,
                                b.expertHidden,
                                up,
                                b.tiles,
                                b.sortedToken,
                                1,
                                latentDim,
                                hidden));
        task(
                g,
                l,
                "moe_experts_relu",
                lanes(rows * used * hidden, ELEMENTWISE_LOCAL),
                t ->
                        g.task(
                                t,
                                NemochonkBatchKernels::squaredReluToHalf,
                                context,
                                b.expertHidden,
                                b.expertHiddenHalf,
                                batchInfo(),
                                used * hidden,
                                config.reluClamp()));
        task(
                g,
                l,
                "moe_experts_down",
                groups(
                        GroupedExpertMmaKernels.splitWorkgroups(maxTiles, latentDim),
                        GroupedExpertMmaKernels.THREADS),
                t ->
                        g.task(
                                t,
                                GroupedExpertMmaKernels::groupedExpertMmaMXFP4,
                                context,
                                b.expertHiddenHalf,
                                b.expertOut,
                                down,
                                b.tiles,
                                b.sortedToken,
                                0,
                                hidden,
                                latentDim));
        task(
                g,
                l,
                "moe_combine",
                groups(rows, NemochonkBatchKernels.GROUP),
                t ->
                        g.task(
                                t,
                                NemochonkBatchKernels::combineNormRows,
                                context,
                                b.expertOut,
                                b.position,
                                b.routingWeights,
                                e.routedNorm()[l].asFloatArray(),
                                b.latentSum,
                                b.wideHalf,
                                batchInfo(),
                                latentDim,
                                used,
                                config.rmsNormEps()));
        gemm(g, l, "moe_latent_up", b.wideHalf, e.latentUp()[l], b.routedOut, dim, latentDim);
        task(
                g,
                l,
                "moe_add",
                lanes(rows * dim, ELEMENTWISE_LOCAL),
                t ->
                        g.task(
                                t,
                                NemochonkBatchKernels::addRows,
                                context,
                                b.out,
                                b.routedOut,
                                batchInfo(),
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

    // ── BatchPrefillTransformerLayerTaskGraphs ────────────────────────────────

    @Override
    public List<ImmutableTaskGraph> getLayerImmutableTaskGraphs() {
        return List.of(graph);
    }

    @Override
    public void updateGridScheduler(GridScheduler scheduler) {
        grids.forEach(scheduler::addWorkerGrid);
    }

    @Override
    public String getLastLayerTaskGraphID() {
        return GRAPH;
    }

    @Override
    public String describeProjections() {
        return "FP16 tensor-core GEMMs on F16 weights; MXFP4 experts grouped by expert";
    }

    @Override
    public String describeAttention() {
        return "JIT paged attention, a workgroup per (row, head)";
    }
}

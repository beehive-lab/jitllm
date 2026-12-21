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
package org.beehive.jitllm.backend.tornado.kernels;

import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.math.TornadoMath;
import uk.ac.manchester.tornado.api.types.HalfFloat;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

// @formatter:off
/**
 * The {@code nemochonk} batched prefill's own kernels: a chunk of prompt tokens a row each, the
 * rows of a chunk laid out one after another at a fixed width.
 *
 * <p>{@code batchInfo} is the chunk's {@code [start position, active rows, cache slot]}. Rows past
 * the active ones are padding that the projections' 128-row tiles compute over and nothing else
 * reads: every kernel here writes active rows only.
 *
 * <p>A row's arithmetic is the single-token kernel's ({@link NemochonkKernels}) wherever it is a
 * row's own: the stream reads and writes, the decay and the delta product, in the same order. The
 * recurrence walks the chunk's rows in order inside one launch, so its state is what one token at a
 * time would leave. The routed experts are grouped by expert, so each expert's weights are read
 * once per chunk rather than once per token that chose it.
 *
 * <p>A value chosen between two computations is blended arithmetically rather than merged from an
 * if/else, which the CUDA backend miscompiles.
 */
// @formatter:on
public final class NemochonkBatchKernels {

    /** The lanes of every workgroup-wide kernel here. */
    public static final int GROUP = NemochonkKernels.GROUP;

    private static final int WARP = GptOssKernels.WARP;

    /** Rows a workgroup of {@link #matVecRowsF32} takes. */
    public static final int ROUTER_ROWS = 8;

    /** Outputs a workgroup of {@link #matVecRowsF32} takes, a warp each. */
    public static final int ROUTER_OUTPUTS = GROUP / 32;

    /** Columns of the rows' inputs {@link #matVecRowsF32} stages at a time. */
    public static final int ROUTER_CHUNK = 256;

    /** The most experts {@link #routerTopKSigmoidRows} selects among. */
    public static final int MAX_EXPERTS = 512;

    /** Lanes that share one value column of {@link #deltaProductScan}, eight key rows each. */
    public static final int SCAN_KEY_LANES = 16;

    /** Value columns a workgroup of {@link #deltaProductScan} takes, two to a warp. */
    public static final int SCAN_COLUMNS = 8;

    /** Lanes of a workgroup of {@link #deltaProductScan}. */
    public static final int SCAN_LANES = SCAN_KEY_LANES * SCAN_COLUMNS;

    /** The key head {@link #deltaProductScan} takes: sixteen lanes of eight rows. */
    public static final int SCAN_KEY_DIM = 128;

    /** The most delta-rule updates per token {@link #deltaProductScan} runs. */
    public static final int SCAN_MAX_STEPS = 3;

    /** The workgroups of {@link #deltaProductScan} over {@code heads} heads of {@code valueDim}. */
    public static int scanWorkgroups(int heads, int valueDim) {
        return heads * (valueDim / SCAN_COLUMNS);
    }

    private NemochonkBatchKernels() {}

    /** The sum of a warp's {@code value}s, in every lane of it. */
    private static float warpTotal(KernelContext context, float value) {
        return context.simdBroadcastFirst(GptOssKernels.warpSum(context, value));
    }

    // ── residual streams ─────────────────────────────────────────────────────

    /**
     * Every stream of each active row starts as its embedding, {@code streams[row][s] = x[row]}, a
     * lane per (row, position). Streams are row-major: {@code count} of them per row.
     */
    public static void streamsInit(
            KernelContext context,
            FloatArray x,
            FloatArray streams,
            IntArray batchInfo,
            int dim,
            int count) {
        int id = context.globalIdx;
        if (id < batchInfo.get(1) * dim) {
            int row = id / dim;
            int i = id - row * dim;
            float v = x.get(id);
            int base = row * count * dim + i;
            for (int s = 0; s < count; s++) {
                streams.set(base + s * dim, v);
            }
        }
    }

    // @formatter:off
    /**
     * {@link NemochonkKernels#streamRead} for every active row, a workgroup of {@link #GROUP} lanes
     * per row: {@code out[row] = rms_norm(sum_s weights[s] * streams[row][s]) * norm}, also stored
     * narrowed to FP16 for the projections that read it.
     *
     * <p>Grid: {@code rows} workgroups of {@link #GROUP} lanes.
     */
    // @formatter:on
    public static void streamReadRows(
            KernelContext context,
            FloatArray streams,
            FloatArray weights,
            FloatArray norm,
            FloatArray out,
            HalfFloatArray outHalf,
            IntArray batchInfo,
            int dim,
            int count,
            float eps) {
        float[] reduce = context.allocateFloatLocalArray(GROUP);
        int row = context.groupIdx;
        int live = row < batchInfo.get(1) ? 1 : 0;
        int base = row * count * dim;
        int outBase = row * dim;
        float ss = 0.0f;
        if (live == 1) {
            for (int i = context.localIdx; i < dim; i += GROUP) {
                float v = 0.0f;
                for (int s = 0; s < count; s++) {
                    v += weights.get(s) * streams.get(base + s * dim + i);
                }
                out.set(outBase + i, v);
                ss += v * v;
            }
        }
        float total = NemochonkKernels.groupSum(context, reduce, ss);
        if (live == 1) {
            float inv = 1.0f / TornadoMath.sqrt(total / dim + eps);
            for (int i = context.localIdx; i < dim; i += GROUP) {
                float y = norm.get(i) * (inv * out.get(outBase + i));
                out.set(outBase + i, y);
                outHalf.set(outBase + i, new HalfFloat(y));
            }
        }
    }

    // @formatter:off
    /**
     * {@link NemochonkKernels#streamWrite} for every active row, a lane per (row, position): {@code
     * streams[row][m] = sum_k mix[m * count + k] * streams[row][k] + write[m] * y[row]}, every new
     * value formed in {@code next} before any stream is overwritten.
     */
    // @formatter:on
    public static void streamWriteRows(
            KernelContext context,
            FloatArray streams,
            FloatArray next,
            FloatArray mix,
            FloatArray write,
            FloatArray y,
            IntArray batchInfo,
            int dim,
            int count) {
        int id = context.globalIdx;
        if (id < batchInfo.get(1) * dim) {
            int row = id / dim;
            int i = id - row * dim;
            int base = row * count * dim + i;
            for (int m = 0; m < count; m++) {
                float v = 0.0f;
                for (int k = 0; k < count; k++) {
                    v += mix.get(m * count + k) * streams.get(base + k * dim);
                }
                next.set(base + m * dim, v + write.get(m) * y.get(id));
            }
            for (int m = 0; m < count; m++) {
                streams.set(base + m * dim, next.get(base + m * dim));
            }
        }
    }

    // ── small projections and conversions ────────────────────────────────────

    // @formatter:off
    /**
     * {@code out[row * outputs + o] = w[o] . x[row]} for F16 weights of {@code cols} columns, a
     * warp per (row, output): the projections too narrow for a 128-column GEMM tile.
     *
     * <p>Grid: {@code rows * outputs * 32} lanes in workgroups of {@link #GROUP}.
     */
    // @formatter:on
    public static void matVecRows(
            KernelContext context,
            FloatArray x,
            HalfFloatArray w,
            FloatArray out,
            IntArray batchInfo,
            int cols,
            int outputs) {
        int warp = context.globalIdx / WARP;
        int lane = context.localIdx & (WARP - 1);
        if (warp < batchInfo.get(1) * outputs) {
            int row = warp / outputs;
            int o = warp - row * outputs;
            int xBase = row * cols;
            int wBase = o * cols;
            float sum = 0.0f;
            for (int c = lane; c < cols; c += WARP) {
                sum += w.get(wBase + c).getFloat32() * x.get(xBase + c);
            }
            float total = GptOssKernels.warpSum(context, sum);
            if (lane == 0) {
                out.set(warp, total);
            }
        }
    }

    /**
     * {@link #matVecRows} for F32 weights: the expert router. A workgroup takes {@link
     * #ROUTER_ROWS} rows by {@link #ROUTER_OUTPUTS} outputs, a warp per output, and stages the
     * rows' inputs in shared memory {@link #ROUTER_CHUNK} columns at a time, so a weight row is
     * read once per eight rows rather than once per row. Each lane sums the columns it takes in the
     * order the warp-per-output form does, so every output is that form's to the bit.
     *
     * <p>Grid: {@code (rows / ROUTER_ROWS) * (outputs / ROUTER_OUTPUTS)} workgroups of {@link
     * #GROUP} lanes. Requires {@code cols % ROUTER_CHUNK == 0} and {@code outputs % ROUTER_OUTPUTS
     * == 0}.
     */
    public static void matVecRowsF32(
            KernelContext context,
            FloatArray x,
            FloatArray w,
            FloatArray out,
            IntArray batchInfo,
            int cols,
            int outputs) {
        int tid = context.localIdx;
        int lane = tid & (WARP - 1);
        int outputTiles = outputs / ROUTER_OUTPUTS;
        int rowTile = context.groupIdx / outputTiles;
        int row0 = rowTile * ROUTER_ROWS;
        int o = (context.groupIdx - rowTile * outputTiles) * ROUTER_OUTPUTS + tid / WARP;
        int active = batchInfo.get(1);
        if (row0 < active) {
            float[] xs = context.allocateFloatLocalArray(ROUTER_ROWS * ROUTER_CHUNK);
            int wBase = o * cols;
            float s0 = 0.0f;
            float s1 = 0.0f;
            float s2 = 0.0f;
            float s3 = 0.0f;
            float s4 = 0.0f;
            float s5 = 0.0f;
            float s6 = 0.0f;
            float s7 = 0.0f;
            for (int base = 0; base < cols; base += ROUTER_CHUNK) {
                // Rows past the active ones stage the last active row; nothing stores them.
                for (int i = tid; i < ROUTER_ROWS * ROUTER_CHUNK; i += GROUP) {
                    int r = i / ROUTER_CHUNK;
                    int row = TornadoMath.min(row0 + r, active - 1);
                    xs[i] = x.get(row * cols + base + i - r * ROUTER_CHUNK);
                }
                context.localBarrier();
                for (int c = lane; c < ROUTER_CHUNK; c += WARP) {
                    float wv = w.get(wBase + base + c);
                    s0 += wv * xs[c];
                    s1 += wv * xs[1 * ROUTER_CHUNK + c];
                    s2 += wv * xs[2 * ROUTER_CHUNK + c];
                    s3 += wv * xs[3 * ROUTER_CHUNK + c];
                    s4 += wv * xs[4 * ROUTER_CHUNK + c];
                    s5 += wv * xs[5 * ROUTER_CHUNK + c];
                    s6 += wv * xs[6 * ROUTER_CHUNK + c];
                    s7 += wv * xs[7 * ROUTER_CHUNK + c];
                }
                context.localBarrier();
            }
            s0 = GptOssKernels.warpSum(context, s0);
            s1 = GptOssKernels.warpSum(context, s1);
            s2 = GptOssKernels.warpSum(context, s2);
            s3 = GptOssKernels.warpSum(context, s3);
            s4 = GptOssKernels.warpSum(context, s4);
            s5 = GptOssKernels.warpSum(context, s5);
            s6 = GptOssKernels.warpSum(context, s6);
            s7 = GptOssKernels.warpSum(context, s7);
            if (lane == 0) {
                if (row0 + 0 < active) {
                    out.set((row0 + 0) * outputs + o, s0);
                }
                if (row0 + 1 < active) {
                    out.set((row0 + 1) * outputs + o, s1);
                }
                if (row0 + 2 < active) {
                    out.set((row0 + 2) * outputs + o, s2);
                }
                if (row0 + 3 < active) {
                    out.set((row0 + 3) * outputs + o, s3);
                }
                if (row0 + 4 < active) {
                    out.set((row0 + 4) * outputs + o, s4);
                }
                if (row0 + 5 < active) {
                    out.set((row0 + 5) * outputs + o, s5);
                }
                if (row0 + 6 < active) {
                    out.set((row0 + 6) * outputs + o, s6);
                }
                if (row0 + 7 < active) {
                    out.set((row0 + 7) * outputs + o, s7);
                }
            }
        }
    }

    /** The active rows of {@code in}, {@code width} values each, narrowed to FP16. */
    public static void toHalfRows(
            KernelContext context,
            FloatArray in,
            HalfFloatArray out,
            IntArray batchInfo,
            int width) {
        int id = context.globalIdx;
        if (id < batchInfo.get(1) * width) {
            out.set(id, new HalfFloat(in.get(id)));
        }
    }

    /** {@code (limit * tanh(x / limit))₊²} of the active rows, stored narrowed to FP16. */
    public static void squaredReluToHalf(
            KernelContext context,
            FloatArray in,
            HalfFloatArray out,
            IntArray batchInfo,
            int width,
            float limit) {
        int id = context.globalIdx;
        if (id < batchInfo.get(1) * width) {
            out.set(id, new HalfFloat(NemochonkKernels.clampedSquaredRelu(in.get(id), limit)));
        }
    }

    // ── gated delta product ──────────────────────────────────────────────────

    // @formatter:off
    /**
     * {@link NemochonkKernels#decayAndBeta} for every active row, a lane per (row, index) over
     * {@code span = max(heads, betas)}: a row's decays are {@code heads} apart, its betas {@code
     * betas} apart.
     */
    // @formatter:on
    public static void decayAndBetaRows(
            KernelContext context,
            FloatArray decay,
            FloatArray dtBias,
            FloatArray a,
            FloatArray beta,
            IntArray batchInfo,
            int heads,
            int betas,
            int span,
            float decayMin,
            int clamp) {
        int id = context.globalIdx;
        if (id < batchInfo.get(1) * span) {
            int row = id / span;
            int i = id - row * span;
            if (i < heads) {
                int e = row * heads + i;
                float z = decay.get(e) + dtBias.get(i);
                float linear = TornadoMath.min(1.0f, TornadoMath.max(0.0f, z - 20.0f) * 1.0e30f);
                float soft = TornadoMath.log(1.0f + TornadoMath.exp(TornadoMath.min(z, 20.0f)));
                float g = (linear * z + (1.0f - linear) * soft) * a.get(i);
                float clamped = TornadoMath.min(TornadoMath.max(g, decayMin), 0.0f);
                float c = clamp;
                decay.set(e, TornadoMath.exp(c * clamped + (1.0f - c) * g));
            }
            if (i < betas) {
                int e = row * betas + i;
                beta.set(e, 1.0f / (1.0f + TornadoMath.exp(-beta.get(e))));
            }
        }
    }

    // @formatter:off
    /**
     * The first {@code heads} heads of {@code headDim} of every active row scaled to unit length,
     * {@code x / sqrt(sum x² + eps)}, rows {@code stride} apart: the delta product's query and keys
     * at the start of each convolved row. A warp per (row, head).
     *
     * <p>Grid: {@code rows * heads * 32} lanes in workgroups of {@link #GROUP}.
     */
    // @formatter:on
    public static void l2NormRows(
            KernelContext context,
            FloatArray values,
            IntArray batchInfo,
            int heads,
            int headDim,
            int stride,
            float eps) {
        int warp = context.globalIdx / WARP;
        int lane = context.localIdx & (WARP - 1);
        if (warp < batchInfo.get(1) * heads) {
            int row = warp / heads;
            int h = warp - row * heads;
            int base = row * stride + h * headDim;
            float ss = 0.0f;
            for (int i = lane; i < headDim; i += WARP) {
                float v = values.get(base + i);
                ss += v * v;
            }
            float inv = 1.0f / TornadoMath.sqrt(warpTotal(context, ss) + eps);
            for (int i = lane; i < headDim; i += WARP) {
                values.set(base + i, values.get(base + i) * inv);
            }
        }
    }

    // @formatter:off
    /**
     * {@link NemochonkKernels#deltaProduct} over every active row of the chunk in order: each row
     * runs every delta-rule update and its read-out, the next row continuing from the state the
     * last one left, so the recurrent state is what single tokens would leave.
     *
     * <p>A head's value columns are independent of each other. Sixteen lanes take one column, eight
     * key rows each ({@code part + 16 m}), and hold them in registers from the first row to the
     * last, storing them back once. The sums over the key rows fold across the sixteen lanes by
     * shuffles, so no row waits on a barrier, and each row's inputs are loaded while the row before
     * it updates.
     *
     * <p>Row {@code r} reads its convolved concatenation at {@code r * channels}, its decays at
     * {@code r * heads}, its betas at {@code r * steps * heads}, and writes its read-out at {@code
     * r * heads * valueDim}.
     *
     * <p>Grid: {@link #scanWorkgroups} workgroups of {@link #SCAN_LANES} lanes. Requires {@code
     * keyDim == SCAN_KEY_DIM}, {@code valueDim % SCAN_COLUMNS == 0} and {@code 1 <= steps <=
     * SCAN_MAX_STEPS}; the updates past {@code steps} change nothing.
     */
    // @formatter:on
    public static void deltaProductScan(
            KernelContext context,
            FloatArray qkv,
            FloatArray decay,
            FloatArray beta,
            FloatArray state,
            FloatArray out,
            IntArray batchInfo,
            int heads,
            int keyDim,
            int valueDim,
            int steps,
            int stateOffset,
            float queryScale) {
        int tid = context.localIdx;
        int lane = tid & 31;
        int part = tid & (SCAN_KEY_LANES - 1);
        int tilesPerHead = valueDim / SCAN_COLUMNS;
        int h = context.groupIdx / tilesPerHead;
        int j = (context.groupIdx - h * tilesPerHead) * SCAN_COLUMNS + tid / SCAN_KEY_LANES;
        if (h < heads && j < valueDim) {
            int keyWidth = heads * keyDim;
            int valueWidth = heads * valueDim;
            int channels = keyWidth * (1 + steps) + steps * valueWidth;
            // An update past the model's last re-reads that one's inputs and is scaled to nothing.
            int step1 = TornadoMath.min(1, steps - 1);
            int step2 = TornadoMath.min(2, steps - 1);
            float use1 = TornadoMath.min(1, steps - 1);
            float use2 = TornadoMath.min(1, TornadoMath.max(0, steps - 2));
            int stateAt = stateOffset + (h * keyDim + part) * valueDim + j;
            int stride = SCAN_KEY_LANES * valueDim;
            float s0 = state.get(stateAt);
            float s1 = state.get(stateAt + 1 * stride);
            float s2 = state.get(stateAt + 2 * stride);
            float s3 = state.get(stateAt + 3 * stride);
            float s4 = state.get(stateAt + 4 * stride);
            float s5 = state.get(stateAt + 5 * stride);
            float s6 = state.get(stateAt + 6 * stride);
            float s7 = state.get(stateAt + 7 * stride);
            int base = 0 * channels;
            int keyAt = base + keyWidth + h * keyDim + part;
            int queryAt = base + h * keyDim + part;
            int valueAt = base + keyWidth * (1 + steps) + h * valueDim + j;
            int betaAt = 0 * steps * heads + h;
            float nDecay = decay.get(0 * heads + h);
            float nq0 = qkv.get(queryAt + 0) * queryScale;
            float nq1 = qkv.get(queryAt + 16) * queryScale;
            float nq2 = qkv.get(queryAt + 32) * queryScale;
            float nq3 = qkv.get(queryAt + 48) * queryScale;
            float nq4 = qkv.get(queryAt + 64) * queryScale;
            float nq5 = qkv.get(queryAt + 80) * queryScale;
            float nq6 = qkv.get(queryAt + 96) * queryScale;
            float nq7 = qkv.get(queryAt + 112) * queryScale;
            float na0 = qkv.get(keyAt + 0);
            float na1 = qkv.get(keyAt + 16);
            float na2 = qkv.get(keyAt + 32);
            float na3 = qkv.get(keyAt + 48);
            float na4 = qkv.get(keyAt + 64);
            float na5 = qkv.get(keyAt + 80);
            float na6 = qkv.get(keyAt + 96);
            float na7 = qkv.get(keyAt + 112);
            float nb0 = qkv.get(keyAt + step1 * keyWidth + 0);
            float nb1 = qkv.get(keyAt + step1 * keyWidth + 16);
            float nb2 = qkv.get(keyAt + step1 * keyWidth + 32);
            float nb3 = qkv.get(keyAt + step1 * keyWidth + 48);
            float nb4 = qkv.get(keyAt + step1 * keyWidth + 64);
            float nb5 = qkv.get(keyAt + step1 * keyWidth + 80);
            float nb6 = qkv.get(keyAt + step1 * keyWidth + 96);
            float nb7 = qkv.get(keyAt + step1 * keyWidth + 112);
            float nc0 = qkv.get(keyAt + step2 * keyWidth + 0);
            float nc1 = qkv.get(keyAt + step2 * keyWidth + 16);
            float nc2 = qkv.get(keyAt + step2 * keyWidth + 32);
            float nc3 = qkv.get(keyAt + step2 * keyWidth + 48);
            float nc4 = qkv.get(keyAt + step2 * keyWidth + 64);
            float nc5 = qkv.get(keyAt + step2 * keyWidth + 80);
            float nc6 = qkv.get(keyAt + step2 * keyWidth + 96);
            float nc7 = qkv.get(keyAt + step2 * keyWidth + 112);
            float nva = qkv.get(valueAt);
            float nvb = qkv.get(valueAt + step1 * valueWidth);
            float nvc = qkv.get(valueAt + step2 * valueWidth);
            float nba = beta.get(betaAt);
            float nbb = beta.get(betaAt + step1 * heads);
            float nbc = beta.get(betaAt + step2 * heads);
            int rows = batchInfo.get(1);
            for (int r = 0; r < rows; r++) {
                // This row's inputs, loaded during the last row; the next row's go out now, so
                // their latency is spent under this row's updates.
                float g = nDecay;
                float q0 = nq0;
                float q1 = nq1;
                float q2 = nq2;
                float q3 = nq3;
                float q4 = nq4;
                float q5 = nq5;
                float q6 = nq6;
                float q7 = nq7;
                float a0 = na0;
                float a1 = na1;
                float a2 = na2;
                float a3 = na3;
                float a4 = na4;
                float a5 = na5;
                float a6 = na6;
                float a7 = na7;
                float b0 = nb0;
                float b1 = nb1;
                float b2 = nb2;
                float b3 = nb3;
                float b4 = nb4;
                float b5 = nb5;
                float b6 = nb6;
                float b7 = nb7;
                float c0 = nc0;
                float c1 = nc1;
                float c2 = nc2;
                float c3 = nc3;
                float c4 = nc4;
                float c5 = nc5;
                float c6 = nc6;
                float c7 = nc7;
                float va = nva;
                float vb = nvb;
                float vc = nvc;
                float ba = nba;
                float bb = nbb;
                float bc = nbc;
                int next = TornadoMath.min(r + 1, rows - 1);
                base = next * channels;
                keyAt = base + keyWidth + h * keyDim + part;
                queryAt = base + h * keyDim + part;
                valueAt = base + keyWidth * (1 + steps) + h * valueDim + j;
                betaAt = next * steps * heads + h;
                nDecay = decay.get(next * heads + h);
                nq0 = qkv.get(queryAt + 0) * queryScale;
                nq1 = qkv.get(queryAt + 16) * queryScale;
                nq2 = qkv.get(queryAt + 32) * queryScale;
                nq3 = qkv.get(queryAt + 48) * queryScale;
                nq4 = qkv.get(queryAt + 64) * queryScale;
                nq5 = qkv.get(queryAt + 80) * queryScale;
                nq6 = qkv.get(queryAt + 96) * queryScale;
                nq7 = qkv.get(queryAt + 112) * queryScale;
                na0 = qkv.get(keyAt + 0);
                na1 = qkv.get(keyAt + 16);
                na2 = qkv.get(keyAt + 32);
                na3 = qkv.get(keyAt + 48);
                na4 = qkv.get(keyAt + 64);
                na5 = qkv.get(keyAt + 80);
                na6 = qkv.get(keyAt + 96);
                na7 = qkv.get(keyAt + 112);
                nb0 = qkv.get(keyAt + step1 * keyWidth + 0);
                nb1 = qkv.get(keyAt + step1 * keyWidth + 16);
                nb2 = qkv.get(keyAt + step1 * keyWidth + 32);
                nb3 = qkv.get(keyAt + step1 * keyWidth + 48);
                nb4 = qkv.get(keyAt + step1 * keyWidth + 64);
                nb5 = qkv.get(keyAt + step1 * keyWidth + 80);
                nb6 = qkv.get(keyAt + step1 * keyWidth + 96);
                nb7 = qkv.get(keyAt + step1 * keyWidth + 112);
                nc0 = qkv.get(keyAt + step2 * keyWidth + 0);
                nc1 = qkv.get(keyAt + step2 * keyWidth + 16);
                nc2 = qkv.get(keyAt + step2 * keyWidth + 32);
                nc3 = qkv.get(keyAt + step2 * keyWidth + 48);
                nc4 = qkv.get(keyAt + step2 * keyWidth + 64);
                nc5 = qkv.get(keyAt + step2 * keyWidth + 80);
                nc6 = qkv.get(keyAt + step2 * keyWidth + 96);
                nc7 = qkv.get(keyAt + step2 * keyWidth + 112);
                nva = qkv.get(valueAt);
                nvb = qkv.get(valueAt + step1 * valueWidth);
                nvc = qkv.get(valueAt + step2 * valueWidth);
                nba = beta.get(betaAt);
                nbb = beta.get(betaAt + step1 * heads);
                nbc = beta.get(betaAt + step2 * heads);
                // The first update decays the state; the later ones do not.
                s0 = s0 * g;
                s1 = s1 * g;
                s2 = s2 * g;
                s3 = s3 * g;
                s4 = s4 * g;
                s5 = s5 * g;
                s6 = s6 * g;
                s7 = s7 * g;
                float correctionA =
                        s0 * a0 + s1 * a1 + s2 * a2 + s3 * a3 + s4 * a4 + s5 * a5 + s6 * a6
                                + s7 * a7;
                correctionA += context.simdShuffle(correctionA, lane ^ 8);
                correctionA += context.simdShuffle(correctionA, lane ^ 4);
                correctionA += context.simdShuffle(correctionA, lane ^ 2);
                correctionA += context.simdShuffle(correctionA, lane ^ 1);
                float deltaA = (va - correctionA) * ba;
                s0 = s0 + a0 * deltaA;
                s1 = s1 + a1 * deltaA;
                s2 = s2 + a2 * deltaA;
                s3 = s3 + a3 * deltaA;
                s4 = s4 + a4 * deltaA;
                s5 = s5 + a5 * deltaA;
                s6 = s6 + a6 * deltaA;
                s7 = s7 + a7 * deltaA;
                float correctionB =
                        s0 * b0 + s1 * b1 + s2 * b2 + s3 * b3 + s4 * b4 + s5 * b5 + s6 * b6
                                + s7 * b7;
                correctionB += context.simdShuffle(correctionB, lane ^ 8);
                correctionB += context.simdShuffle(correctionB, lane ^ 4);
                correctionB += context.simdShuffle(correctionB, lane ^ 2);
                correctionB += context.simdShuffle(correctionB, lane ^ 1);
                float deltaB = (vb - correctionB) * bb * use1;
                s0 = s0 + b0 * deltaB;
                s1 = s1 + b1 * deltaB;
                s2 = s2 + b2 * deltaB;
                s3 = s3 + b3 * deltaB;
                s4 = s4 + b4 * deltaB;
                s5 = s5 + b5 * deltaB;
                s6 = s6 + b6 * deltaB;
                s7 = s7 + b7 * deltaB;
                float correctionC =
                        s0 * c0 + s1 * c1 + s2 * c2 + s3 * c3 + s4 * c4 + s5 * c5 + s6 * c6
                                + s7 * c7;
                correctionC += context.simdShuffle(correctionC, lane ^ 8);
                correctionC += context.simdShuffle(correctionC, lane ^ 4);
                correctionC += context.simdShuffle(correctionC, lane ^ 2);
                correctionC += context.simdShuffle(correctionC, lane ^ 1);
                float deltaC = (vc - correctionC) * bc * use2;
                s0 = s0 + c0 * deltaC;
                s1 = s1 + c1 * deltaC;
                s2 = s2 + c2 * deltaC;
                s3 = s3 + c3 * deltaC;
                s4 = s4 + c4 * deltaC;
                s5 = s5 + c5 * deltaC;
                s6 = s6 + c6 * deltaC;
                s7 = s7 + c7 * deltaC;
                float o =
                        s0 * q0 + s1 * q1 + s2 * q2 + s3 * q3 + s4 * q4 + s5 * q5 + s6 * q6
                                + s7 * q7;
                o += context.simdShuffle(o, lane ^ 8);
                o += context.simdShuffle(o, lane ^ 4);
                o += context.simdShuffle(o, lane ^ 2);
                o += context.simdShuffle(o, lane ^ 1);
                if (part == 0) {
                    out.set(r * valueWidth + h * valueDim + j, o);
                }
            }
            state.set(stateAt, s0);
            state.set(stateAt + 1 * stride, s1);
            state.set(stateAt + 2 * stride, s2);
            state.set(stateAt + 3 * stride, s3);
            state.set(stateAt + 4 * stride, s4);
            state.set(stateAt + 5 * stride, s5);
            state.set(stateAt + 6 * stride, s6);
            state.set(stateAt + 7 * stride, s7);
        }
    }

    // @formatter:off
    /**
     * {@link NemochonkKernels#gateThenNorm} for every active row, a warp per (row, head): {@code
     * values = rms_norm(values * silu(gate)) * weight} per head in place, also stored narrowed to
     * FP16 for the output projection. The weight spans every head.
     *
     * <p>Grid: {@code rows * heads * 32} lanes in workgroups of {@link #GROUP}.
     */
    // @formatter:on
    public static void gateNormRows(
            KernelContext context,
            FloatArray values,
            FloatArray gate,
            FloatArray weight,
            HalfFloatArray outHalf,
            IntArray batchInfo,
            int heads,
            int headDim,
            float eps) {
        int warp = context.globalIdx / WARP;
        int lane = context.localIdx & (WARP - 1);
        if (warp < batchInfo.get(1) * heads) {
            int row = warp / heads;
            int h = warp - row * heads;
            int base = row * heads * headDim + h * headDim;
            float ss = 0.0f;
            for (int i = lane; i < headDim; i += WARP) {
                float z = gate.get(base + i);
                float v = values.get(base + i) * (z / (1.0f + TornadoMath.exp(-z)));
                values.set(base + i, v);
                ss += v * v;
            }
            float inv = 1.0f / TornadoMath.sqrt(warpTotal(context, ss) / headDim + eps);
            for (int i = lane; i < headDim; i += WARP) {
                float y = weight.get(h * headDim + i) * (inv * values.get(base + i));
                values.set(base + i, y);
                outHalf.set(base + i, new HalfFloat(y));
            }
        }
    }

    // ── latent mixture of experts ────────────────────────────────────────────

    // @formatter:off
    /**
     * {@link RoutedExpertKernels#routerTopKSigmoid} for every active row, a workgroup of {@link
     * #GROUP} lanes per row: the top {@code used} of {@code sigmoid(logit) + bias}, weighted by
     * their sigmoids, normalized when {@code normalize} is 1 and scaled. Ties go to the lower
     * expert. A row's logits are {@code experts} apart, its choices {@code used} apart.
     *
     * <p>Grid: {@code rows} workgroups of {@link #GROUP} lanes.
     */
    // @formatter:on
    public static void routerTopKSigmoidRows(
            KernelContext context,
            FloatArray logits,
            FloatArray bias,
            IntArray ids,
            FloatArray weights,
            IntArray batchInfo,
            int experts,
            int used,
            int normalize,
            float scale) {
        int tid = context.localIdx;
        int row = context.groupIdx;
        int live = row < batchInfo.get(1) ? 1 : 0;
        int logitBase = row * experts;
        int choiceBase = row * used;
        float[] select = context.allocateFloatLocalArray(MAX_EXPERTS);
        float[] best = context.allocateFloatLocalArray(GROUP);
        int[] bestIndex = context.allocateIntLocalArray(GROUP);
        for (int e = tid; e < experts; e += GROUP) {
            float p = 1.0f / (1.0f + TornadoMath.exp(-logits.get(logitBase + e)));
            select[e] = p + bias.get(e);
        }
        context.localBarrier();
        for (int k = 0; k < used; k++) {
            float b = Float.NEGATIVE_INFINITY;
            int index = experts;
            for (int e = tid; e < experts; e += GROUP) {
                float s = select[e];
                int better = s > b ? 1 : 0;
                b = better == 1 ? s : b;
                index = better == 1 ? e : index;
            }
            best[tid] = b;
            bestIndex[tid] = index;
            context.localBarrier();
            for (int stride = GROUP / 2; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    float other = best[tid + stride];
                    int otherIndex = bestIndex[tid + stride];
                    int take =
                            other > best[tid] || (other == best[tid] && otherIndex < bestIndex[tid])
                                    ? 1
                                    : 0;
                    best[tid] = take == 1 ? other : best[tid];
                    bestIndex[tid] = take == 1 ? otherIndex : bestIndex[tid];
                }
                context.localBarrier();
            }
            if (tid == 0) {
                int chosen = TornadoMath.min(bestIndex[0], experts - 1);
                if (live == 1) {
                    ids.set(choiceBase + k, chosen);
                    weights.set(
                            choiceBase + k,
                            1.0f / (1.0f + TornadoMath.exp(-logits.get(logitBase + chosen))));
                }
                select[chosen] = Float.NEGATIVE_INFINITY;
            }
            context.localBarrier();
        }
        if (tid == 0 && live == 1) {
            float total = 0.0f;
            for (int k = 0; k < used; k++) {
                total += weights.get(choiceBase + k);
            }
            // A blend rather than a branch: a value merged from an if/else is miscompiled by the
            // CUDA backend.
            float n = normalize;
            float norm = n * (total + 1e-20f) + (1.0f - n);
            for (int k = 0; k < used; k++) {
                weights.set(choiceBase + k, weights.get(choiceBase + k) / norm * scale);
            }
        }
    }

    // @formatter:off
    /**
     * {@link NemochonkKernels#expertsCombineNorm} for every active row, a workgroup of {@link
     * #GROUP} lanes per row: {@code sum[row] = rms_norm(sum_i weights[row][i] *
     * expertOut[position[row * used + i]]) * norm}, the outputs added in selection order, also
     * stored narrowed to FP16 for the latent up projection. {@code position} is the expert-sorted
     * row of each assignment, as {@code Qwen35MoeBatchKernels.groupByExpert} writes it.
     *
     * <p>Grid: {@code rows} workgroups of {@link #GROUP} lanes.
     */
    // @formatter:on
    public static void combineNormRows(
            KernelContext context,
            FloatArray expertOut,
            IntArray position,
            FloatArray weights,
            FloatArray norm,
            FloatArray sum,
            HalfFloatArray sumHalf,
            IntArray batchInfo,
            int latentDim,
            int used,
            float eps) {
        float[] reduce = context.allocateFloatLocalArray(GROUP);
        int row = context.groupIdx;
        int live = row < batchInfo.get(1) ? 1 : 0;
        int base = row * latentDim;
        float ss = 0.0f;
        if (live == 1) {
            for (int c = context.localIdx; c < latentDim; c += GROUP) {
                float v = 0.0f;
                for (int i = 0; i < used; i++) {
                    int a = row * used + i;
                    v += weights.get(a) * expertOut.get(position.get(a) * latentDim + c);
                }
                sum.set(base + c, v);
                ss += v * v;
            }
        }
        float total = NemochonkKernels.groupSum(context, reduce, ss);
        if (live == 1) {
            float inv = 1.0f / TornadoMath.sqrt(total / latentDim + eps);
            for (int c = context.localIdx; c < latentDim; c += GROUP) {
                float y = norm.get(c) * (inv * sum.get(base + c));
                sum.set(base + c, y);
                sumHalf.set(base + c, new HalfFloat(y));
            }
        }
    }

    /** {@code x += delta} over the active rows, {@code width} values each. */
    public static void addRows(
            KernelContext context, FloatArray x, FloatArray delta, IntArray batchInfo, int width) {
        int id = context.globalIdx;
        if (id < batchInfo.get(1) * width) {
            x.set(id, x.get(id) + delta.get(id));
        }
    }
}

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
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

// @formatter:off
/**
 * The kernels only {@code nemochonk} needs: its residual streams, its gated delta product with
 * several rectangular delta-rule updates a token, its clamped squared ReLU and its latent mixture
 * of MXFP4 experts. Each computes what the host reference in {@code NemochonkForward} computes, in
 * the same order where the order is observable.
 *
 * <p>A value chosen between two computations is blended arithmetically rather than merged from an
 * if/else, which the CUDA backend miscompiles.
 */
// @formatter:on
public final class NemochonkKernels {

    /** The lanes of every single-workgroup reduction here. */
    public static final int GROUP = 256;

    /** The state columns one {@link #deltaProduct} workgroup takes. */
    public static final int DELTA_COLUMNS = 32;

    /** The chunks {@link #deltaProduct} splits each state column's rows into. */
    public static final int DELTA_CHUNKS = 8;

    /** The widest expert hidden vector {@link #expertsDown} stages, padded one float per 32. */
    public static final int MAX_EXPERT_HIDDEN = 4096;

    static final int STAGED_HIDDEN = MAX_EXPERT_HIDDEN + MAX_EXPERT_HIDDEN / 32;

    /** The widest latent vector {@link #expertsUp} stages, padded one float per 32. */
    public static final int MAX_EXPERT_LATENT = 1024;

    static final int STAGED_LATENT = MAX_EXPERT_LATENT + MAX_EXPERT_LATENT / 32;

    private static final int WARP = GptOssKernels.WARP;

    /** Expert rows a workgroup of {@link #GROUP} lanes computes: a warp per row. */
    public static final int EXPERT_ROWS = GROUP / WARP;

    private NemochonkKernels() {}

    /** The sum of every lane's {@code value}, in a workgroup of {@link #GROUP} lanes. */
    static float groupSum(KernelContext context, float[] reduce, float value) {
        int tid = context.localIdx;
        reduce[tid] = value;
        context.localBarrier();
        for (int stride = GROUP / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                reduce[tid] += reduce[tid + stride];
            }
            context.localBarrier();
        }
        float total = reduce[0];
        context.localBarrier();
        return total;
    }

    // @formatter:off
    /**
     * A sub-layer's input: {@code out = rms_norm(sum_s weights[s] * streams[s]) * norm}, by one
     * workgroup of {@link #GROUP} lanes, each owning every {@code GROUP}-th position.
     */
    // @formatter:on
    public static void streamRead(
            KernelContext context,
            FloatArray streams,
            FloatArray weights,
            FloatArray norm,
            FloatArray out,
            int dim,
            int count,
            float eps) {
        float[] reduce = context.allocateFloatLocalArray(GROUP);
        float ss = 0.0f;
        for (int i = context.localIdx; i < dim; i += GROUP) {
            float v = 0.0f;
            for (int s = 0; s < count; s++) {
                v += weights.get(s) * streams.get(s * dim + i);
            }
            out.set(i, v);
            ss += v * v;
        }
        float total = groupSum(context, reduce, ss);
        float inv = 1.0f / TornadoMath.sqrt(total / dim + eps);
        for (int i = context.localIdx; i < dim; i += GROUP) {
            out.set(i, norm.get(i) * (inv * out.get(i)));
        }
    }

    /** {@code out = sum_s weights[s] * streams[s]}, a lane per position: the head's read. */
    public static void streamSum(
            KernelContext context,
            FloatArray streams,
            FloatArray weights,
            FloatArray out,
            int dim,
            int count) {
        int i = context.globalIdx;
        if (i < dim) {
            float v = 0.0f;
            for (int s = 0; s < count; s++) {
                v += weights.get(s) * streams.get(s * dim + i);
            }
            out.set(i, v);
        }
    }

    // @formatter:off
    /**
     * A sub-layer's output into the streams: {@code streams[m] = sum_k mix[m * count + k] *
     * streams[k] + write[m] * y}, a lane per position. The lane forms every stream's new value in
     * {@code next} before it overwrites any, so no stream reads a value already replaced.
     */
    // @formatter:on
    public static void streamWrite(
            KernelContext context,
            FloatArray streams,
            FloatArray next,
            FloatArray mix,
            FloatArray write,
            FloatArray y,
            int dim,
            int count) {
        int i = context.globalIdx;
        if (i < dim) {
            for (int m = 0; m < count; m++) {
                float v = 0.0f;
                for (int k = 0; k < count; k++) {
                    v += mix.get(m * count + k) * streams.get(k * dim + i);
                }
                next.set(m * dim + i, v + write.get(m) * y.get(i));
            }
            for (int m = 0; m < count; m++) {
                streams.set(m * dim + i, next.get(m * dim + i));
            }
        }
    }

    // @formatter:off
    /**
     * {@code out[outOffset + r] = w[r] . x} for {@code rows} rows of {@code cols} F16 weights, a
     * workgroup of {@code localSize} lanes per row: the shared row-major product, landing at an
     * offset so several projections can fill one concatenation.
     */
    // @formatter:on
    public static void matVec(
            KernelContext context,
            FloatArray x,
            FloatArray out,
            HalfFloatArray w,
            int cols,
            int rows,
            int outOffset,
            int localSize) {
        int row = context.groupIdx;
        if (row < rows) {
            float sum =
                    TransformerComputeKernelsLayered.matrixVectorRowMajorOptimized(
                            context, localSize, x, w, cols);
            if (context.localIdx == 0) {
                out.set(outOffset + row, sum);
            }
        }
    }

    /** {@code (limit * tanh(x / limit))₊²} in place, a lane per element. */
    public static void squaredRelu(KernelContext context, FloatArray values, int n, float limit) {
        int i = context.globalIdx;
        if (i < n) {
            values.set(i, clampedSquaredRelu(values.get(i), limit));
        }
    }

    static float clampedSquaredRelu(float x, float limit) {
        float r = TornadoMath.max(limit * TornadoMath.tanh(x / limit), 0.0f);
        return r * r;
    }

    // @formatter:off
    /**
     * The delta product's per-head decay and per-step write strengths, in place: {@code decay[h] =
     * exp(softplus(decay[h] + dtBias[h]) * a[h])}, its log clamped to {@code [decayMin, 0]} when
     * {@code clamp} is 1, and {@code beta[i] = sigmoid(beta[i])} for every step's heads. {@code
     * softplus(z)} is {@code z} above 20.
     */
    // @formatter:on
    public static void decayAndBeta(
            KernelContext context,
            FloatArray decay,
            FloatArray dtBias,
            FloatArray a,
            FloatArray beta,
            int heads,
            int betas,
            float decayMin,
            int clamp) {
        int i = context.globalIdx;
        if (i < heads) {
            float z = decay.get(i) + dtBias.get(i);
            float linear = TornadoMath.min(1.0f, TornadoMath.max(0.0f, z - 20.0f) * 1.0e30f);
            float soft = TornadoMath.log(1.0f + TornadoMath.exp(TornadoMath.min(z, 20.0f)));
            float g = (linear * z + (1.0f - linear) * soft) * a.get(i);
            float clamped = TornadoMath.min(TornadoMath.max(g, decayMin), 0.0f);
            float c = clamp;
            decay.set(i, TornadoMath.exp(c * clamped + (1.0f - c) * g));
        }
        if (i < betas) {
            beta.set(i, 1.0f / (1.0f + TornadoMath.exp(-beta.get(i))));
        }
    }

    // @formatter:off
    /**
     * Every delta-rule update of one token, over each head's {@code keyDim × valueDim} state {@code
     * S}, key channel {@code i} as the row. Step {@code t} reads its keys, values and betas from
     * the convolved concatenation {@code [q | k_0..k_{steps-1} | v_0..v_{steps-1}]}: {@code S *=
     * g}, {@code d = (v[j] - sum_i S[i][j] k[i]) * beta}, {@code S[i][j] += k[i] d}, where {@code
     * g} is the head's decay on the first step and one after it. The read-out {@code out[j] = sum_i
     * S[i][j] q[i] * queryScale} is taken after the last step, as the host's zero-query steps leave
     * it.
     *
     * <p>A state column's update reads only its own column, so a workgroup runs every step for
     * {@link #DELTA_COLUMNS} columns of one head, each column's rows split into {@link
     * #DELTA_CHUNKS} chunks, a lane per (chunk, column). A lane reads back only the rows it wrote.
     *
     * <p>Grid: {@code heads * ceil(valueDim / DELTA_COLUMNS)} workgroups of {@code DELTA_COLUMNS *
     * DELTA_CHUNKS} lanes.
     */
    // @formatter:on
    public static void deltaProduct(
            KernelContext context,
            FloatArray qkv,
            FloatArray decay,
            FloatArray beta,
            FloatArray state,
            FloatArray out,
            int heads,
            int keyDim,
            int valueDim,
            int steps,
            int stateOffset,
            float queryScale) {
        int tid = context.localIdx;
        int column = tid % DELTA_COLUMNS;
        int chunk = tid / DELTA_COLUMNS;
        int tiles = (valueDim + DELTA_COLUMNS - 1) / DELTA_COLUMNS;
        int h = context.groupIdx / tiles;
        int j = (context.groupIdx - h * tiles) * DELTA_COLUMNS + column;
        float[] sums = context.allocateFloatLocalArray(DELTA_COLUMNS * DELTA_CHUNKS);
        int rows = (keyDim + DELTA_CHUNKS - 1) / DELTA_CHUNKS;
        int start = chunk * rows;
        int end = TornadoMath.min(keyDim, start + rows);
        int keyWidth = heads * keyDim;
        int valueWidth = heads * valueDim;
        int stateBase = stateOffset + h * keyDim * valueDim + j;
        int active =
                TornadoMath.min(1, TornadoMath.max(0, heads - h))
                        * TornadoMath.min(1, TornadoMath.max(0, valueDim - j));
        for (int t = 0; t < steps; t++) {
            int keyBase = keyWidth + t * keyWidth + h * keyDim;
            int valueBase = keyWidth * (1 + steps) + t * valueWidth + h * valueDim;
            float first = 1 - TornadoMath.min(1, t);
            float g = first * decay.get(TornadoMath.min(h, heads - 1)) + (1.0f - first);
            float correction = 0.0f;
            if (active == 1) {
                for (int i = start; i < end; i++) {
                    correction += state.get(stateBase + i * valueDim) * g * qkv.get(keyBase + i);
                }
            }
            sums[tid] = correction;
            context.localBarrier();
            float total = 0.0f;
            for (int c = 0; c < DELTA_CHUNKS; c++) {
                total += sums[c * DELTA_COLUMNS + column];
            }
            context.localBarrier();
            if (active == 1) {
                float delta = (qkv.get(valueBase + j) - total) * beta.get(t * heads + h);
                for (int i = start; i < end; i++) {
                    int e = stateBase + i * valueDim;
                    state.set(e, state.get(e) * g + qkv.get(keyBase + i) * delta);
                }
            }
        }
        float o = 0.0f;
        if (active == 1) {
            int queryBase = h * keyDim;
            for (int i = start; i < end; i++) {
                o += state.get(stateBase + i * valueDim) * (qkv.get(queryBase + i) * queryScale);
            }
        }
        sums[tid] = o;
        context.localBarrier();
        int writer = active * (1 - TornadoMath.min(1, chunk));
        if (writer == 1) {
            float result = 0.0f;
            for (int c = 0; c < DELTA_CHUNKS; c++) {
                result += sums[c * DELTA_COLUMNS + column];
            }
            out.set(h * valueDim + j, result);
        }
    }

    // @formatter:off
    /**
     * {@code values = rms_norm(values * silu(gate)) * weight} per head, in place, a workgroup of
     * {@link #GROUP} lanes per head: the gate first and the norm after, the Mamba2 order. The
     * weight spans every head.
     */
    // @formatter:on
    public static void gateThenNorm(
            KernelContext context,
            FloatArray values,
            FloatArray gate,
            FloatArray weight,
            int heads,
            int headDim,
            float eps) {
        int h = context.groupIdx;
        float[] reduce = context.allocateFloatLocalArray(GROUP);
        float ss = 0.0f;
        if (h < heads) {
            for (int i = context.localIdx; i < headDim; i += GROUP) {
                int e = h * headDim + i;
                float z = gate.get(e);
                float v = values.get(e) * (z / (1.0f + TornadoMath.exp(-z)));
                values.set(e, v);
                ss += v * v;
            }
        }
        float total = groupSum(context, reduce, ss);
        if (h < heads) {
            float inv = 1.0f / TornadoMath.sqrt(total / headDim + eps);
            for (int i = context.localIdx; i < headDim; i += GROUP) {
                int e = h * headDim + i;
                values.set(e, weight.get(e) * (inv * values.get(e)));
            }
        }
    }

    // @formatter:off
    /**
     * Every selected expert's up rows through the clamped squared ReLU, {@code hidden[slot *
     * hiddenDim + r]}, from MXFP4 experts read as ints, a warp per row. The latent input and the
     * nibble table are staged in shared memory once per workgroup.
     *
     * <p>Grid: {@code ceil(used * hiddenDim / EXPERT_ROWS)} workgroups of {@link #GROUP} lanes.
     */
    // @formatter:on
    public static void expertsUp(
            KernelContext context,
            FloatArray latent,
            IntArray selected,
            IntArray up,
            FloatArray hidden,
            int latentDim,
            int hiddenDim,
            int used,
            float limit) {
        float[] xs = context.allocateFloatLocalArray(STAGED_LATENT);
        float[] lut = context.allocateFloatLocalArray(16);
        GptOssKernels.stageLut(context, lut);
        GptOssKernels.stage(context, xs, latent, 0, latentDim);
        int lane = context.localIdx & (WARP - 1);
        int row = context.groupIdx * EXPERT_ROWS + context.localIdx / WARP;
        if (row < used * hiddenDim) {
            int slot = row / hiddenDim;
            int wrow = selected.get(slot) * hiddenDim + row - slot * hiddenDim;
            float u =
                    GptOssKernels.warpSum(
                            context, GptOssKernels.mxfp4IntDot(up, wrow, lut, xs, latentDim, lane));
            if (lane == 0) {
                hidden.set(row, clampedSquaredRelu(u, limit));
            }
        }
    }

    // @formatter:off
    /**
     * Every selected expert's down rows, unweighted, {@code out[slot * latentDim + r]}, from MXFP4
     * experts read as ints, a warp per row. A workgroup's rows belong to one slot, whose hidden
     * vector it stages. Requires {@code latentDim % EXPERT_ROWS == 0}.
     *
     * <p>Grid: {@code used * latentDim / EXPERT_ROWS} workgroups of {@link #GROUP} lanes.
     */
    // @formatter:on
    public static void expertsDown(
            KernelContext context,
            FloatArray hidden,
            IntArray selected,
            IntArray down,
            FloatArray out,
            int latentDim,
            int hiddenDim,
            int used) {
        float[] xs = context.allocateFloatLocalArray(STAGED_HIDDEN);
        float[] lut = context.allocateFloatLocalArray(16);
        int first = context.groupIdx * EXPERT_ROWS;
        int slot = TornadoMath.min(first / latentDim, used - 1);
        GptOssKernels.stageLut(context, lut);
        GptOssKernels.stage(context, xs, hidden, slot * hiddenDim, hiddenDim);
        int lane = context.localIdx & (WARP - 1);
        int row = first + context.localIdx / WARP;
        if (row < used * latentDim) {
            int wrow = selected.get(slot) * latentDim + row - slot * latentDim;
            float d =
                    GptOssKernels.warpSum(
                            context,
                            GptOssKernels.mxfp4IntDot(down, wrow, lut, xs, hiddenDim, lane));
            if (lane == 0) {
                out.set(row, d);
            }
        }
    }

    // @formatter:off
    /**
     * The routed experts' sum, normalized: {@code sum = rms_norm(sum_i weights[i] * expertOut[i]) *
     * norm}, the outputs added in selection order, by one workgroup of {@link #GROUP} lanes. The
     * weights already carry the routing scale.
     */
    // @formatter:on
    public static void expertsCombineNorm(
            KernelContext context,
            FloatArray expertOut,
            FloatArray weights,
            FloatArray norm,
            FloatArray sum,
            int latentDim,
            int used,
            float eps) {
        float[] reduce = context.allocateFloatLocalArray(GROUP);
        float ss = 0.0f;
        for (int c = context.localIdx; c < latentDim; c += GROUP) {
            float v = 0.0f;
            for (int i = 0; i < used; i++) {
                v += weights.get(i) * expertOut.get(i * latentDim + c);
            }
            sum.set(c, v);
            ss += v * v;
        }
        float total = groupSum(context, reduce, ss);
        float inv = 1.0f / TornadoMath.sqrt(total / latentDim + eps);
        for (int c = context.localIdx; c < latentDim; c += GROUP) {
            sum.set(c, norm.get(c) * (inv * sum.get(c)));
        }
    }
}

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
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;
import uk.ac.manchester.tornado.api.types.vectors.Float4;

// @formatter:off
/**
 * Device kernels of {@code qwen4exp} that the {@code qwen35} layers do not already have: the
 * hyper-connection mixer and combine, the PLE module, the logistic-gated delta-net readout, and the
 * IQ4_XS expert projections. Each mirrors the host step in {@code Qwen4ExpForward} it is named
 * after.
 *
 * <p>The hyper-connection residual is {@code hc} streams of {@code dim}, stream-major; a chunk
 * holds one such residual per row. The batched kernels read the chunk's active row count from
 * {@code batchInfo[1]} and leave padding rows alone.
 *
 * <p>The projections here are small (a hyper-connection's low-rank down and up, its injection
 * logits, the PLE key and value) and are written for clarity: a workgroup per output row, its lanes
 * striding the input. The batched form decodes each weight once for a tile of {@link #ROWS} rows.
 */
// @formatter:on
public final class Qwen4ExpKernels {

    /** Prompt rows one batched projection workgroup covers. */
    public static final int ROWS = 8;

    private static final int Q8_0_BLOCK_BYTES = 34;
    private static final int Q6_K_BLOCK_BYTES = 210;
    private static final int IQ4_XS_BLOCK_BYTES = 136;

    private Qwen4ExpKernels() {}

    private static float logistic(float v) {
        return 1.0f / (1.0f + TornadoMath.exp(-v));
    }

    // ---- weight decoding -----------------------------------------------------------------------

    private static float q8_0(ByteArray w, int row, int n, int k) {
        int block = row * (n / 32) + k / 32;
        int offset = block * Q8_0_BLOCK_BYTES;
        return w.getHalfFloat(offset).getFloat32() * w.get(offset + 2 + (k & 31));
    }

    private static float q6_K(ByteArray w, int row, int n, int k) {
        int block = row * (n / 256) + k / 256;
        return TransformerComputeKernelsQ6_K.decode(w, block * Q6_K_BLOCK_BYTES, k & 255);
    }

    private static float iq4_XS(ByteArray w, int row, int n, int k) {
        int block = row * (n / 256) + k / 256;
        return TransformerComputeKernelsIQ4_XS.decode(w, block * IQ4_XS_BLOCK_BYTES, k & 255);
    }

    /** Reduces {@code sums[0..localSize)} into {@code sums[0]}; every lane returns it. */
    private static float reduce(KernelContext context, float[] sums, int localSize) {
        int localId = context.localIdx;
        context.localBarrier();
        for (int stride = localSize / 2; stride > 0; stride >>= 1) {
            if (localId < stride) {
                sums[localId] += sums[localId + stride];
            }
            context.localBarrier();
        }
        return sums[0];
    }

    // ---- single-token projections ----------------------------------------------------------
    // A workgroup per row for long rows; a warp per row (matVecF16Warp and the shared
    // matrixVector*Warp kernels) for short ones, where a workgroup would leave lanes idle.

    /**
     * {@code scale · (quants . x)} over the eight weights {@code quarter..quarter+8} of the Q8_0
     * block at byte {@code at}, against {@code x[xAt + quarter ..]}: one lane's share when four
     * lanes split a block, as {@link #matVecQ8_0} does.
     */
    private static float quarterDotQ8_0(ByteArray w, int at, FloatArray x, int xAt, int quarter) {
        float scale = w.getHalfFloat(at).getFloat32();
        // Blocks are 34 bytes, so their quants are only two-byte aligned.
        int q = at + 2 + quarter;
        int p0 = w.getHalfFloat(q).getHalfFloatValue();
        int p1 = w.getHalfFloat(q + 2).getHalfFloatValue();
        int p2 = w.getHalfFloat(q + 4).getHalfFloatValue();
        int p3 = w.getHalfFloat(q + 6).getHalfFloatValue();
        Float4 lo = x.getFloat4(xAt + quarter);
        Float4 hi = x.getFloat4(xAt + quarter + 4);
        float dot =
                ((p0 << 24) >> 24) * lo.getX()
                        + ((p0 << 16) >> 24) * lo.getY()
                        + ((p1 << 24) >> 24) * lo.getZ()
                        + ((p1 << 16) >> 24) * lo.getW()
                        + ((p2 << 24) >> 24) * hi.getX()
                        + ((p2 << 16) >> 24) * hi.getY()
                        + ((p3 << 24) >> 24) * hi.getZ()
                        + ((p3 << 16) >> 24) * hi.getW();
        return scale * dot;
    }

    /**
     * A warp's lane-partial dot of the Q8_0 row at byte {@code rowAt} ({@code blocks} blocks) with
     * {@code x}: four lanes to a block, so a warp step covers eight consecutive blocks.
     */
    private static float warpRowDotQ8_0(
            ByteArray w, int rowAt, FloatArray x, int blocks, int lane) {
        int quarter = (lane & 3) << 3;
        float partial = 0.0f;
        for (int b = lane >> 2; b < blocks; b += 8) {
            partial += quarterDotQ8_0(w, rowAt + b * Q8_0_BLOCK_BYTES, x, b * 32, quarter);
        }
        return partial;
    }

    /** The sum of {@code v} over a warp, in lane 0. */
    private static float warpSum(KernelContext context, float v) {
        v += context.simdShuffleDown(v, 16);
        v += context.simdShuffleDown(v, 8);
        v += context.simdShuffleDown(v, 4);
        v += context.simdShuffleDown(v, 2);
        v += context.simdShuffleDown(v, 1);
        return v;
    }

    /**
     * {@code out = w . x} over a Q8_0 {@code [rows, n]} tensor, a warp per row and {@code
     * Gemma4Kernels.WARP_ROWS_PER_GROUP} rows per workgroup, four lanes to a block ({@link
     * #warpRowDotQ8_0}): a row of up to eight blocks is one warp step. Example: Qwen4-35B-A3B's
     * hyper-connection up projections, 8192 rows over {@code n = 256}. Worker: as {@code
     * Gemma4Kernels.matrixVectorQ8_0Warp}.
     */
    public static void matVecQ8_0WarpQuarter(
            KernelContext context, FloatArray x, FloatArray out, ByteArray w, int n, int rows) {
        int lane = context.localIdx & 31;
        int row = context.groupIdx * Gemma4Kernels.WARP_ROWS_PER_GROUP + (context.localIdx >> 5);
        if (row < rows) {
            int blocks = n / 32;
            float sum =
                    warpSum(
                            context,
                            warpRowDotQ8_0(w, row * blocks * Q8_0_BLOCK_BYTES, x, blocks, lane));
            if (lane == 0) {
                out.set(row, sum);
            }
        }
    }

    /**
     * {@code outA = wA . x} and {@code outB = wB . x} in one dispatch, over Q8_0 tensors of {@code
     * dA} and {@code dB} rows of the same {@code n}, a workgroup per row as {@link #matVecQ8_0}.
     * For the hyper-connection down and inject projections, which read the same normed residual:
     * the inject's four rows would otherwise be a dispatch of their own. Worker: {@code dA + dB}
     * workgroups of {@code localSize} lanes.
     */
    public static void matVecQ8_0Pair(
            KernelContext context,
            FloatArray x,
            FloatArray outA,
            ByteArray wA,
            int dA,
            FloatArray outB,
            ByteArray wB,
            int dB,
            int n,
            int localSize) {
        int r = context.groupIdx;
        if (r >= dA + dB) {
            return;
        }
        float[] sums = context.allocateFloatLocalArray(32);
        int blocks = n / 32;
        int quarter = (context.localIdx & 3) << 3;
        float partial = 0.0f;
        if (r < dA) {
            int rowAt = r * blocks * Q8_0_BLOCK_BYTES;
            for (int b = context.localIdx >> 2; b < blocks; b += localSize >> 2) {
                partial += quarterDotQ8_0(wA, rowAt + b * Q8_0_BLOCK_BYTES, x, b * 32, quarter);
            }
        } else {
            int rowAt = (r - dA) * blocks * Q8_0_BLOCK_BYTES;
            for (int b = context.localIdx >> 2; b < blocks; b += localSize >> 2) {
                partial += quarterDotQ8_0(wB, rowAt + b * Q8_0_BLOCK_BYTES, x, b * 32, quarter);
            }
        }
        partial = warpSum(context, partial);
        if ((context.localIdx & 31) == 0) {
            sums[context.localIdx >> 5] = partial;
        }
        context.localBarrier();
        if (context.localIdx == 0) {
            float total = 0.0f;
            for (int i = 0; i < localSize >> 5; i++) {
                total += sums[i];
            }
            if (r < dA) {
                outA.set(r, total);
            } else {
                outB.set(r - dA, total);
            }
        }
    }

    /**
     * {@code out[r] = w[r] . x}, Q8_0, a workgroup per row.
     *
     * <p>Four lanes share each 34-byte block, eight weights a lane, so a warp step covers eight
     * consecutive blocks: its weight loads are one contiguous run of the row and its activation
     * loads two {@code Float4} each, rather than a byte and a scale load per weight. The lanes'
     * sums meet in a shuffle tree and then across the warps in shared memory. {@code localSize} is
     * a whole number of warps.
     */
    public static void matVecQ8_0(
            KernelContext context,
            FloatArray x,
            FloatArray out,
            ByteArray w,
            int n,
            int d,
            int localSize) {
        int r = context.groupIdx;
        if (r >= d) {
            return;
        }
        float[] sums = context.allocateFloatLocalArray(32);
        int blocks = n / 32;
        int rowAt = r * blocks * Q8_0_BLOCK_BYTES;
        int quarter = (context.localIdx & 3) << 3;
        float partial = 0.0f;
        for (int b = context.localIdx >> 2; b < blocks; b += localSize >> 2) {
            int at = rowAt + b * Q8_0_BLOCK_BYTES;
            float scale = w.getHalfFloat(at).getFloat32();
            // Blocks are 34 bytes, so their quants are only two-byte aligned.
            int q = at + 2 + quarter;
            int p0 = w.getHalfFloat(q).getHalfFloatValue();
            int p1 = w.getHalfFloat(q + 2).getHalfFloatValue();
            int p2 = w.getHalfFloat(q + 4).getHalfFloatValue();
            int p3 = w.getHalfFloat(q + 6).getHalfFloatValue();
            Float4 lo = x.getFloat4(b * 32 + quarter);
            Float4 hi = x.getFloat4(b * 32 + quarter + 4);
            float dot =
                    ((p0 << 24) >> 24) * lo.getX()
                            + ((p0 << 16) >> 24) * lo.getY()
                            + ((p1 << 24) >> 24) * lo.getZ()
                            + ((p1 << 16) >> 24) * lo.getW()
                            + ((p2 << 24) >> 24) * hi.getX()
                            + ((p2 << 16) >> 24) * hi.getY()
                            + ((p3 << 24) >> 24) * hi.getZ()
                            + ((p3 << 16) >> 24) * hi.getW();
            partial += scale * dot;
        }
        partial += context.simdShuffleDown(partial, 16);
        partial += context.simdShuffleDown(partial, 8);
        partial += context.simdShuffleDown(partial, 4);
        partial += context.simdShuffleDown(partial, 2);
        partial += context.simdShuffleDown(partial, 1);
        if ((context.localIdx & 31) == 0) {
            sums[context.localIdx >> 5] = partial;
        }
        context.localBarrier();
        if (context.localIdx == 0) {
            float total = 0.0f;
            for (int i = 0; i < localSize >> 5; i++) {
                total += sums[i];
            }
            out.set(r, total);
        }
    }

    /** {@code out[r] = w[r] . x}, Q6_K. */
    public static void matVecQ6_K(
            KernelContext context,
            FloatArray x,
            FloatArray out,
            ByteArray w,
            int n,
            int d,
            int localSize) {
        int r = context.groupIdx;
        if (r >= d) {
            return;
        }
        float[] sums = context.allocateFloatLocalArray(localSize);
        float partial = 0.0f;
        for (int k = context.localIdx; k < n; k += localSize) {
            partial += q6_K(w, r, n, k) * x.get(k);
        }
        sums[context.localIdx] = partial;
        float total = reduce(context, sums, localSize);
        if (context.localIdx == 0) {
            out.set(r, total);
        }
    }

    /** {@code out[r] = w[r] . x}, F16. */
    public static void matVecF16(
            KernelContext context,
            FloatArray x,
            FloatArray out,
            HalfFloatArray w,
            int n,
            int d,
            int localSize) {
        int r = context.groupIdx;
        if (r >= d) {
            return;
        }
        float[] sums = context.allocateFloatLocalArray(localSize);
        float partial = 0.0f;
        int base = r * n;
        for (int k = context.localIdx; k < n; k += localSize) {
            partial += w.get(base + k).getFloat32() * x.get(k);
        }
        sums[context.localIdx] = partial;
        float total = reduce(context, sums, localSize);
        if (context.localIdx == 0) {
            out.set(r, total);
        }
    }

    /**
     * {@code out[r] = w[r] . x}, F16, a warp per row and {@code Gemma4Kernels.WARP_ROWS_PER_GROUP}
     * rows per workgroup: lane {@code l} takes elements {@code l, l + 32, ...}, so each step is one
     * coalesced 64-byte read; a shuffle tree sums the lanes.
     */
    public static void matVecF16Warp(
            KernelContext context, FloatArray x, FloatArray out, HalfFloatArray w, int n, int d) {
        int warp = context.localIdx >> 5;
        int lane = context.localIdx & 31;
        int r = context.groupIdx * Gemma4Kernels.WARP_ROWS_PER_GROUP + warp;
        if (r >= d) {
            return;
        }
        int base = r * n;
        float sum = 0.0f;
        for (int k = lane; k < n; k += 32) {
            sum += w.get(base + k).getFloat32() * x.get(k);
        }
        sum += context.simdShuffleDown(sum, 16);
        sum += context.simdShuffleDown(sum, 8);
        sum += context.simdShuffleDown(sum, 4);
        sum += context.simdShuffleDown(sum, 2);
        sum += context.simdShuffleDown(sum, 1);
        if (lane == 0) {
            out.set(r, sum);
        }
    }

    // ---- batched projections: a workgroup per (output row, tile of ROWS prompt rows) ----------

    private static void storeTile(
            KernelContext context,
            float[] sums,
            float[] acc,
            FloatArray outB,
            int r,
            int d,
            int firstRow,
            int active,
            int localSize) {
        int localId = context.localIdx;
        for (int t = 0; t < ROWS; t++) {
            sums[t * localSize + localId] = acc[t];
        }
        context.localBarrier();
        for (int stride = localSize / 2; stride > 0; stride >>= 1) {
            if (localId < stride) {
                for (int t = 0; t < ROWS; t++) {
                    sums[t * localSize + localId] += sums[t * localSize + localId + stride];
                }
            }
            context.localBarrier();
        }
        if (localId == 0) {
            for (int t = 0; t < ROWS; t++) {
                int b = firstRow + t;
                if (b < active) {
                    outB.set(b * d + r, sums[t * localSize]);
                }
            }
        }
    }

    /** {@code outB[b][r] = w[r] . xB[b]} for a tile of rows, Q8_0. Grid: {@code d * tiles}. */
    public static void matVecBatchQ8_0(
            KernelContext context,
            FloatArray xB,
            FloatArray outB,
            ByteArray w,
            int n,
            int d,
            IntArray batchInfo,
            int localSize) {
        int r = context.groupIdx % d;
        int firstRow = (context.groupIdx / d) * ROWS;
        int active = batchInfo.get(1);
        if (firstRow >= active) {
            return;
        }
        float[] sums = context.allocateFloatLocalArray(localSize * ROWS);
        float[] acc = new float[ROWS];
        for (int t = 0; t < ROWS; t++) {
            acc[t] = 0.0f;
        }
        for (int k = context.localIdx; k < n; k += localSize) {
            float wk = q8_0(w, r, n, k);
            for (int t = 0; t < ROWS; t++) {
                int b = firstRow + t;
                if (b < active) {
                    acc[t] += wk * xB.get(b * n + k);
                }
            }
        }
        storeTile(context, sums, acc, outB, r, d, firstRow, active, localSize);
    }

    /** {@link #matVecBatchQ8_0}, Q6_K. */
    public static void matVecBatchQ6_K(
            KernelContext context,
            FloatArray xB,
            FloatArray outB,
            ByteArray w,
            int n,
            int d,
            IntArray batchInfo,
            int localSize) {
        int r = context.groupIdx % d;
        int firstRow = (context.groupIdx / d) * ROWS;
        int active = batchInfo.get(1);
        if (firstRow >= active) {
            return;
        }
        float[] sums = context.allocateFloatLocalArray(localSize * ROWS);
        float[] acc = new float[ROWS];
        for (int t = 0; t < ROWS; t++) {
            acc[t] = 0.0f;
        }
        for (int k = context.localIdx; k < n; k += localSize) {
            float wk = q6_K(w, r, n, k);
            for (int t = 0; t < ROWS; t++) {
                int b = firstRow + t;
                if (b < active) {
                    acc[t] += wk * xB.get(b * n + k);
                }
            }
        }
        storeTile(context, sums, acc, outB, r, d, firstRow, active, localSize);
    }

    /** {@link #matVecBatchQ8_0}, F16. */
    public static void matVecBatchF16(
            KernelContext context,
            FloatArray xB,
            FloatArray outB,
            HalfFloatArray w,
            int n,
            int d,
            IntArray batchInfo,
            int localSize) {
        int r = context.groupIdx % d;
        int firstRow = (context.groupIdx / d) * ROWS;
        int active = batchInfo.get(1);
        if (firstRow >= active) {
            return;
        }
        float[] sums = context.allocateFloatLocalArray(localSize * ROWS);
        float[] acc = new float[ROWS];
        for (int t = 0; t < ROWS; t++) {
            acc[t] = 0.0f;
        }
        int base = r * n;
        for (int k = context.localIdx; k < n; k += localSize) {
            float wk = w.get(base + k).getFloat32();
            for (int t = 0; t < ROWS; t++) {
                int b = firstRow + t;
                if (b < active) {
                    acc[t] += wk * xB.get(b * n + k);
                }
            }
        }
        storeTile(context, sums, acc, outB, r, d, firstRow, active, localSize);
    }

    // ---- hyper-connections, one token ---------------------------------------------------------

    /**
     * The wide residual as {@code hc} copies of the embedding: {@code residual[i] = x[i % dim]}.
     */
    public static void hcInit(
            KernelContext context, FloatArray x, FloatArray residual, int dim, int hcDim) {
        int i = context.globalIdx;
        if (i < hcDim) {
            residual.set(i, x.get(i % dim));
        }
    }

    /**
     * RMSNorm of each {@code dim}-wide group of {@code in} by its own slice of {@code gamma}, into
     * {@code out} (which may be {@code in}). A workgroup per group, rows of a chunk included: group
     * {@code g} reads gamma slice {@code g % groupsPerRow}.
     */
    public static void groupedRmsNorm(
            KernelContext context,
            FloatArray in,
            FloatArray gamma,
            FloatArray out,
            int dim,
            int groupsPerRow,
            float eps,
            IntArray batchInfo,
            int localSize) {
        int g = context.groupIdx;
        if (g >= groupsPerRow * batchInfo.get(1)) {
            return;
        }
        int base = g * dim;
        int gammaBase = (g % groupsPerRow) * dim;
        float[] sums = context.allocateFloatLocalArray(localSize);
        float partial = 0.0f;
        for (int i = context.localIdx; i < dim; i += localSize) {
            float v = in.get(base + i);
            partial += v * v;
        }
        sums[context.localIdx] = partial;
        float ss = reduce(context, sums, localSize);
        float inv = 1.0f / TornadoMath.sqrt(ss / dim + eps);
        for (int i = context.localIdx; i < dim; i += localSize) {
            out.set(base + i, gamma.get(gammaBase + i) * inv * in.get(base + i));
        }
    }

    /** {@code low[i] = silu(low[i] / hc)}, over the active rows. */
    public static void lowActivate(
            KernelContext context, FloatArray low, int n, float invHc, IntArray batchInfo) {
        int i = context.globalIdx;
        if (i < n * batchInfo.get(1)) {
            float v = low.get(i) * invHc;
            low.set(i, v * logistic(v));
        }
    }

    // @formatter:off
    /**
     * The block input: {@code out[i] = (1/hc) Σ_c normed[c][i] · σ(gate[c][i])} per row, and the
     * row's {@code x} zeroed, so the block's residual-folding projections leave its output there.
     */
    // @formatter:on
    public static void collapse(
            KernelContext context,
            FloatArray normed,
            FloatArray gate,
            FloatArray out,
            FloatArray x,
            int dim,
            int hc,
            IntArray batchInfo) {
        int j = context.globalIdx;
        if (j >= dim * batchInfo.get(1)) {
            return;
        }
        int b = j / dim;
        int i = j - b * dim;
        int base = b * hc * dim + i;
        float sum = 0.0f;
        for (int c = 0; c < hc; c++) {
            sum += normed.get(base + c * dim) * logistic(gate.get(base + c * dim));
        }
        out.set(j, sum / hc);
        x.set(j, 0.0f);
    }

    /** {@link #collapse} for the output mixer: no block follows, so nothing is zeroed. */
    public static void collapseHead(
            KernelContext context,
            FloatArray normed,
            FloatArray gate,
            FloatArray out,
            int dim,
            int hc) {
        int i = context.globalIdx;
        if (i >= dim) {
            return;
        }
        float sum = 0.0f;
        for (int c = 0; c < hc; c++) {
            sum += normed.get(c * dim + i) * logistic(gate.get(c * dim + i));
        }
        out.set(i, sum / hc);
    }

    /** {@code residual[c][i] += 2 σ(inject[c] / hc) · x[i]} per row. */
    public static void combine(
            KernelContext context,
            FloatArray residual,
            FloatArray x,
            FloatArray inject,
            int dim,
            int hc,
            IntArray batchInfo) {
        int j = context.globalIdx;
        int hcDim = hc * dim;
        if (j >= hcDim * batchInfo.get(1)) {
            return;
        }
        int b = j / hcDim;
        int within = j - b * hcDim;
        int c = within / dim;
        int i = within - c * dim;
        float w = 2.0f * logistic(inject.get(b * hc + c) / hc);
        residual.set(j, residual.get(j) + w * x.get(b * dim + i));
    }

    /** {@link #hcInit} per row of a chunk. */
    public static void hcInitBatch(
            KernelContext context,
            FloatArray xB,
            FloatArray residualB,
            int dim,
            int hc,
            IntArray batchInfo) {
        int j = context.globalIdx;
        int hcDim = hc * dim;
        if (j >= hcDim * batchInfo.get(1)) {
            return;
        }
        int b = j / hcDim;
        int i = (j - b * hcDim) % dim;
        residualB.set(j, xB.get(b * dim + i));
    }

    // ---- PLE --------------------------------------------------------------------------------

    // @formatter:off
    /**
     * Per stream {@code c} of each row: {@code s = key[c] . query[c] / sqrt(dim)}, the gate {@code
     * σ(sign(s) sqrt(max(|s|, 1e-6)))}, and {@code gated[c] = value · gate}. A workgroup per (row,
     * stream).
     */
    // @formatter:on
    public static void pleGate(
            KernelContext context,
            FloatArray key,
            FloatArray query,
            FloatArray value,
            FloatArray gated,
            int dim,
            int hc,
            float invSqrtDim,
            IntArray batchInfo,
            int localSize) {
        int g = context.groupIdx;
        if (g >= hc * batchInfo.get(1)) {
            return;
        }
        int b = g / hc;
        int base = g * dim;
        float[] sums = context.allocateFloatLocalArray(localSize);
        float partial = 0.0f;
        for (int i = context.localIdx; i < dim; i += localSize) {
            partial += key.get(base + i) * query.get(base + i);
        }
        sums[context.localIdx] = partial;
        float s = reduce(context, sums, localSize) * invSqrtDim;
        float mag = TornadoMath.sqrt(TornadoMath.max(TornadoMath.abs(s), 1.0e-6f));
        float signed = s > 0.0f ? mag : (s < 0.0f ? -mag : 0.0f);
        float gate = logistic(signed);
        for (int i = context.localIdx; i < dim; i += localSize) {
            gated.set(base + i, value.get(b * dim + i) * gate);
        }
    }

    // @formatter:off
    /**
     * The PLE convolution and residual update, a lane per channel, walking the chunk's rows in
     * order: {@code conv = Σ_k w[ch][k] · x[t - (K-1-k)·dilation]} over the normalized input,
     * {@code residual += gated + silu(conv)}; then the history keeps the last {@code history}
     * normalized inputs, oldest first.
     *
     * <p>A chunk that starts the sequence ({@code batchInfo[0] == 0}) reads the history as zeros,
     * which is the host's reset, so the device needs none of its own.
     */
    // @formatter:on
    public static void pleConvResidual(
            KernelContext context,
            FloatArray residual,
            FloatArray gated,
            FloatArray normalized,
            FloatArray past,
            FloatArray conv,
            int hcDim,
            int kernel,
            int dilation,
            int history,
            IntArray batchInfo) {
        int ch = context.globalIdx;
        if (ch >= hcDim) {
            return;
        }
        int rows = batchInfo.get(1);
        boolean fresh = batchInfo.get(0) == 0;
        for (int t = 0; t < rows; t++) {
            float acc = 0.0f;
            for (int k = 0; k < kernel; k++) {
                int back = (kernel - 1 - k) * dilation;
                int src = t - back;
                float x = 0.0f;
                if (src >= 0) {
                    x = normalized.get(src * hcDim + ch);
                } else if (!fresh && history + src >= 0) {
                    x = past.get((history + src) * hcDim + ch);
                }
                acc += conv.get(ch * kernel + k) * x;
            }
            int at = t * hcDim + ch;
            residual.set(at, residual.get(at) + gated.get(at) + acc * logistic(acc));
        }
        // New history, oldest first: slot j holds time rows - history + j.
        for (int j = 0; j < history; j++) {
            int src = rows - history + j;
            float x = 0.0f;
            if (src >= 0) {
                x = normalized.get(src * hcDim + ch);
            } else if (!fresh) {
                // src + history > j, so the slot read has not been overwritten yet.
                x = past.get((history + src) * hcDim + ch);
            }
            past.set(j * hcDim + ch, x);
        }
    }

    // ---- delta-net readout --------------------------------------------------------------------

    /**
     * {@code Qwen35DeltaNetKernels.gatedNormPerHeadWide} with a logistic gate: a workgroup per
     * head, a lane per element.
     */
    public static void gatedNormLogisticWide(
            KernelContext context,
            FloatArray values,
            FloatArray gate,
            FloatArray weight,
            int headDim,
            float eps) {
        int head = context.groupIdx;
        int lane = context.localIdx;
        int index = head * headDim + lane;
        float[] shared = context.allocateFloatLocalArray(headDim);
        float v = values.get(index);
        shared[lane] = v * v;
        context.localBarrier();
        for (int stride = headDim >> 1; stride > 0; stride >>= 1) {
            if (lane < stride) {
                shared[lane] = shared[lane] + shared[lane + stride];
            }
            context.localBarrier();
        }
        if (lane == 0) {
            shared[0] = 1.0f / TornadoMath.sqrt(shared[0] / headDim + eps);
        }
        context.localBarrier();
        float inv = shared[0];
        values.set(index, weight.get(lane) * (inv * v) * logistic(gate.get(index)));
    }

    /**
     * {@code Qwen35BatchKernels.gatedNormPerHeadBatchGroup} with a logistic gate: a workgroup per
     * (row, head), a lane per element.
     */
    public static void gatedNormLogisticBatch(
            KernelContext context,
            FloatArray values,
            FloatArray gate,
            FloatArray weight,
            int heads,
            int headDim,
            float eps,
            IntArray batchInfo) {
        int group = context.groupIdx;
        if (group >= heads * batchInfo.get(1)) {
            return;
        }
        int lane = context.localIdx;
        int index = group * headDim + lane;
        float[] shared = context.allocateFloatLocalArray(headDim + 1);
        float v = values.get(index);
        shared[lane] = v;
        context.localBarrier();
        if (lane == 0) {
            float ss = 0.0f;
            for (int i = 0; i < headDim; i++) {
                float x = shared[i];
                ss += x * x;
            }
            shared[headDim] = 1.0f / TornadoMath.sqrt(ss / headDim + eps);
        }
        context.localBarrier();
        float inv = shared[headDim];
        values.set(index, weight.get(lane) * (inv * v) * logistic(gate.get(index)));
    }

    // ---- IQ4_XS experts, one token ------------------------------------------------------------

    private static float partialDotIQ4_XS(
            KernelContext context,
            int localSize,
            ByteArray w,
            int row,
            FloatArray x,
            int xOffset,
            int n) {
        float partial = 0.0f;
        for (int k = context.localIdx; k < n; k += localSize) {
            partial += iq4_XS(w, row, n, k) * x.get(xOffset + k);
        }
        return partial;
    }

    // @formatter:off
    /**
     * The shared expert's {@code hb[r] = silu(gate[r] . x) · (up[r] . x)} over Q8_0 {@code [H, n]}
     * tensors, a warp per row and {@value #EXPERT_WARP_ROWS} rows per workgroup: four lanes to a
     * block ({@link #warpRowDotQ8_0}), so a warp step covers eight blocks rather than one; the gate
     * and up rows share the activation loads. Worker: {@code ceil(H / 8) * 256} lanes, local 256.
     */
    // @formatter:on
    public static void sharedGateUpSiLUQ8_0Warp(
            KernelContext context,
            FloatArray x,
            FloatArray hb,
            ByteArray gate,
            ByteArray up,
            int n,
            int hidden) {
        int lane = context.localIdx & 31;
        int row = context.groupIdx * EXPERT_WARP_ROWS + (context.localIdx >> 5);
        if (row >= hidden) {
            return;
        }
        int blocks = n / 32;
        int rowBase = row * blocks * Q8_0_BLOCK_BYTES;
        int quarter = (lane & 3) << 3;
        float g = 0.0f;
        float u = 0.0f;
        for (int b = lane >> 2; b < blocks; b += 8) {
            int off = rowBase + b * Q8_0_BLOCK_BYTES;
            g += quarterDotQ8_0(gate, off, x, b * 32, quarter);
            u += quarterDotQ8_0(up, off, x, b * 32, quarter);
        }
        g = warpSum(context, g);
        u = warpSum(context, u);
        if (lane == 0) {
            hb.set(row, g / (1.0f + TornadoMath.exp(-g)) * u);
        }
    }

    /**
     * The shared expert's {@code out[r] += gateWeight[0] · (down[r] . hb)} over a Q8_0 {@code [d,
     * H]} tensor, in {@link #sharedGateUpSiLUQ8_0Warp}'s scheme. Worker: {@code ceil(d / 8) * 256}
     * lanes, local 256.
     */
    public static void sharedDownResidualQ8_0Warp(
            KernelContext context,
            FloatArray hb,
            FloatArray out,
            ByteArray down,
            FloatArray gateWeight,
            int hidden,
            int d) {
        int lane = context.localIdx & 31;
        int row = context.groupIdx * EXPERT_WARP_ROWS + (context.localIdx >> 5);
        if (row >= d) {
            return;
        }
        int blocks = hidden / 32;
        float sum =
                warpSum(
                        context,
                        warpRowDotQ8_0(down, row * blocks * Q8_0_BLOCK_BYTES, hb, blocks, lane));
        if (lane == 0) {
            out.set(row, out.get(row) + gateWeight.get(0) * sum);
        }
    }

    /** Rows per workgroup of {@link #expertGateUpSiLUIQ4_XSWarp}, a warp each. */
    public static final int EXPERT_WARP_ROWS = 8;

    // @formatter:off
    /**
     * {@code hb[s·H + r] = silu(gate_e[r] . x) · (up_e[r] . x)}, {@code e = selected[s]}, a warp
     * per (slot, row) and {@value #EXPERT_WARP_ROWS} rows per workgroup.
     *
     * <p>The warp walks its row one 256-weight block at a time. Lane {@code l} takes four packed
     * bytes of sub-block {@code l / 4}, bytes {@code 4 * (l % 4)} on: their low nibbles weight four
     * of {@code x[0..16)} of the sub-block and their high nibbles the same four of {@code
     * x[16..32)}. So a warp's weight words are one contiguous run of the block and its activation
     * loads cover the block's 256 activations once, rather than 32 sub-blocks' strided slices
     * (which kept the kernel on the L1 throughput limit). The gate and up rows share every
     * activation load; a shuffle tree sums the lanes. Example: Qwen4-35B-A3B, 8 slots x 512 rows
     * over {@code n = 2048}, eight blocks a row. Worker: {@code ceil(used * H / 8) * 256} lanes,
     * local 256.
     */
    // @formatter:on
    public static void expertGateUpSiLUIQ4_XSWarp(
            KernelContext context,
            FloatArray x,
            FloatArray hb,
            ByteArray gate,
            ByteArray up,
            IntArray selected,
            int n,
            int expertHidden,
            int used) {
        int lane = context.localIdx & 31;
        // The sixteen IQ4_XS values as floats, one copy per bank: lane l reads entry q at
        // 32 * q + l, so a warp's lookups never conflict.
        float[] table = context.allocateFloatLocalArray(512);
        int t = context.localIdx;
        table[t] = TransformerComputeKernelsIQ4_XS.kvalue(t >> 5);
        table[t + 256] = TransformerComputeKernelsIQ4_XS.kvalue((t + 256) >> 5);
        context.localBarrier();
        int row = context.groupIdx * EXPERT_WARP_ROWS + (context.localIdx >> 5);
        if (row >= used * expertHidden) {
            return;
        }
        int slot = row / expertHidden;
        int wrow = selected.get(slot) * expertHidden + (row - slot * expertHidden);
        int blocks = n / 256;
        int sub = lane >> 2;
        int quarter = (lane & 3) << 2;
        int rowAt = wrow * blocks * IQ4_XS_BLOCK_BYTES;
        float g = 0.0f;
        float u = 0.0f;
        for (int b = 0; b < blocks; b++) {
            int blockAt = rowAt + b * IQ4_XS_BLOCK_BYTES;
            int xAt = b * 256 + sub * 32 + quarter;
            Float4 lo = x.getFloat4(xAt);
            Float4 hi = x.getFloat4(xAt + 16);
            // One word load: the block is 136 bytes and the nibbles start 8 + 16 * sub into it.
            int qAt = blockAt + 8 + sub * 16 + quarter;
            g +=
                    TransformerComputeKernelsIQ4_XS.groupScale(gate, blockAt, sub)
                            * iq4XsWordDot(table, lane, gate.getInt(qAt), lo, hi);
            u +=
                    TransformerComputeKernelsIQ4_XS.groupScale(up, blockAt, sub)
                            * iq4XsWordDot(table, lane, up.getInt(qAt), lo, hi);
        }
        g += context.simdShuffleDown(g, 16);
        g += context.simdShuffleDown(g, 8);
        g += context.simdShuffleDown(g, 4);
        g += context.simdShuffleDown(g, 2);
        g += context.simdShuffleDown(g, 1);
        u += context.simdShuffleDown(u, 16);
        u += context.simdShuffleDown(u, 8);
        u += context.simdShuffleDown(u, 4);
        u += context.simdShuffleDown(u, 2);
        u += context.simdShuffleDown(u, 1);
        if (lane == 0) {
            hb.set(row, g / (1.0f + TornadoMath.exp(-g)) * u);
        }
    }

    /**
     * Four packed IQ4_XS bytes dotted with the activations they weight: the low nibbles with {@code
     * lo}, the high nibbles with {@code hi}, each value read from lane {@code lane}'s copy of the
     * table.
     */
    private static float iq4XsWordDot(float[] table, int lane, int word, Float4 lo, Float4 hi) {
        return table[((word & 0xF) << 5) + lane] * lo.getX()
                + table[(((word >>> 8) & 0xF) << 5) + lane] * lo.getY()
                + table[(((word >>> 16) & 0xF) << 5) + lane] * lo.getZ()
                + table[(((word >>> 24) & 0xF) << 5) + lane] * lo.getW()
                + table[(((word >>> 4) & 0xF) << 5) + lane] * hi.getX()
                + table[(((word >>> 12) & 0xF) << 5) + lane] * hi.getY()
                + table[(((word >>> 20) & 0xF) << 5) + lane] * hi.getZ()
                + table[(((word >>> 28) & 0xF) << 5) + lane] * hi.getW();
    }

    /**
     * {@code hb[s·H + r] = silu(gate_e[r] . x) · (up_e[r] . x)}, {@code e = selected[s]}; as {@code
     * Lfm2Kernels.expertGateUpSiLUQ4_K}. One workgroup per (slot, row).
     */
    public static void expertGateUpSiLUIQ4_XS(
            KernelContext context,
            FloatArray x,
            FloatArray hb,
            ByteArray gate,
            ByteArray up,
            IntArray selected,
            int dim,
            int expertHidden,
            int used,
            int localSize) {
        int group = context.groupIdx;
        if (group >= used * expertHidden) {
            return;
        }
        int slot = group / expertHidden;
        int r = group - slot * expertHidden;
        int row = selected.get(slot) * expertHidden + r;
        int localId = context.localIdx;
        float[] gateSums = context.allocateFloatLocalArray(localSize);
        float[] upSums = context.allocateFloatLocalArray(localSize);
        gateSums[localId] = partialDotIQ4_XS(context, localSize, gate, row, x, 0, dim);
        upSums[localId] = partialDotIQ4_XS(context, localSize, up, row, x, 0, dim);
        context.localBarrier();
        for (int stride = localSize / 2; stride > 0; stride >>= 1) {
            if (localId < stride) {
                gateSums[localId] += gateSums[localId + stride];
                upSums[localId] += upSums[localId + stride];
            }
            context.localBarrier();
        }
        if (localId == 0) {
            float g = gateSums[0];
            hb.set(group, g * logistic(g) * upSums[0]);
        }
    }

    /**
     * {@code x[r] += Σ_s weights[s] · (down_e[r] . hb[s·H ..])}; as {@code
     * Lfm2Kernels.expertDownResidualQ4_K}. One workgroup per output row.
     */
    public static void expertDownResidualIQ4_XS(
            KernelContext context,
            FloatArray hb,
            FloatArray x,
            ByteArray down,
            IntArray selected,
            FloatArray weights,
            int dim,
            int expertHidden,
            int used,
            int localSize) {
        int r = context.groupIdx;
        if (r >= dim) {
            return;
        }
        float[] sums = context.allocateFloatLocalArray(localSize);
        float partial = 0.0f;
        for (int s = 0; s < used; s++) {
            int row = selected.get(s) * dim + r;
            partial +=
                    weights.get(s)
                            * partialDotIQ4_XS(
                                    context,
                                    localSize,
                                    down,
                                    row,
                                    hb,
                                    s * expertHidden,
                                    expertHidden);
        }
        sums[context.localIdx] = partial;
        float total = reduce(context, sums, localSize);
        if (context.localIdx == 0) {
            x.set(r, x.get(r) + total);
        }
    }

    /** Bytes of a Q4_K block of 256 weights: d, dmin, twelve scale bytes, 128 nibble bytes. */
    private static final int Q4_K_BLOCK_BYTES = 144;

    /** Bytes of a Q5_K block: d, dmin, twelve scale bytes, 32 high-bit bytes, 128 nibble bytes. */
    private static final int Q5_K_BLOCK_BYTES = 176;

    // @formatter:off
    /**
     * The K-quant lane share of a 256-weight block, as the warp kernels below walk it: lane {@code
     * l} takes eight consecutive weights of 32-weight group {@code l / 4}, weights {@code 8 * (l %
     * 4)} on, so a warp covers the block once and its activation loads are two {@code Float4}s a
     * lane. Every helper returns the lane's eight-term dot product with {@code x0} (weights 0..3)
     * and {@code x1} (weights 4..7), already scaled.
     */
    // @formatter:on
    private static float q4kLaneDot(
            ByteArray w, int blockAt, int group, int first, Float4 x0, Float4 x1) {
        int sm = TransformerComputeKernelsQ4_K.scaleAndMin(w, blockAt + 4, group);
        float d = w.getHalfFloat(blockAt).getFloat32() * (sm >> 8);
        float m = w.getHalfFloat(blockAt + 2).getFloat32() * (sm & 0xFF);
        int qAt = blockAt + 16 + (group >> 1) * 32 + first;
        int shift = (group & 1) << 2;
        int w0 = w.getInt(qAt) >>> shift;
        int w1 = w.getInt(qAt + 4) >>> shift;
        float dot =
                (w0 & 15) * x0.getX()
                        + ((w0 >>> 8) & 15) * x0.getY()
                        + ((w0 >>> 16) & 15) * x0.getZ()
                        + ((w0 >>> 24) & 15) * x0.getW()
                        + (w1 & 15) * x1.getX()
                        + ((w1 >>> 8) & 15) * x1.getY()
                        + ((w1 >>> 16) & 15) * x1.getZ()
                        + ((w1 >>> 24) & 15) * x1.getW();
        float sum =
                x0.getX() + x0.getY() + x0.getZ() + x0.getW() + x1.getX() + x1.getY() + x1.getZ()
                        + x1.getW();
        return d * dot - m * sum;
    }

    /**
     * {@link #q4kLaneDot} for Q5_K: the fifth bit of weight {@code i} is bit {@code group} of
     * qh[i].
     */
    private static float q5kLaneDot(
            ByteArray w, int blockAt, int group, int first, Float4 x0, Float4 x1) {
        int sm = TransformerComputeKernelsQ4_K.scaleAndMin(w, blockAt + 4, group);
        float d = w.getHalfFloat(blockAt).getFloat32() * (sm >> 8);
        float m = w.getHalfFloat(blockAt + 2).getFloat32() * (sm & 0xFF);
        int qAt = blockAt + 48 + (group >> 1) * 32 + first;
        int hAt = blockAt + 16 + first;
        int shift = (group & 1) << 2;
        int w0 = w.getInt(qAt) >>> shift;
        int w1 = w.getInt(qAt + 4) >>> shift;
        int h0 = w.getInt(hAt) >>> group;
        int h1 = w.getInt(hAt + 4) >>> group;
        float dot =
                ((w0 & 15) | ((h0 & 1) << 4)) * x0.getX()
                        + (((w0 >>> 8) & 15) | (((h0 >>> 8) & 1) << 4)) * x0.getY()
                        + (((w0 >>> 16) & 15) | (((h0 >>> 16) & 1) << 4)) * x0.getZ()
                        + (((w0 >>> 24) & 15) | (((h0 >>> 24) & 1) << 4)) * x0.getW()
                        + ((w1 & 15) | ((h1 & 1) << 4)) * x1.getX()
                        + (((w1 >>> 8) & 15) | (((h1 >>> 8) & 1) << 4)) * x1.getY()
                        + (((w1 >>> 16) & 15) | (((h1 >>> 16) & 1) << 4)) * x1.getZ()
                        + (((w1 >>> 24) & 15) | (((h1 >>> 24) & 1) << 4)) * x1.getW();
        float sum =
                x0.getX() + x0.getY() + x0.getZ() + x0.getW() + x1.getX() + x1.getY() + x1.getZ()
                        + x1.getW();
        return d * dot - m * sum;
    }

    /** One Q6_K weight, {@code q - 32}, from its low-bit and high-bit bytes. */
    private static int q6kValue(ByteArray w, int lowAt, int highAt, int lowShift, int highShift) {
        return ((((w.get(lowAt) & 0xFF) >> lowShift) & 15)
                        | ((((w.get(highAt) & 0xFF) >> highShift) & 3) << 4))
                - 32;
    }

    /**
     * {@link #q4kLaneDot} for Q6_K. Group {@code group} is group {@code group % 4} of half {@code
     * group / 4}; a 210-byte block leaves its bytes unaligned, so they are read one at a time.
     */
    private static float q6kLaneDot(
            ByteArray w, int blockAt, int group, int first, Float4 x0, Float4 x1) {
        int half = group >> 2;
        int inHalf = group & 3;
        int lowAt = blockAt + half * 64 + (inHalf & 1) * 32 + first;
        int highAt = blockAt + 128 + half * 32 + first;
        int lowShift = (inHalf >> 1) << 2;
        int highShift = inHalf << 1;
        float scale =
                w.getHalfFloat(blockAt + 208).getFloat32()
                        * w.get(blockAt + 192 + half * 8 + (first >> 4) + inHalf * 2);
        float dot =
                q6kValue(w, lowAt, highAt, lowShift, highShift) * x0.getX()
                        + q6kValue(w, lowAt + 1, highAt + 1, lowShift, highShift) * x0.getY()
                        + q6kValue(w, lowAt + 2, highAt + 2, lowShift, highShift) * x0.getZ()
                        + q6kValue(w, lowAt + 3, highAt + 3, lowShift, highShift) * x0.getW()
                        + q6kValue(w, lowAt + 4, highAt + 4, lowShift, highShift) * x1.getX()
                        + q6kValue(w, lowAt + 5, highAt + 5, lowShift, highShift) * x1.getY()
                        + q6kValue(w, lowAt + 6, highAt + 6, lowShift, highShift) * x1.getZ()
                        + q6kValue(w, lowAt + 7, highAt + 7, lowShift, highShift) * x1.getW();
        return scale * dot;
    }

    // @formatter:off
    /**
     * {@link #expertGateUpSiLUIQ4_XSWarp} for Q4_K gate and up tensors: a warp per (slot, row),
     * {@value #EXPERT_WARP_ROWS} rows per workgroup, each lane eight weights of every block (see
     * {@link #q4kLaneDot}). Worker: as {@link #expertGateUpSiLUIQ4_XSWarp}'s.
     */
    // @formatter:on
    public static void expertGateUpSiLUQ4_KWarp(
            KernelContext context,
            FloatArray x,
            FloatArray hb,
            ByteArray gate,
            ByteArray up,
            IntArray selected,
            int n,
            int expertHidden,
            int used) {
        int lane = context.localIdx & 31;
        int row = context.groupIdx * EXPERT_WARP_ROWS + (context.localIdx >> 5);
        if (row < used * expertHidden) {
            int slot = row / expertHidden;
            int wrow = selected.get(slot) * expertHidden + (row - slot * expertHidden);
            int blocks = n >> 8;
            int group = lane >> 2;
            int first = (lane & 3) << 3;
            int rowAt = wrow * blocks * Q4_K_BLOCK_BYTES;
            float g = 0.0f;
            float u = 0.0f;
            for (int b = 0; b < blocks; b++) {
                int blockAt = rowAt + b * Q4_K_BLOCK_BYTES;
                int xAt = (b << 8) + (group << 5) + first;
                Float4 x0 = x.getFloat4(xAt);
                Float4 x1 = x.getFloat4(xAt + 4);
                g += q4kLaneDot(gate, blockAt, group, first, x0, x1);
                u += q4kLaneDot(up, blockAt, group, first, x0, x1);
            }
            g = warpSum(context, g);
            u = warpSum(context, u);
            if (lane == 0) {
                hb.set(row, g / (1.0f + TornadoMath.exp(-g)) * u);
            }
        }
    }

    /** {@link #expertGateUpSiLUQ4_KWarp} for Q5_K gate and up tensors. */
    public static void expertGateUpSiLUQ5_KWarp(
            KernelContext context,
            FloatArray x,
            FloatArray hb,
            ByteArray gate,
            ByteArray up,
            IntArray selected,
            int n,
            int expertHidden,
            int used) {
        int lane = context.localIdx & 31;
        int row = context.groupIdx * EXPERT_WARP_ROWS + (context.localIdx >> 5);
        if (row < used * expertHidden) {
            int slot = row / expertHidden;
            int wrow = selected.get(slot) * expertHidden + (row - slot * expertHidden);
            int blocks = n >> 8;
            int group = lane >> 2;
            int first = (lane & 3) << 3;
            int rowAt = wrow * blocks * Q5_K_BLOCK_BYTES;
            float g = 0.0f;
            float u = 0.0f;
            for (int b = 0; b < blocks; b++) {
                int blockAt = rowAt + b * Q5_K_BLOCK_BYTES;
                int xAt = (b << 8) + (group << 5) + first;
                Float4 x0 = x.getFloat4(xAt);
                Float4 x1 = x.getFloat4(xAt + 4);
                g += q5kLaneDot(gate, blockAt, group, first, x0, x1);
                u += q5kLaneDot(up, blockAt, group, first, x0, x1);
            }
            g = warpSum(context, g);
            u = warpSum(context, u);
            if (lane == 0) {
                hb.set(row, g / (1.0f + TornadoMath.exp(-g)) * u);
            }
        }
    }

    // @formatter:off
    /**
     * {@code x[r] += Σ_s weights[s] · (down_e[r] . hb[s·H ..])}, {@code e = selected[s]}, for Q4_K
     * down tensors: a warp per output row over every slot and block of the expert hidden width,
     * {@value #EXPERT_WARP_ROWS} rows per workgroup, each lane eight weights of every block (see
     * {@link #q4kLaneDot}). Worker: {@code ceil(dim / 8) * 256} lanes, local 256.
     */
    // @formatter:on
    public static void expertDownResidualQ4_KWarp(
            KernelContext context,
            FloatArray hb,
            FloatArray x,
            ByteArray down,
            IntArray selected,
            FloatArray weights,
            int dim,
            int expertHidden,
            int used) {
        int lane = context.localIdx & 31;
        int r = context.groupIdx * EXPERT_WARP_ROWS + (context.localIdx >> 5);
        if (r < dim) {
            int blocks = expertHidden >> 8;
            int group = lane >> 2;
            int first = (lane & 3) << 3;
            float acc = 0.0f;
            for (int s = 0; s < used; s++) {
                int rowAt = (selected.get(s) * dim + r) * blocks * Q4_K_BLOCK_BYTES;
                float partial = 0.0f;
                for (int b = 0; b < blocks; b++) {
                    int hAt = s * expertHidden + (b << 8) + (group << 5) + first;
                    partial +=
                            q4kLaneDot(
                                    down,
                                    rowAt + b * Q4_K_BLOCK_BYTES,
                                    group,
                                    first,
                                    hb.getFloat4(hAt),
                                    hb.getFloat4(hAt + 4));
                }
                acc += weights.get(s) * partial;
            }
            acc = warpSum(context, acc);
            if (lane == 0) {
                x.set(r, x.get(r) + acc);
            }
        }
    }

    /** {@link #expertDownResidualQ4_KWarp} for Q5_K down tensors. */
    public static void expertDownResidualQ5_KWarp(
            KernelContext context,
            FloatArray hb,
            FloatArray x,
            ByteArray down,
            IntArray selected,
            FloatArray weights,
            int dim,
            int expertHidden,
            int used) {
        int lane = context.localIdx & 31;
        int r = context.groupIdx * EXPERT_WARP_ROWS + (context.localIdx >> 5);
        if (r < dim) {
            int blocks = expertHidden >> 8;
            int group = lane >> 2;
            int first = (lane & 3) << 3;
            float acc = 0.0f;
            for (int s = 0; s < used; s++) {
                int rowAt = (selected.get(s) * dim + r) * blocks * Q5_K_BLOCK_BYTES;
                float partial = 0.0f;
                for (int b = 0; b < blocks; b++) {
                    int hAt = s * expertHidden + (b << 8) + (group << 5) + first;
                    partial +=
                            q5kLaneDot(
                                    down,
                                    rowAt + b * Q5_K_BLOCK_BYTES,
                                    group,
                                    first,
                                    hb.getFloat4(hAt),
                                    hb.getFloat4(hAt + 4));
                }
                acc += weights.get(s) * partial;
            }
            acc = warpSum(context, acc);
            if (lane == 0) {
                x.set(r, x.get(r) + acc);
            }
        }
    }

    /** {@link #expertDownResidualQ4_KWarp} for Q6_K down tensors. */
    public static void expertDownResidualQ6_KWarp(
            KernelContext context,
            FloatArray hb,
            FloatArray x,
            ByteArray down,
            IntArray selected,
            FloatArray weights,
            int dim,
            int expertHidden,
            int used) {
        int lane = context.localIdx & 31;
        int r = context.groupIdx * EXPERT_WARP_ROWS + (context.localIdx >> 5);
        if (r < dim) {
            int blocks = expertHidden >> 8;
            int group = lane >> 2;
            int first = (lane & 3) << 3;
            float acc = 0.0f;
            for (int s = 0; s < used; s++) {
                int rowAt = (selected.get(s) * dim + r) * blocks * Q6_K_BLOCK_BYTES;
                float partial = 0.0f;
                for (int b = 0; b < blocks; b++) {
                    int hAt = s * expertHidden + (b << 8) + (group << 5) + first;
                    partial +=
                            q6kLaneDot(
                                    down,
                                    rowAt + b * Q6_K_BLOCK_BYTES,
                                    group,
                                    first,
                                    hb.getFloat4(hAt),
                                    hb.getFloat4(hAt + 4));
                }
                acc += weights.get(s) * partial;
            }
            acc = warpSum(context, acc);
            if (lane == 0) {
                x.set(r, x.get(r) + acc);
            }
        }
    }
}

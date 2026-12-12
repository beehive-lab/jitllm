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
import uk.ac.manchester.tornado.api.utils.QuantizationUtils;

// @formatter:off
/**
 * Matrix products for a handful of rows: {@code out[r][i] = w[i]·a[r]} for at most {@link
 * #MAX_ROWS} rows, reading each weight <b>once</b> for all of them.
 *
 * <p>Speculative verification runs the target over a few positions at once: the last token and the
 * drafted ones after it. At that width the work is the decode step's, a weight-bound matrix-vector
 * product, and what decides its cost is how often the weights are read. The tensor-core prefill
 * GEMMs pad every chunk to 128 rows, and measured on an RTX 4090 a pass of the Llama-3.2-1B prefill
 * graphs over five rows cost 3.5x (Q8_0) to 4.5x (FP16) a decode step. These kernels are the decode
 * kernels' shape instead, one warp per output row (eight rows per workgroup in the prepacked
 * layout), with an accumulator per input row: measured on weights too large for the L2, four rows
 * cost 0.97-1.06x one row over prepacked Q8_0 and five cost 1.23-1.26x over FP16.
 *
 * <p>Activations are the prefill graphs' FP16 rows ({@code a[r * n + j]}), outputs FP32 rows {@code
 * outStride} apart from {@code outOffset}, so a projection writes its slice of a packed {@code
 * [q|k|v]} or {@code [gate|up]} row as the tensor-core GEMMs do. Rows past {@code rows} are neither
 * read nor written.
 */
// @formatter:on
public final class TransformerSkinnyKernels {

    /** The most rows one launch serves. */
    public static final int MAX_ROWS = 8;

    /** Input rows a prepacked Q8_0 workgroup serves with each weight load. */
    public static final int PACKED_TOKENS = 4;

    private static final int Q8_0_BLOCK_BYTES = 34;

    private static final int TILE_BYTES = Int8GemmKernels.PACKED_TILE_BYTES;

    private static final int QUANT_BYTES = Int8GemmKernels.PACKED_QUANT_BYTES;

    private TransformerSkinnyKernels() {}

    private static float warpSum(KernelContext context, float v) {
        float s = v;
        s += context.simdShuffleDown(s, 16);
        s += context.simdShuffleDown(s, 8);
        s += context.simdShuffleDown(s, 4);
        s += context.simdShuffleDown(s, 2);
        s += context.simdShuffleDown(s, 1);
        return s;
    }

    /** Signed byte {@code i} of {@code v}. */
    private static int signedByte(int v, int i) {
        return (v << (24 - (i << 3))) >> 24;
    }

    /**
     * FP16 weights, one 32-lane workgroup per output row.
     *
     * <p>Worker: {@code d * 32} lanes, local 32.
     */
    public static void skinnyMatMulF16(
            KernelContext context,
            HalfFloatArray a,
            HalfFloatArray w,
            FloatArray out,
            int n,
            int d,
            int rows,
            int outStride,
            int outOffset) {
        int row = context.groupIdx;
        int lane = context.localIdx;
        if (row >= d) {
            return;
        }
        float a0 = 0.0f,
                a1 = 0.0f,
                a2 = 0.0f,
                a3 = 0.0f,
                a4 = 0.0f,
                a5 = 0.0f,
                a6 = 0.0f,
                a7 = 0.0f;
        int base = row * n;
        for (int j = lane; j < n; j += 32) {
            float wv = w.get(base + j).getFloat32();
            a0 += wv * a.get(j).getFloat32();
            if (rows > 1) {
                a1 += wv * a.get(1 * n + j).getFloat32();
            }
            if (rows > 2) {
                a2 += wv * a.get(2 * n + j).getFloat32();
            }
            if (rows > 3) {
                a3 += wv * a.get(3 * n + j).getFloat32();
            }
            if (rows > 4) {
                a4 += wv * a.get(4 * n + j).getFloat32();
            }
            if (rows > 5) {
                a5 += wv * a.get(5 * n + j).getFloat32();
            }
            if (rows > 6) {
                a6 += wv * a.get(6 * n + j).getFloat32();
            }
            if (rows > 7) {
                a7 += wv * a.get(7 * n + j).getFloat32();
            }
        }
        a0 = warpSum(context, a0);
        a1 = warpSum(context, a1);
        a2 = warpSum(context, a2);
        a3 = warpSum(context, a3);
        a4 = warpSum(context, a4);
        a5 = warpSum(context, a5);
        a6 = warpSum(context, a6);
        a7 = warpSum(context, a7);
        if (lane == 0) {
            int at = outOffset + row;
            out.set(at, a0);
            if (rows > 1) {
                out.set(at + 1 * outStride, a1);
            }
            if (rows > 2) {
                out.set(at + 2 * outStride, a2);
            }
            if (rows > 3) {
                out.set(at + 3 * outStride, a3);
            }
            if (rows > 4) {
                out.set(at + 4 * outStride, a4);
            }
            if (rows > 5) {
                out.set(at + 5 * outStride, a5);
            }
            if (rows > 6) {
                out.set(at + 6 * outStride, a6);
            }
            if (rows > 7) {
                out.set(at + 7 * outStride, a7);
            }
        }
    }

    /**
     * Q8_0 weights in the file's layout (34-byte blocks: a half scale, then 32 quants), one 32-lane
     * workgroup per output row.
     *
     * <p>Worker: {@code d * 32} lanes, local 32.
     */
    public static void skinnyMatMulQ8_0(
            KernelContext context,
            HalfFloatArray a,
            ByteArray w,
            FloatArray out,
            int n,
            int d,
            int rows,
            int outStride,
            int outOffset) {
        int row = context.groupIdx;
        int lane = context.localIdx;
        if (row >= d) {
            return;
        }
        float a0 = 0.0f,
                a1 = 0.0f,
                a2 = 0.0f,
                a3 = 0.0f,
                a4 = 0.0f,
                a5 = 0.0f,
                a6 = 0.0f,
                a7 = 0.0f;
        int blockBase = row * (n >> 5);
        for (int j = lane; j < n; j += 32) {
            int block = (blockBase + (j >> 5)) * Q8_0_BLOCK_BYTES;
            float wv = w.getHalfFloat(block).getFloat32() * w.get(block + 2 + (j & 31));
            a0 += wv * a.get(j).getFloat32();
            if (rows > 1) {
                a1 += wv * a.get(1 * n + j).getFloat32();
            }
            if (rows > 2) {
                a2 += wv * a.get(2 * n + j).getFloat32();
            }
            if (rows > 3) {
                a3 += wv * a.get(3 * n + j).getFloat32();
            }
            if (rows > 4) {
                a4 += wv * a.get(4 * n + j).getFloat32();
            }
            if (rows > 5) {
                a5 += wv * a.get(5 * n + j).getFloat32();
            }
            if (rows > 6) {
                a6 += wv * a.get(6 * n + j).getFloat32();
            }
            if (rows > 7) {
                a7 += wv * a.get(7 * n + j).getFloat32();
            }
        }
        a0 = warpSum(context, a0);
        a1 = warpSum(context, a1);
        a2 = warpSum(context, a2);
        a3 = warpSum(context, a3);
        a4 = warpSum(context, a4);
        a5 = warpSum(context, a5);
        a6 = warpSum(context, a6);
        a7 = warpSum(context, a7);
        if (lane == 0) {
            int at = outOffset + row;
            out.set(at, a0);
            if (rows > 1) {
                out.set(at + 1 * outStride, a1);
            }
            if (rows > 2) {
                out.set(at + 2 * outStride, a2);
            }
            if (rows > 3) {
                out.set(at + 3 * outStride, a3);
            }
            if (rows > 4) {
                out.set(at + 4 * outStride, a4);
            }
            if (rows > 5) {
                out.set(at + 5 * outStride, a5);
            }
            if (rows > 6) {
                out.set(at + 6 * outStride, a6);
            }
            if (rows > 7) {
                out.set(at + 7 * outStride, a7);
            }
        }
    }

    /**
     * Each row's FP16 activation as decode quantizes its own ({@code
     * TransformerComputeKernelsQ4_0.quantizeActivationQ8Blocks}): blocks of 32 signed bytes, four
     * to an int in {@code quants}, with an FP32 scale per block in {@code scales}. Row {@code r}'s
     * block {@code b} is at {@code quants[r * n / 4 + b * 8]} and {@code scales[r * n / 32 + b]}.
     *
     * <p>Worker: {@code rows * n} lanes, local 32: one workgroup per block of one row.
     */
    public static void skinnyQuantizeQ8Blocks(
            KernelContext context, HalfFloatArray a, IntArray quants, FloatArray scales, int n) {
        int block = context.groupIdx;
        int lane = context.localIdx;
        float[] shared = context.allocateFloatLocalArray(32);
        int[] sharedQuants = context.allocateIntLocalArray(32);

        float value = a.get(block * 32 + lane).getFloat32();
        shared[lane] = TornadoMath.abs(value);
        context.localBarrier();
        for (int stride = 16; stride > 0; stride >>= 1) {
            if (lane < stride) {
                shared[lane] = TornadoMath.max(shared[lane], shared[lane + stride]);
            }
            context.localBarrier();
        }
        float maxAbs = shared[0];
        float inverse = maxAbs > 0.0f ? 127.0f / maxAbs : 0.0f;
        float scaled = value * inverse;
        int q = (int) (scaled + (scaled >= 0.0f ? 0.5f : -0.5f));
        q = TornadoMath.min(127, TornadoMath.max(-127, q));
        sharedQuants[lane] = q;
        context.localBarrier();
        if (lane < 8) {
            int packed =
                    (sharedQuants[lane * 4] & 0xFF)
                            | ((sharedQuants[lane * 4 + 1] & 0xFF) << 8)
                            | ((sharedQuants[lane * 4 + 2] & 0xFF) << 16)
                            | ((sharedQuants[lane * 4 + 3] & 0xFF) << 24);
            quants.set(block * 8 + lane, packed);
        }
        if (lane == 0) {
            scales.set(block, maxAbs / 127.0f);
        }
    }

    /** Four weight bytes of a Q8_0 block, as one int, read two aligned bytes at a time. */
    private static int weightWord(ByteArray w, int offset) {
        return (w.getHalfFloat(offset).getHalfFloatValue() & 0xFFFF)
                | ((w.getHalfFloat(offset + 2).getHalfFloatValue() & 0xFFFF) << 16);
    }

    /** One quantized row's block dot product against the eight weight words. */
    private static int blockDot(
            IntArray q, int base, int w0, int w1, int w2, int w3, int w4, int w5, int w6, int w7) {
        int dot = QuantizationUtils.dp4a_packed(w0, q.get(base), 0);
        dot = QuantizationUtils.dp4a_packed(w1, q.get(base + 1), dot);
        dot = QuantizationUtils.dp4a_packed(w2, q.get(base + 2), dot);
        dot = QuantizationUtils.dp4a_packed(w3, q.get(base + 3), dot);
        dot = QuantizationUtils.dp4a_packed(w4, q.get(base + 4), dot);
        dot = QuantizationUtils.dp4a_packed(w5, q.get(base + 5), dot);
        dot = QuantizationUtils.dp4a_packed(w6, q.get(base + 6), dot);
        return QuantizationUtils.dp4a_packed(w7, q.get(base + 7), dot);
    }

    /**
     * {@link #skinnyMatMulQ8_0} over activations {@link #skinnyQuantizeQ8Blocks} quantized, with
     * decode's arithmetic ({@code TransformerComputeKernelsQ8_0DP4A}): per block, eight {@code
     * dp4a} on the raw bytes times the two scales. A lane loads a weight block once and takes it
     * through every row.
     *
     * <p>Worker: {@code d * 32} lanes, local 32: one warp per output row.
     */
    public static void skinnyMatMulQ8_0DP4A(
            KernelContext context,
            IntArray quants,
            FloatArray scales,
            ByteArray w,
            FloatArray out,
            int n,
            int d,
            int rows,
            int outStride,
            int outOffset) {
        int row = context.groupIdx;
        int lane = context.localIdx;
        if (row >= d) {
            return;
        }
        float a0 = 0.0f,
                a1 = 0.0f,
                a2 = 0.0f,
                a3 = 0.0f,
                a4 = 0.0f,
                a5 = 0.0f,
                a6 = 0.0f,
                a7 = 0.0f;
        int blocks = n >> 5;
        int words = n >> 2;
        for (int b = lane; b < blocks; b += 32) {
            int at = (row * blocks + b) * Q8_0_BLOCK_BYTES;
            float ws = w.getHalfFloat(at).getFloat32();
            int w0 = weightWord(w, at + 2);
            int w1 = weightWord(w, at + 6);
            int w2 = weightWord(w, at + 10);
            int w3 = weightWord(w, at + 14);
            int w4 = weightWord(w, at + 18);
            int w5 = weightWord(w, at + 22);
            int w6 = weightWord(w, at + 26);
            int w7 = weightWord(w, at + 30);
            int q = b << 3;
            a0 += ws * scales.get(b) * blockDot(quants, q, w0, w1, w2, w3, w4, w5, w6, w7);
            if (rows > 1) {
                a1 +=
                        ws
                                * scales.get(blocks + b)
                                * blockDot(quants, words + q, w0, w1, w2, w3, w4, w5, w6, w7);
            }
            if (rows > 2) {
                a2 +=
                        ws
                                * scales.get(2 * blocks + b)
                                * blockDot(quants, 2 * words + q, w0, w1, w2, w3, w4, w5, w6, w7);
            }
            if (rows > 3) {
                a3 +=
                        ws
                                * scales.get(3 * blocks + b)
                                * blockDot(quants, 3 * words + q, w0, w1, w2, w3, w4, w5, w6, w7);
            }
            if (rows > 4) {
                a4 +=
                        ws
                                * scales.get(4 * blocks + b)
                                * blockDot(quants, 4 * words + q, w0, w1, w2, w3, w4, w5, w6, w7);
            }
            if (rows > 5) {
                a5 +=
                        ws
                                * scales.get(5 * blocks + b)
                                * blockDot(quants, 5 * words + q, w0, w1, w2, w3, w4, w5, w6, w7);
            }
            if (rows > 6) {
                a6 +=
                        ws
                                * scales.get(6 * blocks + b)
                                * blockDot(quants, 6 * words + q, w0, w1, w2, w3, w4, w5, w6, w7);
            }
            if (rows > 7) {
                a7 +=
                        ws
                                * scales.get(7 * blocks + b)
                                * blockDot(quants, 7 * words + q, w0, w1, w2, w3, w4, w5, w6, w7);
            }
        }
        a0 = warpSum(context, a0);
        a1 = warpSum(context, a1);
        a2 = warpSum(context, a2);
        a3 = warpSum(context, a3);
        a4 = warpSum(context, a4);
        a5 = warpSum(context, a5);
        a6 = warpSum(context, a6);
        a7 = warpSum(context, a7);
        if (lane == 0) {
            int at = outOffset + row;
            out.set(at, a0);
            if (rows > 1) {
                out.set(at + 1 * outStride, a1);
            }
            if (rows > 2) {
                out.set(at + 2 * outStride, a2);
            }
            if (rows > 3) {
                out.set(at + 3 * outStride, a3);
            }
            if (rows > 4) {
                out.set(at + 4 * outStride, a4);
            }
            if (rows > 5) {
                out.set(at + 5 * outStride, a5);
            }
            if (rows > 6) {
                out.set(at + 6 * outStride, a6);
            }
            if (rows > 7) {
                out.set(at + 7 * outStride, a7);
            }
        }
    }

    /**
     * Q8_0 weights prepacked by {@link Int8GemmKernels#packQ8_0Tiles}: {@link
     * TransformerComputeKernelsQ8_0Packed#batchedMatrixVectorQ8_0PackedF32} over FP16 activations
     * and into a strided output. A workgroup computes eight output rows for {@link #PACKED_TOKENS}
     * input rows, its {@link TransformerComputeKernelsQ8_0Packed#WARPS} warps splitting the
     * 64-input rounds.
     *
     * <p>Worker: {@code d / 8 * ceil(rows / PACKED_TOKENS) * LOCAL} lanes, local {@link
     * TransformerComputeKernelsQ8_0Packed#LOCAL}. Requires {@code d % 128 == 0} and {@code n % 64
     * == 0}, as the packing does.
     */
    public static void skinnyMatMulQ8_0Packed(
            KernelContext context,
            HalfFloatArray a,
            ByteArray w,
            FloatArray out,
            int n,
            int d,
            int rows,
            int outStride,
            int outOffset) {
        int warps = TransformerComputeKernelsQ8_0Packed.WARPS;
        int rowGroups = d >> 3;
        int rowBase = (context.groupIdx % rowGroups) << 3;
        int firstToken = (context.groupIdx / rowGroups) * PACKED_TOKENS;
        int tokens = Math.min(PACKED_TOKENS, rows - firstToken);
        int lane = context.localIdx & 31;
        int warp = context.localIdx >> 5;
        float[] sums = context.allocateFloatLocalArray(warps * 8 * PACKED_TOKENS);
        float[] acc = new float[4 * PACKED_TOKENS];
        for (int i = 0; i < 4 * PACKED_TOKENS; i++) {
            acc[i] = 0.0f;
        }

        int rounds = n >> 6;
        int colTile = rowBase >> 7;
        int half = (rowBase >> 6) & 1;
        int group = (rowBase >> 3) & 7;
        int wordInBlock = (half << 9) + (group << 6) + (lane << 1);
        int scaleColumn = (rowBase & 127) + ((lane & 1) << 2);
        int kInBlock = (lane >> 1) << 1;
        int tileBase = colTile * rounds * TILE_BYTES;
        for (int round = warp; round < rounds; round += warps) {
            int tile = tileBase + round * TILE_BYTES;
            for (int b = 0; b < 2; b++) {
                int block = round * 2 + b;
                long pair = w.getLong(tile + (((b << 10) + wordInBlock) << 2));
                int w0 = (int) pair;
                int w1 = (int) (pair >>> 32);
                int k = (block << 5) + kInBlock;
                int scales = tile + QUANT_BYTES + (((b << 7) + scaleColumn) << 1);
                float s0 = w.getHalfFloat(scales).getFloat32();
                float s1 = w.getHalfFloat(scales + 2).getFloat32();
                float s2 = w.getHalfFloat(scales + 4).getFloat32();
                float s3 = w.getHalfFloat(scales + 6).getFloat32();
                for (int t = 0; t < tokens; t++) {
                    int at = (firstToken + t) * n + k;
                    float x0 = a.get(at).getFloat32();
                    float x1 = a.get(at + 1).getFloat32();
                    int o = t << 2;
                    acc[o] += s0 * (signedByte(w0, 0) * x0 + signedByte(w0, 1) * x1);
                    acc[o + 1] += s1 * (signedByte(w0, 2) * x0 + signedByte(w0, 3) * x1);
                    acc[o + 2] += s2 * (signedByte(w1, 0) * x0 + signedByte(w1, 1) * x1);
                    acc[o + 3] += s3 * (signedByte(w1, 2) * x0 + signedByte(w1, 3) * x1);
                }
            }
        }

        for (int t = 0; t < PACKED_TOKENS; t++) {
            int o = t << 2;
            float r0 = parity(context, acc[o]);
            float r1 = parity(context, acc[o + 1]);
            float r2 = parity(context, acc[o + 2]);
            float r3 = parity(context, acc[o + 3]);
            if (lane < 2) {
                int slot = t * warps * 8 + (warp << 3) + (lane << 2);
                sums[slot] = r0;
                sums[slot + 1] = r1;
                sums[slot + 2] = r2;
                sums[slot + 3] = r3;
            }
        }
        context.localBarrier();
        int i = context.localIdx;
        if (i < 8 * PACKED_TOKENS) {
            int t = i >> 3;
            int row = i & 7;
            if (t < tokens) {
                float total = 0.0f;
                for (int wi = 0; wi < warps; wi++) {
                    total += sums[t * warps * 8 + (wi << 3) + row];
                }
                out.set((firstToken + t) * outStride + outOffset + rowBase + row, total);
            }
        }
    }

    /** The sum over the lanes of one parity, which hold the same four rows. */
    private static float parity(KernelContext context, float v) {
        float s = v;
        s += context.simdShuffleDown(s, 16);
        s += context.simdShuffleDown(s, 8);
        s += context.simdShuffleDown(s, 4);
        s += context.simdShuffleDown(s, 2);
        return s;
    }

    /**
     * The index of the largest of each row's {@code vocabulary} logits into {@code tokens[r]}, for
     * {@code rows} rows: one workgroup of {@code localSize} lanes per row. Ties go to the lowest
     * index, as the host argmax resolves them.
     *
     * <p>Worker: {@code rows * localSize} lanes, local {@code localSize}.
     */
    public static void rowArgmax(
            KernelContext context,
            FloatArray logits,
            IntArray tokens,
            int vocabulary,
            int localSize) {
        int row = context.groupIdx;
        int lane = context.localIdx;
        float[] bestValue = context.allocateFloatLocalArray(localSize);
        int[] bestIndex = context.allocateIntLocalArray(localSize);
        int base = row * vocabulary;
        float value = Float.NEGATIVE_INFINITY;
        int index = Integer.MAX_VALUE;
        for (int j = lane; j < vocabulary; j += localSize) {
            float v = logits.get(base + j);
            if (v > value) {
                value = v;
                index = j;
            }
        }
        bestValue[lane] = value;
        bestIndex[lane] = index;
        context.localBarrier();
        for (int stride = localSize / 2; stride > 0; stride >>= 1) {
            if (lane < stride) {
                float other = bestValue[lane + stride];
                int otherIndex = bestIndex[lane + stride];
                if (other > bestValue[lane]
                        || (other == bestValue[lane] && otherIndex < bestIndex[lane])) {
                    bestValue[lane] = other;
                    bestIndex[lane] = otherIndex;
                }
            }
            context.localBarrier();
        }
        if (lane == 0) {
            tokens.set(row, bestIndex[0]);
        }
    }
}

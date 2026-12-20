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
import uk.ac.manchester.tornado.api.enums.MMAShape;
import uk.ac.manchester.tornado.api.math.TornadoMath;
import uk.ac.manchester.tornado.api.types.HalfFloat;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;
import uk.ac.manchester.tornado.api.types.matrix.Matrix8x8Float;
import uk.ac.manchester.tornado.api.types.matrix.MatrixFragmentA;
import uk.ac.manchester.tornado.api.types.matrix.MatrixFragmentAcc;
import uk.ac.manchester.tornado.api.types.matrix.MatrixFragmentB;
import uk.ac.manchester.tornado.api.types.vectors.Half2;

// @formatter:off
/**
 * Sliding-window attention for heads 128 wide over the paged FP16 key/value cache: each of the
 * full-context kernels for that width with a {@code window}. A row sees the {@code window} keys up
 * to and including its own position, and the keys no row of a work-group sees are not read, so the
 * cost stops growing with the context once it passes the window. Work-groups, splits, scratch and
 * outputs are those of the kernel each one is the twin of, and {@code window} must be positive.
 */
// @formatter:on
public final class WindowAttentionKernels {

    private static final int ROWS = FragmentAttentionKernels.ROWS;
    private static final int KEYS = 64;
    private static final int HEAD = 128;
    private static final int P_LD = KEYS + 8;
    private static final int F = 16;

    private WindowAttentionKernels() {}

    /** Whether the row at {@code row} sees {@code key}: one sign test, no branch. */
    private static boolean inWindow(int key, int row, int window) {
        return ((row - key) | (key - row + window - 1)) >= 0;
    }

    private static float fastMax(float a, float b) {
        return a > b ? a : b;
    }

    /**
     * {@link TransformerPagedKvKernels#processHeadsFlashAttentionSplitKVFP16PagedLaneHead128} over
     * the window: the splits share the keys in it.
     */
    public static void decodeSplitHead128Window(
            KernelContext context,
            FloatArray q,
            HalfFloatArray key_cache,
            HalfFloatArray value_cache,
            FloatArray att,
            int nHeads,
            int headSize,
            int kvDim,
            int kvMul,
            IntArray positionHolder,
            int layer,
            IntArray blockTable,
            int blockCfg,
            int blockStride,
            int splitsArgument,
            int window) {

        // splitsArgument: the split count in the low 16 bits and, in the high bits, the fewest keys
        // a split takes (LaneAttentionPolicy.splitsArgument); 0 spreads the context over every
        // split.
        final int nSplits = splitsArgument & 0xFFFF;
        final int minChunk = splitsArgument >>> 16;
        final int MAX_WARPS = 16;
        final int HEAD = 128;

        int tid = context.localIdx;
        int blockSize = context.localGroupSizeX;
        int lane = tid & 31;
        int warp = tid >> 5;
        int nWarps = blockSize >> 5;

        int g = context.groupIdx;
        int h = g / nSplits;
        int s = g % nSplits;

        if (h >= nHeads) {
            return;
        }

        int pos = positionHolder.get(0);
        int slot = positionHolder.get(1);
        // The keys the position sees: the last window ones, its own included.
        int oldest = Math.max(0, pos + 1 - window);
        int seqLen = pos + 1 - oldest;
        int chunk = Math.max((seqLen + nSplits - 1) / nSplits, minChunk);
        int startPos = oldest + s * chunk;
        int endPos = Math.min(startPos + chunk, pos + 1); // exclusive

        int layerOff = KvBlockAddress.layerOffset(layer, kvDim, blockCfg);
        int kvHeadIdx = h / kvMul;
        float invSqrt = 1.0f / TornadoMath.sqrt(headSize);

        int dA = lane * 2;
        int dB = 64 + lane * 2;

        int qBase = h * headSize;
        float q0 = q.get(qBase + dA);
        float q1 = q.get(qBase + dA + 1);
        float q2 = q.get(qBase + dB);
        float q3 = q.get(qBase + dB + 1);

        float[] partial = context.allocateFloatLocalArray(MAX_WARPS * HEAD);
        float[] mShared = context.allocateFloatLocalArray(MAX_WARPS);
        float[] lShared = context.allocateFloatLocalArray(MAX_WARPS);

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;
        float m = Float.NEGATIVE_INFINITY;
        float l = 0.0f;

        for (int p = startPos + warp; p < endPos; p += nWarps) {
            int base =
                    KvBlockAddress.offset(
                                    blockTable, slot, p, layerOff, kvDim, blockCfg, blockStride)
                            + kvHeadIdx * headSize;

            Half2 kA = key_cache.getHalf2(base + dA);
            Half2 kB = key_cache.getHalf2(base + dB);
            float part =
                    q0 * Half2.lowFloat(kA)
                            + q1 * Half2.highFloat(kA)
                            + q2 * Half2.lowFloat(kB)
                            + q3 * Half2.highFloat(kB);

            part += context.simdShuffleDown(part, 16);
            part += context.simdShuffleDown(part, 8);
            part += context.simdShuffleDown(part, 4);
            part += context.simdShuffleDown(part, 2);
            part += context.simdShuffleDown(part, 1);
            float score = context.simdBroadcastFirst(part) * invSqrt;

            float newM = Math.max(m, score);
            float corr = (m == Float.NEGATIVE_INFINITY) ? 0.0f : TornadoMath.exp(m - newM);
            float e = TornadoMath.exp(score - newM);

            Half2 vA = value_cache.getHalf2(base + dA);
            Half2 vB = value_cache.getHalf2(base + dB);
            acc0 = acc0 * corr + e * Half2.lowFloat(vA);
            acc1 = acc1 * corr + e * Half2.highFloat(vA);
            acc2 = acc2 * corr + e * Half2.lowFloat(vB);
            acc3 = acc3 * corr + e * Half2.highFloat(vB);
            l = l * corr + e;
            m = newM;
        }

        int warpBase = warp * HEAD;
        partial[warpBase + dA] = acc0;
        partial[warpBase + dA + 1] = acc1;
        partial[warpBase + dB] = acc2;
        partial[warpBase + dB + 1] = acc3;
        if (lane == 0) {
            mShared[warp] = m;
            lShared[warp] = l;
        }
        context.localBarrier();

        int headBase = h * nSplits * (headSize + 2);
        int outBase = headBase + s * headSize;
        int mBase = headBase + nSplits * headSize;
        int lBase = mBase + nSplits;

        float blockMax = Float.NEGATIVE_INFINITY;
        for (int w = 0; w < nWarps; w++) {
            float mw = mShared[w];
            if (mw > blockMax) {
                blockMax = mw;
            }
        }
        float denom = 0.0f;
        for (int w = 0; w < nWarps; w++) {
            float mw = mShared[w];
            float f = (mw == Float.NEGATIVE_INFINITY) ? 0.0f : TornadoMath.exp(mw - blockMax);
            denom += f * lShared[w];
        }

        for (int d = tid; d < headSize; d += blockSize) {
            float sum = 0.0f;
            for (int w = 0; w < nWarps; w++) {
                float mw = mShared[w];
                float f = (mw == Float.NEGATIVE_INFINITY) ? 0.0f : TornadoMath.exp(mw - blockMax);
                sum += f * partial[w * HEAD + d];
            }
            att.set(outBase + d, sum);
        }
        if (tid == 0) {
            att.set(mBase + s, blockMax);
            att.set(lBase + s, denom);
        }
    }

    /** Query heads a work-group of {@link #decodeSplitSimdgroupHeads128Window} serves. */
    public static final int SIMDGROUP_SHARED_HEADS = 8;

    // @formatter:off
    /**
     * {@link #decodeSplitHead128Window} for {@link #SIMDGROUP_SHARED_HEADS} query heads that read
     * the same key/value head, as 8x8 matrix products: a work-group of four SIMD groups takes one
     * split for those heads, and each SIMD group takes 32 keys a step, so a key is read once for
     * eight heads. {@code kvMul} must be a multiple of eight. A window that covers the context is
     * full attention. Worker: {@code nHeads / 8 * splits} groups of 128.
     */
    // @formatter:on
    public static void decodeSplitSimdgroupHeads128Window(
            KernelContext context,
            FloatArray q,
            HalfFloatArray key_cache,
            HalfFloatArray value_cache,
            FloatArray att,
            int nHeads,
            int headSize,
            int kvDim,
            int kvMul,
            IntArray positionHolder,
            int layer,
            IntArray blockTable,
            int blockCfg,
            int blockStride,
            int splits,
            int window) {
        float[] qs = context.allocateFloatLocalArray(1024);
        float[] ss = context.allocateFloatLocalArray(1024);
        float[] ps = context.allocateFloatLocalArray(1024);
        float[] dg = context.allocateFloatLocalArray(256);
        // The values of the newest keys while the loop runs, the SIMD groups' sums after it.
        float[] sums = context.allocateFloatLocalArray(4096);
        float[] tops = context.allocateFloatLocalArray(32);
        float[] dens = context.allocateFloatLocalArray(128);
        int tid = context.localIdx;
        int sg = tid >> 5;
        int lane = tid & 31;
        int g = context.groupIdx;
        int h0 = (g / splits) * 8;
        int s = g % splits;
        if (h0 >= nHeads) {
            return;
        }
        int pos = positionHolder.get(0);
        int slot = positionHolder.get(1);
        int oldest = Math.max(0, pos + 1 - window);
        int lastBlock = pos >> 3;
        int firstBlock = oldest >> 3;
        // Sixteen blocks of eight keys a step.
        int steps = (lastBlock - firstBlock + 16 * splits) / (16 * splits);
        int from = firstBlock + s * steps * 16;
        int layerOff = KvBlockAddress.layerOffset(layer, kvDim, blockCfg);
        int headOff = (h0 / kvMul) * headSize;
        float scale = 1.0f / TornadoMath.sqrt(headSize);
        for (int e = tid; e < 1024; e += 128) {
            qs[e] = q.get(h0 * headSize + e) * scale;
            int key = (lastBlock << 3) + (e >> 7);
            float newest = 0.0f;
            if (key <= pos) {
                newest =
                        value_cache
                                .get(
                                        KvBlockAddress.offset(
                                                        blockTable,
                                                        slot,
                                                        key,
                                                        layerOff,
                                                        kvDim,
                                                        blockCfg,
                                                        blockStride)
                                                + headOff
                                                + (e & 127))
                                .getFloat32();
            }
            sums[e] = newest;
        }
        for (int e = tid; e < 256; e += 128) {
            dg[e] = 0.0f;
        }
        context.localBarrier();
        int row = lane & 7;
        int quarter = lane & 24;
        int mine = (sg << 8) + (row << 5);
        float m = Float.NEGATIVE_INFINITY;
        float l = 0.0f;
        Matrix8x8Float zero = context.simdgroupMatrixZero();
        Matrix8x8Float o0 = context.simdgroupMatrixZero();
        Matrix8x8Float o1 = context.simdgroupMatrixZero();
        Matrix8x8Float o2 = context.simdgroupMatrixZero();
        Matrix8x8Float o3 = context.simdgroupMatrixZero();
        Matrix8x8Float o4 = context.simdgroupMatrixZero();
        Matrix8x8Float o5 = context.simdgroupMatrixZero();
        Matrix8x8Float o6 = context.simdgroupMatrixZero();
        Matrix8x8Float o7 = context.simdgroupMatrixZero();
        Matrix8x8Float o8 = context.simdgroupMatrixZero();
        Matrix8x8Float o9 = context.simdgroupMatrixZero();
        Matrix8x8Float o10 = context.simdgroupMatrixZero();
        Matrix8x8Float o11 = context.simdgroupMatrixZero();
        Matrix8x8Float o12 = context.simdgroupMatrixZero();
        Matrix8x8Float o13 = context.simdgroupMatrixZero();
        Matrix8x8Float o14 = context.simdgroupMatrixZero();
        Matrix8x8Float o15 = context.simdgroupMatrixZero();
        for (int st = 0; st < steps; st++) {
            int block = from + st * 16 + sg * 4;
            int k0 =
                    KvBlockAddress.offset(
                                    blockTable,
                                    slot,
                                    TornadoMath.min(block + 0, lastBlock) << 3,
                                    layerOff,
                                    kvDim,
                                    blockCfg,
                                    blockStride)
                            + headOff;
            Matrix8x8Float s0 = context.simdgroupMatrixZero();
            int k1 =
                    KvBlockAddress.offset(
                                    blockTable,
                                    slot,
                                    TornadoMath.min(block + 1, lastBlock) << 3,
                                    layerOff,
                                    kvDim,
                                    blockCfg,
                                    blockStride)
                            + headOff;
            Matrix8x8Float s1 = context.simdgroupMatrixZero();
            int k2 =
                    KvBlockAddress.offset(
                                    blockTable,
                                    slot,
                                    TornadoMath.min(block + 2, lastBlock) << 3,
                                    layerOff,
                                    kvDim,
                                    blockCfg,
                                    blockStride)
                            + headOff;
            Matrix8x8Float s2 = context.simdgroupMatrixZero();
            int k3 =
                    KvBlockAddress.offset(
                                    blockTable,
                                    slot,
                                    TornadoMath.min(block + 3, lastBlock) << 3,
                                    layerOff,
                                    kvDim,
                                    blockCfg,
                                    blockStride)
                            + headOff;
            Matrix8x8Float s3 = context.simdgroupMatrixZero();
            Matrix8x8Float q0 = context.simdgroupMatrixLoad(qs, 0, 128);
            s0 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q0,
                            context.simdgroupMatrixLoadTransposed(key_cache, k0 + 0, kvDim),
                            s0);
            s1 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q0,
                            context.simdgroupMatrixLoadTransposed(key_cache, k1 + 0, kvDim),
                            s1);
            s2 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q0,
                            context.simdgroupMatrixLoadTransposed(key_cache, k2 + 0, kvDim),
                            s2);
            s3 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q0,
                            context.simdgroupMatrixLoadTransposed(key_cache, k3 + 0, kvDim),
                            s3);
            Matrix8x8Float q1 = context.simdgroupMatrixLoad(qs, 8, 128);
            s0 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q1,
                            context.simdgroupMatrixLoadTransposed(key_cache, k0 + 8, kvDim),
                            s0);
            s1 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q1,
                            context.simdgroupMatrixLoadTransposed(key_cache, k1 + 8, kvDim),
                            s1);
            s2 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q1,
                            context.simdgroupMatrixLoadTransposed(key_cache, k2 + 8, kvDim),
                            s2);
            s3 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q1,
                            context.simdgroupMatrixLoadTransposed(key_cache, k3 + 8, kvDim),
                            s3);
            Matrix8x8Float q2 = context.simdgroupMatrixLoad(qs, 16, 128);
            s0 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q2,
                            context.simdgroupMatrixLoadTransposed(key_cache, k0 + 16, kvDim),
                            s0);
            s1 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q2,
                            context.simdgroupMatrixLoadTransposed(key_cache, k1 + 16, kvDim),
                            s1);
            s2 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q2,
                            context.simdgroupMatrixLoadTransposed(key_cache, k2 + 16, kvDim),
                            s2);
            s3 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q2,
                            context.simdgroupMatrixLoadTransposed(key_cache, k3 + 16, kvDim),
                            s3);
            Matrix8x8Float q3 = context.simdgroupMatrixLoad(qs, 24, 128);
            s0 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q3,
                            context.simdgroupMatrixLoadTransposed(key_cache, k0 + 24, kvDim),
                            s0);
            s1 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q3,
                            context.simdgroupMatrixLoadTransposed(key_cache, k1 + 24, kvDim),
                            s1);
            s2 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q3,
                            context.simdgroupMatrixLoadTransposed(key_cache, k2 + 24, kvDim),
                            s2);
            s3 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q3,
                            context.simdgroupMatrixLoadTransposed(key_cache, k3 + 24, kvDim),
                            s3);
            Matrix8x8Float q4 = context.simdgroupMatrixLoad(qs, 32, 128);
            s0 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q4,
                            context.simdgroupMatrixLoadTransposed(key_cache, k0 + 32, kvDim),
                            s0);
            s1 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q4,
                            context.simdgroupMatrixLoadTransposed(key_cache, k1 + 32, kvDim),
                            s1);
            s2 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q4,
                            context.simdgroupMatrixLoadTransposed(key_cache, k2 + 32, kvDim),
                            s2);
            s3 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q4,
                            context.simdgroupMatrixLoadTransposed(key_cache, k3 + 32, kvDim),
                            s3);
            Matrix8x8Float q5 = context.simdgroupMatrixLoad(qs, 40, 128);
            s0 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q5,
                            context.simdgroupMatrixLoadTransposed(key_cache, k0 + 40, kvDim),
                            s0);
            s1 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q5,
                            context.simdgroupMatrixLoadTransposed(key_cache, k1 + 40, kvDim),
                            s1);
            s2 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q5,
                            context.simdgroupMatrixLoadTransposed(key_cache, k2 + 40, kvDim),
                            s2);
            s3 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q5,
                            context.simdgroupMatrixLoadTransposed(key_cache, k3 + 40, kvDim),
                            s3);
            Matrix8x8Float q6 = context.simdgroupMatrixLoad(qs, 48, 128);
            s0 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q6,
                            context.simdgroupMatrixLoadTransposed(key_cache, k0 + 48, kvDim),
                            s0);
            s1 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q6,
                            context.simdgroupMatrixLoadTransposed(key_cache, k1 + 48, kvDim),
                            s1);
            s2 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q6,
                            context.simdgroupMatrixLoadTransposed(key_cache, k2 + 48, kvDim),
                            s2);
            s3 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q6,
                            context.simdgroupMatrixLoadTransposed(key_cache, k3 + 48, kvDim),
                            s3);
            Matrix8x8Float q7 = context.simdgroupMatrixLoad(qs, 56, 128);
            s0 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q7,
                            context.simdgroupMatrixLoadTransposed(key_cache, k0 + 56, kvDim),
                            s0);
            s1 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q7,
                            context.simdgroupMatrixLoadTransposed(key_cache, k1 + 56, kvDim),
                            s1);
            s2 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q7,
                            context.simdgroupMatrixLoadTransposed(key_cache, k2 + 56, kvDim),
                            s2);
            s3 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q7,
                            context.simdgroupMatrixLoadTransposed(key_cache, k3 + 56, kvDim),
                            s3);
            Matrix8x8Float q8 = context.simdgroupMatrixLoad(qs, 64, 128);
            s0 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q8,
                            context.simdgroupMatrixLoadTransposed(key_cache, k0 + 64, kvDim),
                            s0);
            s1 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q8,
                            context.simdgroupMatrixLoadTransposed(key_cache, k1 + 64, kvDim),
                            s1);
            s2 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q8,
                            context.simdgroupMatrixLoadTransposed(key_cache, k2 + 64, kvDim),
                            s2);
            s3 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q8,
                            context.simdgroupMatrixLoadTransposed(key_cache, k3 + 64, kvDim),
                            s3);
            Matrix8x8Float q9 = context.simdgroupMatrixLoad(qs, 72, 128);
            s0 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q9,
                            context.simdgroupMatrixLoadTransposed(key_cache, k0 + 72, kvDim),
                            s0);
            s1 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q9,
                            context.simdgroupMatrixLoadTransposed(key_cache, k1 + 72, kvDim),
                            s1);
            s2 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q9,
                            context.simdgroupMatrixLoadTransposed(key_cache, k2 + 72, kvDim),
                            s2);
            s3 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q9,
                            context.simdgroupMatrixLoadTransposed(key_cache, k3 + 72, kvDim),
                            s3);
            Matrix8x8Float q10 = context.simdgroupMatrixLoad(qs, 80, 128);
            s0 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q10,
                            context.simdgroupMatrixLoadTransposed(key_cache, k0 + 80, kvDim),
                            s0);
            s1 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q10,
                            context.simdgroupMatrixLoadTransposed(key_cache, k1 + 80, kvDim),
                            s1);
            s2 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q10,
                            context.simdgroupMatrixLoadTransposed(key_cache, k2 + 80, kvDim),
                            s2);
            s3 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q10,
                            context.simdgroupMatrixLoadTransposed(key_cache, k3 + 80, kvDim),
                            s3);
            Matrix8x8Float q11 = context.simdgroupMatrixLoad(qs, 88, 128);
            s0 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q11,
                            context.simdgroupMatrixLoadTransposed(key_cache, k0 + 88, kvDim),
                            s0);
            s1 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q11,
                            context.simdgroupMatrixLoadTransposed(key_cache, k1 + 88, kvDim),
                            s1);
            s2 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q11,
                            context.simdgroupMatrixLoadTransposed(key_cache, k2 + 88, kvDim),
                            s2);
            s3 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q11,
                            context.simdgroupMatrixLoadTransposed(key_cache, k3 + 88, kvDim),
                            s3);
            Matrix8x8Float q12 = context.simdgroupMatrixLoad(qs, 96, 128);
            s0 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q12,
                            context.simdgroupMatrixLoadTransposed(key_cache, k0 + 96, kvDim),
                            s0);
            s1 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q12,
                            context.simdgroupMatrixLoadTransposed(key_cache, k1 + 96, kvDim),
                            s1);
            s2 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q12,
                            context.simdgroupMatrixLoadTransposed(key_cache, k2 + 96, kvDim),
                            s2);
            s3 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q12,
                            context.simdgroupMatrixLoadTransposed(key_cache, k3 + 96, kvDim),
                            s3);
            Matrix8x8Float q13 = context.simdgroupMatrixLoad(qs, 104, 128);
            s0 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q13,
                            context.simdgroupMatrixLoadTransposed(key_cache, k0 + 104, kvDim),
                            s0);
            s1 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q13,
                            context.simdgroupMatrixLoadTransposed(key_cache, k1 + 104, kvDim),
                            s1);
            s2 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q13,
                            context.simdgroupMatrixLoadTransposed(key_cache, k2 + 104, kvDim),
                            s2);
            s3 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q13,
                            context.simdgroupMatrixLoadTransposed(key_cache, k3 + 104, kvDim),
                            s3);
            Matrix8x8Float q14 = context.simdgroupMatrixLoad(qs, 112, 128);
            s0 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q14,
                            context.simdgroupMatrixLoadTransposed(key_cache, k0 + 112, kvDim),
                            s0);
            s1 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q14,
                            context.simdgroupMatrixLoadTransposed(key_cache, k1 + 112, kvDim),
                            s1);
            s2 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q14,
                            context.simdgroupMatrixLoadTransposed(key_cache, k2 + 112, kvDim),
                            s2);
            s3 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q14,
                            context.simdgroupMatrixLoadTransposed(key_cache, k3 + 112, kvDim),
                            s3);
            Matrix8x8Float q15 = context.simdgroupMatrixLoad(qs, 120, 128);
            s0 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q15,
                            context.simdgroupMatrixLoadTransposed(key_cache, k0 + 120, kvDim),
                            s0);
            s1 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q15,
                            context.simdgroupMatrixLoadTransposed(key_cache, k1 + 120, kvDim),
                            s1);
            s2 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q15,
                            context.simdgroupMatrixLoadTransposed(key_cache, k2 + 120, kvDim),
                            s2);
            s3 =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q15,
                            context.simdgroupMatrixLoadTransposed(key_cache, k3 + 120, kvDim),
                            s3);
            context.simdgroupMatrixStore(s0, ss, (sg << 8) + 0, 32);
            context.simdgroupMatrixStore(s1, ss, (sg << 8) + 8, 32);
            context.simdgroupMatrixStore(s2, ss, (sg << 8) + 16, 32);
            context.simdgroupMatrixStore(s3, ss, (sg << 8) + 24, 32);
            context.localBarrier();
            float top = m;
            for (int k = 0; k < 32; k++) {
                if (inWindow((block << 3) + k, pos, window)) {
                    top = TornadoMath.max(top, ss[mine + k]);
                }
            }
            float keep = m == Float.NEGATIVE_INFINITY ? 0.0f : TornadoMath.exp(m - top);
            l = l * keep;
            m = top;
            for (int k = quarter; k < quarter + 8; k++) {
                float p = 0.0f;
                if (inWindow((block << 3) + k, pos, window)) {
                    p = TornadoMath.exp(ss[mine + k] - top);
                }
                ps[mine + k] = p;
                l += p;
            }
            if (lane < 8) {
                dg[(sg << 6) + lane * 9] = keep;
            }
            context.localBarrier();
            Matrix8x8Float d = context.simdgroupMatrixLoad(dg, sg << 6, 8);
            o0 = context.simdgroupMatrixMultiplyAccumulate(d, o0, zero);
            o1 = context.simdgroupMatrixMultiplyAccumulate(d, o1, zero);
            o2 = context.simdgroupMatrixMultiplyAccumulate(d, o2, zero);
            o3 = context.simdgroupMatrixMultiplyAccumulate(d, o3, zero);
            o4 = context.simdgroupMatrixMultiplyAccumulate(d, o4, zero);
            o5 = context.simdgroupMatrixMultiplyAccumulate(d, o5, zero);
            o6 = context.simdgroupMatrixMultiplyAccumulate(d, o6, zero);
            o7 = context.simdgroupMatrixMultiplyAccumulate(d, o7, zero);
            o8 = context.simdgroupMatrixMultiplyAccumulate(d, o8, zero);
            o9 = context.simdgroupMatrixMultiplyAccumulate(d, o9, zero);
            o10 = context.simdgroupMatrixMultiplyAccumulate(d, o10, zero);
            o11 = context.simdgroupMatrixMultiplyAccumulate(d, o11, zero);
            o12 = context.simdgroupMatrixMultiplyAccumulate(d, o12, zero);
            o13 = context.simdgroupMatrixMultiplyAccumulate(d, o13, zero);
            o14 = context.simdgroupMatrixMultiplyAccumulate(d, o14, zero);
            o15 = context.simdgroupMatrixMultiplyAccumulate(d, o15, zero);
            if (block + 0 < lastBlock) {
                int v0 =
                        KvBlockAddress.offset(
                                        blockTable,
                                        slot,
                                        (block + 0) << 3,
                                        layerOff,
                                        kvDim,
                                        blockCfg,
                                        blockStride)
                                + headOff;
                Matrix8x8Float p0 = context.simdgroupMatrixLoad(ps, (sg << 8) + 0, 32);
                o0 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p0, context.simdgroupMatrixLoad(value_cache, v0 + 0, kvDim), o0);
                o1 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p0, context.simdgroupMatrixLoad(value_cache, v0 + 8, kvDim), o1);
                o2 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p0, context.simdgroupMatrixLoad(value_cache, v0 + 16, kvDim), o2);
                o3 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p0, context.simdgroupMatrixLoad(value_cache, v0 + 24, kvDim), o3);
                o4 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p0, context.simdgroupMatrixLoad(value_cache, v0 + 32, kvDim), o4);
                o5 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p0, context.simdgroupMatrixLoad(value_cache, v0 + 40, kvDim), o5);
                o6 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p0, context.simdgroupMatrixLoad(value_cache, v0 + 48, kvDim), o6);
                o7 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p0, context.simdgroupMatrixLoad(value_cache, v0 + 56, kvDim), o7);
                o8 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p0, context.simdgroupMatrixLoad(value_cache, v0 + 64, kvDim), o8);
                o9 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p0, context.simdgroupMatrixLoad(value_cache, v0 + 72, kvDim), o9);
                o10 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p0, context.simdgroupMatrixLoad(value_cache, v0 + 80, kvDim), o10);
                o11 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p0, context.simdgroupMatrixLoad(value_cache, v0 + 88, kvDim), o11);
                o12 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p0, context.simdgroupMatrixLoad(value_cache, v0 + 96, kvDim), o12);
                o13 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p0, context.simdgroupMatrixLoad(value_cache, v0 + 104, kvDim), o13);
                o14 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p0, context.simdgroupMatrixLoad(value_cache, v0 + 112, kvDim), o14);
                o15 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p0, context.simdgroupMatrixLoad(value_cache, v0 + 120, kvDim), o15);
            }
            if (block + 1 < lastBlock) {
                int v1 =
                        KvBlockAddress.offset(
                                        blockTable,
                                        slot,
                                        (block + 1) << 3,
                                        layerOff,
                                        kvDim,
                                        blockCfg,
                                        blockStride)
                                + headOff;
                Matrix8x8Float p1 = context.simdgroupMatrixLoad(ps, (sg << 8) + 8, 32);
                o0 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p1, context.simdgroupMatrixLoad(value_cache, v1 + 0, kvDim), o0);
                o1 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p1, context.simdgroupMatrixLoad(value_cache, v1 + 8, kvDim), o1);
                o2 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p1, context.simdgroupMatrixLoad(value_cache, v1 + 16, kvDim), o2);
                o3 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p1, context.simdgroupMatrixLoad(value_cache, v1 + 24, kvDim), o3);
                o4 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p1, context.simdgroupMatrixLoad(value_cache, v1 + 32, kvDim), o4);
                o5 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p1, context.simdgroupMatrixLoad(value_cache, v1 + 40, kvDim), o5);
                o6 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p1, context.simdgroupMatrixLoad(value_cache, v1 + 48, kvDim), o6);
                o7 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p1, context.simdgroupMatrixLoad(value_cache, v1 + 56, kvDim), o7);
                o8 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p1, context.simdgroupMatrixLoad(value_cache, v1 + 64, kvDim), o8);
                o9 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p1, context.simdgroupMatrixLoad(value_cache, v1 + 72, kvDim), o9);
                o10 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p1, context.simdgroupMatrixLoad(value_cache, v1 + 80, kvDim), o10);
                o11 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p1, context.simdgroupMatrixLoad(value_cache, v1 + 88, kvDim), o11);
                o12 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p1, context.simdgroupMatrixLoad(value_cache, v1 + 96, kvDim), o12);
                o13 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p1, context.simdgroupMatrixLoad(value_cache, v1 + 104, kvDim), o13);
                o14 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p1, context.simdgroupMatrixLoad(value_cache, v1 + 112, kvDim), o14);
                o15 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p1, context.simdgroupMatrixLoad(value_cache, v1 + 120, kvDim), o15);
            }
            if (block + 2 < lastBlock) {
                int v2 =
                        KvBlockAddress.offset(
                                        blockTable,
                                        slot,
                                        (block + 2) << 3,
                                        layerOff,
                                        kvDim,
                                        blockCfg,
                                        blockStride)
                                + headOff;
                Matrix8x8Float p2 = context.simdgroupMatrixLoad(ps, (sg << 8) + 16, 32);
                o0 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p2, context.simdgroupMatrixLoad(value_cache, v2 + 0, kvDim), o0);
                o1 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p2, context.simdgroupMatrixLoad(value_cache, v2 + 8, kvDim), o1);
                o2 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p2, context.simdgroupMatrixLoad(value_cache, v2 + 16, kvDim), o2);
                o3 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p2, context.simdgroupMatrixLoad(value_cache, v2 + 24, kvDim), o3);
                o4 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p2, context.simdgroupMatrixLoad(value_cache, v2 + 32, kvDim), o4);
                o5 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p2, context.simdgroupMatrixLoad(value_cache, v2 + 40, kvDim), o5);
                o6 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p2, context.simdgroupMatrixLoad(value_cache, v2 + 48, kvDim), o6);
                o7 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p2, context.simdgroupMatrixLoad(value_cache, v2 + 56, kvDim), o7);
                o8 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p2, context.simdgroupMatrixLoad(value_cache, v2 + 64, kvDim), o8);
                o9 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p2, context.simdgroupMatrixLoad(value_cache, v2 + 72, kvDim), o9);
                o10 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p2, context.simdgroupMatrixLoad(value_cache, v2 + 80, kvDim), o10);
                o11 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p2, context.simdgroupMatrixLoad(value_cache, v2 + 88, kvDim), o11);
                o12 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p2, context.simdgroupMatrixLoad(value_cache, v2 + 96, kvDim), o12);
                o13 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p2, context.simdgroupMatrixLoad(value_cache, v2 + 104, kvDim), o13);
                o14 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p2, context.simdgroupMatrixLoad(value_cache, v2 + 112, kvDim), o14);
                o15 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p2, context.simdgroupMatrixLoad(value_cache, v2 + 120, kvDim), o15);
            }
            if (block + 3 < lastBlock) {
                int v3 =
                        KvBlockAddress.offset(
                                        blockTable,
                                        slot,
                                        (block + 3) << 3,
                                        layerOff,
                                        kvDim,
                                        blockCfg,
                                        blockStride)
                                + headOff;
                Matrix8x8Float p3 = context.simdgroupMatrixLoad(ps, (sg << 8) + 24, 32);
                o0 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p3, context.simdgroupMatrixLoad(value_cache, v3 + 0, kvDim), o0);
                o1 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p3, context.simdgroupMatrixLoad(value_cache, v3 + 8, kvDim), o1);
                o2 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p3, context.simdgroupMatrixLoad(value_cache, v3 + 16, kvDim), o2);
                o3 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p3, context.simdgroupMatrixLoad(value_cache, v3 + 24, kvDim), o3);
                o4 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p3, context.simdgroupMatrixLoad(value_cache, v3 + 32, kvDim), o4);
                o5 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p3, context.simdgroupMatrixLoad(value_cache, v3 + 40, kvDim), o5);
                o6 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p3, context.simdgroupMatrixLoad(value_cache, v3 + 48, kvDim), o6);
                o7 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p3, context.simdgroupMatrixLoad(value_cache, v3 + 56, kvDim), o7);
                o8 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p3, context.simdgroupMatrixLoad(value_cache, v3 + 64, kvDim), o8);
                o9 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p3, context.simdgroupMatrixLoad(value_cache, v3 + 72, kvDim), o9);
                o10 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p3, context.simdgroupMatrixLoad(value_cache, v3 + 80, kvDim), o10);
                o11 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p3, context.simdgroupMatrixLoad(value_cache, v3 + 88, kvDim), o11);
                o12 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p3, context.simdgroupMatrixLoad(value_cache, v3 + 96, kvDim), o12);
                o13 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p3, context.simdgroupMatrixLoad(value_cache, v3 + 104, kvDim), o13);
                o14 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p3, context.simdgroupMatrixLoad(value_cache, v3 + 112, kvDim), o14);
                o15 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                p3, context.simdgroupMatrixLoad(value_cache, v3 + 120, kvDim), o15);
            }
            int tail = lastBlock - block;
            if (tail >= 0 && tail < 4) {
                Matrix8x8Float pt = context.simdgroupMatrixLoad(ps, (sg << 8) + (tail << 3), 32);
                o0 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                pt, context.simdgroupMatrixLoad(sums, 0, 128), o0);
                o1 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                pt, context.simdgroupMatrixLoad(sums, 8, 128), o1);
                o2 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                pt, context.simdgroupMatrixLoad(sums, 16, 128), o2);
                o3 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                pt, context.simdgroupMatrixLoad(sums, 24, 128), o3);
                o4 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                pt, context.simdgroupMatrixLoad(sums, 32, 128), o4);
                o5 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                pt, context.simdgroupMatrixLoad(sums, 40, 128), o5);
                o6 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                pt, context.simdgroupMatrixLoad(sums, 48, 128), o6);
                o7 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                pt, context.simdgroupMatrixLoad(sums, 56, 128), o7);
                o8 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                pt, context.simdgroupMatrixLoad(sums, 64, 128), o8);
                o9 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                pt, context.simdgroupMatrixLoad(sums, 72, 128), o9);
                o10 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                pt, context.simdgroupMatrixLoad(sums, 80, 128), o10);
                o11 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                pt, context.simdgroupMatrixLoad(sums, 88, 128), o11);
                o12 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                pt, context.simdgroupMatrixLoad(sums, 96, 128), o12);
                o13 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                pt, context.simdgroupMatrixLoad(sums, 104, 128), o13);
                o14 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                pt, context.simdgroupMatrixLoad(sums, 112, 128), o14);
                o15 =
                        context.simdgroupMatrixMultiplyAccumulate(
                                pt, context.simdgroupMatrixLoad(sums, 120, 128), o15);
            }
        }
        context.localBarrier();
        context.simdgroupMatrixStore(o0, sums, (sg << 10) + 0, 128);
        context.simdgroupMatrixStore(o1, sums, (sg << 10) + 8, 128);
        context.simdgroupMatrixStore(o2, sums, (sg << 10) + 16, 128);
        context.simdgroupMatrixStore(o3, sums, (sg << 10) + 24, 128);
        context.simdgroupMatrixStore(o4, sums, (sg << 10) + 32, 128);
        context.simdgroupMatrixStore(o5, sums, (sg << 10) + 40, 128);
        context.simdgroupMatrixStore(o6, sums, (sg << 10) + 48, 128);
        context.simdgroupMatrixStore(o7, sums, (sg << 10) + 56, 128);
        context.simdgroupMatrixStore(o8, sums, (sg << 10) + 64, 128);
        context.simdgroupMatrixStore(o9, sums, (sg << 10) + 72, 128);
        context.simdgroupMatrixStore(o10, sums, (sg << 10) + 80, 128);
        context.simdgroupMatrixStore(o11, sums, (sg << 10) + 88, 128);
        context.simdgroupMatrixStore(o12, sums, (sg << 10) + 96, 128);
        context.simdgroupMatrixStore(o13, sums, (sg << 10) + 104, 128);
        context.simdgroupMatrixStore(o14, sums, (sg << 10) + 112, 128);
        context.simdgroupMatrixStore(o15, sums, (sg << 10) + 120, 128);
        if (lane < 8) {
            tops[(sg << 3) + lane] = m;
        }
        dens[tid] = l;
        context.localBarrier();
        for (int r = 0; r < 8; r++) {
            float best =
                    TornadoMath.max(
                            TornadoMath.max(tops[r], tops[r + 8]),
                            TornadoMath.max(tops[r + 16], tops[r + 24]));
            int headBase = (h0 + r) * splits * (headSize + 2);
            float sum = 0.0f;
            float den = 0.0f;
            for (int i = 0; i < 4; i++) {
                float mi = tops[(i << 3) + r];
                float f = mi == Float.NEGATIVE_INFINITY ? 0.0f : TornadoMath.exp(mi - best);
                int at = (i << 5) + r;
                sum += f * sums[(i << 10) + (r << 7) + tid];
                den += f * (dens[at] + dens[at + 8] + dens[at + 16] + dens[at + 24]);
            }
            att.set(headBase + s * headSize + tid, sum);
            if (tid == r) {
                att.set(headBase + splits * headSize + s, best);
                att.set(headBase + splits * headSize + splits + s, den);
            }
        }
    }

    /**
     * {@link
     * TransformerPagedKvBatchPrefillSimdgroupFP16Kernels#batchedFlashAttentionKVFP16PagedHead128Rows8}
     * over the window.
     */
    public static void prefillSimdgroupHead128Window(
            KernelContext context,
            IntArray batchStartPosHolder,
            FloatArray wrapQBatch,
            HalfFloatArray wrapKeyCache,
            HalfFloatArray wrapValueCache,
            FloatArray wrapXbBatch,
            int nHeads,
            int headSize,
            int kvDim,
            int kvMul,
            int layerIndex,
            IntArray blockTable,
            int blockCfg,
            int blockStride,
            int dim,
            int window) {
        float[] qs = context.allocateFloatLocalArray(1024);
        float[] ss = context.allocateFloatLocalArray(512);
        float[] dg = context.allocateFloatLocalArray(64);
        float[] vt = context.allocateFloatLocalArray(1024);
        int tid = context.localIdx;
        int sg = tid >> 5;
        int lane = tid & 31;
        int grp = context.groupIdx;
        int tile = grp / nHeads;
        int h = grp % nHeads;
        int active = batchStartPosHolder.get(1);
        int t0 = tile << 3;
        if (t0 >= active) {
            return;
        }
        int start = batchStartPosHolder.get(0);
        int slot = batchStartPosHolder.get(2);
        int layerOff = KvBlockAddress.layerOffset(layerIndex, kvDim, blockCfg);
        int headOff = (h / kvMul) * headSize;
        float scale = 1.0f / TornadoMath.sqrt(headSize);
        int lastValid = start + active - 1;
        int maxPos = start + TornadoMath.min(t0 + 7, active - 1);
        int lastGroup = maxPos & ~7;
        // The 64-key step holding the oldest key the first row sees.
        int firstStep = TornadoMath.max(start + t0 - window + 1, 0) & ~63;
        for (int e = tid; e < 1024; e += 128) {
            qs[e] =
                    wrapQBatch.get(
                                    TornadoMath.min(t0 + (e >> 7), active - 1) * dim
                                            + h * headSize
                                            + (e & 127))
                            * scale;
        }
        if (tid < 64) {
            dg[tid] = 0.0f;
        }
        context.localBarrier();
        int ra = sg;
        int rb = sg + 4;
        int posA = start + TornadoMath.min(t0 + ra, active - 1);
        int posB = start + TornadoMath.min(t0 + rb, active - 1);
        float mA = Float.NEGATIVE_INFINITY;
        float lA = 0.0f;
        float mB = Float.NEGATIVE_INFINITY;
        float lB = 0.0f;
        Matrix8x8Float zero = context.simdgroupMatrixZero();
        Matrix8x8Float o0 = context.simdgroupMatrixZero();
        Matrix8x8Float o1 = context.simdgroupMatrixZero();
        Matrix8x8Float o2 = context.simdgroupMatrixZero();
        Matrix8x8Float o3 = context.simdgroupMatrixZero();
        int dOff = sg << 5;
        for (int kb0 = firstStep; kb0 <= maxPos; kb0 += 64) {
            int kpA = kb0 + (sg << 4);
            int kpB = kpA + 8;
            int baseA =
                    KvBlockAddress.offset(
                                    blockTable,
                                    slot,
                                    TornadoMath.min(kpA, lastGroup),
                                    layerOff,
                                    kvDim,
                                    blockCfg,
                                    blockStride)
                            + headOff;
            int baseB =
                    KvBlockAddress.offset(
                                    blockTable,
                                    slot,
                                    TornadoMath.min(kpB, lastGroup),
                                    layerOff,
                                    kvDim,
                                    blockCfg,
                                    blockStride)
                            + headOff;
            Matrix8x8Float sA = context.simdgroupMatrixZero();
            Matrix8x8Float sB = context.simdgroupMatrixZero();
            Matrix8x8Float q0 = context.simdgroupMatrixLoad(qs, 0, 128);
            sA =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q0,
                            context.simdgroupMatrixLoadTransposed(wrapKeyCache, baseA + 0, kvDim),
                            sA);
            sB =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q0,
                            context.simdgroupMatrixLoadTransposed(wrapKeyCache, baseB + 0, kvDim),
                            sB);
            Matrix8x8Float q8 = context.simdgroupMatrixLoad(qs, 8, 128);
            sA =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q8,
                            context.simdgroupMatrixLoadTransposed(wrapKeyCache, baseA + 8, kvDim),
                            sA);
            sB =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q8,
                            context.simdgroupMatrixLoadTransposed(wrapKeyCache, baseB + 8, kvDim),
                            sB);
            Matrix8x8Float q16 = context.simdgroupMatrixLoad(qs, 16, 128);
            sA =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q16,
                            context.simdgroupMatrixLoadTransposed(wrapKeyCache, baseA + 16, kvDim),
                            sA);
            sB =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q16,
                            context.simdgroupMatrixLoadTransposed(wrapKeyCache, baseB + 16, kvDim),
                            sB);
            Matrix8x8Float q24 = context.simdgroupMatrixLoad(qs, 24, 128);
            sA =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q24,
                            context.simdgroupMatrixLoadTransposed(wrapKeyCache, baseA + 24, kvDim),
                            sA);
            sB =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q24,
                            context.simdgroupMatrixLoadTransposed(wrapKeyCache, baseB + 24, kvDim),
                            sB);
            Matrix8x8Float q32 = context.simdgroupMatrixLoad(qs, 32, 128);
            sA =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q32,
                            context.simdgroupMatrixLoadTransposed(wrapKeyCache, baseA + 32, kvDim),
                            sA);
            sB =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q32,
                            context.simdgroupMatrixLoadTransposed(wrapKeyCache, baseB + 32, kvDim),
                            sB);
            Matrix8x8Float q40 = context.simdgroupMatrixLoad(qs, 40, 128);
            sA =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q40,
                            context.simdgroupMatrixLoadTransposed(wrapKeyCache, baseA + 40, kvDim),
                            sA);
            sB =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q40,
                            context.simdgroupMatrixLoadTransposed(wrapKeyCache, baseB + 40, kvDim),
                            sB);
            Matrix8x8Float q48 = context.simdgroupMatrixLoad(qs, 48, 128);
            sA =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q48,
                            context.simdgroupMatrixLoadTransposed(wrapKeyCache, baseA + 48, kvDim),
                            sA);
            sB =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q48,
                            context.simdgroupMatrixLoadTransposed(wrapKeyCache, baseB + 48, kvDim),
                            sB);
            Matrix8x8Float q56 = context.simdgroupMatrixLoad(qs, 56, 128);
            sA =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q56,
                            context.simdgroupMatrixLoadTransposed(wrapKeyCache, baseA + 56, kvDim),
                            sA);
            sB =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q56,
                            context.simdgroupMatrixLoadTransposed(wrapKeyCache, baseB + 56, kvDim),
                            sB);
            Matrix8x8Float q64 = context.simdgroupMatrixLoad(qs, 64, 128);
            sA =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q64,
                            context.simdgroupMatrixLoadTransposed(wrapKeyCache, baseA + 64, kvDim),
                            sA);
            sB =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q64,
                            context.simdgroupMatrixLoadTransposed(wrapKeyCache, baseB + 64, kvDim),
                            sB);
            Matrix8x8Float q72 = context.simdgroupMatrixLoad(qs, 72, 128);
            sA =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q72,
                            context.simdgroupMatrixLoadTransposed(wrapKeyCache, baseA + 72, kvDim),
                            sA);
            sB =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q72,
                            context.simdgroupMatrixLoadTransposed(wrapKeyCache, baseB + 72, kvDim),
                            sB);
            Matrix8x8Float q80 = context.simdgroupMatrixLoad(qs, 80, 128);
            sA =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q80,
                            context.simdgroupMatrixLoadTransposed(wrapKeyCache, baseA + 80, kvDim),
                            sA);
            sB =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q80,
                            context.simdgroupMatrixLoadTransposed(wrapKeyCache, baseB + 80, kvDim),
                            sB);
            Matrix8x8Float q88 = context.simdgroupMatrixLoad(qs, 88, 128);
            sA =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q88,
                            context.simdgroupMatrixLoadTransposed(wrapKeyCache, baseA + 88, kvDim),
                            sA);
            sB =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q88,
                            context.simdgroupMatrixLoadTransposed(wrapKeyCache, baseB + 88, kvDim),
                            sB);
            Matrix8x8Float q96 = context.simdgroupMatrixLoad(qs, 96, 128);
            sA =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q96,
                            context.simdgroupMatrixLoadTransposed(wrapKeyCache, baseA + 96, kvDim),
                            sA);
            sB =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q96,
                            context.simdgroupMatrixLoadTransposed(wrapKeyCache, baseB + 96, kvDim),
                            sB);
            Matrix8x8Float q104 = context.simdgroupMatrixLoad(qs, 104, 128);
            sA =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q104,
                            context.simdgroupMatrixLoadTransposed(wrapKeyCache, baseA + 104, kvDim),
                            sA);
            sB =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q104,
                            context.simdgroupMatrixLoadTransposed(wrapKeyCache, baseB + 104, kvDim),
                            sB);
            Matrix8x8Float q112 = context.simdgroupMatrixLoad(qs, 112, 128);
            sA =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q112,
                            context.simdgroupMatrixLoadTransposed(wrapKeyCache, baseA + 112, kvDim),
                            sA);
            sB =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q112,
                            context.simdgroupMatrixLoadTransposed(wrapKeyCache, baseB + 112, kvDim),
                            sB);
            Matrix8x8Float q120 = context.simdgroupMatrixLoad(qs, 120, 128);
            sA =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q120,
                            context.simdgroupMatrixLoadTransposed(wrapKeyCache, baseA + 120, kvDim),
                            sA);
            sB =
                    context.simdgroupMatrixMultiplyAccumulate(
                            q120,
                            context.simdgroupMatrixLoadTransposed(wrapKeyCache, baseB + 120, kvDim),
                            sB);
            context.simdgroupMatrixStore(sA, ss, sg << 4, 64);
            context.simdgroupMatrixStore(sB, ss, (sg << 4) + 8, 64);
            context.localBarrier();
            float x1A =
                    inWindow(kb0 + lane, posA, window)
                            ? ss[(ra << 6) + lane]
                            : Float.NEGATIVE_INFINITY;
            float x2A =
                    inWindow(kb0 + lane + 32, posA, window)
                            ? ss[(ra << 6) + lane + 32]
                            : Float.NEGATIVE_INFINITY;
            float mxA = TornadoMath.max(x1A, x2A);
            mxA = TornadoMath.max(mxA, context.simdShuffleDown(mxA, 16));
            mxA = TornadoMath.max(mxA, context.simdShuffleDown(mxA, 8));
            mxA = TornadoMath.max(mxA, context.simdShuffleDown(mxA, 4));
            mxA = TornadoMath.max(mxA, context.simdShuffleDown(mxA, 2));
            mxA = TornadoMath.max(mxA, context.simdShuffleDown(mxA, 1));
            mxA = TornadoMath.max(mA, context.simdBroadcastFirst(mxA));
            float alA = mA == Float.NEGATIVE_INFINITY ? 0.0f : TornadoMath.exp(mA - mxA);
            float p1A = inWindow(kb0 + lane, posA, window) ? TornadoMath.exp(x1A - mxA) : 0.0f;
            float p2A = inWindow(kb0 + lane + 32, posA, window) ? TornadoMath.exp(x2A - mxA) : 0.0f;
            lA = lA * alA + context.simdSum(p1A + p2A);
            mA = mxA;
            ss[(ra << 6) + lane] = p1A;
            ss[(ra << 6) + lane + 32] = p2A;
            float x1B =
                    inWindow(kb0 + lane, posB, window)
                            ? ss[(rb << 6) + lane]
                            : Float.NEGATIVE_INFINITY;
            float x2B =
                    inWindow(kb0 + lane + 32, posB, window)
                            ? ss[(rb << 6) + lane + 32]
                            : Float.NEGATIVE_INFINITY;
            float mxB = TornadoMath.max(x1B, x2B);
            mxB = TornadoMath.max(mxB, context.simdShuffleDown(mxB, 16));
            mxB = TornadoMath.max(mxB, context.simdShuffleDown(mxB, 8));
            mxB = TornadoMath.max(mxB, context.simdShuffleDown(mxB, 4));
            mxB = TornadoMath.max(mxB, context.simdShuffleDown(mxB, 2));
            mxB = TornadoMath.max(mxB, context.simdShuffleDown(mxB, 1));
            mxB = TornadoMath.max(mB, context.simdBroadcastFirst(mxB));
            float alB = mB == Float.NEGATIVE_INFINITY ? 0.0f : TornadoMath.exp(mB - mxB);
            float p1B = inWindow(kb0 + lane, posB, window) ? TornadoMath.exp(x1B - mxB) : 0.0f;
            float p2B = inWindow(kb0 + lane + 32, posB, window) ? TornadoMath.exp(x2B - mxB) : 0.0f;
            lB = lB * alB + context.simdSum(p1B + p2B);
            mB = mxB;
            ss[(rb << 6) + lane] = p1B;
            ss[(rb << 6) + lane + 32] = p2B;
            if (lane == 0) {
                dg[ra * 9] = alA;
                dg[rb * 9] = alB;
            }
            context.localBarrier();
            Matrix8x8Float da = context.simdgroupMatrixLoad(dg, 0, 8);
            o0 = context.simdgroupMatrixMultiplyAccumulate(da, o0, zero);
            o1 = context.simdgroupMatrixMultiplyAccumulate(da, o1, zero);
            o2 = context.simdgroupMatrixMultiplyAccumulate(da, o2, zero);
            o3 = context.simdgroupMatrixMultiplyAccumulate(da, o3, zero);
            int kp0 = kb0 + 0;
            if (kp0 <= maxPos) {
                Matrix8x8Float p0 = context.simdgroupMatrixLoad(ss, 0, 64);
                if (kp0 + 7 > lastValid) {
                    for (int e = lane; e < 256; e += 32) {
                        int kp = kp0 + (e >> 5);
                        float vv = 0.0f;
                        if (kp <= lastValid) {
                            vv =
                                    wrapValueCache
                                            .get(
                                                    KvBlockAddress.offset(
                                                                    blockTable,
                                                                    slot,
                                                                    kp,
                                                                    layerOff,
                                                                    kvDim,
                                                                    blockCfg,
                                                                    blockStride)
                                                            + headOff
                                                            + dOff
                                                            + (e & 31))
                                            .getFloat32();
                        }
                        vt[(sg << 8) + e] = vv;
                    }
                    context.localBarrier();
                    o0 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p0, context.simdgroupMatrixLoad(vt, (sg << 8) + 0, 32), o0);
                    o1 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p0, context.simdgroupMatrixLoad(vt, (sg << 8) + 8, 32), o1);
                    o2 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p0, context.simdgroupMatrixLoad(vt, (sg << 8) + 16, 32), o2);
                    o3 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p0, context.simdgroupMatrixLoad(vt, (sg << 8) + 24, 32), o3);
                    context.localBarrier();
                } else {
                    int vb0 =
                            KvBlockAddress.offset(
                                            blockTable,
                                            slot,
                                            kp0,
                                            layerOff,
                                            kvDim,
                                            blockCfg,
                                            blockStride)
                                    + headOff
                                    + dOff;
                    o0 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p0,
                                    context.simdgroupMatrixLoad(wrapValueCache, vb0 + 0, kvDim),
                                    o0);
                    o1 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p0,
                                    context.simdgroupMatrixLoad(wrapValueCache, vb0 + 8, kvDim),
                                    o1);
                    o2 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p0,
                                    context.simdgroupMatrixLoad(wrapValueCache, vb0 + 16, kvDim),
                                    o2);
                    o3 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p0,
                                    context.simdgroupMatrixLoad(wrapValueCache, vb0 + 24, kvDim),
                                    o3);
                }
            }
            int kp1 = kb0 + 8;
            if (kp1 <= maxPos) {
                Matrix8x8Float p1 = context.simdgroupMatrixLoad(ss, 8, 64);
                if (kp1 + 7 > lastValid) {
                    for (int e = lane; e < 256; e += 32) {
                        int kp = kp1 + (e >> 5);
                        float vv = 0.0f;
                        if (kp <= lastValid) {
                            vv =
                                    wrapValueCache
                                            .get(
                                                    KvBlockAddress.offset(
                                                                    blockTable,
                                                                    slot,
                                                                    kp,
                                                                    layerOff,
                                                                    kvDim,
                                                                    blockCfg,
                                                                    blockStride)
                                                            + headOff
                                                            + dOff
                                                            + (e & 31))
                                            .getFloat32();
                        }
                        vt[(sg << 8) + e] = vv;
                    }
                    context.localBarrier();
                    o0 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p1, context.simdgroupMatrixLoad(vt, (sg << 8) + 0, 32), o0);
                    o1 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p1, context.simdgroupMatrixLoad(vt, (sg << 8) + 8, 32), o1);
                    o2 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p1, context.simdgroupMatrixLoad(vt, (sg << 8) + 16, 32), o2);
                    o3 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p1, context.simdgroupMatrixLoad(vt, (sg << 8) + 24, 32), o3);
                    context.localBarrier();
                } else {
                    int vb1 =
                            KvBlockAddress.offset(
                                            blockTable,
                                            slot,
                                            kp1,
                                            layerOff,
                                            kvDim,
                                            blockCfg,
                                            blockStride)
                                    + headOff
                                    + dOff;
                    o0 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p1,
                                    context.simdgroupMatrixLoad(wrapValueCache, vb1 + 0, kvDim),
                                    o0);
                    o1 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p1,
                                    context.simdgroupMatrixLoad(wrapValueCache, vb1 + 8, kvDim),
                                    o1);
                    o2 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p1,
                                    context.simdgroupMatrixLoad(wrapValueCache, vb1 + 16, kvDim),
                                    o2);
                    o3 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p1,
                                    context.simdgroupMatrixLoad(wrapValueCache, vb1 + 24, kvDim),
                                    o3);
                }
            }
            int kp2 = kb0 + 16;
            if (kp2 <= maxPos) {
                Matrix8x8Float p2 = context.simdgroupMatrixLoad(ss, 16, 64);
                if (kp2 + 7 > lastValid) {
                    for (int e = lane; e < 256; e += 32) {
                        int kp = kp2 + (e >> 5);
                        float vv = 0.0f;
                        if (kp <= lastValid) {
                            vv =
                                    wrapValueCache
                                            .get(
                                                    KvBlockAddress.offset(
                                                                    blockTable,
                                                                    slot,
                                                                    kp,
                                                                    layerOff,
                                                                    kvDim,
                                                                    blockCfg,
                                                                    blockStride)
                                                            + headOff
                                                            + dOff
                                                            + (e & 31))
                                            .getFloat32();
                        }
                        vt[(sg << 8) + e] = vv;
                    }
                    context.localBarrier();
                    o0 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p2, context.simdgroupMatrixLoad(vt, (sg << 8) + 0, 32), o0);
                    o1 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p2, context.simdgroupMatrixLoad(vt, (sg << 8) + 8, 32), o1);
                    o2 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p2, context.simdgroupMatrixLoad(vt, (sg << 8) + 16, 32), o2);
                    o3 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p2, context.simdgroupMatrixLoad(vt, (sg << 8) + 24, 32), o3);
                    context.localBarrier();
                } else {
                    int vb2 =
                            KvBlockAddress.offset(
                                            blockTable,
                                            slot,
                                            kp2,
                                            layerOff,
                                            kvDim,
                                            blockCfg,
                                            blockStride)
                                    + headOff
                                    + dOff;
                    o0 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p2,
                                    context.simdgroupMatrixLoad(wrapValueCache, vb2 + 0, kvDim),
                                    o0);
                    o1 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p2,
                                    context.simdgroupMatrixLoad(wrapValueCache, vb2 + 8, kvDim),
                                    o1);
                    o2 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p2,
                                    context.simdgroupMatrixLoad(wrapValueCache, vb2 + 16, kvDim),
                                    o2);
                    o3 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p2,
                                    context.simdgroupMatrixLoad(wrapValueCache, vb2 + 24, kvDim),
                                    o3);
                }
            }
            int kp3 = kb0 + 24;
            if (kp3 <= maxPos) {
                Matrix8x8Float p3 = context.simdgroupMatrixLoad(ss, 24, 64);
                if (kp3 + 7 > lastValid) {
                    for (int e = lane; e < 256; e += 32) {
                        int kp = kp3 + (e >> 5);
                        float vv = 0.0f;
                        if (kp <= lastValid) {
                            vv =
                                    wrapValueCache
                                            .get(
                                                    KvBlockAddress.offset(
                                                                    blockTable,
                                                                    slot,
                                                                    kp,
                                                                    layerOff,
                                                                    kvDim,
                                                                    blockCfg,
                                                                    blockStride)
                                                            + headOff
                                                            + dOff
                                                            + (e & 31))
                                            .getFloat32();
                        }
                        vt[(sg << 8) + e] = vv;
                    }
                    context.localBarrier();
                    o0 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p3, context.simdgroupMatrixLoad(vt, (sg << 8) + 0, 32), o0);
                    o1 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p3, context.simdgroupMatrixLoad(vt, (sg << 8) + 8, 32), o1);
                    o2 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p3, context.simdgroupMatrixLoad(vt, (sg << 8) + 16, 32), o2);
                    o3 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p3, context.simdgroupMatrixLoad(vt, (sg << 8) + 24, 32), o3);
                    context.localBarrier();
                } else {
                    int vb3 =
                            KvBlockAddress.offset(
                                            blockTable,
                                            slot,
                                            kp3,
                                            layerOff,
                                            kvDim,
                                            blockCfg,
                                            blockStride)
                                    + headOff
                                    + dOff;
                    o0 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p3,
                                    context.simdgroupMatrixLoad(wrapValueCache, vb3 + 0, kvDim),
                                    o0);
                    o1 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p3,
                                    context.simdgroupMatrixLoad(wrapValueCache, vb3 + 8, kvDim),
                                    o1);
                    o2 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p3,
                                    context.simdgroupMatrixLoad(wrapValueCache, vb3 + 16, kvDim),
                                    o2);
                    o3 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p3,
                                    context.simdgroupMatrixLoad(wrapValueCache, vb3 + 24, kvDim),
                                    o3);
                }
            }
            int kp4 = kb0 + 32;
            if (kp4 <= maxPos) {
                Matrix8x8Float p4 = context.simdgroupMatrixLoad(ss, 32, 64);
                if (kp4 + 7 > lastValid) {
                    for (int e = lane; e < 256; e += 32) {
                        int kp = kp4 + (e >> 5);
                        float vv = 0.0f;
                        if (kp <= lastValid) {
                            vv =
                                    wrapValueCache
                                            .get(
                                                    KvBlockAddress.offset(
                                                                    blockTable,
                                                                    slot,
                                                                    kp,
                                                                    layerOff,
                                                                    kvDim,
                                                                    blockCfg,
                                                                    blockStride)
                                                            + headOff
                                                            + dOff
                                                            + (e & 31))
                                            .getFloat32();
                        }
                        vt[(sg << 8) + e] = vv;
                    }
                    context.localBarrier();
                    o0 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p4, context.simdgroupMatrixLoad(vt, (sg << 8) + 0, 32), o0);
                    o1 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p4, context.simdgroupMatrixLoad(vt, (sg << 8) + 8, 32), o1);
                    o2 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p4, context.simdgroupMatrixLoad(vt, (sg << 8) + 16, 32), o2);
                    o3 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p4, context.simdgroupMatrixLoad(vt, (sg << 8) + 24, 32), o3);
                    context.localBarrier();
                } else {
                    int vb4 =
                            KvBlockAddress.offset(
                                            blockTable,
                                            slot,
                                            kp4,
                                            layerOff,
                                            kvDim,
                                            blockCfg,
                                            blockStride)
                                    + headOff
                                    + dOff;
                    o0 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p4,
                                    context.simdgroupMatrixLoad(wrapValueCache, vb4 + 0, kvDim),
                                    o0);
                    o1 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p4,
                                    context.simdgroupMatrixLoad(wrapValueCache, vb4 + 8, kvDim),
                                    o1);
                    o2 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p4,
                                    context.simdgroupMatrixLoad(wrapValueCache, vb4 + 16, kvDim),
                                    o2);
                    o3 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p4,
                                    context.simdgroupMatrixLoad(wrapValueCache, vb4 + 24, kvDim),
                                    o3);
                }
            }
            int kp5 = kb0 + 40;
            if (kp5 <= maxPos) {
                Matrix8x8Float p5 = context.simdgroupMatrixLoad(ss, 40, 64);
                if (kp5 + 7 > lastValid) {
                    for (int e = lane; e < 256; e += 32) {
                        int kp = kp5 + (e >> 5);
                        float vv = 0.0f;
                        if (kp <= lastValid) {
                            vv =
                                    wrapValueCache
                                            .get(
                                                    KvBlockAddress.offset(
                                                                    blockTable,
                                                                    slot,
                                                                    kp,
                                                                    layerOff,
                                                                    kvDim,
                                                                    blockCfg,
                                                                    blockStride)
                                                            + headOff
                                                            + dOff
                                                            + (e & 31))
                                            .getFloat32();
                        }
                        vt[(sg << 8) + e] = vv;
                    }
                    context.localBarrier();
                    o0 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p5, context.simdgroupMatrixLoad(vt, (sg << 8) + 0, 32), o0);
                    o1 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p5, context.simdgroupMatrixLoad(vt, (sg << 8) + 8, 32), o1);
                    o2 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p5, context.simdgroupMatrixLoad(vt, (sg << 8) + 16, 32), o2);
                    o3 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p5, context.simdgroupMatrixLoad(vt, (sg << 8) + 24, 32), o3);
                    context.localBarrier();
                } else {
                    int vb5 =
                            KvBlockAddress.offset(
                                            blockTable,
                                            slot,
                                            kp5,
                                            layerOff,
                                            kvDim,
                                            blockCfg,
                                            blockStride)
                                    + headOff
                                    + dOff;
                    o0 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p5,
                                    context.simdgroupMatrixLoad(wrapValueCache, vb5 + 0, kvDim),
                                    o0);
                    o1 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p5,
                                    context.simdgroupMatrixLoad(wrapValueCache, vb5 + 8, kvDim),
                                    o1);
                    o2 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p5,
                                    context.simdgroupMatrixLoad(wrapValueCache, vb5 + 16, kvDim),
                                    o2);
                    o3 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p5,
                                    context.simdgroupMatrixLoad(wrapValueCache, vb5 + 24, kvDim),
                                    o3);
                }
            }
            int kp6 = kb0 + 48;
            if (kp6 <= maxPos) {
                Matrix8x8Float p6 = context.simdgroupMatrixLoad(ss, 48, 64);
                if (kp6 + 7 > lastValid) {
                    for (int e = lane; e < 256; e += 32) {
                        int kp = kp6 + (e >> 5);
                        float vv = 0.0f;
                        if (kp <= lastValid) {
                            vv =
                                    wrapValueCache
                                            .get(
                                                    KvBlockAddress.offset(
                                                                    blockTable,
                                                                    slot,
                                                                    kp,
                                                                    layerOff,
                                                                    kvDim,
                                                                    blockCfg,
                                                                    blockStride)
                                                            + headOff
                                                            + dOff
                                                            + (e & 31))
                                            .getFloat32();
                        }
                        vt[(sg << 8) + e] = vv;
                    }
                    context.localBarrier();
                    o0 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p6, context.simdgroupMatrixLoad(vt, (sg << 8) + 0, 32), o0);
                    o1 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p6, context.simdgroupMatrixLoad(vt, (sg << 8) + 8, 32), o1);
                    o2 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p6, context.simdgroupMatrixLoad(vt, (sg << 8) + 16, 32), o2);
                    o3 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p6, context.simdgroupMatrixLoad(vt, (sg << 8) + 24, 32), o3);
                    context.localBarrier();
                } else {
                    int vb6 =
                            KvBlockAddress.offset(
                                            blockTable,
                                            slot,
                                            kp6,
                                            layerOff,
                                            kvDim,
                                            blockCfg,
                                            blockStride)
                                    + headOff
                                    + dOff;
                    o0 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p6,
                                    context.simdgroupMatrixLoad(wrapValueCache, vb6 + 0, kvDim),
                                    o0);
                    o1 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p6,
                                    context.simdgroupMatrixLoad(wrapValueCache, vb6 + 8, kvDim),
                                    o1);
                    o2 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p6,
                                    context.simdgroupMatrixLoad(wrapValueCache, vb6 + 16, kvDim),
                                    o2);
                    o3 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p6,
                                    context.simdgroupMatrixLoad(wrapValueCache, vb6 + 24, kvDim),
                                    o3);
                }
            }
            int kp7 = kb0 + 56;
            if (kp7 <= maxPos) {
                Matrix8x8Float p7 = context.simdgroupMatrixLoad(ss, 56, 64);
                if (kp7 + 7 > lastValid) {
                    for (int e = lane; e < 256; e += 32) {
                        int kp = kp7 + (e >> 5);
                        float vv = 0.0f;
                        if (kp <= lastValid) {
                            vv =
                                    wrapValueCache
                                            .get(
                                                    KvBlockAddress.offset(
                                                                    blockTable,
                                                                    slot,
                                                                    kp,
                                                                    layerOff,
                                                                    kvDim,
                                                                    blockCfg,
                                                                    blockStride)
                                                            + headOff
                                                            + dOff
                                                            + (e & 31))
                                            .getFloat32();
                        }
                        vt[(sg << 8) + e] = vv;
                    }
                    context.localBarrier();
                    o0 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p7, context.simdgroupMatrixLoad(vt, (sg << 8) + 0, 32), o0);
                    o1 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p7, context.simdgroupMatrixLoad(vt, (sg << 8) + 8, 32), o1);
                    o2 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p7, context.simdgroupMatrixLoad(vt, (sg << 8) + 16, 32), o2);
                    o3 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p7, context.simdgroupMatrixLoad(vt, (sg << 8) + 24, 32), o3);
                    context.localBarrier();
                } else {
                    int vb7 =
                            KvBlockAddress.offset(
                                            blockTable,
                                            slot,
                                            kp7,
                                            layerOff,
                                            kvDim,
                                            blockCfg,
                                            blockStride)
                                    + headOff
                                    + dOff;
                    o0 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p7,
                                    context.simdgroupMatrixLoad(wrapValueCache, vb7 + 0, kvDim),
                                    o0);
                    o1 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p7,
                                    context.simdgroupMatrixLoad(wrapValueCache, vb7 + 8, kvDim),
                                    o1);
                    o2 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p7,
                                    context.simdgroupMatrixLoad(wrapValueCache, vb7 + 16, kvDim),
                                    o2);
                    o3 =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    p7,
                                    context.simdgroupMatrixLoad(wrapValueCache, vb7 + 24, kvDim),
                                    o3);
                }
            }
            context.localBarrier();
        }
        if (lane == 0) {
            dg[ra * 9] = lA > 0.0f ? 1.0f / lA : 0.0f;
            dg[rb * 9] = lB > 0.0f ? 1.0f / lB : 0.0f;
        }
        context.localBarrier();
        Matrix8x8Float dn = context.simdgroupMatrixLoad(dg, 0, 8);
        o0 = context.simdgroupMatrixMultiplyAccumulate(dn, o0, zero);
        o1 = context.simdgroupMatrixMultiplyAccumulate(dn, o1, zero);
        o2 = context.simdgroupMatrixMultiplyAccumulate(dn, o2, zero);
        o3 = context.simdgroupMatrixMultiplyAccumulate(dn, o3, zero);
        int outBase = t0 * dim + h * headSize + dOff;
        if (t0 + 8 <= active) {
            context.simdgroupMatrixStore(o0, wrapXbBatch, outBase + 0, dim);
            context.simdgroupMatrixStore(o1, wrapXbBatch, outBase + 8, dim);
            context.simdgroupMatrixStore(o2, wrapXbBatch, outBase + 16, dim);
            context.simdgroupMatrixStore(o3, wrapXbBatch, outBase + 24, dim);
        } else {
            context.simdgroupMatrixStore(o0, vt, (sg << 8) + 0, 8);
            context.simdgroupMatrixStore(o1, vt, (sg << 8) + 64, 8);
            context.simdgroupMatrixStore(o2, vt, (sg << 8) + 128, 8);
            context.simdgroupMatrixStore(o3, vt, (sg << 8) + 192, 8);
            context.localBarrier();
            for (int e = lane; e < 256; e += 32) {
                int r = (e & 63) >> 3;
                if (t0 + r < active) {
                    wrapXbBatch.set(
                            outBase + r * dim + ((e >> 6) << 3) + (e & 7), vt[(sg << 8) + e]);
                }
            }
        }
    }

    /** {@link TensorCoreAttentionKernels#flashAttentionHead128} over the window. */
    public static void prefillTensorCoreHead128Window(
            KernelContext ctx,
            IntArray batchInfo,
            HalfFloatArray queries,
            HalfFloatArray keysT,
            HalfFloatArray values,
            HalfFloatArray out,
            int heads,
            int kvMul,
            int qDim,
            int rowBlocks,
            int paddedPositions,
            float scale,
            int window) {
        int[] kTile = ctx.allocateIntLocalArray(4096);
        int[] vTile = ctx.allocateIntLocalArray(4096);
        int[] pTile = ctx.allocateIntLocalArray(4 * 16 * 36);
        float[] rowMax = ctx.allocateFloatLocalArray(64);
        float[] rowInv = ctx.allocateFloatLocalArray(64);
        int tid = ctx.localIdx;
        int warp = tid >> 5;
        int lane = tid & 31;
        int quad = lane & 3;
        int h = ctx.groupIdx % heads;
        // The row blocks with the most keys start first.
        int wgRow = (rowBlocks - 1 - ctx.groupIdx / heads) * 64;
        int g = h / kvMul;
        int start = batchInfo.get(0);
        int tokens = batchInfo.get(1);
        int lastRow = Math.min(wgRow + 64, tokens);
        int blocks = lastRow > wgRow ? (start + lastRow + 63) / 64 : 0;
        // The 64-key block holding the oldest key the first row sees.
        int firstBlock = Math.max(start + wgRow - window + 1, 0) / 64;
        int rowBase = wgRow + warp * 16;
        int r0 = rowBase + (lane >> 2);
        int p0 = start + r0;
        int p1 = p0 + 8;
        // A 64-key block of one key/value head: 8192 halves of keys, then 8192 of values.
        int gBase = g * (paddedPositions / 64) * 8192;
        int qCol = h * 128;
        HalfFloat[] q0 = ctx.mmaLoadA(queries, rowBase, qCol + 0, qDim);
        HalfFloat[] q1 = ctx.mmaLoadA(queries, rowBase, qCol + 16, qDim);
        HalfFloat[] q2 = ctx.mmaLoadA(queries, rowBase, qCol + 32, qDim);
        HalfFloat[] q3 = ctx.mmaLoadA(queries, rowBase, qCol + 48, qDim);
        HalfFloat[] q4 = ctx.mmaLoadA(queries, rowBase, qCol + 64, qDim);
        HalfFloat[] q5 = ctx.mmaLoadA(queries, rowBase, qCol + 80, qDim);
        HalfFloat[] q6 = ctx.mmaLoadA(queries, rowBase, qCol + 96, qDim);
        HalfFloat[] q7 = ctx.mmaLoadA(queries, rowBase, qCol + 112, qDim);
        float m0 = -1.0e30f;
        float l0 = 0.0f;
        float m1 = -1.0e30f;
        float l1 = 0.0f;
        for (int kb = firstBlock; kb < blocks; kb++) {
            int key0 = kb * 64;
            int kSrc = gBase + kb * 8192;
            for (int i = tid; i < 1024; i += 128) {
                ctx.asyncCopyToLocal16(kTile, 4 * i, keysT, kSrc + 8 * i);
            }
            ctx.asyncCopyCommit();
            ctx.asyncCopyWaitGroup(0);
            ctx.localBarrier();
            float[] s0 = ctx.mmaFragment(0.0f);
            float[] s1 = ctx.mmaFragment(0.0f);
            float[] s2 = ctx.mmaFragment(0.0f);
            float[] s3 = ctx.mmaFragment(0.0f);
            float[] s4 = ctx.mmaFragment(0.0f);
            float[] s5 = ctx.mmaFragment(0.0f);
            float[] s6 = ctx.mmaFragment(0.0f);
            float[] s7 = ctx.mmaFragment(0.0f);
            s0 = ctx.mma(q0, ctx.mmaLoadB(kTile, 16, 0), s0, MMAShape.M16N8K16);
            s1 = ctx.mma(q0, ctx.mmaLoadB(kTile, 16, 2048), s1, MMAShape.M16N8K16);
            s2 = ctx.mma(q0, ctx.mmaLoadB(kTile, 16, 4096), s2, MMAShape.M16N8K16);
            s3 = ctx.mma(q0, ctx.mmaLoadB(kTile, 16, 6144), s3, MMAShape.M16N8K16);
            s4 = ctx.mma(q0, ctx.mmaLoadB(kTile, 16, 8192), s4, MMAShape.M16N8K16);
            s5 = ctx.mma(q0, ctx.mmaLoadB(kTile, 16, 10240), s5, MMAShape.M16N8K16);
            s6 = ctx.mma(q0, ctx.mmaLoadB(kTile, 16, 12288), s6, MMAShape.M16N8K16);
            s7 = ctx.mma(q0, ctx.mmaLoadB(kTile, 16, 14336), s7, MMAShape.M16N8K16);
            s0 = ctx.mma(q1, ctx.mmaLoadB(kTile, 16, 256), s0, MMAShape.M16N8K16);
            s1 = ctx.mma(q1, ctx.mmaLoadB(kTile, 16, 2304), s1, MMAShape.M16N8K16);
            s2 = ctx.mma(q1, ctx.mmaLoadB(kTile, 16, 4352), s2, MMAShape.M16N8K16);
            s3 = ctx.mma(q1, ctx.mmaLoadB(kTile, 16, 6400), s3, MMAShape.M16N8K16);
            s4 = ctx.mma(q1, ctx.mmaLoadB(kTile, 16, 8448), s4, MMAShape.M16N8K16);
            s5 = ctx.mma(q1, ctx.mmaLoadB(kTile, 16, 10496), s5, MMAShape.M16N8K16);
            s6 = ctx.mma(q1, ctx.mmaLoadB(kTile, 16, 12544), s6, MMAShape.M16N8K16);
            s7 = ctx.mma(q1, ctx.mmaLoadB(kTile, 16, 14592), s7, MMAShape.M16N8K16);
            s0 = ctx.mma(q2, ctx.mmaLoadB(kTile, 16, 512), s0, MMAShape.M16N8K16);
            s1 = ctx.mma(q2, ctx.mmaLoadB(kTile, 16, 2560), s1, MMAShape.M16N8K16);
            s2 = ctx.mma(q2, ctx.mmaLoadB(kTile, 16, 4608), s2, MMAShape.M16N8K16);
            s3 = ctx.mma(q2, ctx.mmaLoadB(kTile, 16, 6656), s3, MMAShape.M16N8K16);
            s4 = ctx.mma(q2, ctx.mmaLoadB(kTile, 16, 8704), s4, MMAShape.M16N8K16);
            s5 = ctx.mma(q2, ctx.mmaLoadB(kTile, 16, 10752), s5, MMAShape.M16N8K16);
            s6 = ctx.mma(q2, ctx.mmaLoadB(kTile, 16, 12800), s6, MMAShape.M16N8K16);
            s7 = ctx.mma(q2, ctx.mmaLoadB(kTile, 16, 14848), s7, MMAShape.M16N8K16);
            s0 = ctx.mma(q3, ctx.mmaLoadB(kTile, 16, 768), s0, MMAShape.M16N8K16);
            s1 = ctx.mma(q3, ctx.mmaLoadB(kTile, 16, 2816), s1, MMAShape.M16N8K16);
            s2 = ctx.mma(q3, ctx.mmaLoadB(kTile, 16, 4864), s2, MMAShape.M16N8K16);
            s3 = ctx.mma(q3, ctx.mmaLoadB(kTile, 16, 6912), s3, MMAShape.M16N8K16);
            s4 = ctx.mma(q3, ctx.mmaLoadB(kTile, 16, 8960), s4, MMAShape.M16N8K16);
            s5 = ctx.mma(q3, ctx.mmaLoadB(kTile, 16, 11008), s5, MMAShape.M16N8K16);
            s6 = ctx.mma(q3, ctx.mmaLoadB(kTile, 16, 13056), s6, MMAShape.M16N8K16);
            s7 = ctx.mma(q3, ctx.mmaLoadB(kTile, 16, 15104), s7, MMAShape.M16N8K16);
            s0 = ctx.mma(q4, ctx.mmaLoadB(kTile, 16, 1024), s0, MMAShape.M16N8K16);
            s1 = ctx.mma(q4, ctx.mmaLoadB(kTile, 16, 3072), s1, MMAShape.M16N8K16);
            s2 = ctx.mma(q4, ctx.mmaLoadB(kTile, 16, 5120), s2, MMAShape.M16N8K16);
            s3 = ctx.mma(q4, ctx.mmaLoadB(kTile, 16, 7168), s3, MMAShape.M16N8K16);
            s4 = ctx.mma(q4, ctx.mmaLoadB(kTile, 16, 9216), s4, MMAShape.M16N8K16);
            s5 = ctx.mma(q4, ctx.mmaLoadB(kTile, 16, 11264), s5, MMAShape.M16N8K16);
            s6 = ctx.mma(q4, ctx.mmaLoadB(kTile, 16, 13312), s6, MMAShape.M16N8K16);
            s7 = ctx.mma(q4, ctx.mmaLoadB(kTile, 16, 15360), s7, MMAShape.M16N8K16);
            s0 = ctx.mma(q5, ctx.mmaLoadB(kTile, 16, 1280), s0, MMAShape.M16N8K16);
            s1 = ctx.mma(q5, ctx.mmaLoadB(kTile, 16, 3328), s1, MMAShape.M16N8K16);
            s2 = ctx.mma(q5, ctx.mmaLoadB(kTile, 16, 5376), s2, MMAShape.M16N8K16);
            s3 = ctx.mma(q5, ctx.mmaLoadB(kTile, 16, 7424), s3, MMAShape.M16N8K16);
            s4 = ctx.mma(q5, ctx.mmaLoadB(kTile, 16, 9472), s4, MMAShape.M16N8K16);
            s5 = ctx.mma(q5, ctx.mmaLoadB(kTile, 16, 11520), s5, MMAShape.M16N8K16);
            s6 = ctx.mma(q5, ctx.mmaLoadB(kTile, 16, 13568), s6, MMAShape.M16N8K16);
            s7 = ctx.mma(q5, ctx.mmaLoadB(kTile, 16, 15616), s7, MMAShape.M16N8K16);
            s0 = ctx.mma(q6, ctx.mmaLoadB(kTile, 16, 1536), s0, MMAShape.M16N8K16);
            s1 = ctx.mma(q6, ctx.mmaLoadB(kTile, 16, 3584), s1, MMAShape.M16N8K16);
            s2 = ctx.mma(q6, ctx.mmaLoadB(kTile, 16, 5632), s2, MMAShape.M16N8K16);
            s3 = ctx.mma(q6, ctx.mmaLoadB(kTile, 16, 7680), s3, MMAShape.M16N8K16);
            s4 = ctx.mma(q6, ctx.mmaLoadB(kTile, 16, 9728), s4, MMAShape.M16N8K16);
            s5 = ctx.mma(q6, ctx.mmaLoadB(kTile, 16, 11776), s5, MMAShape.M16N8K16);
            s6 = ctx.mma(q6, ctx.mmaLoadB(kTile, 16, 13824), s6, MMAShape.M16N8K16);
            s7 = ctx.mma(q6, ctx.mmaLoadB(kTile, 16, 15872), s7, MMAShape.M16N8K16);
            s0 = ctx.mma(q7, ctx.mmaLoadB(kTile, 16, 1792), s0, MMAShape.M16N8K16);
            s1 = ctx.mma(q7, ctx.mmaLoadB(kTile, 16, 3840), s1, MMAShape.M16N8K16);
            s2 = ctx.mma(q7, ctx.mmaLoadB(kTile, 16, 5888), s2, MMAShape.M16N8K16);
            s3 = ctx.mma(q7, ctx.mmaLoadB(kTile, 16, 7936), s3, MMAShape.M16N8K16);
            s4 = ctx.mma(q7, ctx.mmaLoadB(kTile, 16, 9984), s4, MMAShape.M16N8K16);
            s5 = ctx.mma(q7, ctx.mmaLoadB(kTile, 16, 12032), s5, MMAShape.M16N8K16);
            s6 = ctx.mma(q7, ctx.mmaLoadB(kTile, 16, 14080), s6, MMAShape.M16N8K16);
            s7 = ctx.mma(q7, ctx.mmaLoadB(kTile, 16, 16128), s7, MMAShape.M16N8K16);
            ctx.localBarrier();
            int c = key0 + 2 * quad;
            float a00 = inWindow(c, p0, window) ? s0[0] * scale : -1.0e30f;
            float a01 = inWindow(c + 1, p0, window) ? s0[1] * scale : -1.0e30f;
            float a02 = inWindow(c, p1, window) ? s0[2] * scale : -1.0e30f;
            float a03 = inWindow(c + 1, p1, window) ? s0[3] * scale : -1.0e30f;
            float a10 = inWindow(c + 8, p0, window) ? s1[0] * scale : -1.0e30f;
            float a11 = inWindow(c + 9, p0, window) ? s1[1] * scale : -1.0e30f;
            float a12 = inWindow(c + 8, p1, window) ? s1[2] * scale : -1.0e30f;
            float a13 = inWindow(c + 9, p1, window) ? s1[3] * scale : -1.0e30f;
            float a20 = inWindow(c + 16, p0, window) ? s2[0] * scale : -1.0e30f;
            float a21 = inWindow(c + 17, p0, window) ? s2[1] * scale : -1.0e30f;
            float a22 = inWindow(c + 16, p1, window) ? s2[2] * scale : -1.0e30f;
            float a23 = inWindow(c + 17, p1, window) ? s2[3] * scale : -1.0e30f;
            float a30 = inWindow(c + 24, p0, window) ? s3[0] * scale : -1.0e30f;
            float a31 = inWindow(c + 25, p0, window) ? s3[1] * scale : -1.0e30f;
            float a32 = inWindow(c + 24, p1, window) ? s3[2] * scale : -1.0e30f;
            float a33 = inWindow(c + 25, p1, window) ? s3[3] * scale : -1.0e30f;
            float a40 = inWindow(c + 32, p0, window) ? s4[0] * scale : -1.0e30f;
            float a41 = inWindow(c + 33, p0, window) ? s4[1] * scale : -1.0e30f;
            float a42 = inWindow(c + 32, p1, window) ? s4[2] * scale : -1.0e30f;
            float a43 = inWindow(c + 33, p1, window) ? s4[3] * scale : -1.0e30f;
            float a50 = inWindow(c + 40, p0, window) ? s5[0] * scale : -1.0e30f;
            float a51 = inWindow(c + 41, p0, window) ? s5[1] * scale : -1.0e30f;
            float a52 = inWindow(c + 40, p1, window) ? s5[2] * scale : -1.0e30f;
            float a53 = inWindow(c + 41, p1, window) ? s5[3] * scale : -1.0e30f;
            float a60 = inWindow(c + 48, p0, window) ? s6[0] * scale : -1.0e30f;
            float a61 = inWindow(c + 49, p0, window) ? s6[1] * scale : -1.0e30f;
            float a62 = inWindow(c + 48, p1, window) ? s6[2] * scale : -1.0e30f;
            float a63 = inWindow(c + 49, p1, window) ? s6[3] * scale : -1.0e30f;
            float a70 = inWindow(c + 56, p0, window) ? s7[0] * scale : -1.0e30f;
            float a71 = inWindow(c + 57, p0, window) ? s7[1] * scale : -1.0e30f;
            float a72 = inWindow(c + 56, p1, window) ? s7[2] * scale : -1.0e30f;
            float a73 = inWindow(c + 57, p1, window) ? s7[3] * scale : -1.0e30f;
            float b0 =
                    TornadoMath.max(
                            TornadoMath.max(
                                    TornadoMath.max(
                                            TornadoMath.max(
                                                    TornadoMath.max(
                                                            TornadoMath.max(
                                                                    TornadoMath.max(
                                                                            TornadoMath.max(
                                                                                    TornadoMath.max(
                                                                                            TornadoMath
                                                                                                    .max(
                                                                                                            TornadoMath
                                                                                                                    .max(
                                                                                                                            TornadoMath
                                                                                                                                    .max(
                                                                                                                                            TornadoMath
                                                                                                                                                    .max(
                                                                                                                                                            TornadoMath
                                                                                                                                                                    .max(
                                                                                                                                                                            TornadoMath
                                                                                                                                                                                    .max(
                                                                                                                                                                                            a00,
                                                                                                                                                                                            a01),
                                                                                                                                                                            a10),
                                                                                                                                                            a11),
                                                                                                                                            a20),
                                                                                                                            a21),
                                                                                                            a30),
                                                                                            a31),
                                                                                    a40),
                                                                            a41),
                                                                    a50),
                                                            a51),
                                                    a60),
                                            a61),
                                    a70),
                            a71);
            float b1 =
                    TornadoMath.max(
                            TornadoMath.max(
                                    TornadoMath.max(
                                            TornadoMath.max(
                                                    TornadoMath.max(
                                                            TornadoMath.max(
                                                                    TornadoMath.max(
                                                                            TornadoMath.max(
                                                                                    TornadoMath.max(
                                                                                            TornadoMath
                                                                                                    .max(
                                                                                                            TornadoMath
                                                                                                                    .max(
                                                                                                                            TornadoMath
                                                                                                                                    .max(
                                                                                                                                            TornadoMath
                                                                                                                                                    .max(
                                                                                                                                                            TornadoMath
                                                                                                                                                                    .max(
                                                                                                                                                                            TornadoMath
                                                                                                                                                                                    .max(
                                                                                                                                                                                            a02,
                                                                                                                                                                                            a03),
                                                                                                                                                                            a12),
                                                                                                                                                            a13),
                                                                                                                                            a22),
                                                                                                                            a23),
                                                                                                            a32),
                                                                                            a33),
                                                                                    a42),
                                                                            a43),
                                                                    a52),
                                                            a53),
                                                    a62),
                                            a63),
                                    a72),
                            a73);
            float n0 = TornadoMath.max(m0, b0);
            float n1 = TornadoMath.max(m1, b1);
            float e0 =
                    TornadoMath.exp(a00 - n0)
                            + TornadoMath.exp(a01 - n0)
                            + TornadoMath.exp(a10 - n0)
                            + TornadoMath.exp(a11 - n0)
                            + TornadoMath.exp(a20 - n0)
                            + TornadoMath.exp(a21 - n0)
                            + TornadoMath.exp(a30 - n0)
                            + TornadoMath.exp(a31 - n0)
                            + TornadoMath.exp(a40 - n0)
                            + TornadoMath.exp(a41 - n0)
                            + TornadoMath.exp(a50 - n0)
                            + TornadoMath.exp(a51 - n0)
                            + TornadoMath.exp(a60 - n0)
                            + TornadoMath.exp(a61 - n0)
                            + TornadoMath.exp(a70 - n0)
                            + TornadoMath.exp(a71 - n0);
            float e1 =
                    TornadoMath.exp(a02 - n1)
                            + TornadoMath.exp(a03 - n1)
                            + TornadoMath.exp(a12 - n1)
                            + TornadoMath.exp(a13 - n1)
                            + TornadoMath.exp(a22 - n1)
                            + TornadoMath.exp(a23 - n1)
                            + TornadoMath.exp(a32 - n1)
                            + TornadoMath.exp(a33 - n1)
                            + TornadoMath.exp(a42 - n1)
                            + TornadoMath.exp(a43 - n1)
                            + TornadoMath.exp(a52 - n1)
                            + TornadoMath.exp(a53 - n1)
                            + TornadoMath.exp(a62 - n1)
                            + TornadoMath.exp(a63 - n1)
                            + TornadoMath.exp(a72 - n1)
                            + TornadoMath.exp(a73 - n1);
            l0 = l0 * TornadoMath.exp(m0 - n0) + e0;
            l1 = l1 * TornadoMath.exp(m1 - n1) + e1;
            m0 = n0;
            m1 = n1;
        }
        // Each row's four lanes merge their maxima and sums into the first one.
        float om01 = ctx.simdShuffleDown(m0, 1);
        float ol01 = ctx.simdShuffleDown(l0, 1);
        float mm01 = TornadoMath.max(m0, om01);
        l0 = l0 * TornadoMath.exp(m0 - mm01) + ol01 * TornadoMath.exp(om01 - mm01);
        m0 = mm01;
        float om11 = ctx.simdShuffleDown(m1, 1);
        float ol11 = ctx.simdShuffleDown(l1, 1);
        float mm11 = TornadoMath.max(m1, om11);
        l1 = l1 * TornadoMath.exp(m1 - mm11) + ol11 * TornadoMath.exp(om11 - mm11);
        m1 = mm11;
        float om02 = ctx.simdShuffleDown(m0, 2);
        float ol02 = ctx.simdShuffleDown(l0, 2);
        float mm02 = TornadoMath.max(m0, om02);
        l0 = l0 * TornadoMath.exp(m0 - mm02) + ol02 * TornadoMath.exp(om02 - mm02);
        m0 = mm02;
        float om12 = ctx.simdShuffleDown(m1, 2);
        float ol12 = ctx.simdShuffleDown(l1, 2);
        float mm12 = TornadoMath.max(m1, om12);
        l1 = l1 * TornadoMath.exp(m1 - mm12) + ol12 * TornadoMath.exp(om12 - mm12);
        m1 = mm12;
        int statRow = warp * 16 + (lane >> 2);
        if (quad == 0) {
            rowMax[statRow] = m0;
            rowInv[statRow] = 1.0f / TornadoMath.max(l0, 1.0e-30f);
            rowMax[statRow + 8] = m1;
            rowInv[statRow + 8] = 1.0f / TornadoMath.max(l1, 1.0e-30f);
        }
        ctx.localBarrier();
        float x0 = rowMax[statRow];
        float i0 = rowInv[statRow];
        float x1 = rowMax[statRow + 8];
        float i1 = rowInv[statRow + 8];
        float[] o0 = ctx.mmaFragment(0.0f);
        float[] o1 = ctx.mmaFragment(0.0f);
        float[] o2 = ctx.mmaFragment(0.0f);
        float[] o3 = ctx.mmaFragment(0.0f);
        float[] o4 = ctx.mmaFragment(0.0f);
        float[] o5 = ctx.mmaFragment(0.0f);
        float[] o6 = ctx.mmaFragment(0.0f);
        float[] o7 = ctx.mmaFragment(0.0f);
        float[] o8 = ctx.mmaFragment(0.0f);
        float[] o9 = ctx.mmaFragment(0.0f);
        float[] o10 = ctx.mmaFragment(0.0f);
        float[] o11 = ctx.mmaFragment(0.0f);
        float[] o12 = ctx.mmaFragment(0.0f);
        float[] o13 = ctx.mmaFragment(0.0f);
        float[] o14 = ctx.mmaFragment(0.0f);
        float[] o15 = ctx.mmaFragment(0.0f);
        // The warp's probabilities in FP16, 16 rows of 64 keys, rows 72 halves apart.
        int pRow0 = warp * 576 + (lane >> 2) * 36 + quad;
        int pRow1 = pRow0 + 288;
        int pBytes = warp * 2304;
        for (int kb = firstBlock; kb < blocks; kb++) {
            int key0 = kb * 64;
            int kSrc = gBase + kb * 8192;
            for (int i = tid; i < 1024; i += 128) {
                ctx.asyncCopyToLocal16(kTile, 4 * i, keysT, kSrc + 8 * i);
                ctx.asyncCopyToLocal16(vTile, 4 * i, values, kSrc + 8 * i);
            }
            ctx.asyncCopyCommit();
            ctx.asyncCopyWaitGroup(0);
            ctx.localBarrier();
            float[] s0 = ctx.mmaFragment(0.0f);
            float[] s1 = ctx.mmaFragment(0.0f);
            float[] s2 = ctx.mmaFragment(0.0f);
            float[] s3 = ctx.mmaFragment(0.0f);
            float[] s4 = ctx.mmaFragment(0.0f);
            float[] s5 = ctx.mmaFragment(0.0f);
            float[] s6 = ctx.mmaFragment(0.0f);
            float[] s7 = ctx.mmaFragment(0.0f);
            s0 = ctx.mma(q0, ctx.mmaLoadB(kTile, 16, 0), s0, MMAShape.M16N8K16);
            s1 = ctx.mma(q0, ctx.mmaLoadB(kTile, 16, 2048), s1, MMAShape.M16N8K16);
            s2 = ctx.mma(q0, ctx.mmaLoadB(kTile, 16, 4096), s2, MMAShape.M16N8K16);
            s3 = ctx.mma(q0, ctx.mmaLoadB(kTile, 16, 6144), s3, MMAShape.M16N8K16);
            s4 = ctx.mma(q0, ctx.mmaLoadB(kTile, 16, 8192), s4, MMAShape.M16N8K16);
            s5 = ctx.mma(q0, ctx.mmaLoadB(kTile, 16, 10240), s5, MMAShape.M16N8K16);
            s6 = ctx.mma(q0, ctx.mmaLoadB(kTile, 16, 12288), s6, MMAShape.M16N8K16);
            s7 = ctx.mma(q0, ctx.mmaLoadB(kTile, 16, 14336), s7, MMAShape.M16N8K16);
            s0 = ctx.mma(q1, ctx.mmaLoadB(kTile, 16, 256), s0, MMAShape.M16N8K16);
            s1 = ctx.mma(q1, ctx.mmaLoadB(kTile, 16, 2304), s1, MMAShape.M16N8K16);
            s2 = ctx.mma(q1, ctx.mmaLoadB(kTile, 16, 4352), s2, MMAShape.M16N8K16);
            s3 = ctx.mma(q1, ctx.mmaLoadB(kTile, 16, 6400), s3, MMAShape.M16N8K16);
            s4 = ctx.mma(q1, ctx.mmaLoadB(kTile, 16, 8448), s4, MMAShape.M16N8K16);
            s5 = ctx.mma(q1, ctx.mmaLoadB(kTile, 16, 10496), s5, MMAShape.M16N8K16);
            s6 = ctx.mma(q1, ctx.mmaLoadB(kTile, 16, 12544), s6, MMAShape.M16N8K16);
            s7 = ctx.mma(q1, ctx.mmaLoadB(kTile, 16, 14592), s7, MMAShape.M16N8K16);
            s0 = ctx.mma(q2, ctx.mmaLoadB(kTile, 16, 512), s0, MMAShape.M16N8K16);
            s1 = ctx.mma(q2, ctx.mmaLoadB(kTile, 16, 2560), s1, MMAShape.M16N8K16);
            s2 = ctx.mma(q2, ctx.mmaLoadB(kTile, 16, 4608), s2, MMAShape.M16N8K16);
            s3 = ctx.mma(q2, ctx.mmaLoadB(kTile, 16, 6656), s3, MMAShape.M16N8K16);
            s4 = ctx.mma(q2, ctx.mmaLoadB(kTile, 16, 8704), s4, MMAShape.M16N8K16);
            s5 = ctx.mma(q2, ctx.mmaLoadB(kTile, 16, 10752), s5, MMAShape.M16N8K16);
            s6 = ctx.mma(q2, ctx.mmaLoadB(kTile, 16, 12800), s6, MMAShape.M16N8K16);
            s7 = ctx.mma(q2, ctx.mmaLoadB(kTile, 16, 14848), s7, MMAShape.M16N8K16);
            s0 = ctx.mma(q3, ctx.mmaLoadB(kTile, 16, 768), s0, MMAShape.M16N8K16);
            s1 = ctx.mma(q3, ctx.mmaLoadB(kTile, 16, 2816), s1, MMAShape.M16N8K16);
            s2 = ctx.mma(q3, ctx.mmaLoadB(kTile, 16, 4864), s2, MMAShape.M16N8K16);
            s3 = ctx.mma(q3, ctx.mmaLoadB(kTile, 16, 6912), s3, MMAShape.M16N8K16);
            s4 = ctx.mma(q3, ctx.mmaLoadB(kTile, 16, 8960), s4, MMAShape.M16N8K16);
            s5 = ctx.mma(q3, ctx.mmaLoadB(kTile, 16, 11008), s5, MMAShape.M16N8K16);
            s6 = ctx.mma(q3, ctx.mmaLoadB(kTile, 16, 13056), s6, MMAShape.M16N8K16);
            s7 = ctx.mma(q3, ctx.mmaLoadB(kTile, 16, 15104), s7, MMAShape.M16N8K16);
            s0 = ctx.mma(q4, ctx.mmaLoadB(kTile, 16, 1024), s0, MMAShape.M16N8K16);
            s1 = ctx.mma(q4, ctx.mmaLoadB(kTile, 16, 3072), s1, MMAShape.M16N8K16);
            s2 = ctx.mma(q4, ctx.mmaLoadB(kTile, 16, 5120), s2, MMAShape.M16N8K16);
            s3 = ctx.mma(q4, ctx.mmaLoadB(kTile, 16, 7168), s3, MMAShape.M16N8K16);
            s4 = ctx.mma(q4, ctx.mmaLoadB(kTile, 16, 9216), s4, MMAShape.M16N8K16);
            s5 = ctx.mma(q4, ctx.mmaLoadB(kTile, 16, 11264), s5, MMAShape.M16N8K16);
            s6 = ctx.mma(q4, ctx.mmaLoadB(kTile, 16, 13312), s6, MMAShape.M16N8K16);
            s7 = ctx.mma(q4, ctx.mmaLoadB(kTile, 16, 15360), s7, MMAShape.M16N8K16);
            s0 = ctx.mma(q5, ctx.mmaLoadB(kTile, 16, 1280), s0, MMAShape.M16N8K16);
            s1 = ctx.mma(q5, ctx.mmaLoadB(kTile, 16, 3328), s1, MMAShape.M16N8K16);
            s2 = ctx.mma(q5, ctx.mmaLoadB(kTile, 16, 5376), s2, MMAShape.M16N8K16);
            s3 = ctx.mma(q5, ctx.mmaLoadB(kTile, 16, 7424), s3, MMAShape.M16N8K16);
            s4 = ctx.mma(q5, ctx.mmaLoadB(kTile, 16, 9472), s4, MMAShape.M16N8K16);
            s5 = ctx.mma(q5, ctx.mmaLoadB(kTile, 16, 11520), s5, MMAShape.M16N8K16);
            s6 = ctx.mma(q5, ctx.mmaLoadB(kTile, 16, 13568), s6, MMAShape.M16N8K16);
            s7 = ctx.mma(q5, ctx.mmaLoadB(kTile, 16, 15616), s7, MMAShape.M16N8K16);
            s0 = ctx.mma(q6, ctx.mmaLoadB(kTile, 16, 1536), s0, MMAShape.M16N8K16);
            s1 = ctx.mma(q6, ctx.mmaLoadB(kTile, 16, 3584), s1, MMAShape.M16N8K16);
            s2 = ctx.mma(q6, ctx.mmaLoadB(kTile, 16, 5632), s2, MMAShape.M16N8K16);
            s3 = ctx.mma(q6, ctx.mmaLoadB(kTile, 16, 7680), s3, MMAShape.M16N8K16);
            s4 = ctx.mma(q6, ctx.mmaLoadB(kTile, 16, 9728), s4, MMAShape.M16N8K16);
            s5 = ctx.mma(q6, ctx.mmaLoadB(kTile, 16, 11776), s5, MMAShape.M16N8K16);
            s6 = ctx.mma(q6, ctx.mmaLoadB(kTile, 16, 13824), s6, MMAShape.M16N8K16);
            s7 = ctx.mma(q6, ctx.mmaLoadB(kTile, 16, 15872), s7, MMAShape.M16N8K16);
            s0 = ctx.mma(q7, ctx.mmaLoadB(kTile, 16, 1792), s0, MMAShape.M16N8K16);
            s1 = ctx.mma(q7, ctx.mmaLoadB(kTile, 16, 3840), s1, MMAShape.M16N8K16);
            s2 = ctx.mma(q7, ctx.mmaLoadB(kTile, 16, 5888), s2, MMAShape.M16N8K16);
            s3 = ctx.mma(q7, ctx.mmaLoadB(kTile, 16, 7936), s3, MMAShape.M16N8K16);
            s4 = ctx.mma(q7, ctx.mmaLoadB(kTile, 16, 9984), s4, MMAShape.M16N8K16);
            s5 = ctx.mma(q7, ctx.mmaLoadB(kTile, 16, 12032), s5, MMAShape.M16N8K16);
            s6 = ctx.mma(q7, ctx.mmaLoadB(kTile, 16, 14080), s6, MMAShape.M16N8K16);
            s7 = ctx.mma(q7, ctx.mmaLoadB(kTile, 16, 16128), s7, MMAShape.M16N8K16);
            int c = key0 + 2 * quad;
            float w00 = inWindow(c, p0, window) ? TornadoMath.exp(s0[0] * scale - x0) * i0 : 0.0f;
            float w01 =
                    inWindow(c + 1, p0, window) ? TornadoMath.exp(s0[1] * scale - x0) * i0 : 0.0f;
            float w02 = inWindow(c, p1, window) ? TornadoMath.exp(s0[2] * scale - x1) * i1 : 0.0f;
            float w03 =
                    inWindow(c + 1, p1, window) ? TornadoMath.exp(s0[3] * scale - x1) * i1 : 0.0f;
            pTile[pRow0 + 0] =
                    (new HalfFloat(w00).getHalfFloatValue() & 0xFFFF)
                            | (new HalfFloat(w01).getHalfFloatValue() << 16);
            pTile[pRow1 + 0] =
                    (new HalfFloat(w02).getHalfFloatValue() & 0xFFFF)
                            | (new HalfFloat(w03).getHalfFloatValue() << 16);
            float w10 =
                    inWindow(c + 8, p0, window) ? TornadoMath.exp(s1[0] * scale - x0) * i0 : 0.0f;
            float w11 =
                    inWindow(c + 9, p0, window) ? TornadoMath.exp(s1[1] * scale - x0) * i0 : 0.0f;
            float w12 =
                    inWindow(c + 8, p1, window) ? TornadoMath.exp(s1[2] * scale - x1) * i1 : 0.0f;
            float w13 =
                    inWindow(c + 9, p1, window) ? TornadoMath.exp(s1[3] * scale - x1) * i1 : 0.0f;
            pTile[pRow0 + 4] =
                    (new HalfFloat(w10).getHalfFloatValue() & 0xFFFF)
                            | (new HalfFloat(w11).getHalfFloatValue() << 16);
            pTile[pRow1 + 4] =
                    (new HalfFloat(w12).getHalfFloatValue() & 0xFFFF)
                            | (new HalfFloat(w13).getHalfFloatValue() << 16);
            float w20 =
                    inWindow(c + 16, p0, window) ? TornadoMath.exp(s2[0] * scale - x0) * i0 : 0.0f;
            float w21 =
                    inWindow(c + 17, p0, window) ? TornadoMath.exp(s2[1] * scale - x0) * i0 : 0.0f;
            float w22 =
                    inWindow(c + 16, p1, window) ? TornadoMath.exp(s2[2] * scale - x1) * i1 : 0.0f;
            float w23 =
                    inWindow(c + 17, p1, window) ? TornadoMath.exp(s2[3] * scale - x1) * i1 : 0.0f;
            pTile[pRow0 + 8] =
                    (new HalfFloat(w20).getHalfFloatValue() & 0xFFFF)
                            | (new HalfFloat(w21).getHalfFloatValue() << 16);
            pTile[pRow1 + 8] =
                    (new HalfFloat(w22).getHalfFloatValue() & 0xFFFF)
                            | (new HalfFloat(w23).getHalfFloatValue() << 16);
            float w30 =
                    inWindow(c + 24, p0, window) ? TornadoMath.exp(s3[0] * scale - x0) * i0 : 0.0f;
            float w31 =
                    inWindow(c + 25, p0, window) ? TornadoMath.exp(s3[1] * scale - x0) * i0 : 0.0f;
            float w32 =
                    inWindow(c + 24, p1, window) ? TornadoMath.exp(s3[2] * scale - x1) * i1 : 0.0f;
            float w33 =
                    inWindow(c + 25, p1, window) ? TornadoMath.exp(s3[3] * scale - x1) * i1 : 0.0f;
            pTile[pRow0 + 12] =
                    (new HalfFloat(w30).getHalfFloatValue() & 0xFFFF)
                            | (new HalfFloat(w31).getHalfFloatValue() << 16);
            pTile[pRow1 + 12] =
                    (new HalfFloat(w32).getHalfFloatValue() & 0xFFFF)
                            | (new HalfFloat(w33).getHalfFloatValue() << 16);
            float w40 =
                    inWindow(c + 32, p0, window) ? TornadoMath.exp(s4[0] * scale - x0) * i0 : 0.0f;
            float w41 =
                    inWindow(c + 33, p0, window) ? TornadoMath.exp(s4[1] * scale - x0) * i0 : 0.0f;
            float w42 =
                    inWindow(c + 32, p1, window) ? TornadoMath.exp(s4[2] * scale - x1) * i1 : 0.0f;
            float w43 =
                    inWindow(c + 33, p1, window) ? TornadoMath.exp(s4[3] * scale - x1) * i1 : 0.0f;
            pTile[pRow0 + 16] =
                    (new HalfFloat(w40).getHalfFloatValue() & 0xFFFF)
                            | (new HalfFloat(w41).getHalfFloatValue() << 16);
            pTile[pRow1 + 16] =
                    (new HalfFloat(w42).getHalfFloatValue() & 0xFFFF)
                            | (new HalfFloat(w43).getHalfFloatValue() << 16);
            float w50 =
                    inWindow(c + 40, p0, window) ? TornadoMath.exp(s5[0] * scale - x0) * i0 : 0.0f;
            float w51 =
                    inWindow(c + 41, p0, window) ? TornadoMath.exp(s5[1] * scale - x0) * i0 : 0.0f;
            float w52 =
                    inWindow(c + 40, p1, window) ? TornadoMath.exp(s5[2] * scale - x1) * i1 : 0.0f;
            float w53 =
                    inWindow(c + 41, p1, window) ? TornadoMath.exp(s5[3] * scale - x1) * i1 : 0.0f;
            pTile[pRow0 + 20] =
                    (new HalfFloat(w50).getHalfFloatValue() & 0xFFFF)
                            | (new HalfFloat(w51).getHalfFloatValue() << 16);
            pTile[pRow1 + 20] =
                    (new HalfFloat(w52).getHalfFloatValue() & 0xFFFF)
                            | (new HalfFloat(w53).getHalfFloatValue() << 16);
            float w60 =
                    inWindow(c + 48, p0, window) ? TornadoMath.exp(s6[0] * scale - x0) * i0 : 0.0f;
            float w61 =
                    inWindow(c + 49, p0, window) ? TornadoMath.exp(s6[1] * scale - x0) * i0 : 0.0f;
            float w62 =
                    inWindow(c + 48, p1, window) ? TornadoMath.exp(s6[2] * scale - x1) * i1 : 0.0f;
            float w63 =
                    inWindow(c + 49, p1, window) ? TornadoMath.exp(s6[3] * scale - x1) * i1 : 0.0f;
            pTile[pRow0 + 24] =
                    (new HalfFloat(w60).getHalfFloatValue() & 0xFFFF)
                            | (new HalfFloat(w61).getHalfFloatValue() << 16);
            pTile[pRow1 + 24] =
                    (new HalfFloat(w62).getHalfFloatValue() & 0xFFFF)
                            | (new HalfFloat(w63).getHalfFloatValue() << 16);
            float w70 =
                    inWindow(c + 56, p0, window) ? TornadoMath.exp(s7[0] * scale - x0) * i0 : 0.0f;
            float w71 =
                    inWindow(c + 57, p0, window) ? TornadoMath.exp(s7[1] * scale - x0) * i0 : 0.0f;
            float w72 =
                    inWindow(c + 56, p1, window) ? TornadoMath.exp(s7[2] * scale - x1) * i1 : 0.0f;
            float w73 =
                    inWindow(c + 57, p1, window) ? TornadoMath.exp(s7[3] * scale - x1) * i1 : 0.0f;
            pTile[pRow0 + 28] =
                    (new HalfFloat(w70).getHalfFloatValue() & 0xFFFF)
                            | (new HalfFloat(w71).getHalfFloatValue() << 16);
            pTile[pRow1 + 28] =
                    (new HalfFloat(w72).getHalfFloatValue() & 0xFFFF)
                            | (new HalfFloat(w73).getHalfFloatValue() << 16);
            ctx.localBarrier();
            HalfFloat[] pa0 = ctx.mmaLoadA(pTile, 72, pBytes + 0);
            o0 = ctx.mma(pa0, ctx.mmaLoadB(vTile, 16, 0), o0, MMAShape.M16N8K16);
            o1 = ctx.mma(pa0, ctx.mmaLoadB(vTile, 16, 1024), o1, MMAShape.M16N8K16);
            o2 = ctx.mma(pa0, ctx.mmaLoadB(vTile, 16, 2048), o2, MMAShape.M16N8K16);
            o3 = ctx.mma(pa0, ctx.mmaLoadB(vTile, 16, 3072), o3, MMAShape.M16N8K16);
            o4 = ctx.mma(pa0, ctx.mmaLoadB(vTile, 16, 4096), o4, MMAShape.M16N8K16);
            o5 = ctx.mma(pa0, ctx.mmaLoadB(vTile, 16, 5120), o5, MMAShape.M16N8K16);
            o6 = ctx.mma(pa0, ctx.mmaLoadB(vTile, 16, 6144), o6, MMAShape.M16N8K16);
            o7 = ctx.mma(pa0, ctx.mmaLoadB(vTile, 16, 7168), o7, MMAShape.M16N8K16);
            o8 = ctx.mma(pa0, ctx.mmaLoadB(vTile, 16, 8192), o8, MMAShape.M16N8K16);
            o9 = ctx.mma(pa0, ctx.mmaLoadB(vTile, 16, 9216), o9, MMAShape.M16N8K16);
            o10 = ctx.mma(pa0, ctx.mmaLoadB(vTile, 16, 10240), o10, MMAShape.M16N8K16);
            o11 = ctx.mma(pa0, ctx.mmaLoadB(vTile, 16, 11264), o11, MMAShape.M16N8K16);
            o12 = ctx.mma(pa0, ctx.mmaLoadB(vTile, 16, 12288), o12, MMAShape.M16N8K16);
            o13 = ctx.mma(pa0, ctx.mmaLoadB(vTile, 16, 13312), o13, MMAShape.M16N8K16);
            o14 = ctx.mma(pa0, ctx.mmaLoadB(vTile, 16, 14336), o14, MMAShape.M16N8K16);
            o15 = ctx.mma(pa0, ctx.mmaLoadB(vTile, 16, 15360), o15, MMAShape.M16N8K16);
            HalfFloat[] pa1 = ctx.mmaLoadA(pTile, 72, pBytes + 32);
            o0 = ctx.mma(pa1, ctx.mmaLoadB(vTile, 16, 256), o0, MMAShape.M16N8K16);
            o1 = ctx.mma(pa1, ctx.mmaLoadB(vTile, 16, 1280), o1, MMAShape.M16N8K16);
            o2 = ctx.mma(pa1, ctx.mmaLoadB(vTile, 16, 2304), o2, MMAShape.M16N8K16);
            o3 = ctx.mma(pa1, ctx.mmaLoadB(vTile, 16, 3328), o3, MMAShape.M16N8K16);
            o4 = ctx.mma(pa1, ctx.mmaLoadB(vTile, 16, 4352), o4, MMAShape.M16N8K16);
            o5 = ctx.mma(pa1, ctx.mmaLoadB(vTile, 16, 5376), o5, MMAShape.M16N8K16);
            o6 = ctx.mma(pa1, ctx.mmaLoadB(vTile, 16, 6400), o6, MMAShape.M16N8K16);
            o7 = ctx.mma(pa1, ctx.mmaLoadB(vTile, 16, 7424), o7, MMAShape.M16N8K16);
            o8 = ctx.mma(pa1, ctx.mmaLoadB(vTile, 16, 8448), o8, MMAShape.M16N8K16);
            o9 = ctx.mma(pa1, ctx.mmaLoadB(vTile, 16, 9472), o9, MMAShape.M16N8K16);
            o10 = ctx.mma(pa1, ctx.mmaLoadB(vTile, 16, 10496), o10, MMAShape.M16N8K16);
            o11 = ctx.mma(pa1, ctx.mmaLoadB(vTile, 16, 11520), o11, MMAShape.M16N8K16);
            o12 = ctx.mma(pa1, ctx.mmaLoadB(vTile, 16, 12544), o12, MMAShape.M16N8K16);
            o13 = ctx.mma(pa1, ctx.mmaLoadB(vTile, 16, 13568), o13, MMAShape.M16N8K16);
            o14 = ctx.mma(pa1, ctx.mmaLoadB(vTile, 16, 14592), o14, MMAShape.M16N8K16);
            o15 = ctx.mma(pa1, ctx.mmaLoadB(vTile, 16, 15616), o15, MMAShape.M16N8K16);
            HalfFloat[] pa2 = ctx.mmaLoadA(pTile, 72, pBytes + 64);
            o0 = ctx.mma(pa2, ctx.mmaLoadB(vTile, 16, 512), o0, MMAShape.M16N8K16);
            o1 = ctx.mma(pa2, ctx.mmaLoadB(vTile, 16, 1536), o1, MMAShape.M16N8K16);
            o2 = ctx.mma(pa2, ctx.mmaLoadB(vTile, 16, 2560), o2, MMAShape.M16N8K16);
            o3 = ctx.mma(pa2, ctx.mmaLoadB(vTile, 16, 3584), o3, MMAShape.M16N8K16);
            o4 = ctx.mma(pa2, ctx.mmaLoadB(vTile, 16, 4608), o4, MMAShape.M16N8K16);
            o5 = ctx.mma(pa2, ctx.mmaLoadB(vTile, 16, 5632), o5, MMAShape.M16N8K16);
            o6 = ctx.mma(pa2, ctx.mmaLoadB(vTile, 16, 6656), o6, MMAShape.M16N8K16);
            o7 = ctx.mma(pa2, ctx.mmaLoadB(vTile, 16, 7680), o7, MMAShape.M16N8K16);
            o8 = ctx.mma(pa2, ctx.mmaLoadB(vTile, 16, 8704), o8, MMAShape.M16N8K16);
            o9 = ctx.mma(pa2, ctx.mmaLoadB(vTile, 16, 9728), o9, MMAShape.M16N8K16);
            o10 = ctx.mma(pa2, ctx.mmaLoadB(vTile, 16, 10752), o10, MMAShape.M16N8K16);
            o11 = ctx.mma(pa2, ctx.mmaLoadB(vTile, 16, 11776), o11, MMAShape.M16N8K16);
            o12 = ctx.mma(pa2, ctx.mmaLoadB(vTile, 16, 12800), o12, MMAShape.M16N8K16);
            o13 = ctx.mma(pa2, ctx.mmaLoadB(vTile, 16, 13824), o13, MMAShape.M16N8K16);
            o14 = ctx.mma(pa2, ctx.mmaLoadB(vTile, 16, 14848), o14, MMAShape.M16N8K16);
            o15 = ctx.mma(pa2, ctx.mmaLoadB(vTile, 16, 15872), o15, MMAShape.M16N8K16);
            HalfFloat[] pa3 = ctx.mmaLoadA(pTile, 72, pBytes + 96);
            o0 = ctx.mma(pa3, ctx.mmaLoadB(vTile, 16, 768), o0, MMAShape.M16N8K16);
            o1 = ctx.mma(pa3, ctx.mmaLoadB(vTile, 16, 1792), o1, MMAShape.M16N8K16);
            o2 = ctx.mma(pa3, ctx.mmaLoadB(vTile, 16, 2816), o2, MMAShape.M16N8K16);
            o3 = ctx.mma(pa3, ctx.mmaLoadB(vTile, 16, 3840), o3, MMAShape.M16N8K16);
            o4 = ctx.mma(pa3, ctx.mmaLoadB(vTile, 16, 4864), o4, MMAShape.M16N8K16);
            o5 = ctx.mma(pa3, ctx.mmaLoadB(vTile, 16, 5888), o5, MMAShape.M16N8K16);
            o6 = ctx.mma(pa3, ctx.mmaLoadB(vTile, 16, 6912), o6, MMAShape.M16N8K16);
            o7 = ctx.mma(pa3, ctx.mmaLoadB(vTile, 16, 7936), o7, MMAShape.M16N8K16);
            o8 = ctx.mma(pa3, ctx.mmaLoadB(vTile, 16, 8960), o8, MMAShape.M16N8K16);
            o9 = ctx.mma(pa3, ctx.mmaLoadB(vTile, 16, 9984), o9, MMAShape.M16N8K16);
            o10 = ctx.mma(pa3, ctx.mmaLoadB(vTile, 16, 11008), o10, MMAShape.M16N8K16);
            o11 = ctx.mma(pa3, ctx.mmaLoadB(vTile, 16, 12032), o11, MMAShape.M16N8K16);
            o12 = ctx.mma(pa3, ctx.mmaLoadB(vTile, 16, 13056), o12, MMAShape.M16N8K16);
            o13 = ctx.mma(pa3, ctx.mmaLoadB(vTile, 16, 14080), o13, MMAShape.M16N8K16);
            o14 = ctx.mma(pa3, ctx.mmaLoadB(vTile, 16, 15104), o14, MMAShape.M16N8K16);
            o15 = ctx.mma(pa3, ctx.mmaLoadB(vTile, 16, 16128), o15, MMAShape.M16N8K16);
            ctx.localBarrier();
        }
        int ob0 = r0 * qDim + qCol + 2 * quad;
        int ob1 = ob0 + 8 * qDim;
        boolean v0 = r0 < tokens;
        boolean v1 = r0 + 8 < tokens;
        // The value goes through a local: TC drops a conditional written inside new HalfFloat(...).
        float y00 = v0 ? o0[0] : 0.0f;
        out.set(ob0, new HalfFloat(y00));
        float y01 = v0 ? o0[1] : 0.0f;
        out.set(ob0 + 1, new HalfFloat(y01));
        float y02 = v1 ? o0[2] : 0.0f;
        out.set(ob1, new HalfFloat(y02));
        float y03 = v1 ? o0[3] : 0.0f;
        out.set(ob1 + 1, new HalfFloat(y03));
        float y10 = v0 ? o1[0] : 0.0f;
        out.set(ob0 + 8, new HalfFloat(y10));
        float y11 = v0 ? o1[1] : 0.0f;
        out.set(ob0 + 8 + 1, new HalfFloat(y11));
        float y12 = v1 ? o1[2] : 0.0f;
        out.set(ob1 + 8, new HalfFloat(y12));
        float y13 = v1 ? o1[3] : 0.0f;
        out.set(ob1 + 8 + 1, new HalfFloat(y13));
        float y20 = v0 ? o2[0] : 0.0f;
        out.set(ob0 + 16, new HalfFloat(y20));
        float y21 = v0 ? o2[1] : 0.0f;
        out.set(ob0 + 16 + 1, new HalfFloat(y21));
        float y22 = v1 ? o2[2] : 0.0f;
        out.set(ob1 + 16, new HalfFloat(y22));
        float y23 = v1 ? o2[3] : 0.0f;
        out.set(ob1 + 16 + 1, new HalfFloat(y23));
        float y30 = v0 ? o3[0] : 0.0f;
        out.set(ob0 + 24, new HalfFloat(y30));
        float y31 = v0 ? o3[1] : 0.0f;
        out.set(ob0 + 24 + 1, new HalfFloat(y31));
        float y32 = v1 ? o3[2] : 0.0f;
        out.set(ob1 + 24, new HalfFloat(y32));
        float y33 = v1 ? o3[3] : 0.0f;
        out.set(ob1 + 24 + 1, new HalfFloat(y33));
        float y40 = v0 ? o4[0] : 0.0f;
        out.set(ob0 + 32, new HalfFloat(y40));
        float y41 = v0 ? o4[1] : 0.0f;
        out.set(ob0 + 32 + 1, new HalfFloat(y41));
        float y42 = v1 ? o4[2] : 0.0f;
        out.set(ob1 + 32, new HalfFloat(y42));
        float y43 = v1 ? o4[3] : 0.0f;
        out.set(ob1 + 32 + 1, new HalfFloat(y43));
        float y50 = v0 ? o5[0] : 0.0f;
        out.set(ob0 + 40, new HalfFloat(y50));
        float y51 = v0 ? o5[1] : 0.0f;
        out.set(ob0 + 40 + 1, new HalfFloat(y51));
        float y52 = v1 ? o5[2] : 0.0f;
        out.set(ob1 + 40, new HalfFloat(y52));
        float y53 = v1 ? o5[3] : 0.0f;
        out.set(ob1 + 40 + 1, new HalfFloat(y53));
        float y60 = v0 ? o6[0] : 0.0f;
        out.set(ob0 + 48, new HalfFloat(y60));
        float y61 = v0 ? o6[1] : 0.0f;
        out.set(ob0 + 48 + 1, new HalfFloat(y61));
        float y62 = v1 ? o6[2] : 0.0f;
        out.set(ob1 + 48, new HalfFloat(y62));
        float y63 = v1 ? o6[3] : 0.0f;
        out.set(ob1 + 48 + 1, new HalfFloat(y63));
        float y70 = v0 ? o7[0] : 0.0f;
        out.set(ob0 + 56, new HalfFloat(y70));
        float y71 = v0 ? o7[1] : 0.0f;
        out.set(ob0 + 56 + 1, new HalfFloat(y71));
        float y72 = v1 ? o7[2] : 0.0f;
        out.set(ob1 + 56, new HalfFloat(y72));
        float y73 = v1 ? o7[3] : 0.0f;
        out.set(ob1 + 56 + 1, new HalfFloat(y73));
        float y80 = v0 ? o8[0] : 0.0f;
        out.set(ob0 + 64, new HalfFloat(y80));
        float y81 = v0 ? o8[1] : 0.0f;
        out.set(ob0 + 64 + 1, new HalfFloat(y81));
        float y82 = v1 ? o8[2] : 0.0f;
        out.set(ob1 + 64, new HalfFloat(y82));
        float y83 = v1 ? o8[3] : 0.0f;
        out.set(ob1 + 64 + 1, new HalfFloat(y83));
        float y90 = v0 ? o9[0] : 0.0f;
        out.set(ob0 + 72, new HalfFloat(y90));
        float y91 = v0 ? o9[1] : 0.0f;
        out.set(ob0 + 72 + 1, new HalfFloat(y91));
        float y92 = v1 ? o9[2] : 0.0f;
        out.set(ob1 + 72, new HalfFloat(y92));
        float y93 = v1 ? o9[3] : 0.0f;
        out.set(ob1 + 72 + 1, new HalfFloat(y93));
        float y100 = v0 ? o10[0] : 0.0f;
        out.set(ob0 + 80, new HalfFloat(y100));
        float y101 = v0 ? o10[1] : 0.0f;
        out.set(ob0 + 80 + 1, new HalfFloat(y101));
        float y102 = v1 ? o10[2] : 0.0f;
        out.set(ob1 + 80, new HalfFloat(y102));
        float y103 = v1 ? o10[3] : 0.0f;
        out.set(ob1 + 80 + 1, new HalfFloat(y103));
        float y110 = v0 ? o11[0] : 0.0f;
        out.set(ob0 + 88, new HalfFloat(y110));
        float y111 = v0 ? o11[1] : 0.0f;
        out.set(ob0 + 88 + 1, new HalfFloat(y111));
        float y112 = v1 ? o11[2] : 0.0f;
        out.set(ob1 + 88, new HalfFloat(y112));
        float y113 = v1 ? o11[3] : 0.0f;
        out.set(ob1 + 88 + 1, new HalfFloat(y113));
        float y120 = v0 ? o12[0] : 0.0f;
        out.set(ob0 + 96, new HalfFloat(y120));
        float y121 = v0 ? o12[1] : 0.0f;
        out.set(ob0 + 96 + 1, new HalfFloat(y121));
        float y122 = v1 ? o12[2] : 0.0f;
        out.set(ob1 + 96, new HalfFloat(y122));
        float y123 = v1 ? o12[3] : 0.0f;
        out.set(ob1 + 96 + 1, new HalfFloat(y123));
        float y130 = v0 ? o13[0] : 0.0f;
        out.set(ob0 + 104, new HalfFloat(y130));
        float y131 = v0 ? o13[1] : 0.0f;
        out.set(ob0 + 104 + 1, new HalfFloat(y131));
        float y132 = v1 ? o13[2] : 0.0f;
        out.set(ob1 + 104, new HalfFloat(y132));
        float y133 = v1 ? o13[3] : 0.0f;
        out.set(ob1 + 104 + 1, new HalfFloat(y133));
        float y140 = v0 ? o14[0] : 0.0f;
        out.set(ob0 + 112, new HalfFloat(y140));
        float y141 = v0 ? o14[1] : 0.0f;
        out.set(ob0 + 112 + 1, new HalfFloat(y141));
        float y142 = v1 ? o14[2] : 0.0f;
        out.set(ob1 + 112, new HalfFloat(y142));
        float y143 = v1 ? o14[3] : 0.0f;
        out.set(ob1 + 112 + 1, new HalfFloat(y143));
        float y150 = v0 ? o15[0] : 0.0f;
        out.set(ob0 + 120, new HalfFloat(y150));
        float y151 = v0 ? o15[1] : 0.0f;
        out.set(ob0 + 120 + 1, new HalfFloat(y151));
        float y152 = v1 ? o15[2] : 0.0f;
        out.set(ob1 + 120, new HalfFloat(y152));
        float y153 = v1 ? o15[3] : 0.0f;
        out.set(ob1 + 120 + 1, new HalfFloat(y153));
    }

    /** {@link FragmentAttentionKernels#flashHead128Paged} over the window. */
    public static void prefillFragmentHead128Window(
            KernelContext ctx,
            IntArray batchInfo,
            HalfFloatArray queries,
            HalfFloatArray keyCache,
            HalfFloatArray valueCache,
            FloatArray partialO,
            FloatArray partialML,
            int heads,
            int kvMul,
            int qDim,
            int rowBlocks,
            int splits,
            float scale,
            int layer,
            int kvDim,
            IntArray blockTable,
            int blockCfg,
            int blockStride,
            int window) {
        int w = ctx.groupIdx;
        int h = w % heads;
        int rowBlock = (w / heads) % rowBlocks;
        int share = w / (heads * rowBlocks);
        if (share < splits) {
            int tid = ctx.localIdx;
            int rows = rowBlocks * ROWS;
            int start = batchInfo.get(0);
            int tokens = batchInfo.get(1);
            int wgRow = rowBlock * ROWS;
            int lastRow = Math.min(wgRow + ROWS, tokens);
            int seen = lastRow > wgRow ? (start + lastRow + KEYS - 1) / KEYS : 0;
            // The blocks wholly before the first row's window are skipped; the shares split the
            // rest.
            int base = Math.max(0, start + wgRow - window + 1) / KEYS;
            int spanned = (start + tokens + KEYS - 1) / KEYS - base;
            int perShare = (spanned + splits - 1) / splits;
            int first = base + share * perShare;
            int last = Math.min(first + perShare, seen);

            HalfFloat[] pTile = ctx.allocateHalfFloatLocalArray(ROWS * P_LD);

            int grp = ctx.fragmentGroupId();
            int gRow = grp * F;
            int g = h / kvMul;
            int slot = batchInfo.get(2);
            int valid = start + tokens;
            int layerOff = KvBlockAddress.layerOffset(layer, kvDim, blockCfg);
            int qRow = wgRow + gRow;
            int qCol = h * HEAD;
            MatrixFragmentA q0 = ctx.fragmentLoadA(queries, qRow, qCol, qDim);
            MatrixFragmentA q1 = ctx.fragmentLoadA(queries, qRow, qCol + 16, qDim);
            MatrixFragmentA q2 = ctx.fragmentLoadA(queries, qRow, qCol + 32, qDim);
            MatrixFragmentA q3 = ctx.fragmentLoadA(queries, qRow, qCol + 48, qDim);
            MatrixFragmentA q4 = ctx.fragmentLoadA(queries, qRow, qCol + 64, qDim);
            MatrixFragmentA q5 = ctx.fragmentLoadA(queries, qRow, qCol + 80, qDim);
            MatrixFragmentA q6 = ctx.fragmentLoadA(queries, qRow, qCol + 96, qDim);
            MatrixFragmentA q7 = ctx.fragmentLoadA(queries, qRow, qCol + 112, qDim);
            MatrixFragmentAcc o0 = ctx.fragmentZero();
            MatrixFragmentAcc o1 = ctx.fragmentZero();
            MatrixFragmentAcc o2 = ctx.fragmentZero();
            MatrixFragmentAcc o3 = ctx.fragmentZero();
            MatrixFragmentAcc o4 = ctx.fragmentZero();
            MatrixFragmentAcc o5 = ctx.fragmentZero();
            MatrixFragmentAcc o6 = ctx.fragmentZero();
            MatrixFragmentAcc o7 = ctx.fragmentZero();
            // Each lane's running maximum and sum for the row of each of its fragment elements,
            // held
            // in accumulators laid out as the scores and outputs are.
            MatrixFragmentAcc mRow = ctx.fragmentFill(-1.0e30f);
            MatrixFragmentAcc lRow = ctx.fragmentZero();
            int lane = ctx.fragmentGroupLane();
            int rowPos = start + qRow;

            for (int kb = first; kb < last; kb++) {
                int key0 = kb * KEYS;
                MatrixFragmentAcc s0 = ctx.fragmentZero();
                MatrixFragmentAcc s1 = ctx.fragmentZero();
                MatrixFragmentAcc s2 = ctx.fragmentZero();
                MatrixFragmentAcc s3 = ctx.fragmentZero();
                // One block lookup per 16 keys; positions past the valid ones read position 0,
                // whose
                // scores the causal mask drops and whose probabilities are zero.
                int off0 =
                        KvBlockAddress.offset(
                                blockTable,
                                slot,
                                key0 < valid ? key0 : 0,
                                layerOff,
                                kvDim,
                                blockCfg,
                                blockStride);
                int off1 =
                        KvBlockAddress.offset(
                                blockTable,
                                slot,
                                key0 + 16 < valid ? key0 + 16 : 0,
                                layerOff,
                                kvDim,
                                blockCfg,
                                blockStride);
                int off2 =
                        KvBlockAddress.offset(
                                blockTable,
                                slot,
                                key0 + 32 < valid ? key0 + 32 : 0,
                                layerOff,
                                kvDim,
                                blockCfg,
                                blockStride);
                int off3 =
                        KvBlockAddress.offset(
                                blockTable,
                                slot,
                                key0 + 48 < valid ? key0 + 48 : 0,
                                layerOff,
                                kvDim,
                                blockCfg,
                                blockStride);
                int gCol = g * HEAD;
                // The keys in batches of eight fragments loaded before their products, so the loads
                // overlap rather than each waiting for the one before.
                MatrixFragmentB k00x0 =
                        ctx.fragmentLoadBKMajor(keyCache, 0, off0 + gCol + 0, kvDim);
                MatrixFragmentB k01x0 =
                        ctx.fragmentLoadBKMajor(keyCache, 0, off1 + gCol + 0, kvDim);
                MatrixFragmentB k02x0 =
                        ctx.fragmentLoadBKMajor(keyCache, 0, off2 + gCol + 0, kvDim);
                MatrixFragmentB k03x0 =
                        ctx.fragmentLoadBKMajor(keyCache, 0, off3 + gCol + 0, kvDim);
                MatrixFragmentB k10x0 =
                        ctx.fragmentLoadBKMajor(keyCache, 0, off0 + gCol + 16, kvDim);
                MatrixFragmentB k11x0 =
                        ctx.fragmentLoadBKMajor(keyCache, 0, off1 + gCol + 16, kvDim);
                MatrixFragmentB k12x0 =
                        ctx.fragmentLoadBKMajor(keyCache, 0, off2 + gCol + 16, kvDim);
                MatrixFragmentB k13x0 =
                        ctx.fragmentLoadBKMajor(keyCache, 0, off3 + gCol + 16, kvDim);
                s0 = ctx.fragmentMultiplyAccumulate(q0, k00x0, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q0, k01x0, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q0, k02x0, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q0, k03x0, s3);
                s0 = ctx.fragmentMultiplyAccumulate(q1, k10x0, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q1, k11x0, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q1, k12x0, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q1, k13x0, s3);
                MatrixFragmentB k00x1 =
                        ctx.fragmentLoadBKMajor(keyCache, 0, off0 + gCol + 32, kvDim);
                MatrixFragmentB k01x1 =
                        ctx.fragmentLoadBKMajor(keyCache, 0, off1 + gCol + 32, kvDim);
                MatrixFragmentB k02x1 =
                        ctx.fragmentLoadBKMajor(keyCache, 0, off2 + gCol + 32, kvDim);
                MatrixFragmentB k03x1 =
                        ctx.fragmentLoadBKMajor(keyCache, 0, off3 + gCol + 32, kvDim);
                MatrixFragmentB k10x1 =
                        ctx.fragmentLoadBKMajor(keyCache, 0, off0 + gCol + 48, kvDim);
                MatrixFragmentB k11x1 =
                        ctx.fragmentLoadBKMajor(keyCache, 0, off1 + gCol + 48, kvDim);
                MatrixFragmentB k12x1 =
                        ctx.fragmentLoadBKMajor(keyCache, 0, off2 + gCol + 48, kvDim);
                MatrixFragmentB k13x1 =
                        ctx.fragmentLoadBKMajor(keyCache, 0, off3 + gCol + 48, kvDim);
                s0 = ctx.fragmentMultiplyAccumulate(q2, k00x1, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q2, k01x1, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q2, k02x1, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q2, k03x1, s3);
                s0 = ctx.fragmentMultiplyAccumulate(q3, k10x1, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q3, k11x1, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q3, k12x1, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q3, k13x1, s3);
                MatrixFragmentB k00x2 =
                        ctx.fragmentLoadBKMajor(keyCache, 0, off0 + gCol + 64, kvDim);
                MatrixFragmentB k01x2 =
                        ctx.fragmentLoadBKMajor(keyCache, 0, off1 + gCol + 64, kvDim);
                MatrixFragmentB k02x2 =
                        ctx.fragmentLoadBKMajor(keyCache, 0, off2 + gCol + 64, kvDim);
                MatrixFragmentB k03x2 =
                        ctx.fragmentLoadBKMajor(keyCache, 0, off3 + gCol + 64, kvDim);
                MatrixFragmentB k10x2 =
                        ctx.fragmentLoadBKMajor(keyCache, 0, off0 + gCol + 80, kvDim);
                MatrixFragmentB k11x2 =
                        ctx.fragmentLoadBKMajor(keyCache, 0, off1 + gCol + 80, kvDim);
                MatrixFragmentB k12x2 =
                        ctx.fragmentLoadBKMajor(keyCache, 0, off2 + gCol + 80, kvDim);
                MatrixFragmentB k13x2 =
                        ctx.fragmentLoadBKMajor(keyCache, 0, off3 + gCol + 80, kvDim);
                s0 = ctx.fragmentMultiplyAccumulate(q4, k00x2, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q4, k01x2, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q4, k02x2, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q4, k03x2, s3);
                s0 = ctx.fragmentMultiplyAccumulate(q5, k10x2, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q5, k11x2, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q5, k12x2, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q5, k13x2, s3);
                MatrixFragmentB k00x3 =
                        ctx.fragmentLoadBKMajor(keyCache, 0, off0 + gCol + 96, kvDim);
                MatrixFragmentB k01x3 =
                        ctx.fragmentLoadBKMajor(keyCache, 0, off1 + gCol + 96, kvDim);
                MatrixFragmentB k02x3 =
                        ctx.fragmentLoadBKMajor(keyCache, 0, off2 + gCol + 96, kvDim);
                MatrixFragmentB k03x3 =
                        ctx.fragmentLoadBKMajor(keyCache, 0, off3 + gCol + 96, kvDim);
                MatrixFragmentB k10x3 =
                        ctx.fragmentLoadBKMajor(keyCache, 0, off0 + gCol + 112, kvDim);
                MatrixFragmentB k11x3 =
                        ctx.fragmentLoadBKMajor(keyCache, 0, off1 + gCol + 112, kvDim);
                MatrixFragmentB k12x3 =
                        ctx.fragmentLoadBKMajor(keyCache, 0, off2 + gCol + 112, kvDim);
                MatrixFragmentB k13x3 =
                        ctx.fragmentLoadBKMajor(keyCache, 0, off3 + gCol + 112, kvDim);
                s0 = ctx.fragmentMultiplyAccumulate(q6, k00x3, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q6, k01x3, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q6, k02x3, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q6, k03x3, s3);
                s0 = ctx.fragmentMultiplyAccumulate(q7, k10x3, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q7, k11x3, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q7, k12x3, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q7, k13x3, s3);
                // Softmax on the score fragments: a lane holds one key column of several rows, and
                // the 16 lanes holding one row's columns combine their maxima by shuffles; each
                // keeps its own sum.
                for (int e = 0; e < ctx.fragmentElements(); e++) {
                    int r = ctx.fragmentRowOf(e);
                    int c = ctx.fragmentColOf(e);
                    int limit = rowPos + r - key0;
                    boolean in0 = inWindow(c, limit, window);
                    boolean in1 = inWindow(c + 16, limit, window);
                    boolean in2 = inWindow(c + 32, limit, window);
                    boolean in3 = inWindow(c + 48, limit, window);
                    float v0 = in0 ? ctx.fragmentGet(s0, e) * scale : -1.0e30f;
                    float v1 = in1 ? ctx.fragmentGet(s1, e) * scale : -1.0e30f;
                    float v2 = in2 ? ctx.fragmentGet(s2, e) * scale : -1.0e30f;
                    float v3 = in3 ? ctx.fragmentGet(s3, e) * scale : -1.0e30f;
                    float mx = fastMax(fastMax(v0, v1), fastMax(v2, v3));
                    mx = fastMax(mx, ctx.simdShuffle(mx, lane ^ 1));
                    mx = fastMax(mx, ctx.simdShuffle(mx, lane ^ 2));
                    mx = fastMax(mx, ctx.simdShuffle(mx, lane ^ 4));
                    mx = fastMax(mx, ctx.simdShuffle(mx, lane ^ 8));
                    float mOld = ctx.fragmentGet(mRow, e);
                    float newMax = fastMax(mOld, mx);
                    float a = TornadoMath.exp(mOld - newMax);
                    float p0 = in0 ? TornadoMath.exp(v0 - newMax) : 0.0f;
                    float p1 = in1 ? TornadoMath.exp(v1 - newMax) : 0.0f;
                    float p2 = in2 ? TornadoMath.exp(v2 - newMax) : 0.0f;
                    float p3 = in3 ? TornadoMath.exp(v3 - newMax) : 0.0f;
                    float sum = (p0 + p1) + (p2 + p3);
                    mRow = ctx.fragmentSet(mRow, e, newMax);
                    lRow = ctx.fragmentSet(lRow, e, ctx.fragmentGet(lRow, e) * a + sum);
                    int pRow = (gRow + r) * P_LD;
                    pTile[pRow + c] = new HalfFloat(p0);
                    pTile[pRow + c + 16] = new HalfFloat(p1);
                    pTile[pRow + c + 32] = new HalfFloat(p2);
                    pTile[pRow + c + 48] = new HalfFloat(p3);
                    o0 = ctx.fragmentSet(o0, e, ctx.fragmentGet(o0, e) * a);
                    o1 = ctx.fragmentSet(o1, e, ctx.fragmentGet(o1, e) * a);
                    o2 = ctx.fragmentSet(o2, e, ctx.fragmentGet(o2, e) * a);
                    o3 = ctx.fragmentSet(o3, e, ctx.fragmentGet(o3, e) * a);
                    o4 = ctx.fragmentSet(o4, e, ctx.fragmentGet(o4, e) * a);
                    o5 = ctx.fragmentSet(o5, e, ctx.fragmentGet(o5, e) * a);
                    o6 = ctx.fragmentSet(o6, e, ctx.fragmentGet(o6, e) * a);
                    o7 = ctx.fragmentSet(o7, e, ctx.fragmentGet(o7, e) * a);
                }
                ctx.localBarrier();
                for (int kk = 0; kk < KEYS; kk += F) {
                    MatrixFragmentA p = ctx.fragmentLoadA(pTile, gRow, kk, P_LD);
                    int vRow = (kk == 0 ? off0 : kk == 16 ? off1 : kk == 32 ? off2 : off3) / kvDim;
                    MatrixFragmentB v0 = ctx.fragmentLoadBNMajor(valueCache, vRow, gCol + 0, kvDim);
                    MatrixFragmentB v1 =
                            ctx.fragmentLoadBNMajor(valueCache, vRow, gCol + 16, kvDim);
                    MatrixFragmentB v2 =
                            ctx.fragmentLoadBNMajor(valueCache, vRow, gCol + 32, kvDim);
                    MatrixFragmentB v3 =
                            ctx.fragmentLoadBNMajor(valueCache, vRow, gCol + 48, kvDim);
                    MatrixFragmentB v4 =
                            ctx.fragmentLoadBNMajor(valueCache, vRow, gCol + 64, kvDim);
                    MatrixFragmentB v5 =
                            ctx.fragmentLoadBNMajor(valueCache, vRow, gCol + 80, kvDim);
                    MatrixFragmentB v6 =
                            ctx.fragmentLoadBNMajor(valueCache, vRow, gCol + 96, kvDim);
                    MatrixFragmentB v7 =
                            ctx.fragmentLoadBNMajor(valueCache, vRow, gCol + 112, kvDim);
                    o0 = ctx.fragmentMultiplyAccumulate(p, v0, o0);
                    o1 = ctx.fragmentMultiplyAccumulate(p, v1, o1);
                    o2 = ctx.fragmentMultiplyAccumulate(p, v2, o2);
                    o3 = ctx.fragmentMultiplyAccumulate(p, v3, o3);
                    o4 = ctx.fragmentMultiplyAccumulate(p, v4, o4);
                    o5 = ctx.fragmentMultiplyAccumulate(p, v5, o5);
                    o6 = ctx.fragmentMultiplyAccumulate(p, v6, o6);
                    o7 = ctx.fragmentMultiplyAccumulate(p, v7, o7);
                }
                ctx.localBarrier();
            }
            int oRow = share * rows + wgRow + gRow;
            ctx.fragmentStore(o0, partialO, oRow, qCol, qDim);
            ctx.fragmentStore(o1, partialO, oRow, qCol + 16, qDim);
            ctx.fragmentStore(o2, partialO, oRow, qCol + 32, qDim);
            ctx.fragmentStore(o3, partialO, oRow, qCol + 48, qDim);
            ctx.fragmentStore(o4, partialO, oRow, qCol + 64, qDim);
            ctx.fragmentStore(o5, partialO, oRow, qCol + 80, qDim);
            ctx.fragmentStore(o6, partialO, oRow, qCol + 96, qDim);
            ctx.fragmentStore(o7, partialO, oRow, qCol + 112, qDim);
            // The lanes holding column 0 write their rows' maximum and sum.
            for (int e = 0; e < ctx.fragmentElements(); e++) {
                // Each lane summed only its own columns: the 16 lanes of a row add theirs here.
                float rowSum = ctx.fragmentGet(lRow, e);
                rowSum += ctx.simdShuffle(rowSum, lane ^ 1);
                rowSum += ctx.simdShuffle(rowSum, lane ^ 2);
                rowSum += ctx.simdShuffle(rowSum, lane ^ 4);
                rowSum += ctx.simdShuffle(rowSum, lane ^ 8);
                if (ctx.fragmentColOf(e) == 0) {
                    int ml = ((share * rows + qRow + ctx.fragmentRowOf(e)) * heads + h) * 2;
                    partialML.set(ml, ctx.fragmentGet(mRow, e));
                    partialML.set(ml + 1, rowSum);
                }
            }
        }
    }
}

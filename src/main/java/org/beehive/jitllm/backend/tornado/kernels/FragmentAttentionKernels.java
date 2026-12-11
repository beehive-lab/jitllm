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
import uk.ac.manchester.tornado.api.types.matrix.MatrixFragmentA;
import uk.ac.manchester.tornado.api.types.matrix.MatrixFragmentAcc;
import uk.ac.manchester.tornado.api.types.matrix.MatrixFragmentB;

// @formatter:off
/**
 * Causal batched-prefill attention for heads 128 or 64 wide on matrix fragments, split along the keys.
 *
 * <p>{@link #gatherPagedKeyValues} copies the cached keys and values of the positions so far into
 * plain rows, {@code [g][t][d]} for key/value head {@code g}. {@link #flashHead128} gives a
 * work-group 64 query rows of one head and one share of their keys: per 64-key block, four
 * fragment groups of 32 lanes each compute their 16 rows' scores {@code Q K^T} on fragments, turn
 * them into probabilities on the fragments themselves (a running maximum per row, combined across
 * the 16 lanes that hold a row's columns by shuffles, and a running sum per lane, combined once at
 * the end), and add {@code P V} to their output
 * fragments after rescaling them; the probabilities pass through local memory only to become the
 * A operand of {@code P V}.
 * Each share writes its unnormalised output, maximum and sum; {@link #combine} merges the shares.
 * Splitting the keys keeps the device full when a chunk has few row blocks and many keys before
 * it.
 */
// @formatter:on
public final class FragmentAttentionKernels {

    /** Query rows per work-group, keys per block, and the head width. */
    public static final int ROWS = 64;

    private static final int KEYS = 64;

    /** Rows of one key fragment: the span {@link #zeroPagedValueTail} clears past the valid keys. */
    public static final int TAIL_ROWS = 16;

    private static final int HEAD = 128;
    private static final int HEAD64 = 64;
    private static final int HEAD96 = 96;
    private static final int HEAD256 = 256;

    /** Lanes per work-group: four fragment groups of 32. */
    public static final int THREADS = 128;

    /** Local rows of scores (floats) and probabilities (halves), padded off the bank stride. */
    private static final int S_LD = KEYS + 4;

    private static final int P_LD = KEYS + 8;

    private static final int F = 16;

    private FragmentAttentionKernels() {}

    // @formatter:off
    /**
     * Zeroes the cached values of the positions from {@code start + tokens} to the next multiple of
     * 16, which the paged flash kernels load inside the last 16-key fragment and multiply
     * by a zero probability: a never-written slot holding NaN or infinity would otherwise reach the
     * output. Those positions sit in the block of the last valid one and are written later by the
     * tokens that own them. One thread per element of {@link #TAIL_ROWS} rows.
     */
    public static void zeroPagedValueTail(
            KernelContext context,
            IntArray batchInfo,
            HalfFloatArray valueCache,
            int layer,
            int kvDim,
            IntArray blockTable,
            int blockCfg,
            int blockStride) {
        int id = context.globalIdx;
        int total = TAIL_ROWS * kvDim;
        if (id < total) {
            int valid = batchInfo.get(0) + batchInfo.get(1);
            int filled = ((valid + TAIL_ROWS - 1) / TAIL_ROWS) * TAIL_ROWS;
            int pos = valid + id / kvDim;
            if (pos < filled) {
                int layerOff = KvBlockAddress.layerOffset(layer, kvDim, blockCfg);
                int off =
                        KvBlockAddress.offset(
                                blockTable,
                                batchInfo.get(2),
                                pos,
                                layerOff,
                                kvDim,
                                blockCfg,
                                blockStride);
                valueCache.set(off + id % kvDim, new HalfFloat(0.0f));
            }
        }
    }

    /**
     * The keys and values of positions {@code [0, valid)} of {@code layer} as {@code keys[g][t][d]}
     * and {@code values[g][t][d]}, positions up to the next multiple of 64 zero. Worker: {@code
     * paddedPositions * kvDim} lanes.
     */
    // @formatter:on
    public static void gatherPagedKeyValues(
            KernelContext context,
            IntArray batchInfo,
            HalfFloatArray keyCache,
            HalfFloatArray valueCache,
            HalfFloatArray keys,
            HalfFloatArray values,
            int layer,
            int kvDim,
            int headSize,
            IntArray blockTable,
            int blockCfg,
            int blockStride,
            int paddedPositions) {
        int idx = context.globalIdx;
        int valid = batchInfo.get(0) + batchInfo.get(1);
        int filled = ((valid + KEYS - 1) / KEYS) * KEYS;
        if (idx < Math.min(paddedPositions, filled) * kvDim) {
            int t = idx / kvDim;
            int c = idx - t * kvDim;
            int g = c / headSize;
            int d = c - g * headSize;
            int dst = (g * paddedPositions + t) * headSize + d;
            if (t < valid) {
                int layerOff = KvBlockAddress.layerOffset(layer, kvDim, blockCfg);
                int off =
                        KvBlockAddress.offset(
                                        blockTable,
                                        batchInfo.get(2),
                                        t,
                                        layerOff,
                                        kvDim,
                                        blockCfg,
                                        blockStride)
                                + c;
                keys.set(dst, keyCache.get(off));
                values.set(dst, valueCache.get(off));
            } else {
                keys.set(dst, new HalfFloat(0.0f));
                values.set(dst, new HalfFloat(0.0f));
            }
        }
    }

    // @formatter:off
    /**
     * One share of the causal attention of 64 query rows of one head. Work-group {@code w} is head
     * {@code w % heads}, row block {@code (w / heads) % rowBlocks} and key share {@code w / (heads
     * * rowBlocks)} of {@code splits}: the share takes its part of the 64-key blocks the chunk's
     * positions span, and of those the blocks the row block's last row sees. Writes {@code
     * partialO[s][r][h * 128 + d]} (unnormalised), {@code partialML[((s * rows + r) * heads + h) *
     * 2]} the row's maximum scaled score and {@code + 1} its sum of exponentials; a share with no
     * keys writes a maximum of {@code -1e30} and a sum of 0. Worker: {@code rowBlocks * heads *
     * splits} work-groups of {@link #THREADS}.
     */
    // @formatter:on
    public static void flashHead128(
            KernelContext ctx,
            IntArray batchInfo,
            HalfFloatArray queries,
            HalfFloatArray keys,
            HalfFloatArray values,
            FloatArray partialO,
            FloatArray partialML,
            int heads,
            int kvMul,
            int qDim,
            int rowBlocks,
            int paddedPositions,
            int splits,
            float scale) {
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
            int spanned = (start + tokens + KEYS - 1) / KEYS;
            int perShare = (spanned + splits - 1) / splits;
            int first = share * perShare;
            int last = Math.min(first + perShare, seen);

            HalfFloat[] pTile = ctx.allocateHalfFloatLocalArray(ROWS * P_LD);

            int grp = ctx.fragmentGroupId();
            int gRow = grp * F;
            int g = h / kvMul;
            int kvBase = g * paddedPositions * HEAD;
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
            // Each lane's running maximum and sum for the row of each of its fragment elements, held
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
                int kRow = kvBase + key0 * HEAD;
                // The keys in batches of eight fragments loaded before their products, so the loads
                // overlap rather than each waiting for the one before.
                MatrixFragmentB k00x0 = ctx.fragmentLoadBKMajor(keys, 0, kRow + 0, HEAD);
                MatrixFragmentB k01x0 = ctx.fragmentLoadBKMajor(keys, 16, kRow + 0, HEAD);
                MatrixFragmentB k02x0 = ctx.fragmentLoadBKMajor(keys, 32, kRow + 0, HEAD);
                MatrixFragmentB k03x0 = ctx.fragmentLoadBKMajor(keys, 48, kRow + 0, HEAD);
                MatrixFragmentB k10x0 = ctx.fragmentLoadBKMajor(keys, 0, kRow + 16, HEAD);
                MatrixFragmentB k11x0 = ctx.fragmentLoadBKMajor(keys, 16, kRow + 16, HEAD);
                MatrixFragmentB k12x0 = ctx.fragmentLoadBKMajor(keys, 32, kRow + 16, HEAD);
                MatrixFragmentB k13x0 = ctx.fragmentLoadBKMajor(keys, 48, kRow + 16, HEAD);
                s0 = ctx.fragmentMultiplyAccumulate(q0, k00x0, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q0, k01x0, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q0, k02x0, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q0, k03x0, s3);
                s0 = ctx.fragmentMultiplyAccumulate(q1, k10x0, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q1, k11x0, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q1, k12x0, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q1, k13x0, s3);
                MatrixFragmentB k00x1 = ctx.fragmentLoadBKMajor(keys, 0, kRow + 32, HEAD);
                MatrixFragmentB k01x1 = ctx.fragmentLoadBKMajor(keys, 16, kRow + 32, HEAD);
                MatrixFragmentB k02x1 = ctx.fragmentLoadBKMajor(keys, 32, kRow + 32, HEAD);
                MatrixFragmentB k03x1 = ctx.fragmentLoadBKMajor(keys, 48, kRow + 32, HEAD);
                MatrixFragmentB k10x1 = ctx.fragmentLoadBKMajor(keys, 0, kRow + 48, HEAD);
                MatrixFragmentB k11x1 = ctx.fragmentLoadBKMajor(keys, 16, kRow + 48, HEAD);
                MatrixFragmentB k12x1 = ctx.fragmentLoadBKMajor(keys, 32, kRow + 48, HEAD);
                MatrixFragmentB k13x1 = ctx.fragmentLoadBKMajor(keys, 48, kRow + 48, HEAD);
                s0 = ctx.fragmentMultiplyAccumulate(q2, k00x1, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q2, k01x1, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q2, k02x1, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q2, k03x1, s3);
                s0 = ctx.fragmentMultiplyAccumulate(q3, k10x1, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q3, k11x1, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q3, k12x1, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q3, k13x1, s3);
                MatrixFragmentB k00x2 = ctx.fragmentLoadBKMajor(keys, 0, kRow + 64, HEAD);
                MatrixFragmentB k01x2 = ctx.fragmentLoadBKMajor(keys, 16, kRow + 64, HEAD);
                MatrixFragmentB k02x2 = ctx.fragmentLoadBKMajor(keys, 32, kRow + 64, HEAD);
                MatrixFragmentB k03x2 = ctx.fragmentLoadBKMajor(keys, 48, kRow + 64, HEAD);
                MatrixFragmentB k10x2 = ctx.fragmentLoadBKMajor(keys, 0, kRow + 80, HEAD);
                MatrixFragmentB k11x2 = ctx.fragmentLoadBKMajor(keys, 16, kRow + 80, HEAD);
                MatrixFragmentB k12x2 = ctx.fragmentLoadBKMajor(keys, 32, kRow + 80, HEAD);
                MatrixFragmentB k13x2 = ctx.fragmentLoadBKMajor(keys, 48, kRow + 80, HEAD);
                s0 = ctx.fragmentMultiplyAccumulate(q4, k00x2, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q4, k01x2, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q4, k02x2, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q4, k03x2, s3);
                s0 = ctx.fragmentMultiplyAccumulate(q5, k10x2, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q5, k11x2, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q5, k12x2, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q5, k13x2, s3);
                MatrixFragmentB k00x3 = ctx.fragmentLoadBKMajor(keys, 0, kRow + 96, HEAD);
                MatrixFragmentB k01x3 = ctx.fragmentLoadBKMajor(keys, 16, kRow + 96, HEAD);
                MatrixFragmentB k02x3 = ctx.fragmentLoadBKMajor(keys, 32, kRow + 96, HEAD);
                MatrixFragmentB k03x3 = ctx.fragmentLoadBKMajor(keys, 48, kRow + 96, HEAD);
                MatrixFragmentB k10x3 = ctx.fragmentLoadBKMajor(keys, 0, kRow + 112, HEAD);
                MatrixFragmentB k11x3 = ctx.fragmentLoadBKMajor(keys, 16, kRow + 112, HEAD);
                MatrixFragmentB k12x3 = ctx.fragmentLoadBKMajor(keys, 32, kRow + 112, HEAD);
                MatrixFragmentB k13x3 = ctx.fragmentLoadBKMajor(keys, 48, kRow + 112, HEAD);
                s0 = ctx.fragmentMultiplyAccumulate(q6, k00x3, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q6, k01x3, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q6, k02x3, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q6, k03x3, s3);
                s0 = ctx.fragmentMultiplyAccumulate(q7, k10x3, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q7, k11x3, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q7, k12x3, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q7, k13x3, s3);
                // Softmax on the score fragments: a lane holds one key column of several rows, and
                // the 16 lanes holding one row's columns combine their maxima by shuffles; each keeps its own sum.
                for (int e = 0; e < ctx.fragmentElements(); e++) {
                    int r = ctx.fragmentRowOf(e);
                    int c = ctx.fragmentColOf(e);
                    int limit = rowPos + r - key0;
                    float v0 = c <= limit ? ctx.fragmentGet(s0, e) * scale : -1.0e30f;
                    float v1 = c + 16 <= limit ? ctx.fragmentGet(s1, e) * scale : -1.0e30f;
                    float v2 = c + 32 <= limit ? ctx.fragmentGet(s2, e) * scale : -1.0e30f;
                    float v3 = c + 48 <= limit ? ctx.fragmentGet(s3, e) * scale : -1.0e30f;
                    float mx = fastMax(fastMax(v0, v1), fastMax(v2, v3));
                    mx = fastMax(mx, ctx.simdShuffle(mx, lane ^ 1));
                    mx = fastMax(mx, ctx.simdShuffle(mx, lane ^ 2));
                    mx = fastMax(mx, ctx.simdShuffle(mx, lane ^ 4));
                    mx = fastMax(mx, ctx.simdShuffle(mx, lane ^ 8));
                    float mOld = ctx.fragmentGet(mRow, e);
                    float newMax = fastMax(mOld, mx);
                    float a = TornadoMath.exp(mOld - newMax);
                    float p0 = c <= limit ? TornadoMath.exp(v0 - newMax) : 0.0f;
                    float p1 = c + 16 <= limit ? TornadoMath.exp(v1 - newMax) : 0.0f;
                    float p2 = c + 32 <= limit ? TornadoMath.exp(v2 - newMax) : 0.0f;
                    float p3 = c + 48 <= limit ? TornadoMath.exp(v3 - newMax) : 0.0f;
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
                    int vRow = g * paddedPositions + key0 + kk;
                    MatrixFragmentB v0 = ctx.fragmentLoadBNMajor(values, vRow, 0, HEAD);
                    MatrixFragmentB v1 = ctx.fragmentLoadBNMajor(values, vRow, 16, HEAD);
                    MatrixFragmentB v2 = ctx.fragmentLoadBNMajor(values, vRow, 32, HEAD);
                    MatrixFragmentB v3 = ctx.fragmentLoadBNMajor(values, vRow, 48, HEAD);
                    MatrixFragmentB v4 = ctx.fragmentLoadBNMajor(values, vRow, 64, HEAD);
                    MatrixFragmentB v5 = ctx.fragmentLoadBNMajor(values, vRow, 80, HEAD);
                    MatrixFragmentB v6 = ctx.fragmentLoadBNMajor(values, vRow, 96, HEAD);
                    MatrixFragmentB v7 = ctx.fragmentLoadBNMajor(values, vRow, 112, HEAD);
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

    // @formatter:off
    /**
     * {@link #flashHead128} reading keys and values straight from the paged cache of {@code layer}
     * instead of a gathered copy: a 16-key fragment lies in one block, so each takes one block-table
     * lookup and the block's row stride {@code kvDim}. Needs a block size that is a multiple of 16.
     */
    // @formatter:on
    public static void flashHead128Paged(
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
            int blockStride) {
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
            int spanned = (start + tokens + KEYS - 1) / KEYS;
            int perShare = (spanned + splits - 1) / splits;
            int first = share * perShare;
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
            // Each lane's running maximum and sum for the row of each of its fragment elements, held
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
                // One block lookup per 16 keys; positions past the valid ones read position 0, whose
                // scores the causal mask drops and whose probabilities are zero.
                int off0 = KvBlockAddress.offset(blockTable, slot, key0 < valid ? key0 : 0, layerOff, kvDim, blockCfg, blockStride);
                int off1 = KvBlockAddress.offset(blockTable, slot, key0 + 16 < valid ? key0 + 16 : 0, layerOff, kvDim, blockCfg, blockStride);
                int off2 = KvBlockAddress.offset(blockTable, slot, key0 + 32 < valid ? key0 + 32 : 0, layerOff, kvDim, blockCfg, blockStride);
                int off3 = KvBlockAddress.offset(blockTable, slot, key0 + 48 < valid ? key0 + 48 : 0, layerOff, kvDim, blockCfg, blockStride);
                int gCol = g * HEAD;
                // The keys in batches of eight fragments loaded before their products, so the loads
                // overlap rather than each waiting for the one before.
                MatrixFragmentB k00x0 = ctx.fragmentLoadBKMajor(keyCache, 0, off0 + gCol + 0, kvDim);
                MatrixFragmentB k01x0 = ctx.fragmentLoadBKMajor(keyCache, 0, off1 + gCol + 0, kvDim);
                MatrixFragmentB k02x0 = ctx.fragmentLoadBKMajor(keyCache, 0, off2 + gCol + 0, kvDim);
                MatrixFragmentB k03x0 = ctx.fragmentLoadBKMajor(keyCache, 0, off3 + gCol + 0, kvDim);
                MatrixFragmentB k10x0 = ctx.fragmentLoadBKMajor(keyCache, 0, off0 + gCol + 16, kvDim);
                MatrixFragmentB k11x0 = ctx.fragmentLoadBKMajor(keyCache, 0, off1 + gCol + 16, kvDim);
                MatrixFragmentB k12x0 = ctx.fragmentLoadBKMajor(keyCache, 0, off2 + gCol + 16, kvDim);
                MatrixFragmentB k13x0 = ctx.fragmentLoadBKMajor(keyCache, 0, off3 + gCol + 16, kvDim);
                s0 = ctx.fragmentMultiplyAccumulate(q0, k00x0, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q0, k01x0, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q0, k02x0, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q0, k03x0, s3);
                s0 = ctx.fragmentMultiplyAccumulate(q1, k10x0, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q1, k11x0, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q1, k12x0, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q1, k13x0, s3);
                MatrixFragmentB k00x1 = ctx.fragmentLoadBKMajor(keyCache, 0, off0 + gCol + 32, kvDim);
                MatrixFragmentB k01x1 = ctx.fragmentLoadBKMajor(keyCache, 0, off1 + gCol + 32, kvDim);
                MatrixFragmentB k02x1 = ctx.fragmentLoadBKMajor(keyCache, 0, off2 + gCol + 32, kvDim);
                MatrixFragmentB k03x1 = ctx.fragmentLoadBKMajor(keyCache, 0, off3 + gCol + 32, kvDim);
                MatrixFragmentB k10x1 = ctx.fragmentLoadBKMajor(keyCache, 0, off0 + gCol + 48, kvDim);
                MatrixFragmentB k11x1 = ctx.fragmentLoadBKMajor(keyCache, 0, off1 + gCol + 48, kvDim);
                MatrixFragmentB k12x1 = ctx.fragmentLoadBKMajor(keyCache, 0, off2 + gCol + 48, kvDim);
                MatrixFragmentB k13x1 = ctx.fragmentLoadBKMajor(keyCache, 0, off3 + gCol + 48, kvDim);
                s0 = ctx.fragmentMultiplyAccumulate(q2, k00x1, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q2, k01x1, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q2, k02x1, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q2, k03x1, s3);
                s0 = ctx.fragmentMultiplyAccumulate(q3, k10x1, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q3, k11x1, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q3, k12x1, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q3, k13x1, s3);
                MatrixFragmentB k00x2 = ctx.fragmentLoadBKMajor(keyCache, 0, off0 + gCol + 64, kvDim);
                MatrixFragmentB k01x2 = ctx.fragmentLoadBKMajor(keyCache, 0, off1 + gCol + 64, kvDim);
                MatrixFragmentB k02x2 = ctx.fragmentLoadBKMajor(keyCache, 0, off2 + gCol + 64, kvDim);
                MatrixFragmentB k03x2 = ctx.fragmentLoadBKMajor(keyCache, 0, off3 + gCol + 64, kvDim);
                MatrixFragmentB k10x2 = ctx.fragmentLoadBKMajor(keyCache, 0, off0 + gCol + 80, kvDim);
                MatrixFragmentB k11x2 = ctx.fragmentLoadBKMajor(keyCache, 0, off1 + gCol + 80, kvDim);
                MatrixFragmentB k12x2 = ctx.fragmentLoadBKMajor(keyCache, 0, off2 + gCol + 80, kvDim);
                MatrixFragmentB k13x2 = ctx.fragmentLoadBKMajor(keyCache, 0, off3 + gCol + 80, kvDim);
                s0 = ctx.fragmentMultiplyAccumulate(q4, k00x2, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q4, k01x2, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q4, k02x2, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q4, k03x2, s3);
                s0 = ctx.fragmentMultiplyAccumulate(q5, k10x2, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q5, k11x2, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q5, k12x2, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q5, k13x2, s3);
                MatrixFragmentB k00x3 = ctx.fragmentLoadBKMajor(keyCache, 0, off0 + gCol + 96, kvDim);
                MatrixFragmentB k01x3 = ctx.fragmentLoadBKMajor(keyCache, 0, off1 + gCol + 96, kvDim);
                MatrixFragmentB k02x3 = ctx.fragmentLoadBKMajor(keyCache, 0, off2 + gCol + 96, kvDim);
                MatrixFragmentB k03x3 = ctx.fragmentLoadBKMajor(keyCache, 0, off3 + gCol + 96, kvDim);
                MatrixFragmentB k10x3 = ctx.fragmentLoadBKMajor(keyCache, 0, off0 + gCol + 112, kvDim);
                MatrixFragmentB k11x3 = ctx.fragmentLoadBKMajor(keyCache, 0, off1 + gCol + 112, kvDim);
                MatrixFragmentB k12x3 = ctx.fragmentLoadBKMajor(keyCache, 0, off2 + gCol + 112, kvDim);
                MatrixFragmentB k13x3 = ctx.fragmentLoadBKMajor(keyCache, 0, off3 + gCol + 112, kvDim);
                s0 = ctx.fragmentMultiplyAccumulate(q6, k00x3, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q6, k01x3, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q6, k02x3, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q6, k03x3, s3);
                s0 = ctx.fragmentMultiplyAccumulate(q7, k10x3, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q7, k11x3, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q7, k12x3, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q7, k13x3, s3);
                // Softmax on the score fragments: a lane holds one key column of several rows, and
                // the 16 lanes holding one row's columns combine their maxima by shuffles; each keeps its own sum.
                for (int e = 0; e < ctx.fragmentElements(); e++) {
                    int r = ctx.fragmentRowOf(e);
                    int c = ctx.fragmentColOf(e);
                    int limit = rowPos + r - key0;
                    float v0 = c <= limit ? ctx.fragmentGet(s0, e) * scale : -1.0e30f;
                    float v1 = c + 16 <= limit ? ctx.fragmentGet(s1, e) * scale : -1.0e30f;
                    float v2 = c + 32 <= limit ? ctx.fragmentGet(s2, e) * scale : -1.0e30f;
                    float v3 = c + 48 <= limit ? ctx.fragmentGet(s3, e) * scale : -1.0e30f;
                    float mx = fastMax(fastMax(v0, v1), fastMax(v2, v3));
                    mx = fastMax(mx, ctx.simdShuffle(mx, lane ^ 1));
                    mx = fastMax(mx, ctx.simdShuffle(mx, lane ^ 2));
                    mx = fastMax(mx, ctx.simdShuffle(mx, lane ^ 4));
                    mx = fastMax(mx, ctx.simdShuffle(mx, lane ^ 8));
                    float mOld = ctx.fragmentGet(mRow, e);
                    float newMax = fastMax(mOld, mx);
                    float a = TornadoMath.exp(mOld - newMax);
                    float p0 = c <= limit ? TornadoMath.exp(v0 - newMax) : 0.0f;
                    float p1 = c + 16 <= limit ? TornadoMath.exp(v1 - newMax) : 0.0f;
                    float p2 = c + 32 <= limit ? TornadoMath.exp(v2 - newMax) : 0.0f;
                    float p3 = c + 48 <= limit ? TornadoMath.exp(v3 - newMax) : 0.0f;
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
                    MatrixFragmentB v1 = ctx.fragmentLoadBNMajor(valueCache, vRow, gCol + 16, kvDim);
                    MatrixFragmentB v2 = ctx.fragmentLoadBNMajor(valueCache, vRow, gCol + 32, kvDim);
                    MatrixFragmentB v3 = ctx.fragmentLoadBNMajor(valueCache, vRow, gCol + 48, kvDim);
                    MatrixFragmentB v4 = ctx.fragmentLoadBNMajor(valueCache, vRow, gCol + 64, kvDim);
                    MatrixFragmentB v5 = ctx.fragmentLoadBNMajor(valueCache, vRow, gCol + 80, kvDim);
                    MatrixFragmentB v6 = ctx.fragmentLoadBNMajor(valueCache, vRow, gCol + 96, kvDim);
                    MatrixFragmentB v7 = ctx.fragmentLoadBNMajor(valueCache, vRow, gCol + 112, kvDim);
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

    // @formatter:off
    /**
     * {@link #flashHead128Paged} for heads 256 wide: the query fragments are loaded per 16-wide
     * step of the head rather than held, and each fragment group keeps sixteen output fragments.
     * Same work-groups, shares, paged reads and outputs ({@code partialO} rows {@code qDim} wide).
     */
    // @formatter:on
    public static void flashHead256Paged(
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
            int blockStride) {
        int w = ctx.groupIdx;
        int h = w % heads;
        int rowBlock = (w / heads) % rowBlocks;
        int share = w / (heads * rowBlocks);
        if (share < splits) {
            int rows = rowBlocks * ROWS;
            int start = batchInfo.get(0);
            int tokens = batchInfo.get(1);
            int wgRow = rowBlock * ROWS;
            int lastRow = Math.min(wgRow + ROWS, tokens);
            int seen = lastRow > wgRow ? (start + lastRow + KEYS - 1) / KEYS : 0;
            int spanned = (start + tokens + KEYS - 1) / KEYS;
            int perShare = (spanned + splits - 1) / splits;
            int first = share * perShare;
            int last = Math.min(first + perShare, seen);

            HalfFloat[] pTile = ctx.allocateHalfFloatLocalArray(ROWS * P_LD);

            int grp = ctx.fragmentGroupId();
            int gRow = grp * F;
            int g = h / kvMul;
            int slot = batchInfo.get(2);
            int valid = start + tokens;
            int layerOff = KvBlockAddress.layerOffset(layer, kvDim, blockCfg);
            int qRow = wgRow + gRow;
            int qCol = h * HEAD256;
            int gCol = g * HEAD256;
            MatrixFragmentAcc o0 = ctx.fragmentZero();
            MatrixFragmentAcc o1 = ctx.fragmentZero();
            MatrixFragmentAcc o2 = ctx.fragmentZero();
            MatrixFragmentAcc o3 = ctx.fragmentZero();
            MatrixFragmentAcc o4 = ctx.fragmentZero();
            MatrixFragmentAcc o5 = ctx.fragmentZero();
            MatrixFragmentAcc o6 = ctx.fragmentZero();
            MatrixFragmentAcc o7 = ctx.fragmentZero();
            MatrixFragmentAcc o8 = ctx.fragmentZero();
            MatrixFragmentAcc o9 = ctx.fragmentZero();
            MatrixFragmentAcc o10 = ctx.fragmentZero();
            MatrixFragmentAcc o11 = ctx.fragmentZero();
            MatrixFragmentAcc o12 = ctx.fragmentZero();
            MatrixFragmentAcc o13 = ctx.fragmentZero();
            MatrixFragmentAcc o14 = ctx.fragmentZero();
            MatrixFragmentAcc o15 = ctx.fragmentZero();
            MatrixFragmentAcc mRow = ctx.fragmentFill(-1.0e30f);
            MatrixFragmentAcc lRow = ctx.fragmentZero();
            int lane = ctx.fragmentGroupLane();
            int rowPos = start + qRow;

            for (int kb = first; kb < last; kb++) {
                int key0 = kb * KEYS;
                // One block lookup per 16 keys; positions past the valid ones read position 0,
                // whose scores the causal mask drops and whose probabilities are zero.
                int off0 = KvBlockAddress.offset(blockTable, slot, key0 < valid ? key0 : 0, layerOff, kvDim, blockCfg, blockStride);
                int off1 = KvBlockAddress.offset(blockTable, slot, key0 + 16 < valid ? key0 + 16 : 0, layerOff, kvDim, blockCfg, blockStride);
                int off2 = KvBlockAddress.offset(blockTable, slot, key0 + 32 < valid ? key0 + 32 : 0, layerOff, kvDim, blockCfg, blockStride);
                int off3 = KvBlockAddress.offset(blockTable, slot, key0 + 48 < valid ? key0 + 48 : 0, layerOff, kvDim, blockCfg, blockStride);
                MatrixFragmentAcc s0 = ctx.fragmentZero();
                MatrixFragmentAcc s1 = ctx.fragmentZero();
                MatrixFragmentAcc s2 = ctx.fragmentZero();
                MatrixFragmentAcc s3 = ctx.fragmentZero();
                MatrixFragmentA q0 = ctx.fragmentLoadA(queries, qRow, qCol + 0, qDim);
                MatrixFragmentB k0x0 = ctx.fragmentLoadBKMajor(keyCache, 0, off0 + gCol + 0, kvDim);
                MatrixFragmentB k0x1 = ctx.fragmentLoadBKMajor(keyCache, 0, off1 + gCol + 0, kvDim);
                MatrixFragmentB k0x2 = ctx.fragmentLoadBKMajor(keyCache, 0, off2 + gCol + 0, kvDim);
                MatrixFragmentB k0x3 = ctx.fragmentLoadBKMajor(keyCache, 0, off3 + gCol + 0, kvDim);
                s0 = ctx.fragmentMultiplyAccumulate(q0, k0x0, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q0, k0x1, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q0, k0x2, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q0, k0x3, s3);
                MatrixFragmentA q1 = ctx.fragmentLoadA(queries, qRow, qCol + 16, qDim);
                MatrixFragmentB k1x0 = ctx.fragmentLoadBKMajor(keyCache, 0, off0 + gCol + 16, kvDim);
                MatrixFragmentB k1x1 = ctx.fragmentLoadBKMajor(keyCache, 0, off1 + gCol + 16, kvDim);
                MatrixFragmentB k1x2 = ctx.fragmentLoadBKMajor(keyCache, 0, off2 + gCol + 16, kvDim);
                MatrixFragmentB k1x3 = ctx.fragmentLoadBKMajor(keyCache, 0, off3 + gCol + 16, kvDim);
                s0 = ctx.fragmentMultiplyAccumulate(q1, k1x0, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q1, k1x1, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q1, k1x2, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q1, k1x3, s3);
                MatrixFragmentA q2 = ctx.fragmentLoadA(queries, qRow, qCol + 32, qDim);
                MatrixFragmentB k2x0 = ctx.fragmentLoadBKMajor(keyCache, 0, off0 + gCol + 32, kvDim);
                MatrixFragmentB k2x1 = ctx.fragmentLoadBKMajor(keyCache, 0, off1 + gCol + 32, kvDim);
                MatrixFragmentB k2x2 = ctx.fragmentLoadBKMajor(keyCache, 0, off2 + gCol + 32, kvDim);
                MatrixFragmentB k2x3 = ctx.fragmentLoadBKMajor(keyCache, 0, off3 + gCol + 32, kvDim);
                s0 = ctx.fragmentMultiplyAccumulate(q2, k2x0, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q2, k2x1, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q2, k2x2, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q2, k2x3, s3);
                MatrixFragmentA q3 = ctx.fragmentLoadA(queries, qRow, qCol + 48, qDim);
                MatrixFragmentB k3x0 = ctx.fragmentLoadBKMajor(keyCache, 0, off0 + gCol + 48, kvDim);
                MatrixFragmentB k3x1 = ctx.fragmentLoadBKMajor(keyCache, 0, off1 + gCol + 48, kvDim);
                MatrixFragmentB k3x2 = ctx.fragmentLoadBKMajor(keyCache, 0, off2 + gCol + 48, kvDim);
                MatrixFragmentB k3x3 = ctx.fragmentLoadBKMajor(keyCache, 0, off3 + gCol + 48, kvDim);
                s0 = ctx.fragmentMultiplyAccumulate(q3, k3x0, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q3, k3x1, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q3, k3x2, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q3, k3x3, s3);
                MatrixFragmentA q4 = ctx.fragmentLoadA(queries, qRow, qCol + 64, qDim);
                MatrixFragmentB k4x0 = ctx.fragmentLoadBKMajor(keyCache, 0, off0 + gCol + 64, kvDim);
                MatrixFragmentB k4x1 = ctx.fragmentLoadBKMajor(keyCache, 0, off1 + gCol + 64, kvDim);
                MatrixFragmentB k4x2 = ctx.fragmentLoadBKMajor(keyCache, 0, off2 + gCol + 64, kvDim);
                MatrixFragmentB k4x3 = ctx.fragmentLoadBKMajor(keyCache, 0, off3 + gCol + 64, kvDim);
                s0 = ctx.fragmentMultiplyAccumulate(q4, k4x0, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q4, k4x1, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q4, k4x2, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q4, k4x3, s3);
                MatrixFragmentA q5 = ctx.fragmentLoadA(queries, qRow, qCol + 80, qDim);
                MatrixFragmentB k5x0 = ctx.fragmentLoadBKMajor(keyCache, 0, off0 + gCol + 80, kvDim);
                MatrixFragmentB k5x1 = ctx.fragmentLoadBKMajor(keyCache, 0, off1 + gCol + 80, kvDim);
                MatrixFragmentB k5x2 = ctx.fragmentLoadBKMajor(keyCache, 0, off2 + gCol + 80, kvDim);
                MatrixFragmentB k5x3 = ctx.fragmentLoadBKMajor(keyCache, 0, off3 + gCol + 80, kvDim);
                s0 = ctx.fragmentMultiplyAccumulate(q5, k5x0, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q5, k5x1, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q5, k5x2, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q5, k5x3, s3);
                MatrixFragmentA q6 = ctx.fragmentLoadA(queries, qRow, qCol + 96, qDim);
                MatrixFragmentB k6x0 = ctx.fragmentLoadBKMajor(keyCache, 0, off0 + gCol + 96, kvDim);
                MatrixFragmentB k6x1 = ctx.fragmentLoadBKMajor(keyCache, 0, off1 + gCol + 96, kvDim);
                MatrixFragmentB k6x2 = ctx.fragmentLoadBKMajor(keyCache, 0, off2 + gCol + 96, kvDim);
                MatrixFragmentB k6x3 = ctx.fragmentLoadBKMajor(keyCache, 0, off3 + gCol + 96, kvDim);
                s0 = ctx.fragmentMultiplyAccumulate(q6, k6x0, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q6, k6x1, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q6, k6x2, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q6, k6x3, s3);
                MatrixFragmentA q7 = ctx.fragmentLoadA(queries, qRow, qCol + 112, qDim);
                MatrixFragmentB k7x0 = ctx.fragmentLoadBKMajor(keyCache, 0, off0 + gCol + 112, kvDim);
                MatrixFragmentB k7x1 = ctx.fragmentLoadBKMajor(keyCache, 0, off1 + gCol + 112, kvDim);
                MatrixFragmentB k7x2 = ctx.fragmentLoadBKMajor(keyCache, 0, off2 + gCol + 112, kvDim);
                MatrixFragmentB k7x3 = ctx.fragmentLoadBKMajor(keyCache, 0, off3 + gCol + 112, kvDim);
                s0 = ctx.fragmentMultiplyAccumulate(q7, k7x0, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q7, k7x1, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q7, k7x2, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q7, k7x3, s3);
                MatrixFragmentA q8 = ctx.fragmentLoadA(queries, qRow, qCol + 128, qDim);
                MatrixFragmentB k8x0 = ctx.fragmentLoadBKMajor(keyCache, 0, off0 + gCol + 128, kvDim);
                MatrixFragmentB k8x1 = ctx.fragmentLoadBKMajor(keyCache, 0, off1 + gCol + 128, kvDim);
                MatrixFragmentB k8x2 = ctx.fragmentLoadBKMajor(keyCache, 0, off2 + gCol + 128, kvDim);
                MatrixFragmentB k8x3 = ctx.fragmentLoadBKMajor(keyCache, 0, off3 + gCol + 128, kvDim);
                s0 = ctx.fragmentMultiplyAccumulate(q8, k8x0, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q8, k8x1, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q8, k8x2, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q8, k8x3, s3);
                MatrixFragmentA q9 = ctx.fragmentLoadA(queries, qRow, qCol + 144, qDim);
                MatrixFragmentB k9x0 = ctx.fragmentLoadBKMajor(keyCache, 0, off0 + gCol + 144, kvDim);
                MatrixFragmentB k9x1 = ctx.fragmentLoadBKMajor(keyCache, 0, off1 + gCol + 144, kvDim);
                MatrixFragmentB k9x2 = ctx.fragmentLoadBKMajor(keyCache, 0, off2 + gCol + 144, kvDim);
                MatrixFragmentB k9x3 = ctx.fragmentLoadBKMajor(keyCache, 0, off3 + gCol + 144, kvDim);
                s0 = ctx.fragmentMultiplyAccumulate(q9, k9x0, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q9, k9x1, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q9, k9x2, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q9, k9x3, s3);
                MatrixFragmentA q10 = ctx.fragmentLoadA(queries, qRow, qCol + 160, qDim);
                MatrixFragmentB k10x0 = ctx.fragmentLoadBKMajor(keyCache, 0, off0 + gCol + 160, kvDim);
                MatrixFragmentB k10x1 = ctx.fragmentLoadBKMajor(keyCache, 0, off1 + gCol + 160, kvDim);
                MatrixFragmentB k10x2 = ctx.fragmentLoadBKMajor(keyCache, 0, off2 + gCol + 160, kvDim);
                MatrixFragmentB k10x3 = ctx.fragmentLoadBKMajor(keyCache, 0, off3 + gCol + 160, kvDim);
                s0 = ctx.fragmentMultiplyAccumulate(q10, k10x0, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q10, k10x1, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q10, k10x2, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q10, k10x3, s3);
                MatrixFragmentA q11 = ctx.fragmentLoadA(queries, qRow, qCol + 176, qDim);
                MatrixFragmentB k11x0 = ctx.fragmentLoadBKMajor(keyCache, 0, off0 + gCol + 176, kvDim);
                MatrixFragmentB k11x1 = ctx.fragmentLoadBKMajor(keyCache, 0, off1 + gCol + 176, kvDim);
                MatrixFragmentB k11x2 = ctx.fragmentLoadBKMajor(keyCache, 0, off2 + gCol + 176, kvDim);
                MatrixFragmentB k11x3 = ctx.fragmentLoadBKMajor(keyCache, 0, off3 + gCol + 176, kvDim);
                s0 = ctx.fragmentMultiplyAccumulate(q11, k11x0, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q11, k11x1, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q11, k11x2, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q11, k11x3, s3);
                MatrixFragmentA q12 = ctx.fragmentLoadA(queries, qRow, qCol + 192, qDim);
                MatrixFragmentB k12x0 = ctx.fragmentLoadBKMajor(keyCache, 0, off0 + gCol + 192, kvDim);
                MatrixFragmentB k12x1 = ctx.fragmentLoadBKMajor(keyCache, 0, off1 + gCol + 192, kvDim);
                MatrixFragmentB k12x2 = ctx.fragmentLoadBKMajor(keyCache, 0, off2 + gCol + 192, kvDim);
                MatrixFragmentB k12x3 = ctx.fragmentLoadBKMajor(keyCache, 0, off3 + gCol + 192, kvDim);
                s0 = ctx.fragmentMultiplyAccumulate(q12, k12x0, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q12, k12x1, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q12, k12x2, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q12, k12x3, s3);
                MatrixFragmentA q13 = ctx.fragmentLoadA(queries, qRow, qCol + 208, qDim);
                MatrixFragmentB k13x0 = ctx.fragmentLoadBKMajor(keyCache, 0, off0 + gCol + 208, kvDim);
                MatrixFragmentB k13x1 = ctx.fragmentLoadBKMajor(keyCache, 0, off1 + gCol + 208, kvDim);
                MatrixFragmentB k13x2 = ctx.fragmentLoadBKMajor(keyCache, 0, off2 + gCol + 208, kvDim);
                MatrixFragmentB k13x3 = ctx.fragmentLoadBKMajor(keyCache, 0, off3 + gCol + 208, kvDim);
                s0 = ctx.fragmentMultiplyAccumulate(q13, k13x0, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q13, k13x1, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q13, k13x2, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q13, k13x3, s3);
                MatrixFragmentA q14 = ctx.fragmentLoadA(queries, qRow, qCol + 224, qDim);
                MatrixFragmentB k14x0 = ctx.fragmentLoadBKMajor(keyCache, 0, off0 + gCol + 224, kvDim);
                MatrixFragmentB k14x1 = ctx.fragmentLoadBKMajor(keyCache, 0, off1 + gCol + 224, kvDim);
                MatrixFragmentB k14x2 = ctx.fragmentLoadBKMajor(keyCache, 0, off2 + gCol + 224, kvDim);
                MatrixFragmentB k14x3 = ctx.fragmentLoadBKMajor(keyCache, 0, off3 + gCol + 224, kvDim);
                s0 = ctx.fragmentMultiplyAccumulate(q14, k14x0, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q14, k14x1, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q14, k14x2, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q14, k14x3, s3);
                MatrixFragmentA q15 = ctx.fragmentLoadA(queries, qRow, qCol + 240, qDim);
                MatrixFragmentB k15x0 = ctx.fragmentLoadBKMajor(keyCache, 0, off0 + gCol + 240, kvDim);
                MatrixFragmentB k15x1 = ctx.fragmentLoadBKMajor(keyCache, 0, off1 + gCol + 240, kvDim);
                MatrixFragmentB k15x2 = ctx.fragmentLoadBKMajor(keyCache, 0, off2 + gCol + 240, kvDim);
                MatrixFragmentB k15x3 = ctx.fragmentLoadBKMajor(keyCache, 0, off3 + gCol + 240, kvDim);
                s0 = ctx.fragmentMultiplyAccumulate(q15, k15x0, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q15, k15x1, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q15, k15x2, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q15, k15x3, s3);
                for (int e = 0; e < ctx.fragmentElements(); e++) {
                    int r = ctx.fragmentRowOf(e);
                    int c = ctx.fragmentColOf(e);
                    int limit = rowPos + r - key0;
                    float v0 = c <= limit ? ctx.fragmentGet(s0, e) * scale : -1.0e30f;
                    float v1 = c + 16 <= limit ? ctx.fragmentGet(s1, e) * scale : -1.0e30f;
                    float v2 = c + 32 <= limit ? ctx.fragmentGet(s2, e) * scale : -1.0e30f;
                    float v3 = c + 48 <= limit ? ctx.fragmentGet(s3, e) * scale : -1.0e30f;
                    float mx = fastMax(fastMax(v0, v1), fastMax(v2, v3));
                    mx = fastMax(mx, ctx.simdShuffle(mx, lane ^ 1));
                    mx = fastMax(mx, ctx.simdShuffle(mx, lane ^ 2));
                    mx = fastMax(mx, ctx.simdShuffle(mx, lane ^ 4));
                    mx = fastMax(mx, ctx.simdShuffle(mx, lane ^ 8));
                    float mOld = ctx.fragmentGet(mRow, e);
                    float newMax = fastMax(mOld, mx);
                    float a = TornadoMath.exp(mOld - newMax);
                    float p0 = c <= limit ? TornadoMath.exp(v0 - newMax) : 0.0f;
                    float p1 = c + 16 <= limit ? TornadoMath.exp(v1 - newMax) : 0.0f;
                    float p2 = c + 32 <= limit ? TornadoMath.exp(v2 - newMax) : 0.0f;
                    float p3 = c + 48 <= limit ? TornadoMath.exp(v3 - newMax) : 0.0f;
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
                    o8 = ctx.fragmentSet(o8, e, ctx.fragmentGet(o8, e) * a);
                    o9 = ctx.fragmentSet(o9, e, ctx.fragmentGet(o9, e) * a);
                    o10 = ctx.fragmentSet(o10, e, ctx.fragmentGet(o10, e) * a);
                    o11 = ctx.fragmentSet(o11, e, ctx.fragmentGet(o11, e) * a);
                    o12 = ctx.fragmentSet(o12, e, ctx.fragmentGet(o12, e) * a);
                    o13 = ctx.fragmentSet(o13, e, ctx.fragmentGet(o13, e) * a);
                    o14 = ctx.fragmentSet(o14, e, ctx.fragmentGet(o14, e) * a);
                    o15 = ctx.fragmentSet(o15, e, ctx.fragmentGet(o15, e) * a);
                }
                ctx.localBarrier();
                for (int kk = 0; kk < KEYS; kk += F) {
                    MatrixFragmentA p = ctx.fragmentLoadA(pTile, gRow, kk, P_LD);
                    int vRow = (kk == 0 ? off0 : kk == 16 ? off1 : kk == 32 ? off2 : off3) / kvDim;
                    MatrixFragmentB v0 = ctx.fragmentLoadBNMajor(valueCache, vRow, gCol + 0, kvDim);
                    MatrixFragmentB v1 = ctx.fragmentLoadBNMajor(valueCache, vRow, gCol + 16, kvDim);
                    MatrixFragmentB v2 = ctx.fragmentLoadBNMajor(valueCache, vRow, gCol + 32, kvDim);
                    MatrixFragmentB v3 = ctx.fragmentLoadBNMajor(valueCache, vRow, gCol + 48, kvDim);
                    MatrixFragmentB v4 = ctx.fragmentLoadBNMajor(valueCache, vRow, gCol + 64, kvDim);
                    MatrixFragmentB v5 = ctx.fragmentLoadBNMajor(valueCache, vRow, gCol + 80, kvDim);
                    MatrixFragmentB v6 = ctx.fragmentLoadBNMajor(valueCache, vRow, gCol + 96, kvDim);
                    MatrixFragmentB v7 = ctx.fragmentLoadBNMajor(valueCache, vRow, gCol + 112, kvDim);
                    o0 = ctx.fragmentMultiplyAccumulate(p, v0, o0);
                    o1 = ctx.fragmentMultiplyAccumulate(p, v1, o1);
                    o2 = ctx.fragmentMultiplyAccumulate(p, v2, o2);
                    o3 = ctx.fragmentMultiplyAccumulate(p, v3, o3);
                    o4 = ctx.fragmentMultiplyAccumulate(p, v4, o4);
                    o5 = ctx.fragmentMultiplyAccumulate(p, v5, o5);
                    o6 = ctx.fragmentMultiplyAccumulate(p, v6, o6);
                    o7 = ctx.fragmentMultiplyAccumulate(p, v7, o7);
                    MatrixFragmentB v8 = ctx.fragmentLoadBNMajor(valueCache, vRow, gCol + 128, kvDim);
                    MatrixFragmentB v9 = ctx.fragmentLoadBNMajor(valueCache, vRow, gCol + 144, kvDim);
                    MatrixFragmentB v10 = ctx.fragmentLoadBNMajor(valueCache, vRow, gCol + 160, kvDim);
                    MatrixFragmentB v11 = ctx.fragmentLoadBNMajor(valueCache, vRow, gCol + 176, kvDim);
                    MatrixFragmentB v12 = ctx.fragmentLoadBNMajor(valueCache, vRow, gCol + 192, kvDim);
                    MatrixFragmentB v13 = ctx.fragmentLoadBNMajor(valueCache, vRow, gCol + 208, kvDim);
                    MatrixFragmentB v14 = ctx.fragmentLoadBNMajor(valueCache, vRow, gCol + 224, kvDim);
                    MatrixFragmentB v15 = ctx.fragmentLoadBNMajor(valueCache, vRow, gCol + 240, kvDim);
                    o8 = ctx.fragmentMultiplyAccumulate(p, v8, o8);
                    o9 = ctx.fragmentMultiplyAccumulate(p, v9, o9);
                    o10 = ctx.fragmentMultiplyAccumulate(p, v10, o10);
                    o11 = ctx.fragmentMultiplyAccumulate(p, v11, o11);
                    o12 = ctx.fragmentMultiplyAccumulate(p, v12, o12);
                    o13 = ctx.fragmentMultiplyAccumulate(p, v13, o13);
                    o14 = ctx.fragmentMultiplyAccumulate(p, v14, o14);
                    o15 = ctx.fragmentMultiplyAccumulate(p, v15, o15);
                }
                ctx.localBarrier();
            }
            int oRow = share * rows + wgRow + gRow;
            ctx.fragmentStore(o0, partialO, oRow, qCol + 0, qDim);
            ctx.fragmentStore(o1, partialO, oRow, qCol + 16, qDim);
            ctx.fragmentStore(o2, partialO, oRow, qCol + 32, qDim);
            ctx.fragmentStore(o3, partialO, oRow, qCol + 48, qDim);
            ctx.fragmentStore(o4, partialO, oRow, qCol + 64, qDim);
            ctx.fragmentStore(o5, partialO, oRow, qCol + 80, qDim);
            ctx.fragmentStore(o6, partialO, oRow, qCol + 96, qDim);
            ctx.fragmentStore(o7, partialO, oRow, qCol + 112, qDim);
            ctx.fragmentStore(o8, partialO, oRow, qCol + 128, qDim);
            ctx.fragmentStore(o9, partialO, oRow, qCol + 144, qDim);
            ctx.fragmentStore(o10, partialO, oRow, qCol + 160, qDim);
            ctx.fragmentStore(o11, partialO, oRow, qCol + 176, qDim);
            ctx.fragmentStore(o12, partialO, oRow, qCol + 192, qDim);
            ctx.fragmentStore(o13, partialO, oRow, qCol + 208, qDim);
            ctx.fragmentStore(o14, partialO, oRow, qCol + 224, qDim);
            ctx.fragmentStore(o15, partialO, oRow, qCol + 240, qDim);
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

    /** {@link #combine} writing FP32. */
    public static void combineFloat(
            KernelContext ctx,
            IntArray batchInfo,
            FloatArray partialO,
            FloatArray partialML,
            FloatArray out,
            int heads,
            int qDim,
            int rows,
            int splits,
            int headSize) {
        int idx = ctx.globalIdx;
        if (idx < rows * qDim) {
            int r = idx / qDim;
            int c = idx - r * qDim;
            int h = c / headSize;
            float result = 0.0f;
            if (r < batchInfo.get(1)) {
                float max = -1.0e30f;
                for (int s = 0; s < splits; s++) {
                    max = Math.max(max, partialML.get(((s * rows + r) * heads + h) * 2));
                }
                float num = 0.0f;
                float den = 0.0f;
                for (int s = 0; s < splits; s++) {
                    int ml = ((s * rows + r) * heads + h) * 2;
                    float l = partialML.get(ml + 1);
                    if (l > 0.0f) {
                        float wgt = TornadoMath.exp(partialML.get(ml) - max);
                        num += wgt * partialO.get((s * rows + r) * qDim + c);
                        den += wgt * l;
                    }
                }
                result = den > 0.0f ? num / den : 0.0f;
            }
            out.set(idx, result);
        }
    }

    // @formatter:off
    /**
     * {@link #flashHead128} for heads 64 wide: four query and output fragments per group, the keys
     * in two batches of eight. Same work-groups, shares and outputs.
     */
    // @formatter:on
    public static void flashHead64(
            KernelContext ctx,
            IntArray batchInfo,
            HalfFloatArray queries,
            HalfFloatArray keys,
            HalfFloatArray values,
            FloatArray partialO,
            FloatArray partialML,
            int heads,
            int kvMul,
            int qDim,
            int rowBlocks,
            int paddedPositions,
            int splits,
            float scale) {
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
            int spanned = (start + tokens + KEYS - 1) / KEYS;
            int perShare = (spanned + splits - 1) / splits;
            int first = share * perShare;
            int last = Math.min(first + perShare, seen);

            HalfFloat[] pTile = ctx.allocateHalfFloatLocalArray(ROWS * P_LD);

            int grp = ctx.fragmentGroupId();
            int gRow = grp * F;
            int g = h / kvMul;
            int kvBase = g * paddedPositions * HEAD64;
            int qRow = wgRow + gRow;
            int qCol = h * HEAD64;
            MatrixFragmentA q0 = ctx.fragmentLoadA(queries, qRow, qCol, qDim);
            MatrixFragmentA q1 = ctx.fragmentLoadA(queries, qRow, qCol + 16, qDim);
            MatrixFragmentA q2 = ctx.fragmentLoadA(queries, qRow, qCol + 32, qDim);
            MatrixFragmentA q3 = ctx.fragmentLoadA(queries, qRow, qCol + 48, qDim);
            MatrixFragmentAcc o0 = ctx.fragmentZero();
            MatrixFragmentAcc o1 = ctx.fragmentZero();
            MatrixFragmentAcc o2 = ctx.fragmentZero();
            MatrixFragmentAcc o3 = ctx.fragmentZero();
            // Each lane's running maximum and sum for the row of each of its fragment elements, held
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
                int kRow = kvBase + key0 * HEAD64;
                // The keys in batches of eight fragments loaded before their products, so the loads
                // overlap rather than each waiting for the one before.
                MatrixFragmentB k00x0 = ctx.fragmentLoadBKMajor(keys, 0, kRow + 0, HEAD64);
                MatrixFragmentB k01x0 = ctx.fragmentLoadBKMajor(keys, 16, kRow + 0, HEAD64);
                MatrixFragmentB k02x0 = ctx.fragmentLoadBKMajor(keys, 32, kRow + 0, HEAD64);
                MatrixFragmentB k03x0 = ctx.fragmentLoadBKMajor(keys, 48, kRow + 0, HEAD64);
                MatrixFragmentB k10x0 = ctx.fragmentLoadBKMajor(keys, 0, kRow + 16, HEAD64);
                MatrixFragmentB k11x0 = ctx.fragmentLoadBKMajor(keys, 16, kRow + 16, HEAD64);
                MatrixFragmentB k12x0 = ctx.fragmentLoadBKMajor(keys, 32, kRow + 16, HEAD64);
                MatrixFragmentB k13x0 = ctx.fragmentLoadBKMajor(keys, 48, kRow + 16, HEAD64);
                s0 = ctx.fragmentMultiplyAccumulate(q0, k00x0, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q0, k01x0, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q0, k02x0, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q0, k03x0, s3);
                s0 = ctx.fragmentMultiplyAccumulate(q1, k10x0, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q1, k11x0, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q1, k12x0, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q1, k13x0, s3);
                MatrixFragmentB k00x1 = ctx.fragmentLoadBKMajor(keys, 0, kRow + 32, HEAD64);
                MatrixFragmentB k01x1 = ctx.fragmentLoadBKMajor(keys, 16, kRow + 32, HEAD64);
                MatrixFragmentB k02x1 = ctx.fragmentLoadBKMajor(keys, 32, kRow + 32, HEAD64);
                MatrixFragmentB k03x1 = ctx.fragmentLoadBKMajor(keys, 48, kRow + 32, HEAD64);
                MatrixFragmentB k10x1 = ctx.fragmentLoadBKMajor(keys, 0, kRow + 48, HEAD64);
                MatrixFragmentB k11x1 = ctx.fragmentLoadBKMajor(keys, 16, kRow + 48, HEAD64);
                MatrixFragmentB k12x1 = ctx.fragmentLoadBKMajor(keys, 32, kRow + 48, HEAD64);
                MatrixFragmentB k13x1 = ctx.fragmentLoadBKMajor(keys, 48, kRow + 48, HEAD64);
                s0 = ctx.fragmentMultiplyAccumulate(q2, k00x1, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q2, k01x1, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q2, k02x1, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q2, k03x1, s3);
                s0 = ctx.fragmentMultiplyAccumulate(q3, k10x1, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q3, k11x1, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q3, k12x1, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q3, k13x1, s3);
                // Softmax on the score fragments: a lane holds one key column of several rows, and
                // the 16 lanes holding one row's columns combine their maxima by shuffles; each keeps its own sum.
                for (int e = 0; e < ctx.fragmentElements(); e++) {
                    int r = ctx.fragmentRowOf(e);
                    int c = ctx.fragmentColOf(e);
                    int limit = rowPos + r - key0;
                    float v0 = c <= limit ? ctx.fragmentGet(s0, e) * scale : -1.0e30f;
                    float v1 = c + 16 <= limit ? ctx.fragmentGet(s1, e) * scale : -1.0e30f;
                    float v2 = c + 32 <= limit ? ctx.fragmentGet(s2, e) * scale : -1.0e30f;
                    float v3 = c + 48 <= limit ? ctx.fragmentGet(s3, e) * scale : -1.0e30f;
                    float mx = fastMax(fastMax(v0, v1), fastMax(v2, v3));
                    mx = fastMax(mx, ctx.simdShuffle(mx, lane ^ 1));
                    mx = fastMax(mx, ctx.simdShuffle(mx, lane ^ 2));
                    mx = fastMax(mx, ctx.simdShuffle(mx, lane ^ 4));
                    mx = fastMax(mx, ctx.simdShuffle(mx, lane ^ 8));
                    float mOld = ctx.fragmentGet(mRow, e);
                    float newMax = fastMax(mOld, mx);
                    float a = TornadoMath.exp(mOld - newMax);
                    float p0 = c <= limit ? TornadoMath.exp(v0 - newMax) : 0.0f;
                    float p1 = c + 16 <= limit ? TornadoMath.exp(v1 - newMax) : 0.0f;
                    float p2 = c + 32 <= limit ? TornadoMath.exp(v2 - newMax) : 0.0f;
                    float p3 = c + 48 <= limit ? TornadoMath.exp(v3 - newMax) : 0.0f;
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
                }
                ctx.localBarrier();
                for (int kk = 0; kk < KEYS; kk += F) {
                    MatrixFragmentA p = ctx.fragmentLoadA(pTile, gRow, kk, P_LD);
                    int vRow = g * paddedPositions + key0 + kk;
                    MatrixFragmentB v0 = ctx.fragmentLoadBNMajor(values, vRow, 0, HEAD64);
                    MatrixFragmentB v1 = ctx.fragmentLoadBNMajor(values, vRow, 16, HEAD64);
                    MatrixFragmentB v2 = ctx.fragmentLoadBNMajor(values, vRow, 32, HEAD64);
                    MatrixFragmentB v3 = ctx.fragmentLoadBNMajor(values, vRow, 48, HEAD64);
                    o0 = ctx.fragmentMultiplyAccumulate(p, v0, o0);
                    o1 = ctx.fragmentMultiplyAccumulate(p, v1, o1);
                    o2 = ctx.fragmentMultiplyAccumulate(p, v2, o2);
                    o3 = ctx.fragmentMultiplyAccumulate(p, v3, o3);
                }
                ctx.localBarrier();
            }
            int oRow = share * rows + wgRow + gRow;
            ctx.fragmentStore(o0, partialO, oRow, qCol, qDim);
            ctx.fragmentStore(o1, partialO, oRow, qCol + 16, qDim);
            ctx.fragmentStore(o2, partialO, oRow, qCol + 32, qDim);
            ctx.fragmentStore(o3, partialO, oRow, qCol + 48, qDim);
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

    // @formatter:off
    /**
     * {@link #flashHead64} with a sliding window: with {@code window > 0} a row sees the {@code
     * window} keys up to and including its own position, and the key blocks wholly before the row
     * block's first row's window are not visited. Same work-groups, shares and outputs.
     */
    // @formatter:on
    public static void flashHead64Window(
            KernelContext ctx,
            IntArray batchInfo,
            HalfFloatArray queries,
            HalfFloatArray keys,
            HalfFloatArray values,
            FloatArray partialO,
            FloatArray partialML,
            int heads,
            int kvMul,
            int qDim,
            int rowBlocks,
            int paddedPositions,
            int splits,
            float scale,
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
            // With a window, the blocks wholly before the row block's first row's window are
            // skipped, and the shares split the rest.
            int base = window > 0 ? Math.max(0, start + wgRow - window + 1) / KEYS : 0;
            int spanned = (start + tokens + KEYS - 1) / KEYS - base;
            int perShare = (spanned + splits - 1) / splits;
            int first = base + share * perShare;
            int last = Math.min(first + perShare, seen);

            HalfFloat[] pTile = ctx.allocateHalfFloatLocalArray(ROWS * P_LD);

            int grp = ctx.fragmentGroupId();
            int gRow = grp * F;
            int g = h / kvMul;
            int kvBase = g * paddedPositions * HEAD64;
            int qRow = wgRow + gRow;
            int qCol = h * HEAD64;
            MatrixFragmentA q0 = ctx.fragmentLoadA(queries, qRow, qCol, qDim);
            MatrixFragmentA q1 = ctx.fragmentLoadA(queries, qRow, qCol + 16, qDim);
            MatrixFragmentA q2 = ctx.fragmentLoadA(queries, qRow, qCol + 32, qDim);
            MatrixFragmentA q3 = ctx.fragmentLoadA(queries, qRow, qCol + 48, qDim);
            MatrixFragmentAcc o0 = ctx.fragmentZero();
            MatrixFragmentAcc o1 = ctx.fragmentZero();
            MatrixFragmentAcc o2 = ctx.fragmentZero();
            MatrixFragmentAcc o3 = ctx.fragmentZero();
            // Each lane's running maximum and sum for the row of each of its fragment elements, held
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
                int kRow = kvBase + key0 * HEAD64;
                // The keys in batches of eight fragments loaded before their products, so the loads
                // overlap rather than each waiting for the one before.
                MatrixFragmentB k00x0 = ctx.fragmentLoadBKMajor(keys, 0, kRow + 0, HEAD64);
                MatrixFragmentB k01x0 = ctx.fragmentLoadBKMajor(keys, 16, kRow + 0, HEAD64);
                MatrixFragmentB k02x0 = ctx.fragmentLoadBKMajor(keys, 32, kRow + 0, HEAD64);
                MatrixFragmentB k03x0 = ctx.fragmentLoadBKMajor(keys, 48, kRow + 0, HEAD64);
                MatrixFragmentB k10x0 = ctx.fragmentLoadBKMajor(keys, 0, kRow + 16, HEAD64);
                MatrixFragmentB k11x0 = ctx.fragmentLoadBKMajor(keys, 16, kRow + 16, HEAD64);
                MatrixFragmentB k12x0 = ctx.fragmentLoadBKMajor(keys, 32, kRow + 16, HEAD64);
                MatrixFragmentB k13x0 = ctx.fragmentLoadBKMajor(keys, 48, kRow + 16, HEAD64);
                s0 = ctx.fragmentMultiplyAccumulate(q0, k00x0, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q0, k01x0, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q0, k02x0, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q0, k03x0, s3);
                s0 = ctx.fragmentMultiplyAccumulate(q1, k10x0, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q1, k11x0, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q1, k12x0, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q1, k13x0, s3);
                MatrixFragmentB k00x1 = ctx.fragmentLoadBKMajor(keys, 0, kRow + 32, HEAD64);
                MatrixFragmentB k01x1 = ctx.fragmentLoadBKMajor(keys, 16, kRow + 32, HEAD64);
                MatrixFragmentB k02x1 = ctx.fragmentLoadBKMajor(keys, 32, kRow + 32, HEAD64);
                MatrixFragmentB k03x1 = ctx.fragmentLoadBKMajor(keys, 48, kRow + 32, HEAD64);
                MatrixFragmentB k10x1 = ctx.fragmentLoadBKMajor(keys, 0, kRow + 48, HEAD64);
                MatrixFragmentB k11x1 = ctx.fragmentLoadBKMajor(keys, 16, kRow + 48, HEAD64);
                MatrixFragmentB k12x1 = ctx.fragmentLoadBKMajor(keys, 32, kRow + 48, HEAD64);
                MatrixFragmentB k13x1 = ctx.fragmentLoadBKMajor(keys, 48, kRow + 48, HEAD64);
                s0 = ctx.fragmentMultiplyAccumulate(q2, k00x1, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q2, k01x1, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q2, k02x1, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q2, k03x1, s3);
                s0 = ctx.fragmentMultiplyAccumulate(q3, k10x1, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q3, k11x1, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q3, k12x1, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q3, k13x1, s3);
                // Softmax on the score fragments: a lane holds one key column of several rows, and
                // the 16 lanes holding one row's columns combine their maxima by shuffles; each keeps its own sum.
                for (int e = 0; e < ctx.fragmentElements(); e++) {
                    int r = ctx.fragmentRowOf(e);
                    int c = ctx.fragmentColOf(e);
                    int limit = rowPos + r - key0;
                    int lo = window > 0 ? limit - window + 1 : -1000000000;
                    boolean in0 = c <= limit && c >= lo;
                    boolean in1 = c + 16 <= limit && c + 16 >= lo;
                    boolean in2 = c + 32 <= limit && c + 32 >= lo;
                    boolean in3 = c + 48 <= limit && c + 48 >= lo;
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
                }
                ctx.localBarrier();
                for (int kk = 0; kk < KEYS; kk += F) {
                    MatrixFragmentA p = ctx.fragmentLoadA(pTile, gRow, kk, P_LD);
                    int vRow = g * paddedPositions + key0 + kk;
                    MatrixFragmentB v0 = ctx.fragmentLoadBNMajor(values, vRow, 0, HEAD64);
                    MatrixFragmentB v1 = ctx.fragmentLoadBNMajor(values, vRow, 16, HEAD64);
                    MatrixFragmentB v2 = ctx.fragmentLoadBNMajor(values, vRow, 32, HEAD64);
                    MatrixFragmentB v3 = ctx.fragmentLoadBNMajor(values, vRow, 48, HEAD64);
                    o0 = ctx.fragmentMultiplyAccumulate(p, v0, o0);
                    o1 = ctx.fragmentMultiplyAccumulate(p, v1, o1);
                    o2 = ctx.fragmentMultiplyAccumulate(p, v2, o2);
                    o3 = ctx.fragmentMultiplyAccumulate(p, v3, o3);
                }
                ctx.localBarrier();
            }
            int oRow = share * rows + wgRow + gRow;
            ctx.fragmentStore(o0, partialO, oRow, qCol, qDim);
            ctx.fragmentStore(o1, partialO, oRow, qCol + 16, qDim);
            ctx.fragmentStore(o2, partialO, oRow, qCol + 32, qDim);
            ctx.fragmentStore(o3, partialO, oRow, qCol + 48, qDim);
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

    // @formatter:off
    /**
     * {@link #flashHead128} for heads 96 wide: six query and output fragments per group, the keys
     * in three batches of eight. Same work-groups, shares and outputs.
     */
    // @formatter:on
    public static void flashHead96(
            KernelContext ctx,
            IntArray batchInfo,
            HalfFloatArray queries,
            HalfFloatArray keys,
            HalfFloatArray values,
            FloatArray partialO,
            FloatArray partialML,
            int heads,
            int kvMul,
            int qDim,
            int rowBlocks,
            int paddedPositions,
            int splits,
            float scale) {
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
            int spanned = (start + tokens + KEYS - 1) / KEYS;
            int perShare = (spanned + splits - 1) / splits;
            int first = share * perShare;
            int last = Math.min(first + perShare, seen);

            HalfFloat[] pTile = ctx.allocateHalfFloatLocalArray(ROWS * P_LD);

            int grp = ctx.fragmentGroupId();
            int gRow = grp * F;
            int g = h / kvMul;
            int kvBase = g * paddedPositions * HEAD96;
            int qRow = wgRow + gRow;
            int qCol = h * HEAD96;
            MatrixFragmentA q0 = ctx.fragmentLoadA(queries, qRow, qCol, qDim);
            MatrixFragmentA q1 = ctx.fragmentLoadA(queries, qRow, qCol + 16, qDim);
            MatrixFragmentA q2 = ctx.fragmentLoadA(queries, qRow, qCol + 32, qDim);
            MatrixFragmentA q3 = ctx.fragmentLoadA(queries, qRow, qCol + 48, qDim);
            MatrixFragmentA q4 = ctx.fragmentLoadA(queries, qRow, qCol + 64, qDim);
            MatrixFragmentA q5 = ctx.fragmentLoadA(queries, qRow, qCol + 80, qDim);
            MatrixFragmentAcc o0 = ctx.fragmentZero();
            MatrixFragmentAcc o1 = ctx.fragmentZero();
            MatrixFragmentAcc o2 = ctx.fragmentZero();
            MatrixFragmentAcc o3 = ctx.fragmentZero();
            MatrixFragmentAcc o4 = ctx.fragmentZero();
            MatrixFragmentAcc o5 = ctx.fragmentZero();
            // Each lane's running maximum and sum for the row of each of its fragment elements, held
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
                int kRow = kvBase + key0 * HEAD96;
                // The keys in batches of eight fragments loaded before their products, so the loads
                // overlap rather than each waiting for the one before.
                MatrixFragmentB k00x0 = ctx.fragmentLoadBKMajor(keys, 0, kRow + 0, HEAD96);
                MatrixFragmentB k01x0 = ctx.fragmentLoadBKMajor(keys, 16, kRow + 0, HEAD96);
                MatrixFragmentB k02x0 = ctx.fragmentLoadBKMajor(keys, 32, kRow + 0, HEAD96);
                MatrixFragmentB k03x0 = ctx.fragmentLoadBKMajor(keys, 48, kRow + 0, HEAD96);
                MatrixFragmentB k10x0 = ctx.fragmentLoadBKMajor(keys, 0, kRow + 16, HEAD96);
                MatrixFragmentB k11x0 = ctx.fragmentLoadBKMajor(keys, 16, kRow + 16, HEAD96);
                MatrixFragmentB k12x0 = ctx.fragmentLoadBKMajor(keys, 32, kRow + 16, HEAD96);
                MatrixFragmentB k13x0 = ctx.fragmentLoadBKMajor(keys, 48, kRow + 16, HEAD96);
                s0 = ctx.fragmentMultiplyAccumulate(q0, k00x0, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q0, k01x0, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q0, k02x0, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q0, k03x0, s3);
                s0 = ctx.fragmentMultiplyAccumulate(q1, k10x0, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q1, k11x0, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q1, k12x0, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q1, k13x0, s3);
                MatrixFragmentB k00x1 = ctx.fragmentLoadBKMajor(keys, 0, kRow + 32, HEAD96);
                MatrixFragmentB k01x1 = ctx.fragmentLoadBKMajor(keys, 16, kRow + 32, HEAD96);
                MatrixFragmentB k02x1 = ctx.fragmentLoadBKMajor(keys, 32, kRow + 32, HEAD96);
                MatrixFragmentB k03x1 = ctx.fragmentLoadBKMajor(keys, 48, kRow + 32, HEAD96);
                MatrixFragmentB k10x1 = ctx.fragmentLoadBKMajor(keys, 0, kRow + 48, HEAD96);
                MatrixFragmentB k11x1 = ctx.fragmentLoadBKMajor(keys, 16, kRow + 48, HEAD96);
                MatrixFragmentB k12x1 = ctx.fragmentLoadBKMajor(keys, 32, kRow + 48, HEAD96);
                MatrixFragmentB k13x1 = ctx.fragmentLoadBKMajor(keys, 48, kRow + 48, HEAD96);
                s0 = ctx.fragmentMultiplyAccumulate(q2, k00x1, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q2, k01x1, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q2, k02x1, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q2, k03x1, s3);
                s0 = ctx.fragmentMultiplyAccumulate(q3, k10x1, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q3, k11x1, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q3, k12x1, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q3, k13x1, s3);
                MatrixFragmentB k00x2 = ctx.fragmentLoadBKMajor(keys, 0, kRow + 64, HEAD96);
                MatrixFragmentB k01x2 = ctx.fragmentLoadBKMajor(keys, 16, kRow + 64, HEAD96);
                MatrixFragmentB k02x2 = ctx.fragmentLoadBKMajor(keys, 32, kRow + 64, HEAD96);
                MatrixFragmentB k03x2 = ctx.fragmentLoadBKMajor(keys, 48, kRow + 64, HEAD96);
                MatrixFragmentB k10x2 = ctx.fragmentLoadBKMajor(keys, 0, kRow + 80, HEAD96);
                MatrixFragmentB k11x2 = ctx.fragmentLoadBKMajor(keys, 16, kRow + 80, HEAD96);
                MatrixFragmentB k12x2 = ctx.fragmentLoadBKMajor(keys, 32, kRow + 80, HEAD96);
                MatrixFragmentB k13x2 = ctx.fragmentLoadBKMajor(keys, 48, kRow + 80, HEAD96);
                s0 = ctx.fragmentMultiplyAccumulate(q4, k00x2, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q4, k01x2, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q4, k02x2, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q4, k03x2, s3);
                s0 = ctx.fragmentMultiplyAccumulate(q5, k10x2, s0);
                s1 = ctx.fragmentMultiplyAccumulate(q5, k11x2, s1);
                s2 = ctx.fragmentMultiplyAccumulate(q5, k12x2, s2);
                s3 = ctx.fragmentMultiplyAccumulate(q5, k13x2, s3);
                // Softmax on the score fragments: a lane holds one key column of several rows, and
                // the 16 lanes holding one row's columns combine their maxima by shuffles; each keeps its own sum.
                for (int e = 0; e < ctx.fragmentElements(); e++) {
                    int r = ctx.fragmentRowOf(e);
                    int c = ctx.fragmentColOf(e);
                    int limit = rowPos + r - key0;
                    float v0 = c <= limit ? ctx.fragmentGet(s0, e) * scale : -1.0e30f;
                    float v1 = c + 16 <= limit ? ctx.fragmentGet(s1, e) * scale : -1.0e30f;
                    float v2 = c + 32 <= limit ? ctx.fragmentGet(s2, e) * scale : -1.0e30f;
                    float v3 = c + 48 <= limit ? ctx.fragmentGet(s3, e) * scale : -1.0e30f;
                    float mx = fastMax(fastMax(v0, v1), fastMax(v2, v3));
                    mx = fastMax(mx, ctx.simdShuffle(mx, lane ^ 1));
                    mx = fastMax(mx, ctx.simdShuffle(mx, lane ^ 2));
                    mx = fastMax(mx, ctx.simdShuffle(mx, lane ^ 4));
                    mx = fastMax(mx, ctx.simdShuffle(mx, lane ^ 8));
                    float mOld = ctx.fragmentGet(mRow, e);
                    float newMax = fastMax(mOld, mx);
                    float a = TornadoMath.exp(mOld - newMax);
                    float p0 = c <= limit ? TornadoMath.exp(v0 - newMax) : 0.0f;
                    float p1 = c + 16 <= limit ? TornadoMath.exp(v1 - newMax) : 0.0f;
                    float p2 = c + 32 <= limit ? TornadoMath.exp(v2 - newMax) : 0.0f;
                    float p3 = c + 48 <= limit ? TornadoMath.exp(v3 - newMax) : 0.0f;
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
                }
                ctx.localBarrier();
                for (int kk = 0; kk < KEYS; kk += F) {
                    MatrixFragmentA p = ctx.fragmentLoadA(pTile, gRow, kk, P_LD);
                    int vRow = g * paddedPositions + key0 + kk;
                    MatrixFragmentB v0 = ctx.fragmentLoadBNMajor(values, vRow, 0, HEAD96);
                    MatrixFragmentB v1 = ctx.fragmentLoadBNMajor(values, vRow, 16, HEAD96);
                    MatrixFragmentB v2 = ctx.fragmentLoadBNMajor(values, vRow, 32, HEAD96);
                    MatrixFragmentB v3 = ctx.fragmentLoadBNMajor(values, vRow, 48, HEAD96);
                    MatrixFragmentB v4 = ctx.fragmentLoadBNMajor(values, vRow, 64, HEAD96);
                    MatrixFragmentB v5 = ctx.fragmentLoadBNMajor(values, vRow, 80, HEAD96);
                    o0 = ctx.fragmentMultiplyAccumulate(p, v0, o0);
                    o1 = ctx.fragmentMultiplyAccumulate(p, v1, o1);
                    o2 = ctx.fragmentMultiplyAccumulate(p, v2, o2);
                    o3 = ctx.fragmentMultiplyAccumulate(p, v3, o3);
                    o4 = ctx.fragmentMultiplyAccumulate(p, v4, o4);
                    o5 = ctx.fragmentMultiplyAccumulate(p, v5, o5);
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

    // @formatter:off
    /**
     * {@link #flashHead128} with the softmax in local memory: the scores go through a local tile and
     * one lane per row walks its 64 keys. Kept for comparison ({@code
     * -Djitllm.prefill.attentionSoftmax=local}).
     */
    // @formatter:on
    public static void flashHead128LocalSoftmax(
            KernelContext ctx,
            IntArray batchInfo,
            HalfFloatArray queries,
            HalfFloatArray keys,
            HalfFloatArray values,
            FloatArray partialO,
            FloatArray partialML,
            int heads,
            int kvMul,
            int qDim,
            int rowBlocks,
            int paddedPositions,
            int splits,
            float scale) {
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
            int spanned = (start + tokens + KEYS - 1) / KEYS;
            int perShare = (spanned + splits - 1) / splits;
            int first = share * perShare;
            int last = Math.min(first + perShare, seen);

            float[] sTile = ctx.allocateFloatLocalArray(ROWS * S_LD);
            HalfFloat[] pTile = ctx.allocateHalfFloatLocalArray(ROWS * P_LD);
            float[] alpha = ctx.allocateFloatLocalArray(ROWS);

            int grp = ctx.fragmentGroupId();
            int gRow = grp * F;
            int g = h / kvMul;
            int kvBase = g * paddedPositions * HEAD;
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
            // The row lane's running maximum and sum: lane r < 64 owns row r of the block.
            float m = -1.0e30f;
            float l = 0.0f;
            int myPos = start + wgRow + tid;

            for (int kb = first; kb < last; kb++) {
                int key0 = kb * KEYS;
                MatrixFragmentAcc s0 = ctx.fragmentZero();
                MatrixFragmentAcc s1 = ctx.fragmentZero();
                MatrixFragmentAcc s2 = ctx.fragmentZero();
                MatrixFragmentAcc s3 = ctx.fragmentZero();
                int kRow = kvBase + key0 * HEAD;
                s0 = ctx.fragmentMultiplyAccumulate(q0, ctx.fragmentLoadBKMajor(keys, 0, kRow + 0, HEAD), s0);
                s1 = ctx.fragmentMultiplyAccumulate(q0, ctx.fragmentLoadBKMajor(keys, 16, kRow + 0, HEAD), s1);
                s2 = ctx.fragmentMultiplyAccumulate(q0, ctx.fragmentLoadBKMajor(keys, 32, kRow + 0, HEAD), s2);
                s3 = ctx.fragmentMultiplyAccumulate(q0, ctx.fragmentLoadBKMajor(keys, 48, kRow + 0, HEAD), s3);
                s0 = ctx.fragmentMultiplyAccumulate(q1, ctx.fragmentLoadBKMajor(keys, 0, kRow + 16, HEAD), s0);
                s1 = ctx.fragmentMultiplyAccumulate(q1, ctx.fragmentLoadBKMajor(keys, 16, kRow + 16, HEAD), s1);
                s2 = ctx.fragmentMultiplyAccumulate(q1, ctx.fragmentLoadBKMajor(keys, 32, kRow + 16, HEAD), s2);
                s3 = ctx.fragmentMultiplyAccumulate(q1, ctx.fragmentLoadBKMajor(keys, 48, kRow + 16, HEAD), s3);
                s0 = ctx.fragmentMultiplyAccumulate(q2, ctx.fragmentLoadBKMajor(keys, 0, kRow + 32, HEAD), s0);
                s1 = ctx.fragmentMultiplyAccumulate(q2, ctx.fragmentLoadBKMajor(keys, 16, kRow + 32, HEAD), s1);
                s2 = ctx.fragmentMultiplyAccumulate(q2, ctx.fragmentLoadBKMajor(keys, 32, kRow + 32, HEAD), s2);
                s3 = ctx.fragmentMultiplyAccumulate(q2, ctx.fragmentLoadBKMajor(keys, 48, kRow + 32, HEAD), s3);
                s0 = ctx.fragmentMultiplyAccumulate(q3, ctx.fragmentLoadBKMajor(keys, 0, kRow + 48, HEAD), s0);
                s1 = ctx.fragmentMultiplyAccumulate(q3, ctx.fragmentLoadBKMajor(keys, 16, kRow + 48, HEAD), s1);
                s2 = ctx.fragmentMultiplyAccumulate(q3, ctx.fragmentLoadBKMajor(keys, 32, kRow + 48, HEAD), s2);
                s3 = ctx.fragmentMultiplyAccumulate(q3, ctx.fragmentLoadBKMajor(keys, 48, kRow + 48, HEAD), s3);
                s0 = ctx.fragmentMultiplyAccumulate(q4, ctx.fragmentLoadBKMajor(keys, 0, kRow + 64, HEAD), s0);
                s1 = ctx.fragmentMultiplyAccumulate(q4, ctx.fragmentLoadBKMajor(keys, 16, kRow + 64, HEAD), s1);
                s2 = ctx.fragmentMultiplyAccumulate(q4, ctx.fragmentLoadBKMajor(keys, 32, kRow + 64, HEAD), s2);
                s3 = ctx.fragmentMultiplyAccumulate(q4, ctx.fragmentLoadBKMajor(keys, 48, kRow + 64, HEAD), s3);
                s0 = ctx.fragmentMultiplyAccumulate(q5, ctx.fragmentLoadBKMajor(keys, 0, kRow + 80, HEAD), s0);
                s1 = ctx.fragmentMultiplyAccumulate(q5, ctx.fragmentLoadBKMajor(keys, 16, kRow + 80, HEAD), s1);
                s2 = ctx.fragmentMultiplyAccumulate(q5, ctx.fragmentLoadBKMajor(keys, 32, kRow + 80, HEAD), s2);
                s3 = ctx.fragmentMultiplyAccumulate(q5, ctx.fragmentLoadBKMajor(keys, 48, kRow + 80, HEAD), s3);
                s0 = ctx.fragmentMultiplyAccumulate(q6, ctx.fragmentLoadBKMajor(keys, 0, kRow + 96, HEAD), s0);
                s1 = ctx.fragmentMultiplyAccumulate(q6, ctx.fragmentLoadBKMajor(keys, 16, kRow + 96, HEAD), s1);
                s2 = ctx.fragmentMultiplyAccumulate(q6, ctx.fragmentLoadBKMajor(keys, 32, kRow + 96, HEAD), s2);
                s3 = ctx.fragmentMultiplyAccumulate(q6, ctx.fragmentLoadBKMajor(keys, 48, kRow + 96, HEAD), s3);
                s0 = ctx.fragmentMultiplyAccumulate(q7, ctx.fragmentLoadBKMajor(keys, 0, kRow + 112, HEAD), s0);
                s1 = ctx.fragmentMultiplyAccumulate(q7, ctx.fragmentLoadBKMajor(keys, 16, kRow + 112, HEAD), s1);
                s2 = ctx.fragmentMultiplyAccumulate(q7, ctx.fragmentLoadBKMajor(keys, 32, kRow + 112, HEAD), s2);
                s3 = ctx.fragmentMultiplyAccumulate(q7, ctx.fragmentLoadBKMajor(keys, 48, kRow + 112, HEAD), s3);
                ctx.fragmentStore(s0, sTile, gRow, 0, S_LD);
                ctx.fragmentStore(s1, sTile, gRow, 16, S_LD);
                ctx.fragmentStore(s2, sTile, gRow, 32, S_LD);
                ctx.fragmentStore(s3, sTile, gRow, 48, S_LD);
                ctx.localBarrier();
                if (tid < ROWS) {
                    // Keys past this row's own position are masked; so are rows past the chunk.
                    int limit = myPos - key0;
                    float blockMax = -1.0e30f;
                    for (int j = 0; j < KEYS; j++) {
                        if (j <= limit) {
                            blockMax = Math.max(blockMax, sTile[tid * S_LD + j] * scale);
                        }
                    }
                    float newMax = Math.max(m, blockMax);
                    float a = TornadoMath.exp(m - newMax);
                    float sum = 0.0f;
                    for (int j = 0; j < KEYS; j++) {
                        float p =
                                j <= limit
                                        ? TornadoMath.exp(sTile[tid * S_LD + j] * scale - newMax)
                                        : 0.0f;
                        sum += p;
                        pTile[tid * P_LD + j] = new HalfFloat(p);
                    }
                    l = l * a + sum;
                    m = newMax;
                    alpha[tid] = a;
                }
                ctx.localBarrier();
                for (int e = 0; e < ctx.fragmentElements(); e++) {
                    float a = alpha[gRow + ctx.fragmentRowOf(e)];
                    o0 = ctx.fragmentSet(o0, e, ctx.fragmentGet(o0, e) * a);
                    o1 = ctx.fragmentSet(o1, e, ctx.fragmentGet(o1, e) * a);
                    o2 = ctx.fragmentSet(o2, e, ctx.fragmentGet(o2, e) * a);
                    o3 = ctx.fragmentSet(o3, e, ctx.fragmentGet(o3, e) * a);
                    o4 = ctx.fragmentSet(o4, e, ctx.fragmentGet(o4, e) * a);
                    o5 = ctx.fragmentSet(o5, e, ctx.fragmentGet(o5, e) * a);
                    o6 = ctx.fragmentSet(o6, e, ctx.fragmentGet(o6, e) * a);
                    o7 = ctx.fragmentSet(o7, e, ctx.fragmentGet(o7, e) * a);
                }
                for (int kk = 0; kk < KEYS; kk += F) {
                    MatrixFragmentA p = ctx.fragmentLoadA(pTile, gRow, kk, P_LD);
                    int vRow = g * paddedPositions + key0 + kk;
                    o0 = ctx.fragmentMultiplyAccumulate(p, ctx.fragmentLoadBNMajor(values, vRow, 0, HEAD), o0);
                    o1 = ctx.fragmentMultiplyAccumulate(p, ctx.fragmentLoadBNMajor(values, vRow, 16, HEAD), o1);
                    o2 = ctx.fragmentMultiplyAccumulate(p, ctx.fragmentLoadBNMajor(values, vRow, 32, HEAD), o2);
                    o3 = ctx.fragmentMultiplyAccumulate(p, ctx.fragmentLoadBNMajor(values, vRow, 48, HEAD), o3);
                    o4 = ctx.fragmentMultiplyAccumulate(p, ctx.fragmentLoadBNMajor(values, vRow, 64, HEAD), o4);
                    o5 = ctx.fragmentMultiplyAccumulate(p, ctx.fragmentLoadBNMajor(values, vRow, 80, HEAD), o5);
                    o6 = ctx.fragmentMultiplyAccumulate(p, ctx.fragmentLoadBNMajor(values, vRow, 96, HEAD), o6);
                    o7 = ctx.fragmentMultiplyAccumulate(p, ctx.fragmentLoadBNMajor(values, vRow, 112, HEAD), o7);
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
            if (tid < ROWS) {
                int ml = ((share * rows + wgRow + tid) * heads + h) * 2;
                partialML.set(ml, m);
                partialML.set(ml + 1, l);
            }
        }
    }

    /**
     * {@code a > b ? a : b}: the larger of two scores that are never NaN. {@link Math#max} keeps Java's
     * NaN and signed-zero rules, which the HIP compiler turns into branches around every call.
     */
    private static float fastMax(float a, float b) {
        return a > b ? a : b;
    }

    // @formatter:off
    /**
     * {@code out[r][h * headSize + d]}: the shares of {@link #flashHead128} or {@link #flashHead64} merged, zero for rows past
     * the chunk's tokens. Worker: {@code rows * qDim} lanes.
     */
    // @formatter:on
    public static void combine(
            KernelContext ctx,
            IntArray batchInfo,
            FloatArray partialO,
            FloatArray partialML,
            HalfFloatArray out,
            int heads,
            int qDim,
            int rows,
            int splits,
            int headSize) {
        int idx = ctx.globalIdx;
        if (idx < rows * qDim) {
            int r = idx / qDim;
            int c = idx - r * qDim;
            int h = c / headSize;
            float result = 0.0f;
            if (r < batchInfo.get(1)) {
                float max = -1.0e30f;
                for (int s = 0; s < splits; s++) {
                    max = Math.max(max, partialML.get(((s * rows + r) * heads + h) * 2));
                }
                float num = 0.0f;
                float den = 0.0f;
                for (int s = 0; s < splits; s++) {
                    int ml = ((s * rows + r) * heads + h) * 2;
                    float l = partialML.get(ml + 1);
                    if (l > 0.0f) {
                        float wgt = TornadoMath.exp(partialML.get(ml) - max);
                        num += wgt * partialO.get((s * rows + r) * qDim + c);
                        den += wgt * l;
                    }
                }
                result = den > 0.0f ? num / den : 0.0f;
            }
            out.set(idx, new HalfFloat(result));
        }
    }

    // @formatter:off
    /**
     * {@link #combine} with a learned sink per head: each row's softmax also covers the logit
     * {@code sinks[h]}, which takes its share of the denominator and adds nothing to the output.
     */
    // @formatter:on
    public static void combineSinks(
            KernelContext ctx,
            IntArray batchInfo,
            FloatArray partialO,
            FloatArray partialML,
            FloatArray sinks,
            HalfFloatArray out,
            int heads,
            int qDim,
            int rows,
            int splits,
            int headSize) {
        int idx = ctx.globalIdx;
        if (idx < rows * qDim) {
            int r = idx / qDim;
            int c = idx - r * qDim;
            int h = c / headSize;
            float result = 0.0f;
            if (r < batchInfo.get(1)) {
                float sink = sinks.get(h);
                float max = sink;
                for (int s = 0; s < splits; s++) {
                    max = Math.max(max, partialML.get(((s * rows + r) * heads + h) * 2));
                }
                float num = 0.0f;
                float den = TornadoMath.exp(sink - max);
                for (int s = 0; s < splits; s++) {
                    int ml = ((s * rows + r) * heads + h) * 2;
                    float l = partialML.get(ml + 1);
                    if (l > 0.0f) {
                        float wgt = TornadoMath.exp(partialML.get(ml) - max);
                        num += wgt * partialO.get((s * rows + r) * qDim + c);
                        den += wgt * l;
                    }
                }
                result = num / den;
            }
            out.set(idx, new HalfFloat(result));
        }
    }
}

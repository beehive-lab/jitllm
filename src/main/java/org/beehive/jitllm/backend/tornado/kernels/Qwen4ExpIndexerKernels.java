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
import uk.ac.manchester.tornado.api.types.vectors.Half2;

// @formatter:off
/**
 * {@code qwen4exp}'s block-sparse attention indexer: which blocks of {@code ratio} positions the
 * token attends to, written as a block table the paged attention kernels read.
 *
 * <p>Example: at position 9000 with a ratio of 4 and a budget of 512 blocks, 2250 blocks are
 * complete. The 512 of highest score and the incomplete block go into the table in position order,
 * and attention then runs over 2049 to 2051 positions as if they were the whole sequence. With at
 * most 512 complete blocks the table holds all of them: dense attention.
 *
 * <p>Mirrors {@code Qwen4ExpForward.selectPositions}, ties included: the earlier block wins.
 */
// @formatter:on
public final class Qwen4ExpIndexerKernels {

    /** Lanes of the key, query and selection workgroups. */
    public static final int LOCAL = 128;

    private Qwen4ExpIndexerKernels() {}

    /** The sum of {@code values} over the workgroup, in every lane. */
    private static float sum(KernelContext context, float[] values) {
        int tid = context.localIdx;
        context.localBarrier();
        for (int stride = LOCAL / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                values[tid] += values[tid + stride];
            }
            context.localBarrier();
        }
        float total = values[0];
        context.localBarrier();
        return total;
    }

    // @formatter:off
    /**
     * Stores the token's raw key in the layer's ring of {@code ratio} rows and, when it completes a
     * block, writes the block's key: the mean of the ring, RMS-normalized and rotated at the
     * block's first position. One workgroup of {@link #LOCAL} lanes.
     */
    // @formatter:on
    public static void blockKey(
            KernelContext context,
            FloatArray rawKey,
            FloatArray ring,
            FloatArray norm,
            FloatArray freqCisReal,
            FloatArray freqCisImag,
            FloatArray blockKeys,
            IntArray positionHolder,
            int headDim,
            int ratio,
            int rotaryDim,
            int ringOffset,
            int keyOffset,
            float eps) {
        int tid = context.localIdx;
        int position = positionHolder.get(0);
        int row = position % ratio;
        float[] squares = context.allocateFloatLocalArray(LOCAL);
        float[] key = context.allocateFloatLocalArray(headDim);
        for (int i = tid; i < headDim; i += LOCAL) {
            ring.set(ringOffset + row * headDim + i, rawKey.get(i));
        }
        if (row == ratio - 1) {
            int block = position / ratio;
            float square = 0.0f;
            for (int i = tid; i < headDim; i += LOCAL) {
                float mean = 0.0f;
                for (int j = 0; j < ratio - 1; j++) {
                    mean += ring.get(ringOffset + j * headDim + i);
                }
                mean = (mean + rawKey.get(i)) / ratio;
                key[i] = mean;
                square += mean * mean;
            }
            squares[tid] = square;
            float inv = 1.0f / TornadoMath.sqrt(sum(context, squares) / headDim + eps);
            for (int i = tid; i < headDim; i += LOCAL) {
                key[i] = key[i] * inv * norm.get(i);
            }
            context.localBarrier();
            int half = rotaryDim / 2;
            int freq = block * ratio * half;
            int out = keyOffset + block * headDim;
            for (int i = tid; i < headDim; i += LOCAL) {
                if (i >= rotaryDim) {
                    blockKeys.set(out + i, key[i]);
                }
                if (i < half) {
                    float re = freqCisReal.get(freq + i);
                    float im = freqCisImag.get(freq + i);
                    blockKeys.set(out + i, key[i] * re - key[i + half] * im);
                    blockKeys.set(out + i + half, key[i] * im + key[i + half] * re);
                }
            }
        }
    }

    /**
     * Each head of the token's index query, RMS-normalized and rotated at its position, in place. A
     * workgroup of {@link #LOCAL} lanes per head.
     */
    public static void query(
            KernelContext context,
            FloatArray query,
            FloatArray norm,
            FloatArray freqCisReal,
            FloatArray freqCisImag,
            IntArray positionHolder,
            int heads,
            int headDim,
            int rotaryDim,
            float eps) {
        int tid = context.localIdx;
        int h = context.groupIdx;
        float[] squares = context.allocateFloatLocalArray(LOCAL);
        float[] q = context.allocateFloatLocalArray(headDim);
        if (h < heads) {
            int base = h * headDim;
            float square = 0.0f;
            for (int i = tid; i < headDim; i += LOCAL) {
                float v = query.get(base + i);
                q[i] = v;
                square += v * v;
            }
            squares[tid] = square;
            float inv = 1.0f / TornadoMath.sqrt(sum(context, squares) / headDim + eps);
            for (int i = tid; i < headDim; i += LOCAL) {
                q[i] = q[i] * inv * norm.get(i);
            }
            context.localBarrier();
            int half = rotaryDim / 2;
            int freq = positionHolder.get(0) * half;
            for (int i = tid; i < headDim; i += LOCAL) {
                if (i >= rotaryDim) {
                    query.set(base + i, q[i]);
                }
                if (i < half) {
                    float re = freqCisReal.get(freq + i);
                    float im = freqCisImag.get(freq + i);
                    query.set(base + i, q[i] * re - q[i + half] * im);
                    query.set(base + i + half, q[i] * im + q[i + half] * re);
                }
            }
        }
    }

    /**
     * Each complete block's score, the sum over heads of {@code max(q_h . key, 0)}; a lane per
     * block. Nothing to score while every complete block fits the {@code budget}.
     */
    public static void scores(
            KernelContext context,
            FloatArray query,
            FloatArray blockKeys,
            FloatArray scores,
            IntArray positionHolder,
            int heads,
            int headDim,
            int ratio,
            int budget,
            int keyOffset) {
        int b = context.globalIdx;
        int complete = (positionHolder.get(0) + 1) / ratio;
        if (complete > budget && b < complete) {
            int key = keyOffset + b * headDim;
            float score = 0.0f;
            for (int h = 0; h < heads; h++) {
                float dot = 0.0f;
                for (int i = 0; i < headDim; i++) {
                    dot += query.get(h * headDim + i) * blockKeys.get(key + i);
                }
                score += TornadoMath.max(dot, 0.0f);
            }
            scores.set(b, score);
        }
    }

    // @formatter:off
    /**
     * The token's attention as a paged sequence of its own: {@code table} lists the chosen blocks
     * in position order and then the incomplete one, and {@code selected} holds {@code [positions -
     * 1, 0]}, the position holder of a sequence that long.
     *
     * <p>The table counts in blocks of {@code ratio} positions of this layer, {@code ratio * kvDim}
     * elements each, so the attention kernels read it with a block size of {@code ratio}, a block
     * stride of {@code ratio * kvDim} and layer 0.
     *
     * <p>A bisection finds the score that {@code budget} blocks reach; blocks above it are chosen,
     * and those that tie on it are taken in block order. One workgroup of {@link #LOCAL} lanes,
     * each over its own run of blocks, so that a prefix sum gives each lane its place in the table.
     */
    // @formatter:on
    public static void select(
            KernelContext context,
            FloatArray scores,
            IntArray positionHolder,
            IntArray blockTable,
            IntArray table,
            IntArray selected,
            int ratio,
            int budget,
            int layer,
            int kvDim,
            int blockCfg,
            int blockStride) {

        float[] reduceMin = context.allocateFloatLocalArray(LOCAL);
        float[] reduceMax = context.allocateFloatLocalArray(LOCAL);
        int[] counts = context.allocateIntLocalArray(LOCAL);
        int[] ties = context.allocateIntLocalArray(LOCAL);
        selectRow(
                context,
                reduceMin,
                reduceMax,
                counts,
                ties,
                scores,
                0,
                positionHolder.get(0) + 1,
                blockTable,
                positionHolder.get(1) * (blockCfg >>> 16),
                table,
                0,
                selected,
                ratio,
                budget,
                (blockCfg & 0xFFFF) / ratio,
                blockStride / (ratio * kvDim),
                layer * ((blockCfg & 0xFFFF) / ratio));
        if (context.localIdx == 0) {
            selected.set(1, 0);
        }
    }

    /** The selection of one row, whose table starts at {@code tableOffset}: see {@link #select}. */
    private static void selectRow(
            KernelContext context,
            float[] reduceMin,
            float[] reduceMax,
            int[] counts,
            int[] ties,
            FloatArray scores,
            int scoreOffset,
            int visible,
            IntArray blockTable,
            int slotBlocks,
            IntArray table,
            int tableOffset,
            IntArray selected,
            int ratio,
            int budget,
            int perBlock,
            int perStride,
            int layerOffset) {
        int tid = context.localIdx;
        int complete = visible / ratio;
        int tail = visible - complete * ratio;
        int chosen = TornadoMath.min(complete, budget);

        if (complete <= budget) {
            for (int b = tid; b < complete; b += LOCAL) {
                int phys = blockTable.get(slotBlocks + b / perBlock);
                table.set(tableOffset + b, phys * perStride + layerOffset + b % perBlock);
            }
        } else {
            int run = (complete + LOCAL - 1) / LOCAL;
            int from = TornadoMath.min(tid * run, complete);
            int to = TornadoMath.min(from + run, complete);
            float lo = Float.POSITIVE_INFINITY;
            float hi = Float.NEGATIVE_INFINITY;
            for (int b = from; b < to; b++) {
                float s = scores.get(scoreOffset + b);
                lo = TornadoMath.min(lo, s);
                hi = TornadoMath.max(hi, s);
            }
            reduceMin[tid] = lo;
            reduceMax[tid] = hi;
            context.localBarrier();
            for (int stride = LOCAL / 2; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    reduceMin[tid] = TornadoMath.min(reduceMin[tid], reduceMin[tid + stride]);
                    reduceMax[tid] = TornadoMath.max(reduceMax[tid], reduceMax[tid + stride]);
                }
                context.localBarrier();
            }
            // Invariant: count(score >= low) >= budget and count(score >= high) < budget.
            float low = reduceMin[0];
            float high = reduceMax[0] + 1.0f;
            for (int it = 0; it < 64; it++) {
                float mid = 0.5f * (low + high);
                int count = 0;
                for (int b = from; b < to; b++) {
                    count += scores.get(scoreOffset + b) >= mid ? 1 : 0;
                }
                counts[tid] = count;
                context.localBarrier();
                for (int stride = LOCAL / 2; stride > 0; stride >>= 1) {
                    if (tid < stride) {
                        counts[tid] += counts[tid + stride];
                    }
                    context.localBarrier();
                }
                int total = counts[0];
                context.localBarrier();
                float nextLow = total >= budget ? mid : low;
                float nextHigh = total >= budget ? high : mid;
                low = nextLow;
                high = nextHigh;
            }
            int above = 0;
            int tied = 0;
            for (int b = from; b < to; b++) {
                float s = scores.get(scoreOffset + b);
                above += s >= high ? 1 : 0;
                tied += s >= low && s < high ? 1 : 0;
            }
            counts[tid] = above;
            ties[tid] = tied;
            context.localBarrier();
            int aboveBefore = 0;
            int aboveAll = 0;
            int tiedBefore = 0;
            for (int i = 0; i < LOCAL; i++) {
                int before = i < tid ? 1 : 0;
                aboveBefore += before * counts[i];
                aboveAll += counts[i];
                tiedBefore += before * ties[i];
            }
            int need = budget - aboveAll;
            int out = aboveBefore + TornadoMath.min(tiedBefore, need);
            int tie = tiedBefore;
            for (int b = from; b < to; b++) {
                float s = scores.get(scoreOffset + b);
                int isTie = s >= low && s < high ? 1 : 0;
                int take = (s >= high ? 1 : 0) + (tie < need ? isTie : 0);
                tie += isTie;
                if (take == 1) {
                    int phys = blockTable.get(slotBlocks + b / perBlock);
                    table.set(tableOffset + out, phys * perStride + layerOffset + b % perBlock);
                }
                out += take;
            }
        }
        if (tid == 0) {
            if (tail > 0) {
                int phys = blockTable.get(slotBlocks + complete / perBlock);
                table.set(
                        tableOffset + chosen, phys * perStride + layerOffset + complete % perBlock);
            }
            selected.set(tableOffset / (budget + 1), chosen * ratio + tail - 1);
        }
    }

    // ── a chunk of rows ───────────────────────────────────────────────────────

    /*
     * The chunk kernels take two holders: batchInfo, [first position, rows, slot], and denseInfo,
     * the same with only the leading rows that attend densely. Rows from denseInfo's count on are
     * the ones selected for.
     */

    // @formatter:off
    /**
     * The key of every block the chunk completes, as {@link #blockKey}: rows before the chunk come
     * from the layer's ring, the others from {@code rawKeys}. A workgroup of {@link #LOCAL} lanes
     * per block, {@code rows / ratio + 1} of them.
     */
    // @formatter:on
    public static void blockKeysBatch(
            KernelContext context,
            FloatArray rawKeys,
            FloatArray ring,
            FloatArray norm,
            FloatArray freqCisReal,
            FloatArray freqCisImag,
            FloatArray blockKeys,
            IntArray batchInfo,
            int headDim,
            int ratio,
            int rotaryDim,
            int ringOffset,
            int keyOffset,
            float eps) {
        int tid = context.localIdx;
        float[] squares = context.allocateFloatLocalArray(LOCAL);
        float[] key = context.allocateFloatLocalArray(headDim);
        int start = batchInfo.get(0);
        int block = start / ratio + context.groupIdx;
        int first = block * ratio;
        int last = first + ratio - 1;
        if (last >= start && last < start + batchInfo.get(1)) {
            float square = 0.0f;
            for (int i = tid; i < headDim; i += LOCAL) {
                float mean = 0.0f;
                for (int j = 0; j < ratio; j++) {
                    int row = first + j - start;
                    if (row < 0) {
                        mean += ring.get(ringOffset + j * headDim + i);
                    }
                    if (row >= 0) {
                        mean += rawKeys.get(row * headDim + i);
                    }
                }
                mean = mean / ratio;
                key[i] = mean;
                square += mean * mean;
            }
            squares[tid] = square;
            float inv = 1.0f / TornadoMath.sqrt(sum(context, squares) / headDim + eps);
            for (int i = tid; i < headDim; i += LOCAL) {
                key[i] = key[i] * inv * norm.get(i);
            }
            context.localBarrier();
            int half = rotaryDim / 2;
            int freq = first * half;
            int out = keyOffset + block * headDim;
            for (int i = tid; i < headDim; i += LOCAL) {
                if (i >= rotaryDim) {
                    blockKeys.set(out + i, key[i]);
                }
                if (i < half) {
                    float re = freqCisReal.get(freq + i);
                    float im = freqCisImag.get(freq + i);
                    blockKeys.set(out + i, key[i] * re - key[i + half] * im);
                    blockKeys.set(out + i + half, key[i] * im + key[i + half] * re);
                }
            }
        }
    }

    /**
     * The chunk's last rows' raw keys into the layer's ring, for the block they leave open. A lane
     * per element of {@code ratio} rows.
     */
    public static void ringBatch(
            KernelContext context,
            FloatArray rawKeys,
            FloatArray ring,
            IntArray batchInfo,
            int headDim,
            int ratio,
            int ringOffset) {
        int id = context.globalIdx;
        if (id < ratio * headDim) {
            int back = id / headDim;
            int i = id - back * headDim;
            int row = batchInfo.get(1) - 1 - back;
            if (row >= 0) {
                int position = batchInfo.get(0) + row;
                ring.set(
                        ringOffset + position % ratio * headDim + i,
                        rawKeys.get(row * headDim + i));
            }
        }
    }

    /** {@link #query} for every selecting row, a workgroup per (row, head). */
    public static void queryBatch(
            KernelContext context,
            FloatArray query,
            FloatArray norm,
            FloatArray freqCisReal,
            FloatArray freqCisImag,
            IntArray batchInfo,
            IntArray denseInfo,
            int heads,
            int headDim,
            int rotaryDim,
            float eps) {
        int tid = context.localIdx;
        int g = context.groupIdx;
        int b = g / heads;
        float[] squares = context.allocateFloatLocalArray(LOCAL);
        float[] q = context.allocateFloatLocalArray(headDim);
        if (b >= denseInfo.get(1) && b < batchInfo.get(1)) {
            int base = g * headDim;
            float square = 0.0f;
            for (int i = tid; i < headDim; i += LOCAL) {
                float v = query.get(base + i);
                q[i] = v;
                square += v * v;
            }
            squares[tid] = square;
            float inv = 1.0f / TornadoMath.sqrt(sum(context, squares) / headDim + eps);
            for (int i = tid; i < headDim; i += LOCAL) {
                q[i] = q[i] * inv * norm.get(i);
            }
            context.localBarrier();
            int half = rotaryDim / 2;
            int freq = (batchInfo.get(0) + b) * half;
            for (int i = tid; i < headDim; i += LOCAL) {
                if (i >= rotaryDim) {
                    query.set(base + i, q[i]);
                }
                if (i < half) {
                    float re = freqCisReal.get(freq + i);
                    float im = freqCisImag.get(freq + i);
                    query.set(base + i, q[i] * re - q[i + half] * im);
                    query.set(base + i + half, q[i] * im + q[i + half] * re);
                }
            }
        }
    }

    /** {@link #scores} for every selecting row, a lane per (row, block). */
    public static void scoresBatch(
            KernelContext context,
            FloatArray query,
            FloatArray blockKeys,
            FloatArray scores,
            IntArray batchInfo,
            IntArray denseInfo,
            int heads,
            int headDim,
            int ratio,
            int budget,
            int blocks,
            int keyOffset) {
        int id = context.globalIdx;
        int row = id / blocks;
        int b = id - row * blocks;
        if (row >= denseInfo.get(1) && row < batchInfo.get(1)) {
            int complete = (batchInfo.get(0) + row + 1) / ratio;
            if (complete > budget && b < complete) {
                int base = row * heads * headDim;
                int key = keyOffset + b * headDim;
                float score = 0.0f;
                for (int h = 0; h < heads; h++) {
                    float dot = 0.0f;
                    for (int i = 0; i < headDim; i++) {
                        dot += query.get(base + h * headDim + i) * blockKeys.get(key + i);
                    }
                    score += TornadoMath.max(dot, 0.0f);
                }
                scores.set(id, score);
            }
        }
    }

    /**
     * {@link #select} for every selecting row, a workgroup per row: row {@code b}'s table starts at
     * {@code b * (budget + 1)} and its last position in it is {@code selected[b]}.
     */
    public static void selectBatch(
            KernelContext context,
            FloatArray scores,
            IntArray batchInfo,
            IntArray denseInfo,
            IntArray blockTable,
            IntArray table,
            IntArray selected,
            int ratio,
            int budget,
            int blocks,
            int layer,
            int kvDim,
            int blockCfg,
            int blockStride) {
        int b = context.groupIdx;
        float[] reduceMin = context.allocateFloatLocalArray(LOCAL);
        float[] reduceMax = context.allocateFloatLocalArray(LOCAL);
        int[] counts = context.allocateIntLocalArray(LOCAL);
        int[] ties = context.allocateIntLocalArray(LOCAL);
        if (b >= denseInfo.get(1) && b < batchInfo.get(1)) {
            selectRow(
                    context,
                    reduceMin,
                    reduceMax,
                    counts,
                    ties,
                    scores,
                    b * blocks,
                    batchInfo.get(0) + b + 1,
                    blockTable,
                    batchInfo.get(2) * (blockCfg >>> 16),
                    table,
                    b * (budget + 1),
                    selected,
                    ratio,
                    budget,
                    (blockCfg & 0xFFFF) / ratio,
                    blockStride / (ratio * kvDim),
                    layer * ((blockCfg & 0xFFFF) / ratio));
        }
    }

    // @formatter:off
    /**
     * Attention of every selecting row over the positions of its own table, a warp per (row, head):
     * {@code TransformerPagedKvKernels.processHeadsFlashAttentionSplitKVFP16PagedWarp} unsplit.
     * Each lane holds eight elements of a 256-wide head and runs the online softmax over the
     * positions.
     */
    // @formatter:on
    public static void attentionBatch(
            KernelContext context,
            IntArray batchInfo,
            IntArray denseInfo,
            FloatArray q,
            HalfFloatArray keyCache,
            HalfFloatArray valueCache,
            IntArray table,
            IntArray selected,
            FloatArray out,
            int heads,
            int headSize,
            int kvDim,
            int kvMul,
            int ratio,
            int budget) {
        int lane = context.localIdx;
        int g = context.groupIdx;
        int b = g / heads;
        int h = g - b * heads;
        if (b >= denseInfo.get(1) && b < batchInfo.get(1)) {
            int positions = selected.get(b) + 1;
            int rowTable = b * (budget + 1);
            int d0 = lane << 1;
            int kvHead = h / kvMul * headSize + d0;
            float invSqrt = 1.0f / TornadoMath.sqrt(headSize);
            int qBase = g * headSize + d0;
            float q0 = q.get(qBase);
            float q1 = q.get(qBase + 1);
            float q2 = q.get(qBase + 64);
            float q3 = q.get(qBase + 65);
            float q4 = q.get(qBase + 128);
            float q5 = q.get(qBase + 129);
            float q6 = q.get(qBase + 192);
            float q7 = q.get(qBase + 193);
            float m = Float.NEGATIVE_INFINITY;
            float l = 0.0f;
            float a0 = 0.0f;
            float a1 = 0.0f;
            float a2 = 0.0f;
            float a3 = 0.0f;
            float a4 = 0.0f;
            float a5 = 0.0f;
            float a6 = 0.0f;
            float a7 = 0.0f;
            for (int p = 0; p < positions; p++) {
                int block = p / ratio;
                int base =
                        (table.get(rowTable + block) * ratio + p - block * ratio) * kvDim + kvHead;
                Half2 k0 = keyCache.getHalf2(base);
                Half2 k1 = keyCache.getHalf2(base + 64);
                Half2 k2 = keyCache.getHalf2(base + 128);
                Half2 k3 = keyCache.getHalf2(base + 192);
                float partial = q0 * Half2.lowFloat(k0);
                partial += q1 * Half2.highFloat(k0);
                partial += q2 * Half2.lowFloat(k1);
                partial += q3 * Half2.highFloat(k1);
                partial += q4 * Half2.lowFloat(k2);
                partial += q5 * Half2.highFloat(k2);
                partial += q6 * Half2.lowFloat(k3);
                partial += q7 * Half2.highFloat(k3);
                partial += context.simdShuffleDown(partial, 16);
                partial += context.simdShuffleDown(partial, 8);
                partial += context.simdShuffleDown(partial, 4);
                partial += context.simdShuffleDown(partial, 2);
                partial += context.simdShuffleDown(partial, 1);
                float score = context.simdBroadcastFirst(partial) * invSqrt;
                float newM = Math.max(m, score);
                float corr = (m == Float.NEGATIVE_INFINITY) ? 0.0f : TornadoMath.exp(m - newM);
                float e = TornadoMath.exp(score - newM);
                Half2 v0 = valueCache.getHalf2(base);
                Half2 v1 = valueCache.getHalf2(base + 64);
                Half2 v2 = valueCache.getHalf2(base + 128);
                Half2 v3 = valueCache.getHalf2(base + 192);
                a0 = a0 * corr + e * Half2.lowFloat(v0);
                a1 = a1 * corr + e * Half2.highFloat(v0);
                a2 = a2 * corr + e * Half2.lowFloat(v1);
                a3 = a3 * corr + e * Half2.highFloat(v1);
                a4 = a4 * corr + e * Half2.lowFloat(v2);
                a5 = a5 * corr + e * Half2.highFloat(v2);
                a6 = a6 * corr + e * Half2.lowFloat(v3);
                a7 = a7 * corr + e * Half2.highFloat(v3);
                l = l * corr + e;
                m = newM;
            }
            float inv = 1.0f / l;
            out.set(qBase, a0 * inv);
            out.set(qBase + 1, a1 * inv);
            out.set(qBase + 64, a2 * inv);
            out.set(qBase + 65, a3 * inv);
            out.set(qBase + 128, a4 * inv);
            out.set(qBase + 129, a5 * inv);
            out.set(qBase + 192, a6 * inv);
            out.set(qBase + 193, a7 * inv);
        }
    }
}

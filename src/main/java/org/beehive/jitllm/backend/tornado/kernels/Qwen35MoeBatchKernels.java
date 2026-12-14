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
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

// @formatter:off
/**
 * The mixture-of-experts feed-forward of {@code qwen35moe} over a chunk of prompt tokens.
 *
 * <ol>
 *   <li>{@link #routerBatch} and {@link #routerTopKBatch}: every token's expert scores and shared
 *       gate, then its {@code used} experts and their weights, as {@link Qwen35MoeKernels} does for
 *       one token.
 *   <li>{@link #groupByExpert}: the chunk's (token, slot) assignments sorted by expert, in token
 *       order within an expert, and cut into tiles of at most {@link #TILE_ROWS} rows of one
 *       expert. A chunk of 256 tokens routes 2048 assignments over 256 experts, about eight an
 *       expert, which is why the tiles are 16 rows and not the dense GEMM's 128.
 *   <li>{@link #groupedGateUpQ8_0} and {@link #groupedDownQ8_0}: a block-scaled int8 tensor-core
 *       GEMM per tile, reading the expert's rows in place from the stacked Q8_0 tensors; the
 *       gate/up one gathers its activation rows by token and writes {@code silu(gate) * up}.
 *   <li>{@link #combine}: each token's routed outputs, weighted, in slot order, and its shared
 *       expert's output times its gate, added to the residual stream.
 * </ol>
 *
 * <p>The tile table is {@code tiles[0]} = the number of tiles, then {@code (expert, first sorted
 * row, rows)} per tile. A GEMM is launched for the most tiles a chunk can produce ({@link
 * #maxTiles}); a block whose tile does not exist returns before its first barrier.
 *
 * <p>The GEMMs are the arithmetic of {@link Int8GemmKernels#gemmInt8Q8_0} on a 64 x 128 tile: eight
 * warps, each the tile's rows by 16 columns, a round of two 32-blocks, {@code m16n8k32} int8 MMAs,
 * and each block's product scaled by the activation's and the weight's block scales before it is
 * accumulated in FP32.
 */
// @formatter:on
public final class Qwen35MoeBatchKernels {

    private Qwen35MoeBatchKernels() {}

    /** Rows of one expert tile: four 16-row MMA sub-tiles sharing each staged weight tile. */
    public static final int TILE_ROWS = 64;

    static final int SUB_TILES = TILE_ROWS / 16;

    /** Output columns of one GEMM block. */
    public static final int TILE_COLS = 128;

    /** Threads of one GEMM block: eight warps. */
    public static final int GEMM_THREADS = 256;

    private static final int QK = 32;
    private static final int BLOCK_BYTES = 34;

    /** Words of one round's activation tile per 32-block: 64 rows of 32 bytes. */
    static final int A_WORDS = 512;

    /** Words of one round's weight tile per 32-block: 128 columns of 32 bytes. */
    static final int B_WORDS = 1024;

    /** The most tiles a chunk of {@code assignments} over {@code experts} experts can cut into. */
    public static int maxTiles(int assignments, int experts) {
        return experts + (assignments + TILE_ROWS - 1) / TILE_ROWS;
    }

    private static float warpSum(KernelContext context, float value) {
        float v = value;
        v += context.simdShuffleDown(v, 16);
        v += context.simdShuffleDown(v, 8);
        v += context.simdShuffleDown(v, 4);
        v += context.simdShuffleDown(v, 2);
        v += context.simdShuffleDown(v, 1);
        return v;
    }

    /**
     * {@code logits[t][e] = router[e] . x[t]} and {@code sharedGate[t] = sigmoid(gate . x[t])} for
     * the active tokens, a warp per (token, expert or gate). Worker: {@code batch * (experts + 1) *
     * 32} lanes, local 128.
     */
    public static void routerBatch(
            KernelContext context,
            FloatArray x,
            FloatArray router,
            FloatArray sharedGateInput,
            FloatArray logits,
            FloatArray sharedGate,
            IntArray batchInfo,
            int dim,
            int experts) {
        int warp = context.globalIdx >> 5;
        int lane = context.localIdx & 31;
        int token = warp / (experts + 1);
        int e = warp - token * (experts + 1);
        // Each branch reduces and stores its own sum: a value merged from an if/else is
        // miscompiled by the CUDA backend (the merge re-assigns the else branch's value).
        if (token < batchInfo.get(1) && e < experts) {
            int xBase = token * dim;
            int base = e * dim;
            float sum = 0.0f;
            for (int i = lane; i < dim; i += 32) {
                sum += router.get(base + i) * x.get(xBase + i);
            }
            sum = warpSum(context, sum);
            if (lane == 0) {
                logits.set(token * experts + e, sum);
            }
        }
        if (token < batchInfo.get(1) && e == experts) {
            int xBase = token * dim;
            float sum = 0.0f;
            for (int i = lane; i < dim; i += 32) {
                sum += sharedGateInput.get(i) * x.get(xBase + i);
            }
            sum = warpSum(context, sum);
            if (lane == 0) {
                sharedGate.set(token, 1.0f / (1.0f + TornadoMath.exp(-sum)));
            }
        }
    }

    /** Tokens and experts of one {@link #routerTiled} block. */
    public static final int ROUTER_TILE = 64;

    /** Columns of one {@link #routerTiled} chunk: K splits into whole chunks. */
    public static final int ROUTER_K = 32;

    // @formatter:off
    /**
     * {@code logits[t][e] = router[e] . x[t]}, in FP32, as a tiled matrix product: block {@code
     * (groupIdx, groupIdy)} is 64 tokens by 64 experts, staged 32 columns at a time through shared
     * memory, each of the 256 lanes accumulating a 4 x 4 patch. Tokens past the active ones are
     * computed and not stored.
     *
     * <p>{@code splits > 1} splits K: block row {@code groupIdy} is expert tile {@code groupIdy /
     * splits} and split {@code groupIdy % splits}, which sums its share of the 32-column chunks and
     * writes them to slice {@code split} of {@code logits}, {@code sliceStride} floats apart, for
     * {@link #routerTopKBatch} to add in split order. A 512-token chunk over 256 experts is only 32
     * tiles, too few blocks for the device unsplit. Worker: {@code WorkerGrid2D((batch / 64) * 256,
     * experts / 64 * splits)}, local 256; {@code experts} and {@code dim} multiples of 64 and 32.
     */
    // @formatter:on
    public static void routerTiled(
            KernelContext ctx,
            FloatArray x,
            FloatArray router,
            FloatArray logits,
            IntArray batchInfo,
            int dim,
            int experts,
            int splits,
            int sliceStride) {
        int tid = ctx.localIdx;
        int tokenBase = ROUTER_TILE * ctx.groupIdx;
        int expertTile = ctx.groupIdy / splits;
        int split = ctx.groupIdy - expertTile * splits;
        int expertBase = ROUTER_TILE * expertTile;
        int chunks = dim / ROUTER_K;
        int chunksPerSplit = (chunks + splits - 1) / splits;
        int kBegin = split * chunksPerSplit * ROUTER_K;
        int kEnd = Math.min(chunks, (split + 1) * chunksPerSplit) * ROUTER_K;
        if (tokenBase < batchInfo.get(1) && expertBase < experts) {
            float[] xs = ctx.allocateFloatLocalArray(ROUTER_TILE * (ROUTER_K + 1));
            float[] rs = ctx.allocateFloatLocalArray(ROUTER_TILE * (ROUTER_K + 1));
            int ty = tid >> 4;
            int tx = tid & 15;
            float[] acc = new float[16];
            for (int i = 0; i < 16; i++) {
                acc[i] = 0.0f;
            }
            for (int k0 = kBegin; k0 < kEnd; k0 += ROUTER_K) {
                for (int s = 0; s < 8; s++) {
                    int linear = tid + (s << 8);
                    int row = linear >> 5;
                    int col = linear & 31;
                    xs[row * (ROUTER_K + 1) + col] = x.get((tokenBase + row) * dim + k0 + col);
                    rs[row * (ROUTER_K + 1) + col] =
                            router.get((expertBase + row) * dim + k0 + col);
                }
                ctx.localBarrier();
                for (int kk = 0; kk < ROUTER_K; kk++) {
                    float x0 = xs[(ty * 4) * (ROUTER_K + 1) + kk];
                    float x1 = xs[(ty * 4 + 1) * (ROUTER_K + 1) + kk];
                    float x2 = xs[(ty * 4 + 2) * (ROUTER_K + 1) + kk];
                    float x3 = xs[(ty * 4 + 3) * (ROUTER_K + 1) + kk];
                    float r0 = rs[(tx * 4) * (ROUTER_K + 1) + kk];
                    float r1 = rs[(tx * 4 + 1) * (ROUTER_K + 1) + kk];
                    float r2 = rs[(tx * 4 + 2) * (ROUTER_K + 1) + kk];
                    float r3 = rs[(tx * 4 + 3) * (ROUTER_K + 1) + kk];
                    acc[0] += x0 * r0;
                    acc[1] += x0 * r1;
                    acc[2] += x0 * r2;
                    acc[3] += x0 * r3;
                    acc[4] += x1 * r0;
                    acc[5] += x1 * r1;
                    acc[6] += x1 * r2;
                    acc[7] += x1 * r3;
                    acc[8] += x2 * r0;
                    acc[9] += x2 * r1;
                    acc[10] += x2 * r2;
                    acc[11] += x2 * r3;
                    acc[12] += x3 * r0;
                    acc[13] += x3 * r1;
                    acc[14] += x3 * r2;
                    acc[15] += x3 * r3;
                }
                ctx.localBarrier();
            }
            int active = batchInfo.get(1);
            for (int i = 0; i < 4; i++) {
                int token = tokenBase + ty * 4 + i;
                if (token < active) {
                    for (int j = 0; j < 4; j++) {
                        logits.set(
                                split * sliceStride + token * experts + expertBase + tx * 4 + j,
                                acc[i * 4 + j]);
                    }
                }
            }
        }
    }

    /**
     * {@code sharedGate[t] = sigmoid(gate . x[t])} for the active tokens, a warp each. Worker:
     * {@code batch * 32} lanes, local 128.
     */
    public static void sharedGateBatch(
            KernelContext context,
            FloatArray x,
            FloatArray sharedGateInput,
            FloatArray sharedGate,
            IntArray batchInfo,
            int dim) {
        int token = context.globalIdx >> 5;
        int lane = context.localIdx & 31;
        if (token < batchInfo.get(1)) {
            float sum = 0.0f;
            for (int i = lane; i < dim; i += 32) {
                sum += sharedGateInput.get(i) * x.get(token * dim + i);
            }
            sum = warpSum(context, sum);
            if (lane == 0) {
                sharedGate.set(token, 1.0f / (1.0f + TornadoMath.exp(-sum)));
            }
        }
    }

    /**
     * {@link Qwen35MoeKernels#routerTopK} for every active token, a 32-lane block each. A token's
     * logit is the sum of its {@code splits} slices of {@code logits}, {@code sliceStride} floats
     * apart, added in split order: {@link #routerTiled}'s K-split partial sums, or the logits
     * themselves with one split. Worker: {@code batch * 32} lanes, local 32.
     */
    public static void routerTopKBatch(
            KernelContext context,
            FloatArray logits,
            IntArray ids,
            FloatArray weights,
            IntArray batchInfo,
            int experts,
            int used,
            int splits,
            int sliceStride) {
        int token = context.groupIdx;
        int lane = context.localIdx;
        float[] scores = context.allocateFloatLocalArray(Qwen35MoeKernels.MAX_EXPERTS);
        if (token < batchInfo.get(1)) {
            for (int e = lane; e < experts; e += 32) {
                float logit = logits.get(token * experts + e);
                for (int s = 1; s < splits; s++) {
                    logit += logits.get(s * sliceStride + token * experts + e);
                }
                scores[e] = logit;
            }
        }
        context.localBarrier();
        if (token < batchInfo.get(1)) {
            float top = 0.0f;
            float total = 0.0f;
            float mine = 0.0f;
            for (int k = 0; k < used; k++) {
                float best = Float.NEGATIVE_INFINITY;
                float bestIndex = 1.0e9f;
                for (int e = lane; e < experts; e += 32) {
                    float s = scores[e];
                    if (s > best) {
                        best = s;
                        bestIndex = e;
                    }
                }
                float max = best;
                max = TornadoMath.max(max, context.simdShuffleDown(max, 16));
                max = TornadoMath.max(max, context.simdShuffleDown(max, 8));
                max = TornadoMath.max(max, context.simdShuffleDown(max, 4));
                max = TornadoMath.max(max, context.simdShuffleDown(max, 2));
                max = TornadoMath.max(max, context.simdShuffleDown(max, 1));
                max = context.simdBroadcastFirst(max);
                float index = best == max ? bestIndex : 1.0e9f;
                index = TornadoMath.min(index, context.simdShuffleDown(index, 16));
                index = TornadoMath.min(index, context.simdShuffleDown(index, 8));
                index = TornadoMath.min(index, context.simdShuffleDown(index, 4));
                index = TornadoMath.min(index, context.simdShuffleDown(index, 2));
                index = TornadoMath.min(index, context.simdShuffleDown(index, 1));
                int chosen = (int) context.simdBroadcastFirst(index);
                if (k == 0) {
                    top = max;
                }
                float w = TornadoMath.exp(max - top);
                total += w;
                if (lane == k) {
                    mine = w;
                }
                if ((chosen & 31) == lane) {
                    scores[chosen] = Float.NEGATIVE_INFINITY;
                }
                if (lane == 0) {
                    ids.set(token * used + k, chosen);
                }
            }
            if (lane < used) {
                weights.set(token * used + lane, mine / total);
            }
        }
    }

    /** Lanes of the {@link #groupByExpert} block. */
    public static final int GROUP_THREADS = 1024;

    // @formatter:off
    /**
     * Sorts the active tokens' assignments by expert and cuts them into tiles, in one block.
     *
     * <p>The lanes count every expert's assignments with shared-memory atomics, lane zero turns the
     * counts into offsets and the tile table, and the lanes then claim each assignment a row of its
     * expert's range with an atomic increment: {@code sortedToken[row]} is the token of sorted row
     * {@code row}, and {@code position[token * used + slot]} the sorted row of that assignment.
     * Which row of its expert's range an assignment gets depends on timing, and nothing computed
     * depends on it: every row of a tile is computed from its own token alone, and {@link #combine}
     * reads each assignment back through {@code position}.
     *
     * <p>An assignment to an expert id of {@code experts} or more (a device of a tensor split sends
     * there every assignment to an expert another device holds, with weight 0) is neither counted
     * nor sorted: it takes row 0 as its position, which {@link #combine} weighs by 0, and does not
     * queue on one counter with every other such assignment. Worker: one block of {@link
     * #GROUP_THREADS} lanes ({@code experts} at most that).
     */
    // @formatter:on
    public static void groupByExpert(
            KernelContext context,
            IntArray ids,
            IntArray batchInfo,
            IntArray sortedToken,
            IntArray position,
            IntArray tiles,
            int experts,
            int used,
            int batch) {
        int tid = context.localIdx;
        int[] counts = context.allocateIntLocalArray(GROUP_THREADS);
        int[] cursor = context.allocateIntLocalArray(GROUP_THREADS);
        int total = batchInfo.get(1) * used;
        if (tid < experts) {
            counts[tid] = 0;
        }
        context.localBarrier();
        for (int a = tid; a < total; a += GROUP_THREADS) {
            int e = ids.get(a);
            if (e < experts) {
                context.atomicAdd(counts, e, 1);
            }
        }
        context.localBarrier();
        if (tid == 0) {
            int running = 0;
            int tileCount = 0;
            for (int x = 0; x < experts; x++) {
                int c = counts[x];
                cursor[x] = running;
                for (int start = 0; start < c; start += TILE_ROWS) {
                    tiles.set(1 + 3 * tileCount, x);
                    tiles.set(2 + 3 * tileCount, running + start);
                    tiles.set(3 + 3 * tileCount, Math.min(TILE_ROWS, c - start));
                    tileCount++;
                }
                running += c;
            }
            tiles.set(0, tileCount);
        }
        context.localBarrier();
        for (int a = tid; a < total; a += GROUP_THREADS) {
            int e = ids.get(a);
            if (e < experts) {
                int expected = cursor[e];
                int seen = context.atomicCAS(cursor, e, expected, expected + 1);
                while (seen != expected) {
                    expected = seen;
                    seen = context.atomicCAS(cursor, e, expected, expected + 1);
                }
                sortedToken.set(expected, a / used);
                position.set(a, expected);
            } else {
                position.set(a, 0);
            }
        }
    }

    private static int halfBits(ByteArray w, int offset) {
        return w.getHalfFloat(offset).getHalfFloatValue() & 0xFFFF;
    }

    /** Stages one round's activation tile and scales: 64 rows, two blocks, four words a lane. */
    static void stageA(
            KernelContext ctx,
            int[] aTile,
            float[] sA,
            ByteArray a8,
            FloatArray dA,
            IntArray sortedToken,
            int gather,
            int rowStart,
            int rows,
            int round,
            int buf,
            int k,
            int tid) {
        int kBlocks = k / QK;
        int kb0 = round * 2;
        for (int s = 0; s < 4; s++) {
            int linear = tid + (s << 8);
            int b = linear >> 9;
            int row = (linear >> 3) & 63;
            int quad = linear & 7;
            int sorted = rowStart + (row < rows ? row : 0);
            int source = gather != 0 ? sortedToken.get(sorted) : sorted;
            ctx.asyncCopyToLocal(
                    aTile,
                    buf * 2 * A_WORDS + linear,
                    a8,
                    source * k + (kb0 + b) * QK + (quad << 2));
        }
        if (tid < 2 * TILE_ROWS) {
            int sb = tid >> 6;
            int sr = tid & 63;
            int sSorted = rowStart + (sr < rows ? sr : 0);
            int sSource = gather != 0 ? sortedToken.get(sSorted) : sSorted;
            sA[buf * 2 * TILE_ROWS + sb * TILE_ROWS + sr] = dA.get(sSource * kBlocks + kb0 + sb);
        }
    }

    /**
     * Stages one round's weight tile of one matrix — 128 columns starting at weight row {@code
     * firstRow}, two blocks — and its scales: eight words a lane, read with 16-bit loads.
     */
    static void stageB(
            int[] bTile,
            float[] sW,
            ByteArray w,
            int firstRow,
            int rowBytes,
            int round,
            int buf,
            int tid) {
        int kRow = tid & 15;
        int colPair = (tid >> 4) & 15;
        int slot = ((colPair >> 2) << 6) + (kRow << 2) + (colPair & 3);
        int base =
                (firstRow + (colPair << 1)) * rowBytes + round * 2 * BLOCK_BYTES + 2 + (kRow << 1);
        int dst = buf * 2 * B_WORDS + slot;
        for (int s = 0; s < 8; s++) {
            int offset = base + (s >> 2) * BLOCK_BYTES + (s & 3) * 32 * rowBytes;
            bTile[dst + (s >> 2) * B_WORDS + (s & 3) * 256] =
                    halfBits(w, offset) | (halfBits(w, offset + rowBytes) << 16);
        }
        int b = tid >> 7;
        int col = tid & 127;
        sW[buf * 256 + b * 128 + col] =
                w.getHalfFloat((firstRow + col) * rowBytes + (round * 2 + b) * BLOCK_BYTES)
                        .getFloat32();
    }

    // @formatter:off
    /**
     * {@code hidden[row][c] = silu(gate_e[c] . x[token(row)]) * (up_e[c] . x[token(row)])} for
     * every sorted row of every tile, {@code e} the tile's expert, over the quantized chunk.
     *
     * <p>Block {@code (groupIdx, groupIdy)} is column block {@code groupIdx} of tile {@code
     * groupIdy}. Warp {@code w} computes the tile's 16 rows by columns {@code 16 w .. 16 w + 15} of
     * both projections. Worker: {@code WorkerGrid2D((hiddenDim / 128) * 256, maxTiles)}, local 256.
     */
    // @formatter:on
    public static void groupedGateUpQ8_0(
            KernelContext ctx,
            ByteArray a8,
            FloatArray dA,
            IntArray sortedToken,
            IntArray tiles,
            ByteArray gateExperts,
            ByteArray upExperts,
            FloatArray hidden,
            int dim,
            int hiddenDim) {
        int tid = ctx.localIdx;
        int tile = ctx.groupIdy;
        int blockCol = TILE_COLS * ctx.groupIdx;
        if (tile < tiles.get(0) && blockCol < hiddenDim) {
            int expert = tiles.get(1 + 3 * tile);
            int rowStart = tiles.get(2 + 3 * tile);
            int rows = tiles.get(3 + 3 * tile);
            int warp = tid >> 5;
            int lane = tid & 31;
            int rounds = dim / (2 * QK);
            int rowBytes = (dim / QK) * BLOCK_BYTES;
            int firstRow = expert * hiddenDim + blockCol;

            int[] aTile = ctx.allocateIntLocalArray(2 * 2 * A_WORDS);
            int[] gTile = ctx.allocateIntLocalArray(2 * 2 * B_WORDS);
            int[] uTile = ctx.allocateIntLocalArray(2 * 2 * B_WORDS);
            float[] sA = ctx.allocateFloatLocalArray(2 * 2 * TILE_ROWS);
            float[] sG = ctx.allocateFloatLocalArray(2 * 256);
            float[] sU = ctx.allocateFloatLocalArray(2 * 256);

            // Sub-tile t, n8 tile j, element e at [t * 8 + j * 4 + e].
            float[] gate = new float[SUB_TILES * 8];
            float[] up = new float[SUB_TILES * 8];
            for (int i = 0; i < SUB_TILES * 8; i++) {
                gate[i] = 0.0f;
                up[i] = 0.0f;
            }
            int rowInWarp = lane >> 2;
            int colInWarp = (lane & 3) << 1;
            int activeSub = (rows + 15) >> 4;

            stageA(ctx, aTile, sA, a8, dA, sortedToken, 1, rowStart, rows, 0, 0, dim, tid);
            stageB(gTile, sG, gateExperts, firstRow, rowBytes, 0, 0, tid);
            stageB(uTile, sU, upExperts, firstRow, rowBytes, 0, 0, tid);
            ctx.asyncCopyCommit();
            ctx.asyncCopyWaitGroup(0);
            ctx.localBarrier();

            for (int round = 0; round < rounds; round++) {
                int buf = round & 1;
                int next = 1 - buf;
                if (round + 1 < rounds) {
                    stageA(
                            ctx,
                            aTile,
                            sA,
                            a8,
                            dA,
                            sortedToken,
                            1,
                            rowStart,
                            rows,
                            round + 1,
                            next,
                            dim,
                            tid);
                    ctx.asyncCopyCommit();
                    stageB(gTile, sG, gateExperts, firstRow, rowBytes, round + 1, next, tid);
                    stageB(uTile, sU, upExperts, firstRow, rowBytes, round + 1, next, tid);
                }
                for (int b = 0; b < 2; b++) {
                    for (int j = 0; j < 2; j++) {
                        int bOff = (buf * 2 + b) * B_WORDS * 4 + (warp * 2 + j) * 256;
                        int sCol = buf * 256 + b * 128 + warp * 16 + j * 8 + colInWarp;
                        byte[] fg = ctx.mmaLoadBInt8(gTile, 32, bOff);
                        byte[] fu = ctx.mmaLoadBInt8(uTile, 32, bOff);
                        float g0 = sG[sCol];
                        float g1 = sG[sCol + 1];
                        float u0 = sU[sCol];
                        float u1 = sU[sCol + 1];
                        for (int t = 0; t < SUB_TILES; t++) {
                            if (t < activeSub) {
                                byte[] fa =
                                        ctx.mmaLoadAInt8(
                                                aTile, 32, (buf * 2 + b) * A_WORDS * 4 + t * 512);
                                int sRow = buf * 2 * TILE_ROWS + b * TILE_ROWS + t * 16 + rowInWarp;
                                float dA0 = sA[sRow];
                                float dA1 = sA[sRow + 8];
                                int[] dg =
                                        ctx.mmaInt8(
                                                fa, fg, ctx.mmaFragmentInt(0), MMAShape.M16N8K32);
                                int[] du =
                                        ctx.mmaInt8(
                                                fa, fu, ctx.mmaFragmentInt(0), MMAShape.M16N8K32);
                                int o = t * 8 + j * 4;
                                gate[o] += (float) dg[0] * dA0 * g0;
                                gate[o + 1] += (float) dg[1] * dA0 * g1;
                                gate[o + 2] += (float) dg[2] * dA1 * g0;
                                gate[o + 3] += (float) dg[3] * dA1 * g1;
                                up[o] += (float) du[0] * dA0 * u0;
                                up[o + 1] += (float) du[1] * dA0 * u1;
                                up[o + 2] += (float) du[2] * dA1 * u0;
                                up[o + 3] += (float) du[3] * dA1 * u1;
                            }
                        }
                    }
                }
                if (round + 1 < rounds) {
                    ctx.asyncCopyWaitGroup(0);
                }
                ctx.localBarrier();
            }

            for (int t = 0; t < SUB_TILES; t++) {
                for (int j = 0; j < 2; j++) {
                    int col = blockCol + warp * 16 + j * 8 + colInWarp;
                    for (int e = 0; e < 4; e++) {
                        int row = t * 16 + rowInWarp + 8 * (e >> 1);
                        if (row < rows) {
                            float g = gate[t * 8 + j * 4 + e];
                            hidden.set(
                                    (rowStart + row) * hiddenDim + col + (e & 1),
                                    g / (1.0f + TornadoMath.exp(-g)) * up[t * 8 + j * 4 + e]);
                        }
                    }
                }
            }
        }
    }

    // @formatter:off
    /**
     * {@code out[row][c] = down_e[c] . hidden[row]} for every sorted row of every tile, over the
     * quantized hidden activations (sorted order, so nothing is gathered). Block {@code (groupIdx,
     * groupIdy)} is column block {@code groupIdx} of tile {@code groupIdy}. Worker: {@code
     * WorkerGrid2D((dim / 128) * 256, maxTiles)}, local 256.
     */
    // @formatter:on
    public static void groupedDownQ8_0(
            KernelContext ctx,
            ByteArray h8,
            FloatArray dH,
            IntArray tiles,
            ByteArray downExperts,
            FloatArray out,
            int dim,
            int hiddenDim) {
        int tid = ctx.localIdx;
        int tile = ctx.groupIdy;
        int blockCol = TILE_COLS * ctx.groupIdx;
        if (tile < tiles.get(0) && blockCol < dim) {
            int expert = tiles.get(1 + 3 * tile);
            int rowStart = tiles.get(2 + 3 * tile);
            int rows = tiles.get(3 + 3 * tile);
            int warp = tid >> 5;
            int lane = tid & 31;
            int rounds = hiddenDim / (2 * QK);
            int rowBytes = (hiddenDim / QK) * BLOCK_BYTES;
            int firstRow = expert * dim + blockCol;

            int[] aTile = ctx.allocateIntLocalArray(2 * 2 * A_WORDS);
            int[] bTile = ctx.allocateIntLocalArray(2 * 2 * B_WORDS);
            float[] sA = ctx.allocateFloatLocalArray(2 * 2 * TILE_ROWS);
            float[] sW = ctx.allocateFloatLocalArray(2 * 256);

            float[] acc = new float[SUB_TILES * 8];
            for (int i = 0; i < SUB_TILES * 8; i++) {
                acc[i] = 0.0f;
            }
            int rowInWarp = lane >> 2;
            int colInWarp = (lane & 3) << 1;
            int activeSub = (rows + 15) >> 4;

            stageA(ctx, aTile, sA, h8, dH, tiles, 0, rowStart, rows, 0, 0, hiddenDim, tid);
            stageB(bTile, sW, downExperts, firstRow, rowBytes, 0, 0, tid);
            ctx.asyncCopyCommit();
            ctx.asyncCopyWaitGroup(0);
            ctx.localBarrier();

            for (int round = 0; round < rounds; round++) {
                int buf = round & 1;
                int next = 1 - buf;
                if (round + 1 < rounds) {
                    stageA(
                            ctx, aTile, sA, h8, dH, tiles, 0, rowStart, rows, round + 1, next,
                            hiddenDim, tid);
                    ctx.asyncCopyCommit();
                    stageB(bTile, sW, downExperts, firstRow, rowBytes, round + 1, next, tid);
                }
                for (int b = 0; b < 2; b++) {
                    for (int j = 0; j < 2; j++) {
                        int bOff = (buf * 2 + b) * B_WORDS * 4 + (warp * 2 + j) * 256;
                        int sCol = buf * 256 + b * 128 + warp * 16 + j * 8 + colInWarp;
                        byte[] fb = ctx.mmaLoadBInt8(bTile, 32, bOff);
                        float w0 = sW[sCol];
                        float w1 = sW[sCol + 1];
                        for (int t = 0; t < SUB_TILES; t++) {
                            if (t < activeSub) {
                                byte[] fa =
                                        ctx.mmaLoadAInt8(
                                                aTile, 32, (buf * 2 + b) * A_WORDS * 4 + t * 512);
                                int sRow = buf * 2 * TILE_ROWS + b * TILE_ROWS + t * 16 + rowInWarp;
                                float dA0 = sA[sRow];
                                float dA1 = sA[sRow + 8];
                                int[] d =
                                        ctx.mmaInt8(
                                                fa, fb, ctx.mmaFragmentInt(0), MMAShape.M16N8K32);
                                int o = t * 8 + j * 4;
                                acc[o] += (float) d[0] * dA0 * w0;
                                acc[o + 1] += (float) d[1] * dA0 * w1;
                                acc[o + 2] += (float) d[2] * dA1 * w0;
                                acc[o + 3] += (float) d[3] * dA1 * w1;
                            }
                        }
                    }
                }
                if (round + 1 < rounds) {
                    ctx.asyncCopyWaitGroup(0);
                }
                ctx.localBarrier();
            }

            for (int t = 0; t < SUB_TILES; t++) {
                for (int j = 0; j < 2; j++) {
                    int col = blockCol + warp * 16 + j * 8 + colInWarp;
                    for (int e = 0; e < 4; e++) {
                        int row = t * 16 + rowInWarp + 8 * (e >> 1);
                        if (row < rows) {
                            out.set((rowStart + row) * dim + col + (e & 1), acc[t * 8 + j * 4 + e]);
                        }
                    }
                }
            }
        }
    }

    // ── The same GEMMs over experts that keep the file's own representations ─────────────────
    //
    // groupedGateUpQ8_0 and groupedDownQ8_0 with only the weight staging changed: each word of the
    // weight tile is still the int8 quants of two columns at one pair of k, decoded from the
    // type's blocks, with the block's scale. Q4_0 recentres its nibbles by 8 and needs nothing
    // else. Q4_1, Q4_K and Q5_K store unsigned quants and a minimum per 32 weights: a block's dot
    // product is scale * sum(q a) + min * sum(a), and sum(a) is one more MMA, against a tile of
    // ones. Q6_K's scales cover sixteen weights, which one m16n8k32 MMA cannot separate, so each
    // 32-block is staged as two virtual blocks, each holding one sub-block's quants and zeros.

    /**
     * Quants {@code 2 kRow} and {@code 2 kRow + 1} of 32-block {@code blk} of the Q4_0 row at byte
     * {@code rowOffset}, as two int8 lanes of a 16-bit half-word.
     */
    private static int pairQ4_0(ByteArray w, int rowOffset, int blk, int kRow) {
        int blockOffset = rowOffset + blk * 18;
        int h = halfBits(w, blockOffset + 2 + ((kRow << 1) & 15));
        int shift = (kRow >> 3) << 2;
        int v0 = ((h >> shift) & 0xF) - 8;
        int v1 = ((h >> (8 + shift)) & 0xF) - 8;
        return (v0 & 0xFF) | ((v1 & 0xFF) << 8);
    }

    /** The scale of 32-block {@code blk} of the Q4_0 row at byte {@code rowOffset}. */
    private static float scaleQ4_0(ByteArray w, int rowOffset, int blk) {
        return w.getHalfFloat(rowOffset + blk * 18).getFloat32();
    }

    /**
     * {@link #stageB} for Q4_0 weights: the same tile, each word the int8 quants of two columns at
     * one pair of k, decoded from Q4_0 blocks.
     */
    static void stageBQ4_0(
            int[] bTile,
            float[] sW,
            ByteArray w,
            int firstRow,
            int rowBytes,
            int round,
            int buf,
            int tid) {
        int kRow = tid & 15;
        int colPair = (tid >> 4) & 15;
        int slot = ((colPair >> 2) << 6) + (kRow << 2) + (colPair & 3);
        int row = firstRow + (colPair << 1);
        int dst = buf * 2 * B_WORDS + slot;
        for (int s = 0; s < 8; s++) {
            int blk = round * 2 + (s >> 2);
            int rowOffset = (row + (s & 3) * 32) * rowBytes;
            bTile[dst + (s >> 2) * B_WORDS + (s & 3) * 256] =
                    pairQ4_0(w, rowOffset, blk, kRow)
                            | (pairQ4_0(w, rowOffset + rowBytes, blk, kRow) << 16);
        }
        int b = tid >> 7;
        int col = tid & 127;
        sW[buf * 256 + b * 128 + col] = scaleQ4_0(w, (firstRow + col) * rowBytes, round * 2 + b);
    }

    /** {@link #groupedGateUpQ8_0} over stacked Q4_0 experts. */
    public static void groupedGateUpQ4_0(
            KernelContext ctx,
            ByteArray a8,
            FloatArray dA,
            IntArray sortedToken,
            IntArray tiles,
            ByteArray gateExperts,
            ByteArray upExperts,
            FloatArray hidden,
            int dim,
            int hiddenDim) {
        int tid = ctx.localIdx;
        int tile = ctx.groupIdy;
        int blockCol = TILE_COLS * ctx.groupIdx;
        if (tile < tiles.get(0) && blockCol < hiddenDim) {
            int expert = tiles.get(1 + 3 * tile);
            int rowStart = tiles.get(2 + 3 * tile);
            int rows = tiles.get(3 + 3 * tile);
            int warp = tid >> 5;
            int lane = tid & 31;
            int rounds = dim / (2 * QK);
            int rowBytes = (dim / 32) * 18;
            int firstRow = expert * hiddenDim + blockCol;

            int[] aTile = ctx.allocateIntLocalArray(2 * 2 * A_WORDS);
            int[] gTile = ctx.allocateIntLocalArray(2 * 2 * B_WORDS);
            int[] uTile = ctx.allocateIntLocalArray(2 * 2 * B_WORDS);
            float[] sA = ctx.allocateFloatLocalArray(2 * 2 * TILE_ROWS);
            float[] sG = ctx.allocateFloatLocalArray(2 * 256);
            float[] sU = ctx.allocateFloatLocalArray(2 * 256);

            float[] gate = new float[SUB_TILES * 8];
            float[] up = new float[SUB_TILES * 8];
            for (int i = 0; i < SUB_TILES * 8; i++) {
                gate[i] = 0.0f;
                up[i] = 0.0f;
            }
            int rowInWarp = lane >> 2;
            int colInWarp = (lane & 3) << 1;
            int activeSub = (rows + 15) >> 4;

            stageA(ctx, aTile, sA, a8, dA, sortedToken, 1, rowStart, rows, 0, 0, dim, tid);
            stageBQ4_0(gTile, sG, gateExperts, firstRow, rowBytes, 0, 0, tid);
            stageBQ4_0(uTile, sU, upExperts, firstRow, rowBytes, 0, 0, tid);
            ctx.asyncCopyCommit();
            ctx.asyncCopyWaitGroup(0);
            ctx.localBarrier();

            for (int round = 0; round < rounds; round++) {
                int buf = round & 1;
                int next = 1 - buf;
                if (round + 1 < rounds) {
                    stageA(
                            ctx,
                            aTile,
                            sA,
                            a8,
                            dA,
                            sortedToken,
                            1,
                            rowStart,
                            rows,
                            round + 1,
                            next,
                            dim,
                            tid);
                    ctx.asyncCopyCommit();
                    stageBQ4_0(gTile, sG, gateExperts, firstRow, rowBytes, round + 1, next, tid);
                    stageBQ4_0(uTile, sU, upExperts, firstRow, rowBytes, round + 1, next, tid);
                }
                for (int b = 0; b < 2; b++) {
                    for (int j = 0; j < 2; j++) {
                        int bOff = (buf * 2 + b) * B_WORDS * 4 + (warp * 2 + j) * 256;
                        int sCol = buf * 256 + b * 128 + warp * 16 + j * 8 + colInWarp;
                        byte[] fg = ctx.mmaLoadBInt8(gTile, 32, bOff);
                        byte[] fu = ctx.mmaLoadBInt8(uTile, 32, bOff);
                        float g0 = sG[sCol];
                        float g1 = sG[sCol + 1];
                        float u0 = sU[sCol];
                        float u1 = sU[sCol + 1];
                        for (int t = 0; t < SUB_TILES; t++) {
                            if (t < activeSub) {
                                byte[] fa =
                                        ctx.mmaLoadAInt8(
                                                aTile, 32, (buf * 2 + b) * A_WORDS * 4 + t * 512);
                                int sRow = buf * 2 * TILE_ROWS + b * TILE_ROWS + t * 16 + rowInWarp;
                                float dA0 = sA[sRow];
                                float dA1 = sA[sRow + 8];
                                int[] dg =
                                        ctx.mmaInt8(
                                                fa, fg, ctx.mmaFragmentInt(0), MMAShape.M16N8K32);
                                int[] du =
                                        ctx.mmaInt8(
                                                fa, fu, ctx.mmaFragmentInt(0), MMAShape.M16N8K32);
                                int o = t * 8 + j * 4;
                                gate[o] += (float) dg[0] * dA0 * g0;
                                gate[o + 1] += (float) dg[1] * dA0 * g1;
                                gate[o + 2] += (float) dg[2] * dA1 * g0;
                                gate[o + 3] += (float) dg[3] * dA1 * g1;
                                up[o] += (float) du[0] * dA0 * u0;
                                up[o + 1] += (float) du[1] * dA0 * u1;
                                up[o + 2] += (float) du[2] * dA1 * u0;
                                up[o + 3] += (float) du[3] * dA1 * u1;
                            }
                        }
                    }
                }
                if (round + 1 < rounds) {
                    ctx.asyncCopyWaitGroup(0);
                }
                ctx.localBarrier();
            }

            for (int t = 0; t < SUB_TILES; t++) {
                for (int j = 0; j < 2; j++) {
                    int col = blockCol + warp * 16 + j * 8 + colInWarp;
                    for (int e = 0; e < 4; e++) {
                        int row = t * 16 + rowInWarp + 8 * (e >> 1);
                        if (row < rows) {
                            float g = gate[t * 8 + j * 4 + e];
                            hidden.set(
                                    (rowStart + row) * hiddenDim + col + (e & 1),
                                    g / (1.0f + TornadoMath.exp(-g)) * up[t * 8 + j * 4 + e]);
                        }
                    }
                }
            }
        }
    }

    /** {@link #groupedDownQ8_0} over stacked Q4_0 experts. */
    public static void groupedDownQ4_0(
            KernelContext ctx,
            ByteArray h8,
            FloatArray dH,
            IntArray tiles,
            ByteArray downExperts,
            FloatArray out,
            int dim,
            int hiddenDim) {
        int tid = ctx.localIdx;
        int tile = ctx.groupIdy;
        int blockCol = TILE_COLS * ctx.groupIdx;
        if (tile < tiles.get(0) && blockCol < dim) {
            int expert = tiles.get(1 + 3 * tile);
            int rowStart = tiles.get(2 + 3 * tile);
            int rows = tiles.get(3 + 3 * tile);
            int warp = tid >> 5;
            int lane = tid & 31;
            int rounds = hiddenDim / (2 * QK);
            int rowBytes = (hiddenDim / 32) * 18;
            int firstRow = expert * dim + blockCol;

            int[] aTile = ctx.allocateIntLocalArray(2 * 2 * A_WORDS);
            int[] bTile = ctx.allocateIntLocalArray(2 * 2 * B_WORDS);
            float[] sA = ctx.allocateFloatLocalArray(2 * 2 * TILE_ROWS);
            float[] sW = ctx.allocateFloatLocalArray(2 * 256);

            float[] acc = new float[SUB_TILES * 8];
            for (int i = 0; i < SUB_TILES * 8; i++) {
                acc[i] = 0.0f;
            }
            int rowInWarp = lane >> 2;
            int colInWarp = (lane & 3) << 1;
            int activeSub = (rows + 15) >> 4;

            stageA(ctx, aTile, sA, h8, dH, tiles, 0, rowStart, rows, 0, 0, hiddenDim, tid);
            stageBQ4_0(bTile, sW, downExperts, firstRow, rowBytes, 0, 0, tid);
            ctx.asyncCopyCommit();
            ctx.asyncCopyWaitGroup(0);
            ctx.localBarrier();

            for (int round = 0; round < rounds; round++) {
                int buf = round & 1;
                int next = 1 - buf;
                if (round + 1 < rounds) {
                    stageA(
                            ctx, aTile, sA, h8, dH, tiles, 0, rowStart, rows, round + 1, next,
                            hiddenDim, tid);
                    ctx.asyncCopyCommit();
                    stageBQ4_0(bTile, sW, downExperts, firstRow, rowBytes, round + 1, next, tid);
                }
                for (int b = 0; b < 2; b++) {
                    for (int j = 0; j < 2; j++) {
                        int bOff = (buf * 2 + b) * B_WORDS * 4 + (warp * 2 + j) * 256;
                        int sCol = buf * 256 + b * 128 + warp * 16 + j * 8 + colInWarp;
                        byte[] fb = ctx.mmaLoadBInt8(bTile, 32, bOff);
                        float w0 = sW[sCol];
                        float w1 = sW[sCol + 1];
                        for (int t = 0; t < SUB_TILES; t++) {
                            if (t < activeSub) {
                                byte[] fa =
                                        ctx.mmaLoadAInt8(
                                                aTile, 32, (buf * 2 + b) * A_WORDS * 4 + t * 512);
                                int sRow = buf * 2 * TILE_ROWS + b * TILE_ROWS + t * 16 + rowInWarp;
                                float dA0 = sA[sRow];
                                float dA1 = sA[sRow + 8];
                                int[] d =
                                        ctx.mmaInt8(
                                                fa, fb, ctx.mmaFragmentInt(0), MMAShape.M16N8K32);
                                int o = t * 8 + j * 4;
                                acc[o] += (float) d[0] * dA0 * w0;
                                acc[o + 1] += (float) d[1] * dA0 * w1;
                                acc[o + 2] += (float) d[2] * dA1 * w0;
                                acc[o + 3] += (float) d[3] * dA1 * w1;
                            }
                        }
                    }
                }
                if (round + 1 < rounds) {
                    ctx.asyncCopyWaitGroup(0);
                }
                ctx.localBarrier();
            }

            for (int t = 0; t < SUB_TILES; t++) {
                for (int j = 0; j < 2; j++) {
                    int col = blockCol + warp * 16 + j * 8 + colInWarp;
                    for (int e = 0; e < 4; e++) {
                        int row = t * 16 + rowInWarp + 8 * (e >> 1);
                        if (row < rows) {
                            out.set((rowStart + row) * dim + col + (e & 1), acc[t * 8 + j * 4 + e]);
                        }
                    }
                }
            }
        }
    }

    /**
     * Quants {@code 2 kRow} and {@code 2 kRow + 1} of 32-block {@code blk} of the Q4_1 row at byte
     * {@code rowOffset}, as two int8 lanes of a 16-bit half-word.
     */
    private static int pairQ4_1(ByteArray w, int rowOffset, int blk, int kRow) {
        int blockOffset = rowOffset + blk * 20;
        int h = halfBits(w, blockOffset + 4 + ((kRow << 1) & 15));
        int shift = (kRow >> 3) << 2;
        return ((h >> shift) & 0xF) | (((h >> (8 + shift)) & 0xF) << 8);
    }

    /** The scale of 32-block {@code blk} of the Q4_1 row at byte {@code rowOffset}. */
    private static float scaleQ4_1(ByteArray w, int rowOffset, int blk) {
        return w.getHalfFloat(rowOffset + blk * 20).getFloat32();
    }

    /** What 32-block {@code blk} of the Q4_1 row at byte {@code rowOffset} adds per unit of x. */
    private static float minQ4_1(ByteArray w, int rowOffset, int blk) {
        return w.getHalfFloat(rowOffset + blk * 20 + 2).getFloat32();
    }

    /**
     * {@link #stageB} for Q4_1 weights: the same tile, each word the int8 quants of two columns at
     * one pair of k, decoded from Q4_1 blocks.
     */
    private static void stageBQ4_1(
            int[] bTile,
            float[] sW,
            ByteArray w,
            int firstRow,
            int rowBytes,
            int round,
            int buf,
            int tid) {
        int kRow = tid & 15;
        int colPair = (tid >> 4) & 15;
        int slot = ((colPair >> 2) << 6) + (kRow << 2) + (colPair & 3);
        int row = firstRow + (colPair << 1);
        int dst = buf * 2 * B_WORDS + slot;
        for (int s = 0; s < 8; s++) {
            int blk = round * 2 + (s >> 2);
            int rowOffset = (row + (s & 3) * 32) * rowBytes;
            bTile[dst + (s >> 2) * B_WORDS + (s & 3) * 256] =
                    pairQ4_1(w, rowOffset, blk, kRow)
                            | (pairQ4_1(w, rowOffset + rowBytes, blk, kRow) << 16);
        }
        int b = tid >> 7;
        int col = tid & 127;
        sW[buf * 256 + b * 128 + col] = scaleQ4_1(w, (firstRow + col) * rowBytes, round * 2 + b);
    }

    /** {@link #groupedGateUpQ8_0} over stacked Q4_1 experts. */
    public static void groupedGateUpQ4_1(
            KernelContext ctx,
            ByteArray a8,
            FloatArray dA,
            IntArray sortedToken,
            IntArray tiles,
            ByteArray gateExperts,
            ByteArray upExperts,
            FloatArray hidden,
            int dim,
            int hiddenDim) {
        int tid = ctx.localIdx;
        int tile = ctx.groupIdy;
        int blockCol = TILE_COLS * ctx.groupIdx;
        if (tile < tiles.get(0) && blockCol < hiddenDim) {
            int expert = tiles.get(1 + 3 * tile);
            int rowStart = tiles.get(2 + 3 * tile);
            int rows = tiles.get(3 + 3 * tile);
            int warp = tid >> 5;
            int lane = tid & 31;
            int rounds = dim / (2 * QK);
            int rowBytes = (dim / 32) * 20;
            int firstRow = expert * hiddenDim + blockCol;

            int[] aTile = ctx.allocateIntLocalArray(2 * 2 * A_WORDS);
            int[] gTile = ctx.allocateIntLocalArray(2 * 2 * B_WORDS);
            int[] uTile = ctx.allocateIntLocalArray(2 * 2 * B_WORDS);
            float[] sA = ctx.allocateFloatLocalArray(2 * 2 * TILE_ROWS);
            float[] sG = ctx.allocateFloatLocalArray(2 * 256);
            float[] sU = ctx.allocateFloatLocalArray(2 * 256);
            int[] ones = ctx.allocateIntLocalArray(64);
            if (tid < 64) {
                ones[tid] = 0x01010101;
            }

            float[] gate = new float[SUB_TILES * 8];
            float[] up = new float[SUB_TILES * 8];
            for (int i = 0; i < SUB_TILES * 8; i++) {
                gate[i] = 0.0f;
                up[i] = 0.0f;
            }
            int rowInWarp = lane >> 2;
            int colInWarp = (lane & 3) << 1;
            int activeSub = (rows + 15) >> 4;

            stageA(ctx, aTile, sA, a8, dA, sortedToken, 1, rowStart, rows, 0, 0, dim, tid);
            stageBQ4_1(gTile, sG, gateExperts, firstRow, rowBytes, 0, 0, tid);
            stageBQ4_1(uTile, sU, upExperts, firstRow, rowBytes, 0, 0, tid);
            ctx.asyncCopyCommit();
            ctx.asyncCopyWaitGroup(0);
            ctx.localBarrier();
            byte[] fOnes = ctx.mmaLoadBInt8(ones, 32, 0);

            for (int round = 0; round < rounds; round++) {
                int buf = round & 1;
                int next = 1 - buf;
                if (round + 1 < rounds) {
                    stageA(
                            ctx,
                            aTile,
                            sA,
                            a8,
                            dA,
                            sortedToken,
                            1,
                            rowStart,
                            rows,
                            round + 1,
                            next,
                            dim,
                            tid);
                    ctx.asyncCopyCommit();
                    stageBQ4_1(gTile, sG, gateExperts, firstRow, rowBytes, round + 1, next, tid);
                    stageBQ4_1(uTile, sU, upExperts, firstRow, rowBytes, round + 1, next, tid);
                }
                for (int b = 0; b < 2; b++) {
                    for (int j = 0; j < 2; j++) {
                        int bOff = (buf * 2 + b) * B_WORDS * 4 + (warp * 2 + j) * 256;
                        int sCol = buf * 256 + b * 128 + warp * 16 + j * 8 + colInWarp;
                        byte[] fg = ctx.mmaLoadBInt8(gTile, 32, bOff);
                        byte[] fu = ctx.mmaLoadBInt8(uTile, 32, bOff);
                        float g0 = sG[sCol];
                        float g1 = sG[sCol + 1];
                        float u0 = sU[sCol];
                        float u1 = sU[sCol + 1];
                        // The minima are read where they lie: staged beside the scales they
                        // would take the two tiles past 48 KB of shared memory.
                        int minCol = firstRow + warp * 16 + j * 8 + colInWarp;
                        int minBlk = round * 2 + b;
                        float gm0 = minQ4_1(gateExperts, minCol * rowBytes, minBlk);
                        float gm1 = minQ4_1(gateExperts, (minCol + 1) * rowBytes, minBlk);
                        float um0 = minQ4_1(upExperts, minCol * rowBytes, minBlk);
                        float um1 = minQ4_1(upExperts, (minCol + 1) * rowBytes, minBlk);
                        for (int t = 0; t < SUB_TILES; t++) {
                            if (t < activeSub) {
                                byte[] fa =
                                        ctx.mmaLoadAInt8(
                                                aTile, 32, (buf * 2 + b) * A_WORDS * 4 + t * 512);
                                int sRow = buf * 2 * TILE_ROWS + b * TILE_ROWS + t * 16 + rowInWarp;
                                float dA0 = sA[sRow];
                                float dA1 = sA[sRow + 8];
                                int[] dg =
                                        ctx.mmaInt8(
                                                fa, fg, ctx.mmaFragmentInt(0), MMAShape.M16N8K32);
                                int[] du =
                                        ctx.mmaInt8(
                                                fa, fu, ctx.mmaFragmentInt(0), MMAShape.M16N8K32);
                                int[] ds =
                                        ctx.mmaInt8(
                                                fa,
                                                fOnes,
                                                ctx.mmaFragmentInt(0),
                                                MMAShape.M16N8K32);
                                int o = t * 8 + j * 4;
                                gate[o] += dA0 * ((float) dg[0] * g0 + (float) ds[0] * gm0);
                                gate[o + 1] += dA0 * ((float) dg[1] * g1 + (float) ds[1] * gm1);
                                gate[o + 2] += dA1 * ((float) dg[2] * g0 + (float) ds[2] * gm0);
                                gate[o + 3] += dA1 * ((float) dg[3] * g1 + (float) ds[3] * gm1);
                                up[o] += dA0 * ((float) du[0] * u0 + (float) ds[0] * um0);
                                up[o + 1] += dA0 * ((float) du[1] * u1 + (float) ds[1] * um1);
                                up[o + 2] += dA1 * ((float) du[2] * u0 + (float) ds[2] * um0);
                                up[o + 3] += dA1 * ((float) du[3] * u1 + (float) ds[3] * um1);
                            }
                        }
                    }
                }
                if (round + 1 < rounds) {
                    ctx.asyncCopyWaitGroup(0);
                }
                ctx.localBarrier();
            }

            for (int t = 0; t < SUB_TILES; t++) {
                for (int j = 0; j < 2; j++) {
                    int col = blockCol + warp * 16 + j * 8 + colInWarp;
                    for (int e = 0; e < 4; e++) {
                        int row = t * 16 + rowInWarp + 8 * (e >> 1);
                        if (row < rows) {
                            float g = gate[t * 8 + j * 4 + e];
                            hidden.set(
                                    (rowStart + row) * hiddenDim + col + (e & 1),
                                    g / (1.0f + TornadoMath.exp(-g)) * up[t * 8 + j * 4 + e]);
                        }
                    }
                }
            }
        }
    }

    /** {@link #groupedDownQ8_0} over stacked Q4_1 experts. */
    public static void groupedDownQ4_1(
            KernelContext ctx,
            ByteArray h8,
            FloatArray dH,
            IntArray tiles,
            ByteArray downExperts,
            FloatArray out,
            int dim,
            int hiddenDim) {
        int tid = ctx.localIdx;
        int tile = ctx.groupIdy;
        int blockCol = TILE_COLS * ctx.groupIdx;
        if (tile < tiles.get(0) && blockCol < dim) {
            int expert = tiles.get(1 + 3 * tile);
            int rowStart = tiles.get(2 + 3 * tile);
            int rows = tiles.get(3 + 3 * tile);
            int warp = tid >> 5;
            int lane = tid & 31;
            int rounds = hiddenDim / (2 * QK);
            int rowBytes = (hiddenDim / 32) * 20;
            int firstRow = expert * dim + blockCol;

            int[] aTile = ctx.allocateIntLocalArray(2 * 2 * A_WORDS);
            int[] bTile = ctx.allocateIntLocalArray(2 * 2 * B_WORDS);
            float[] sA = ctx.allocateFloatLocalArray(2 * 2 * TILE_ROWS);
            float[] sW = ctx.allocateFloatLocalArray(2 * 256);
            int[] ones = ctx.allocateIntLocalArray(64);
            if (tid < 64) {
                ones[tid] = 0x01010101;
            }

            float[] acc = new float[SUB_TILES * 8];
            for (int i = 0; i < SUB_TILES * 8; i++) {
                acc[i] = 0.0f;
            }
            int rowInWarp = lane >> 2;
            int colInWarp = (lane & 3) << 1;
            int activeSub = (rows + 15) >> 4;

            stageA(ctx, aTile, sA, h8, dH, tiles, 0, rowStart, rows, 0, 0, hiddenDim, tid);
            stageBQ4_1(bTile, sW, downExperts, firstRow, rowBytes, 0, 0, tid);
            ctx.asyncCopyCommit();
            ctx.asyncCopyWaitGroup(0);
            ctx.localBarrier();
            byte[] fOnes = ctx.mmaLoadBInt8(ones, 32, 0);

            for (int round = 0; round < rounds; round++) {
                int buf = round & 1;
                int next = 1 - buf;
                if (round + 1 < rounds) {
                    stageA(
                            ctx, aTile, sA, h8, dH, tiles, 0, rowStart, rows, round + 1, next,
                            hiddenDim, tid);
                    ctx.asyncCopyCommit();
                    stageBQ4_1(bTile, sW, downExperts, firstRow, rowBytes, round + 1, next, tid);
                }
                for (int b = 0; b < 2; b++) {
                    for (int j = 0; j < 2; j++) {
                        int bOff = (buf * 2 + b) * B_WORDS * 4 + (warp * 2 + j) * 256;
                        int sCol = buf * 256 + b * 128 + warp * 16 + j * 8 + colInWarp;
                        byte[] fb = ctx.mmaLoadBInt8(bTile, 32, bOff);
                        float w0 = sW[sCol];
                        float w1 = sW[sCol + 1];
                        int minCol = firstRow + warp * 16 + j * 8 + colInWarp;
                        float m0 = minQ4_1(downExperts, minCol * rowBytes, round * 2 + b);
                        float m1 = minQ4_1(downExperts, (minCol + 1) * rowBytes, round * 2 + b);
                        for (int t = 0; t < SUB_TILES; t++) {
                            if (t < activeSub) {
                                byte[] fa =
                                        ctx.mmaLoadAInt8(
                                                aTile, 32, (buf * 2 + b) * A_WORDS * 4 + t * 512);
                                int sRow = buf * 2 * TILE_ROWS + b * TILE_ROWS + t * 16 + rowInWarp;
                                float dA0 = sA[sRow];
                                float dA1 = sA[sRow + 8];
                                int[] d =
                                        ctx.mmaInt8(
                                                fa, fb, ctx.mmaFragmentInt(0), MMAShape.M16N8K32);
                                int[] ds =
                                        ctx.mmaInt8(
                                                fa,
                                                fOnes,
                                                ctx.mmaFragmentInt(0),
                                                MMAShape.M16N8K32);
                                int o = t * 8 + j * 4;
                                acc[o] += dA0 * ((float) d[0] * w0 + (float) ds[0] * m0);
                                acc[o + 1] += dA0 * ((float) d[1] * w1 + (float) ds[1] * m1);
                                acc[o + 2] += dA1 * ((float) d[2] * w0 + (float) ds[2] * m0);
                                acc[o + 3] += dA1 * ((float) d[3] * w1 + (float) ds[3] * m1);
                            }
                        }
                    }
                }
                if (round + 1 < rounds) {
                    ctx.asyncCopyWaitGroup(0);
                }
                ctx.localBarrier();
            }

            for (int t = 0; t < SUB_TILES; t++) {
                for (int j = 0; j < 2; j++) {
                    int col = blockCol + warp * 16 + j * 8 + colInWarp;
                    for (int e = 0; e < 4; e++) {
                        int row = t * 16 + rowInWarp + 8 * (e >> 1);
                        if (row < rows) {
                            out.set((rowStart + row) * dim + col + (e & 1), acc[t * 8 + j * 4 + e]);
                        }
                    }
                }
            }
        }
    }

    /**
     * Quants {@code 2 kRow} and {@code 2 kRow + 1} of 32-block {@code blk} of the Q4_K row at byte
     * {@code rowOffset}, as two int8 lanes of a 16-bit half-word.
     */
    private static int pairQ4_K(ByteArray w, int rowOffset, int blk, int kRow) {
        int sub = blk & 7;
        int superOffset = rowOffset + (blk >> 3) * 144;
        int h = halfBits(w, superOffset + 16 + (sub >> 1) * 32 + (kRow << 1));
        int shift = (sub & 1) << 2;
        return ((h >> shift) & 0xF) | (((h >> (8 + shift)) & 0xF) << 8);
    }

    /** The scale of 32-block {@code blk} of the Q4_K row at byte {@code rowOffset}. */
    private static float scaleQ4_K(ByteArray w, int rowOffset, int blk) {
        int superOffset = rowOffset + (blk >> 3) * 144;
        int packed = TransformerComputeKernelsQ4_K.scaleAndMin(w, superOffset + 4, blk & 7);
        return w.getHalfFloat(superOffset).getFloat32() * (packed >> 8);
    }

    /** What 32-block {@code blk} of the Q4_K row at byte {@code rowOffset} adds per unit of x. */
    private static float minQ4_K(ByteArray w, int rowOffset, int blk) {
        int superOffset = rowOffset + (blk >> 3) * 144;
        int packed = TransformerComputeKernelsQ4_K.scaleAndMin(w, superOffset + 4, blk & 7);
        return -w.getHalfFloat(superOffset + 2).getFloat32() * (packed & 0xFF);
    }

    /**
     * Stages round {@code round}'s {@link #minQ4_K} for the 128 columns from {@code firstRow} into
     * {@code sM}, beside the scales {@link #stageBQ4_K} stages into {@code sW} and at the same
     * index, so the MMA loop reads both from shared memory. Read from the weights in the loop, the
     * minima's loads were the down GEMM's largest stall.
     */
    private static void stageMinQ4_K(
            float[] sM, ByteArray w, int firstRow, int rowBytes, int round, int buf, int tid) {
        int b = tid >> 7;
        int col = tid & 127;
        sM[buf * 256 + b * 128 + col] = minQ4_K(w, (firstRow + col) * rowBytes, round * 2 + b);
    }

    /**
     * {@link #stageB} for Q4_K weights: the same tile, each word the int8 quants of two columns at
     * one pair of k, decoded from Q4_K blocks.
     */
    private static void stageBQ4_K(
            int[] bTile,
            float[] sW,
            ByteArray w,
            int firstRow,
            int rowBytes,
            int round,
            int buf,
            int tid) {
        int kRow = tid & 15;
        int colPair = (tid >> 4) & 15;
        int slot = ((colPair >> 2) << 6) + (kRow << 2) + (colPair & 3);
        int row = firstRow + (colPair << 1);
        int dst = buf * 2 * B_WORDS + slot;
        for (int s = 0; s < 8; s++) {
            int blk = round * 2 + (s >> 2);
            int rowOffset = (row + (s & 3) * 32) * rowBytes;
            bTile[dst + (s >> 2) * B_WORDS + (s & 3) * 256] =
                    pairQ4_K(w, rowOffset, blk, kRow)
                            | (pairQ4_K(w, rowOffset + rowBytes, blk, kRow) << 16);
        }
        int b = tid >> 7;
        int col = tid & 127;
        sW[buf * 256 + b * 128 + col] = scaleQ4_K(w, (firstRow + col) * rowBytes, round * 2 + b);
    }

    /** {@link #groupedGateUpQ8_0} over stacked Q4_K experts. */
    public static void groupedGateUpQ4_K(
            KernelContext ctx,
            ByteArray a8,
            FloatArray dA,
            IntArray sortedToken,
            IntArray tiles,
            ByteArray gateExperts,
            ByteArray upExperts,
            FloatArray hidden,
            int dim,
            int hiddenDim) {
        int tid = ctx.localIdx;
        int tile = ctx.groupIdy;
        int blockCol = TILE_COLS * ctx.groupIdx;
        if (tile < tiles.get(0) && blockCol < hiddenDim) {
            int expert = tiles.get(1 + 3 * tile);
            int rowStart = tiles.get(2 + 3 * tile);
            int rows = tiles.get(3 + 3 * tile);
            int warp = tid >> 5;
            int lane = tid & 31;
            int rounds = dim / (2 * QK);
            int rowBytes = (dim / 256) * 144;
            int firstRow = expert * hiddenDim + blockCol;

            int[] aTile = ctx.allocateIntLocalArray(2 * 2 * A_WORDS);
            int[] gTile = ctx.allocateIntLocalArray(2 * 2 * B_WORDS);
            int[] uTile = ctx.allocateIntLocalArray(2 * 2 * B_WORDS);
            float[] sA = ctx.allocateFloatLocalArray(2 * 2 * TILE_ROWS);
            float[] sG = ctx.allocateFloatLocalArray(2 * 256);
            float[] sU = ctx.allocateFloatLocalArray(2 * 256);
            // The minima of one round only: double-buffered beside the scales they would take the
            // two tiles past 48 KB of shared memory. Each thread loads its next round's pair while
            // the round runs and stores it once the round's last read is behind a barrier.
            float[] sGm = ctx.allocateFloatLocalArray(256);
            float[] sUm = ctx.allocateFloatLocalArray(256);
            int minRow = (firstRow + (tid & 127)) * rowBytes;
            int minB = tid >> 7;
            int[] ones = ctx.allocateIntLocalArray(64);
            if (tid < 64) {
                ones[tid] = 0x01010101;
            }

            float[] gate = new float[SUB_TILES * 8];
            float[] up = new float[SUB_TILES * 8];
            for (int i = 0; i < SUB_TILES * 8; i++) {
                gate[i] = 0.0f;
                up[i] = 0.0f;
            }
            int rowInWarp = lane >> 2;
            int colInWarp = (lane & 3) << 1;
            int activeSub = (rows + 15) >> 4;

            stageA(ctx, aTile, sA, a8, dA, sortedToken, 1, rowStart, rows, 0, 0, dim, tid);
            stageBQ4_K(gTile, sG, gateExperts, firstRow, rowBytes, 0, 0, tid);
            stageBQ4_K(uTile, sU, upExperts, firstRow, rowBytes, 0, 0, tid);
            sGm[tid] = minQ4_K(gateExperts, minRow, minB);
            sUm[tid] = minQ4_K(upExperts, minRow, minB);
            ctx.asyncCopyCommit();
            ctx.asyncCopyWaitGroup(0);
            ctx.localBarrier();
            byte[] fOnes = ctx.mmaLoadBInt8(ones, 32, 0);

            for (int round = 0; round < rounds; round++) {
                int buf = round & 1;
                int next = 1 - buf;
                float nextGm = 0.0f;
                float nextUm = 0.0f;
                if (round + 1 < rounds) {
                    stageA(
                            ctx,
                            aTile,
                            sA,
                            a8,
                            dA,
                            sortedToken,
                            1,
                            rowStart,
                            rows,
                            round + 1,
                            next,
                            dim,
                            tid);
                    ctx.asyncCopyCommit();
                    stageBQ4_K(gTile, sG, gateExperts, firstRow, rowBytes, round + 1, next, tid);
                    stageBQ4_K(uTile, sU, upExperts, firstRow, rowBytes, round + 1, next, tid);
                    nextGm = minQ4_K(gateExperts, minRow, (round + 1) * 2 + minB);
                    nextUm = minQ4_K(upExperts, minRow, (round + 1) * 2 + minB);
                }
                for (int b = 0; b < 2; b++) {
                    int bOff = (buf * 2 + b) * B_WORDS * 4 + warp * 2 * 256;
                    int mCol = b * 128 + warp * 16 + colInWarp;
                    int sCol = buf * 256 + mCol;
                    byte[] fg0 = ctx.mmaLoadBInt8(gTile, 32, bOff);
                    byte[] fu0 = ctx.mmaLoadBInt8(uTile, 32, bOff);
                    byte[] fg1 = ctx.mmaLoadBInt8(gTile, 32, bOff + 256);
                    byte[] fu1 = ctx.mmaLoadBInt8(uTile, 32, bOff + 256);
                    float g00 = sG[sCol];
                    float g01 = sG[sCol + 1];
                    float g10 = sG[sCol + 8];
                    float g11 = sG[sCol + 9];
                    float u00 = sU[sCol];
                    float u01 = sU[sCol + 1];
                    float u10 = sU[sCol + 8];
                    float u11 = sU[sCol + 9];
                    float gm00 = sGm[mCol];
                    float gm01 = sGm[mCol + 1];
                    float gm10 = sGm[mCol + 8];
                    float gm11 = sGm[mCol + 9];
                    float um00 = sUm[mCol];
                    float um01 = sUm[mCol + 1];
                    float um10 = sUm[mCol + 8];
                    float um11 = sUm[mCol + 9];
                    for (int t = 0; t < SUB_TILES; t++) {
                        if (t < activeSub) {
                            byte[] fa =
                                    ctx.mmaLoadAInt8(
                                            aTile, 32, (buf * 2 + b) * A_WORDS * 4 + t * 512);
                            int sRow = buf * 2 * TILE_ROWS + b * TILE_ROWS + t * 16 + rowInWarp;
                            float dA0 = sA[sRow];
                            float dA1 = sA[sRow + 8];
                            // Every column of the ones product is the row's quant sum.
                            int[] ds =
                                    ctx.mmaInt8(
                                            fa, fOnes, ctx.mmaFragmentInt(0), MMAShape.M16N8K32);
                            float s0 = dA0 * (float) ds[0];
                            float s1 = dA1 * (float) ds[2];
                            int[] dg0 =
                                    ctx.mmaInt8(fa, fg0, ctx.mmaFragmentInt(0), MMAShape.M16N8K32);
                            int[] du0 =
                                    ctx.mmaInt8(fa, fu0, ctx.mmaFragmentInt(0), MMAShape.M16N8K32);
                            int[] dg1 =
                                    ctx.mmaInt8(fa, fg1, ctx.mmaFragmentInt(0), MMAShape.M16N8K32);
                            int[] du1 =
                                    ctx.mmaInt8(fa, fu1, ctx.mmaFragmentInt(0), MMAShape.M16N8K32);
                            int o = t * 8;
                            gate[o] += dA0 * (float) dg0[0] * g00 + s0 * gm00;
                            gate[o + 1] += dA0 * (float) dg0[1] * g01 + s0 * gm01;
                            gate[o + 2] += dA1 * (float) dg0[2] * g00 + s1 * gm00;
                            gate[o + 3] += dA1 * (float) dg0[3] * g01 + s1 * gm01;
                            gate[o + 4] += dA0 * (float) dg1[0] * g10 + s0 * gm10;
                            gate[o + 5] += dA0 * (float) dg1[1] * g11 + s0 * gm11;
                            gate[o + 6] += dA1 * (float) dg1[2] * g10 + s1 * gm10;
                            gate[o + 7] += dA1 * (float) dg1[3] * g11 + s1 * gm11;
                            up[o] += dA0 * (float) du0[0] * u00 + s0 * um00;
                            up[o + 1] += dA0 * (float) du0[1] * u01 + s0 * um01;
                            up[o + 2] += dA1 * (float) du0[2] * u00 + s1 * um00;
                            up[o + 3] += dA1 * (float) du0[3] * u01 + s1 * um01;
                            up[o + 4] += dA0 * (float) du1[0] * u10 + s0 * um10;
                            up[o + 5] += dA0 * (float) du1[1] * u11 + s0 * um11;
                            up[o + 6] += dA1 * (float) du1[2] * u10 + s1 * um10;
                            up[o + 7] += dA1 * (float) du1[3] * u11 + s1 * um11;
                        }
                    }
                }
                if (round + 1 < rounds) {
                    ctx.asyncCopyWaitGroup(0);
                }
                ctx.localBarrier();
                if (round + 1 < rounds) {
                    sGm[tid] = nextGm;
                    sUm[tid] = nextUm;
                    ctx.localBarrier();
                }
            }

            for (int t = 0; t < SUB_TILES; t++) {
                for (int j = 0; j < 2; j++) {
                    int col = blockCol + warp * 16 + j * 8 + colInWarp;
                    for (int e = 0; e < 4; e++) {
                        int row = t * 16 + rowInWarp + 8 * (e >> 1);
                        if (row < rows) {
                            float g = gate[t * 8 + j * 4 + e];
                            hidden.set(
                                    (rowStart + row) * hiddenDim + col + (e & 1),
                                    g / (1.0f + TornadoMath.exp(-g)) * up[t * 8 + j * 4 + e]);
                        }
                    }
                }
            }
        }
    }

    /**
     * The scale {@code d * (ls - 32)} of 32-block {@code blk} of the IQ4_XS row at {@code
     * rowOffset}.
     */
    private static float scaleIQ4_XS(ByteArray w, int rowOffset, int blk) {
        int superOffset = rowOffset + (blk >> 3) * 136;
        return TransformerComputeKernelsIQ4_XS.groupScale(w, superOffset, blk & 7);
    }

    // @formatter:off
    /**
     * {@link #stageBQ4_K} for IQ4_XS weights, through the nibble table {@code kv}: entry {@code (q
     * << 5) + lane} holds {@code kvalues_iq4nl[q]} as a byte, one copy of the sixteen per shared
     * memory bank, so a warp's lookups (lane {@code l} reads copy {@code l}) never conflict. A
     * 256-entry byte-pair table indexed by the quant byte needed half the lookups, but random bytes
     * collide in the banks: Nsight Compute counted 3.3 wavefronts a lookup. A lane loads the two
     * quant bytes of k-pair {@code kLow} of a column once and writes both the low-nibble word
     * (k-pair {@code kLow}) and the high-nibble word ({@code kLow + 8}).
     */
    // @formatter:on
    private static void stageBIQ4_XS(
            int[] bTile,
            float[] sW,
            int[] kv,
            ByteArray w,
            int firstRow,
            int rowBytes,
            int round,
            int buf,
            int tid) {
        int kLow = tid & 7;
        int colPair = (tid >> 3) & 15;
        int half = tid >> 7;
        int lane = tid & 31;
        int blk = round * 2 + half;
        int row = firstRow + (colPair << 1);
        int qOffset = (blk >> 3) * 136 + 8 + (blk & 7) * 16 + (kLow << 1);
        int slot = ((colPair >> 2) << 6) + (kLow << 2) + (colPair & 3);
        int dst = buf * 2 * B_WORDS + half * B_WORDS + slot;
        for (int s = 0; s < 4; s++) {
            int rowOffset = (row + s * 32) * rowBytes + qOffset;
            int c0 = halfBits(w, rowOffset);
            int c1 = halfBits(w, rowOffset + rowBytes);
            int p0 =
                    kv[((c0 & 0xF) << 5) + lane]
                            | (kv[(((c0 >> 8) & 0xF) << 5) + lane] << 8)
                            | (kv[(((c0 >> 4) & 0xF) << 5) + lane] << 16)
                            | (kv[(((c0 >> 12) & 0xF) << 5) + lane] << 24);
            int p1 =
                    kv[((c1 & 0xF) << 5) + lane]
                            | (kv[(((c1 >> 8) & 0xF) << 5) + lane] << 8)
                            | (kv[(((c1 >> 4) & 0xF) << 5) + lane] << 16)
                            | (kv[(((c1 >> 12) & 0xF) << 5) + lane] << 24);
            bTile[dst + s * 256] = (p0 & 0xFFFF) | (p1 << 16);
            bTile[dst + s * 256 + 32] = ((p0 >> 16) & 0xFFFF) | (p1 & 0xFFFF0000);
        }
        int b = tid >> 7;
        int col = tid & 127;
        sW[buf * 256 + b * 128 + col] = scaleIQ4_XS(w, (firstRow + col) * rowBytes, round * 2 + b);
    }

    /**
     * {@link #groupedGateUpQ8_0} over stacked IQ4_XS experts: no minima, the quants already signed.
     */
    public static void groupedGateUpIQ4_XS(
            KernelContext ctx,
            ByteArray a8,
            FloatArray dA,
            IntArray sortedToken,
            IntArray tiles,
            ByteArray gateExperts,
            ByteArray upExperts,
            FloatArray hidden,
            int dim,
            int hiddenDim) {
        int tid = ctx.localIdx;
        int tile = ctx.groupIdy;
        int blockCol = TILE_COLS * ctx.groupIdx;
        if (tile < tiles.get(0) && blockCol < hiddenDim) {
            int expert = tiles.get(1 + 3 * tile);
            int rowStart = tiles.get(2 + 3 * tile);
            int rows = tiles.get(3 + 3 * tile);
            int warp = tid >> 5;
            int lane = tid & 31;
            int rounds = dim / (2 * QK);
            int rowBytes = (dim / 256) * 136;
            int firstRow = expert * hiddenDim + blockCol;

            int[] aTile = ctx.allocateIntLocalArray(2 * 2 * A_WORDS);
            int[] gTile = ctx.allocateIntLocalArray(2 * 2 * B_WORDS);
            int[] uTile = ctx.allocateIntLocalArray(2 * 2 * B_WORDS);
            float[] sA = ctx.allocateFloatLocalArray(2 * 2 * TILE_ROWS);
            float[] sG = ctx.allocateFloatLocalArray(2 * 256);
            float[] sU = ctx.allocateFloatLocalArray(2 * 256);
            int[] kv = ctx.allocateIntLocalArray(512);
            kv[tid] = TransformerComputeKernelsIQ4_XS.kvalue(tid >> 5) & 0xFF;
            kv[tid + 256] = TransformerComputeKernelsIQ4_XS.kvalue((tid + 256) >> 5) & 0xFF;
            ctx.localBarrier();

            float[] gate = new float[SUB_TILES * 8];
            float[] up = new float[SUB_TILES * 8];
            for (int i = 0; i < SUB_TILES * 8; i++) {
                gate[i] = 0.0f;
                up[i] = 0.0f;
            }
            int rowInWarp = lane >> 2;
            int colInWarp = (lane & 3) << 1;
            int activeSub = (rows + 15) >> 4;

            stageA(ctx, aTile, sA, a8, dA, sortedToken, 1, rowStart, rows, 0, 0, dim, tid);
            stageBIQ4_XS(gTile, sG, kv, gateExperts, firstRow, rowBytes, 0, 0, tid);
            stageBIQ4_XS(uTile, sU, kv, upExperts, firstRow, rowBytes, 0, 0, tid);
            ctx.asyncCopyCommit();
            ctx.asyncCopyWaitGroup(0);
            ctx.localBarrier();

            for (int round = 0; round < rounds; round++) {
                int buf = round & 1;
                int next = 1 - buf;
                if (round + 1 < rounds) {
                    stageA(
                            ctx,
                            aTile,
                            sA,
                            a8,
                            dA,
                            sortedToken,
                            1,
                            rowStart,
                            rows,
                            round + 1,
                            next,
                            dim,
                            tid);
                    ctx.asyncCopyCommit();
                    stageBIQ4_XS(
                            gTile, sG, kv, gateExperts, firstRow, rowBytes, round + 1, next, tid);
                    stageBIQ4_XS(
                            uTile, sU, kv, upExperts, firstRow, rowBytes, round + 1, next, tid);
                }
                for (int b = 0; b < 2; b++) {
                    for (int j = 0; j < 2; j++) {
                        int bOff = (buf * 2 + b) * B_WORDS * 4 + (warp * 2 + j) * 256;
                        int sCol = buf * 256 + b * 128 + warp * 16 + j * 8 + colInWarp;
                        byte[] fg = ctx.mmaLoadBInt8(gTile, 32, bOff);
                        byte[] fu = ctx.mmaLoadBInt8(uTile, 32, bOff);
                        float g0 = sG[sCol];
                        float g1 = sG[sCol + 1];
                        float u0 = sU[sCol];
                        float u1 = sU[sCol + 1];
                        for (int t = 0; t < SUB_TILES; t++) {
                            if (t < activeSub) {
                                byte[] fa =
                                        ctx.mmaLoadAInt8(
                                                aTile, 32, (buf * 2 + b) * A_WORDS * 4 + t * 512);
                                int sRow = buf * 2 * TILE_ROWS + b * TILE_ROWS + t * 16 + rowInWarp;
                                float dA0 = sA[sRow];
                                float dA1 = sA[sRow + 8];
                                int[] dg =
                                        ctx.mmaInt8(
                                                fa, fg, ctx.mmaFragmentInt(0), MMAShape.M16N8K32);
                                int[] du =
                                        ctx.mmaInt8(
                                                fa, fu, ctx.mmaFragmentInt(0), MMAShape.M16N8K32);
                                int o = t * 8 + j * 4;
                                gate[o] += dA0 * (float) dg[0] * g0;
                                gate[o + 1] += dA0 * (float) dg[1] * g1;
                                gate[o + 2] += dA1 * (float) dg[2] * g0;
                                gate[o + 3] += dA1 * (float) dg[3] * g1;
                                up[o] += dA0 * (float) du[0] * u0;
                                up[o + 1] += dA0 * (float) du[1] * u1;
                                up[o + 2] += dA1 * (float) du[2] * u0;
                                up[o + 3] += dA1 * (float) du[3] * u1;
                            }
                        }
                    }
                }
                if (round + 1 < rounds) {
                    ctx.asyncCopyWaitGroup(0);
                }
                ctx.localBarrier();
            }

            for (int t = 0; t < SUB_TILES; t++) {
                for (int j = 0; j < 2; j++) {
                    int col = blockCol + warp * 16 + j * 8 + colInWarp;
                    for (int e = 0; e < 4; e++) {
                        int row = t * 16 + rowInWarp + 8 * (e >> 1);
                        if (row < rows) {
                            float g = gate[t * 8 + j * 4 + e];
                            hidden.set(
                                    (rowStart + row) * hiddenDim + col + (e & 1),
                                    g / (1.0f + TornadoMath.exp(-g)) * up[t * 8 + j * 4 + e]);
                        }
                    }
                }
            }
        }
    }

    /** {@link #groupedDownQ8_0} over stacked Q4_K experts. */
    public static void groupedDownQ4_K(
            KernelContext ctx,
            ByteArray h8,
            FloatArray dH,
            IntArray tiles,
            ByteArray downExperts,
            FloatArray out,
            int dim,
            int hiddenDim) {
        int tid = ctx.localIdx;
        int tile = ctx.groupIdy;
        int blockCol = TILE_COLS * ctx.groupIdx;
        if (tile < tiles.get(0) && blockCol < dim) {
            int expert = tiles.get(1 + 3 * tile);
            int rowStart = tiles.get(2 + 3 * tile);
            int rows = tiles.get(3 + 3 * tile);
            int warp = tid >> 5;
            int lane = tid & 31;
            int rounds = hiddenDim / (2 * QK);
            int rowBytes = (hiddenDim / 256) * 144;
            int firstRow = expert * dim + blockCol;

            int[] aTile = ctx.allocateIntLocalArray(2 * 2 * A_WORDS);
            int[] bTile = ctx.allocateIntLocalArray(2 * 2 * B_WORDS);
            float[] sA = ctx.allocateFloatLocalArray(2 * 2 * TILE_ROWS);
            float[] sW = ctx.allocateFloatLocalArray(2 * 256);
            float[] sM = ctx.allocateFloatLocalArray(2 * 256);
            int[] ones = ctx.allocateIntLocalArray(64);
            if (tid < 64) {
                ones[tid] = 0x01010101;
            }

            float[] acc = new float[SUB_TILES * 8];
            for (int i = 0; i < SUB_TILES * 8; i++) {
                acc[i] = 0.0f;
            }
            int rowInWarp = lane >> 2;
            int colInWarp = (lane & 3) << 1;
            int activeSub = (rows + 15) >> 4;

            stageA(ctx, aTile, sA, h8, dH, tiles, 0, rowStart, rows, 0, 0, hiddenDim, tid);
            stageBQ4_K(bTile, sW, downExperts, firstRow, rowBytes, 0, 0, tid);
            stageMinQ4_K(sM, downExperts, firstRow, rowBytes, 0, 0, tid);
            ctx.asyncCopyCommit();
            ctx.asyncCopyWaitGroup(0);
            ctx.localBarrier();
            byte[] fOnes = ctx.mmaLoadBInt8(ones, 32, 0);

            for (int round = 0; round < rounds; round++) {
                int buf = round & 1;
                int next = 1 - buf;
                if (round + 1 < rounds) {
                    stageA(
                            ctx, aTile, sA, h8, dH, tiles, 0, rowStart, rows, round + 1, next,
                            hiddenDim, tid);
                    ctx.asyncCopyCommit();
                    stageBQ4_K(bTile, sW, downExperts, firstRow, rowBytes, round + 1, next, tid);
                    stageMinQ4_K(sM, downExperts, firstRow, rowBytes, round + 1, next, tid);
                }
                for (int b = 0; b < 2; b++) {
                    for (int j = 0; j < 2; j++) {
                        int bOff = (buf * 2 + b) * B_WORDS * 4 + (warp * 2 + j) * 256;
                        int sCol = buf * 256 + b * 128 + warp * 16 + j * 8 + colInWarp;
                        byte[] fb = ctx.mmaLoadBInt8(bTile, 32, bOff);
                        float w0 = sW[sCol];
                        float w1 = sW[sCol + 1];
                        float m0 = sM[sCol];
                        float m1 = sM[sCol + 1];
                        for (int t = 0; t < SUB_TILES; t++) {
                            if (t < activeSub) {
                                byte[] fa =
                                        ctx.mmaLoadAInt8(
                                                aTile, 32, (buf * 2 + b) * A_WORDS * 4 + t * 512);
                                int sRow = buf * 2 * TILE_ROWS + b * TILE_ROWS + t * 16 + rowInWarp;
                                float dA0 = sA[sRow];
                                float dA1 = sA[sRow + 8];
                                int[] d =
                                        ctx.mmaInt8(
                                                fa, fb, ctx.mmaFragmentInt(0), MMAShape.M16N8K32);
                                int[] ds =
                                        ctx.mmaInt8(
                                                fa,
                                                fOnes,
                                                ctx.mmaFragmentInt(0),
                                                MMAShape.M16N8K32);
                                int o = t * 8 + j * 4;
                                acc[o] += dA0 * ((float) d[0] * w0 + (float) ds[0] * m0);
                                acc[o + 1] += dA0 * ((float) d[1] * w1 + (float) ds[1] * m1);
                                acc[o + 2] += dA1 * ((float) d[2] * w0 + (float) ds[2] * m0);
                                acc[o + 3] += dA1 * ((float) d[3] * w1 + (float) ds[3] * m1);
                            }
                        }
                    }
                }
                if (round + 1 < rounds) {
                    ctx.asyncCopyWaitGroup(0);
                }
                ctx.localBarrier();
            }

            for (int t = 0; t < SUB_TILES; t++) {
                for (int j = 0; j < 2; j++) {
                    int col = blockCol + warp * 16 + j * 8 + colInWarp;
                    for (int e = 0; e < 4; e++) {
                        int row = t * 16 + rowInWarp + 8 * (e >> 1);
                        if (row < rows) {
                            out.set((rowStart + row) * dim + col + (e & 1), acc[t * 8 + j * 4 + e]);
                        }
                    }
                }
            }
        }
    }

    /**
     * Quants {@code 2 kRow} and {@code 2 kRow + 1} of 32-block {@code blk} of the Q5_K row at byte
     * {@code rowOffset}, as two int8 lanes of a 16-bit half-word.
     */
    private static int pairQ5_K(ByteArray w, int rowOffset, int blk, int kRow) {
        int sub = blk & 7;
        int superOffset = rowOffset + (blk >> 3) * 176;
        int h = halfBits(w, superOffset + 48 + (sub >> 1) * 32 + (kRow << 1));
        int high = halfBits(w, superOffset + 16 + (kRow << 1));
        int shift = (sub & 1) << 2;
        int v0 = ((h >> shift) & 0xF) | (((high >> sub) & 1) << 4);
        int v1 = ((h >> (8 + shift)) & 0xF) | (((high >> (8 + sub)) & 1) << 4);
        return v0 | (v1 << 8);
    }

    /** The scale of 32-block {@code blk} of the Q5_K row at byte {@code rowOffset}. */
    private static float scaleQ5_K(ByteArray w, int rowOffset, int blk) {
        int superOffset = rowOffset + (blk >> 3) * 176;
        int packed = TransformerComputeKernelsQ4_K.scaleAndMin(w, superOffset + 4, blk & 7);
        return w.getHalfFloat(superOffset).getFloat32() * (packed >> 8);
    }

    /** What 32-block {@code blk} of the Q5_K row at byte {@code rowOffset} adds per unit of x. */
    private static float minQ5_K(ByteArray w, int rowOffset, int blk) {
        int superOffset = rowOffset + (blk >> 3) * 176;
        int packed = TransformerComputeKernelsQ4_K.scaleAndMin(w, superOffset + 4, blk & 7);
        return -w.getHalfFloat(superOffset + 2).getFloat32() * (packed & 0xFF);
    }

    /**
     * Stages round {@code round}'s {@link #minQ5_K} for the 128 columns from {@code firstRow} into
     * {@code sM}, beside the scales {@link #stageBQ5_K} stages into {@code sW} and at the same
     * index, so the MMA loop reads both from shared memory. Read from the weights in the loop, the
     * minima's loads were the down GEMM's largest stall.
     */
    private static void stageMinQ5_K(
            float[] sM, ByteArray w, int firstRow, int rowBytes, int round, int buf, int tid) {
        int b = tid >> 7;
        int col = tid & 127;
        sM[buf * 256 + b * 128 + col] = minQ5_K(w, (firstRow + col) * rowBytes, round * 2 + b);
    }

    /**
     * {@link #stageB} for Q5_K weights: the same tile, each word the int8 quants of two columns at
     * one pair of k, decoded from Q5_K blocks.
     */
    private static void stageBQ5_K(
            int[] bTile,
            float[] sW,
            ByteArray w,
            int firstRow,
            int rowBytes,
            int round,
            int buf,
            int tid) {
        int kRow = tid & 15;
        int colPair = (tid >> 4) & 15;
        int slot = ((colPair >> 2) << 6) + (kRow << 2) + (colPair & 3);
        int row = firstRow + (colPair << 1);
        int dst = buf * 2 * B_WORDS + slot;
        for (int s = 0; s < 8; s++) {
            int blk = round * 2 + (s >> 2);
            int rowOffset = (row + (s & 3) * 32) * rowBytes;
            bTile[dst + (s >> 2) * B_WORDS + (s & 3) * 256] =
                    pairQ5_K(w, rowOffset, blk, kRow)
                            | (pairQ5_K(w, rowOffset + rowBytes, blk, kRow) << 16);
        }
        int b = tid >> 7;
        int col = tid & 127;
        sW[buf * 256 + b * 128 + col] = scaleQ5_K(w, (firstRow + col) * rowBytes, round * 2 + b);
    }

    /** {@link #groupedGateUpQ8_0} over stacked Q5_K experts. */
    public static void groupedGateUpQ5_K(
            KernelContext ctx,
            ByteArray a8,
            FloatArray dA,
            IntArray sortedToken,
            IntArray tiles,
            ByteArray gateExperts,
            ByteArray upExperts,
            FloatArray hidden,
            int dim,
            int hiddenDim) {
        int tid = ctx.localIdx;
        int tile = ctx.groupIdy;
        int blockCol = TILE_COLS * ctx.groupIdx;
        if (tile < tiles.get(0) && blockCol < hiddenDim) {
            int expert = tiles.get(1 + 3 * tile);
            int rowStart = tiles.get(2 + 3 * tile);
            int rows = tiles.get(3 + 3 * tile);
            int warp = tid >> 5;
            int lane = tid & 31;
            int rounds = dim / (2 * QK);
            int rowBytes = (dim / 256) * 176;
            int firstRow = expert * hiddenDim + blockCol;

            int[] aTile = ctx.allocateIntLocalArray(2 * 2 * A_WORDS);
            int[] gTile = ctx.allocateIntLocalArray(2 * 2 * B_WORDS);
            int[] uTile = ctx.allocateIntLocalArray(2 * 2 * B_WORDS);
            float[] sA = ctx.allocateFloatLocalArray(2 * 2 * TILE_ROWS);
            float[] sG = ctx.allocateFloatLocalArray(2 * 256);
            float[] sU = ctx.allocateFloatLocalArray(2 * 256);
            // The minima of one round only: double-buffered beside the scales they would take the
            // two tiles past 48 KB of shared memory. Each thread loads its next round's pair while
            // the round runs and stores it once the round's last read is behind a barrier.
            float[] sGm = ctx.allocateFloatLocalArray(256);
            float[] sUm = ctx.allocateFloatLocalArray(256);
            int minRow = (firstRow + (tid & 127)) * rowBytes;
            int minB = tid >> 7;
            int[] ones = ctx.allocateIntLocalArray(64);
            if (tid < 64) {
                ones[tid] = 0x01010101;
            }

            float[] gate = new float[SUB_TILES * 8];
            float[] up = new float[SUB_TILES * 8];
            for (int i = 0; i < SUB_TILES * 8; i++) {
                gate[i] = 0.0f;
                up[i] = 0.0f;
            }
            int rowInWarp = lane >> 2;
            int colInWarp = (lane & 3) << 1;
            int activeSub = (rows + 15) >> 4;

            stageA(ctx, aTile, sA, a8, dA, sortedToken, 1, rowStart, rows, 0, 0, dim, tid);
            stageBQ5_K(gTile, sG, gateExperts, firstRow, rowBytes, 0, 0, tid);
            stageBQ5_K(uTile, sU, upExperts, firstRow, rowBytes, 0, 0, tid);
            sGm[tid] = minQ5_K(gateExperts, minRow, minB);
            sUm[tid] = minQ5_K(upExperts, minRow, minB);
            ctx.asyncCopyCommit();
            ctx.asyncCopyWaitGroup(0);
            ctx.localBarrier();
            byte[] fOnes = ctx.mmaLoadBInt8(ones, 32, 0);

            for (int round = 0; round < rounds; round++) {
                int buf = round & 1;
                int next = 1 - buf;
                float nextGm = 0.0f;
                float nextUm = 0.0f;
                if (round + 1 < rounds) {
                    stageA(
                            ctx,
                            aTile,
                            sA,
                            a8,
                            dA,
                            sortedToken,
                            1,
                            rowStart,
                            rows,
                            round + 1,
                            next,
                            dim,
                            tid);
                    ctx.asyncCopyCommit();
                    stageBQ5_K(gTile, sG, gateExperts, firstRow, rowBytes, round + 1, next, tid);
                    stageBQ5_K(uTile, sU, upExperts, firstRow, rowBytes, round + 1, next, tid);
                    nextGm = minQ5_K(gateExperts, minRow, (round + 1) * 2 + minB);
                    nextUm = minQ5_K(upExperts, minRow, (round + 1) * 2 + minB);
                }
                for (int b = 0; b < 2; b++) {
                    int bOff = (buf * 2 + b) * B_WORDS * 4 + warp * 2 * 256;
                    int mCol = b * 128 + warp * 16 + colInWarp;
                    int sCol = buf * 256 + mCol;
                    byte[] fg0 = ctx.mmaLoadBInt8(gTile, 32, bOff);
                    byte[] fu0 = ctx.mmaLoadBInt8(uTile, 32, bOff);
                    byte[] fg1 = ctx.mmaLoadBInt8(gTile, 32, bOff + 256);
                    byte[] fu1 = ctx.mmaLoadBInt8(uTile, 32, bOff + 256);
                    float g00 = sG[sCol];
                    float g01 = sG[sCol + 1];
                    float g10 = sG[sCol + 8];
                    float g11 = sG[sCol + 9];
                    float u00 = sU[sCol];
                    float u01 = sU[sCol + 1];
                    float u10 = sU[sCol + 8];
                    float u11 = sU[sCol + 9];
                    float gm00 = sGm[mCol];
                    float gm01 = sGm[mCol + 1];
                    float gm10 = sGm[mCol + 8];
                    float gm11 = sGm[mCol + 9];
                    float um00 = sUm[mCol];
                    float um01 = sUm[mCol + 1];
                    float um10 = sUm[mCol + 8];
                    float um11 = sUm[mCol + 9];
                    for (int t = 0; t < SUB_TILES; t++) {
                        if (t < activeSub) {
                            byte[] fa =
                                    ctx.mmaLoadAInt8(
                                            aTile, 32, (buf * 2 + b) * A_WORDS * 4 + t * 512);
                            int sRow = buf * 2 * TILE_ROWS + b * TILE_ROWS + t * 16 + rowInWarp;
                            float dA0 = sA[sRow];
                            float dA1 = sA[sRow + 8];
                            // Every column of the ones product is the row's quant sum.
                            int[] ds =
                                    ctx.mmaInt8(
                                            fa, fOnes, ctx.mmaFragmentInt(0), MMAShape.M16N8K32);
                            float s0 = dA0 * (float) ds[0];
                            float s1 = dA1 * (float) ds[2];
                            int[] dg0 =
                                    ctx.mmaInt8(fa, fg0, ctx.mmaFragmentInt(0), MMAShape.M16N8K32);
                            int[] du0 =
                                    ctx.mmaInt8(fa, fu0, ctx.mmaFragmentInt(0), MMAShape.M16N8K32);
                            int[] dg1 =
                                    ctx.mmaInt8(fa, fg1, ctx.mmaFragmentInt(0), MMAShape.M16N8K32);
                            int[] du1 =
                                    ctx.mmaInt8(fa, fu1, ctx.mmaFragmentInt(0), MMAShape.M16N8K32);
                            int o = t * 8;
                            gate[o] += dA0 * (float) dg0[0] * g00 + s0 * gm00;
                            gate[o + 1] += dA0 * (float) dg0[1] * g01 + s0 * gm01;
                            gate[o + 2] += dA1 * (float) dg0[2] * g00 + s1 * gm00;
                            gate[o + 3] += dA1 * (float) dg0[3] * g01 + s1 * gm01;
                            gate[o + 4] += dA0 * (float) dg1[0] * g10 + s0 * gm10;
                            gate[o + 5] += dA0 * (float) dg1[1] * g11 + s0 * gm11;
                            gate[o + 6] += dA1 * (float) dg1[2] * g10 + s1 * gm10;
                            gate[o + 7] += dA1 * (float) dg1[3] * g11 + s1 * gm11;
                            up[o] += dA0 * (float) du0[0] * u00 + s0 * um00;
                            up[o + 1] += dA0 * (float) du0[1] * u01 + s0 * um01;
                            up[o + 2] += dA1 * (float) du0[2] * u00 + s1 * um00;
                            up[o + 3] += dA1 * (float) du0[3] * u01 + s1 * um01;
                            up[o + 4] += dA0 * (float) du1[0] * u10 + s0 * um10;
                            up[o + 5] += dA0 * (float) du1[1] * u11 + s0 * um11;
                            up[o + 6] += dA1 * (float) du1[2] * u10 + s1 * um10;
                            up[o + 7] += dA1 * (float) du1[3] * u11 + s1 * um11;
                        }
                    }
                }
                if (round + 1 < rounds) {
                    ctx.asyncCopyWaitGroup(0);
                }
                ctx.localBarrier();
                if (round + 1 < rounds) {
                    sGm[tid] = nextGm;
                    sUm[tid] = nextUm;
                    ctx.localBarrier();
                }
            }

            for (int t = 0; t < SUB_TILES; t++) {
                for (int j = 0; j < 2; j++) {
                    int col = blockCol + warp * 16 + j * 8 + colInWarp;
                    for (int e = 0; e < 4; e++) {
                        int row = t * 16 + rowInWarp + 8 * (e >> 1);
                        if (row < rows) {
                            float g = gate[t * 8 + j * 4 + e];
                            hidden.set(
                                    (rowStart + row) * hiddenDim + col + (e & 1),
                                    g / (1.0f + TornadoMath.exp(-g)) * up[t * 8 + j * 4 + e]);
                        }
                    }
                }
            }
        }
    }

    /** {@link #groupedDownQ8_0} over stacked Q5_K experts. */
    public static void groupedDownQ5_K(
            KernelContext ctx,
            ByteArray h8,
            FloatArray dH,
            IntArray tiles,
            ByteArray downExperts,
            FloatArray out,
            int dim,
            int hiddenDim) {
        int tid = ctx.localIdx;
        int tile = ctx.groupIdy;
        int blockCol = TILE_COLS * ctx.groupIdx;
        if (tile < tiles.get(0) && blockCol < dim) {
            int expert = tiles.get(1 + 3 * tile);
            int rowStart = tiles.get(2 + 3 * tile);
            int rows = tiles.get(3 + 3 * tile);
            int warp = tid >> 5;
            int lane = tid & 31;
            int rounds = hiddenDim / (2 * QK);
            int rowBytes = (hiddenDim / 256) * 176;
            int firstRow = expert * dim + blockCol;

            int[] aTile = ctx.allocateIntLocalArray(2 * 2 * A_WORDS);
            int[] bTile = ctx.allocateIntLocalArray(2 * 2 * B_WORDS);
            float[] sA = ctx.allocateFloatLocalArray(2 * 2 * TILE_ROWS);
            float[] sW = ctx.allocateFloatLocalArray(2 * 256);
            float[] sM = ctx.allocateFloatLocalArray(2 * 256);
            int[] ones = ctx.allocateIntLocalArray(64);
            if (tid < 64) {
                ones[tid] = 0x01010101;
            }

            float[] acc = new float[SUB_TILES * 8];
            for (int i = 0; i < SUB_TILES * 8; i++) {
                acc[i] = 0.0f;
            }
            int rowInWarp = lane >> 2;
            int colInWarp = (lane & 3) << 1;
            int activeSub = (rows + 15) >> 4;

            stageA(ctx, aTile, sA, h8, dH, tiles, 0, rowStart, rows, 0, 0, hiddenDim, tid);
            stageBQ5_K(bTile, sW, downExperts, firstRow, rowBytes, 0, 0, tid);
            stageMinQ5_K(sM, downExperts, firstRow, rowBytes, 0, 0, tid);
            ctx.asyncCopyCommit();
            ctx.asyncCopyWaitGroup(0);
            ctx.localBarrier();
            byte[] fOnes = ctx.mmaLoadBInt8(ones, 32, 0);

            for (int round = 0; round < rounds; round++) {
                int buf = round & 1;
                int next = 1 - buf;
                if (round + 1 < rounds) {
                    stageA(
                            ctx, aTile, sA, h8, dH, tiles, 0, rowStart, rows, round + 1, next,
                            hiddenDim, tid);
                    ctx.asyncCopyCommit();
                    stageBQ5_K(bTile, sW, downExperts, firstRow, rowBytes, round + 1, next, tid);
                    stageMinQ5_K(sM, downExperts, firstRow, rowBytes, round + 1, next, tid);
                }
                for (int b = 0; b < 2; b++) {
                    for (int j = 0; j < 2; j++) {
                        int bOff = (buf * 2 + b) * B_WORDS * 4 + (warp * 2 + j) * 256;
                        int sCol = buf * 256 + b * 128 + warp * 16 + j * 8 + colInWarp;
                        byte[] fb = ctx.mmaLoadBInt8(bTile, 32, bOff);
                        float w0 = sW[sCol];
                        float w1 = sW[sCol + 1];
                        float m0 = sM[sCol];
                        float m1 = sM[sCol + 1];
                        for (int t = 0; t < SUB_TILES; t++) {
                            if (t < activeSub) {
                                byte[] fa =
                                        ctx.mmaLoadAInt8(
                                                aTile, 32, (buf * 2 + b) * A_WORDS * 4 + t * 512);
                                int sRow = buf * 2 * TILE_ROWS + b * TILE_ROWS + t * 16 + rowInWarp;
                                float dA0 = sA[sRow];
                                float dA1 = sA[sRow + 8];
                                int[] d =
                                        ctx.mmaInt8(
                                                fa, fb, ctx.mmaFragmentInt(0), MMAShape.M16N8K32);
                                int[] ds =
                                        ctx.mmaInt8(
                                                fa,
                                                fOnes,
                                                ctx.mmaFragmentInt(0),
                                                MMAShape.M16N8K32);
                                int o = t * 8 + j * 4;
                                acc[o] += dA0 * ((float) d[0] * w0 + (float) ds[0] * m0);
                                acc[o + 1] += dA0 * ((float) d[1] * w1 + (float) ds[1] * m1);
                                acc[o + 2] += dA1 * ((float) d[2] * w0 + (float) ds[2] * m0);
                                acc[o + 3] += dA1 * ((float) d[3] * w1 + (float) ds[3] * m1);
                            }
                        }
                    }
                }
                if (round + 1 < rounds) {
                    ctx.asyncCopyWaitGroup(0);
                }
                ctx.localBarrier();
            }

            for (int t = 0; t < SUB_TILES; t++) {
                for (int j = 0; j < 2; j++) {
                    int col = blockCol + warp * 16 + j * 8 + colInWarp;
                    for (int e = 0; e < 4; e++) {
                        int row = t * 16 + rowInWarp + 8 * (e >> 1);
                        if (row < rows) {
                            out.set((rowStart + row) * dim + col + (e & 1), acc[t * 8 + j * 4 + e]);
                        }
                    }
                }
            }
        }
    }

    /**
     * {@link #stageA} for one 32-block a round, the shape of the Q6_K GEMMs: 64 rows of 32 bytes,
     * two words a lane.
     */
    private static void stageA1(
            KernelContext ctx,
            int[] aTile,
            float[] sA,
            ByteArray a8,
            FloatArray dA,
            IntArray sortedToken,
            int gather,
            int rowStart,
            int rows,
            int round,
            int buf,
            int k,
            int tid) {
        int kBlocks = k / QK;
        for (int s = 0; s < 2; s++) {
            int linear = tid + (s << 8);
            int row = (linear >> 3) & 63;
            int quad = linear & 7;
            int sorted = rowStart + (row < rows ? row : 0);
            int source = gather != 0 ? sortedToken.get(sorted) : sorted;
            ctx.asyncCopyToLocal(
                    aTile, buf * A_WORDS + linear, a8, source * k + round * QK + (quad << 2));
        }
        if (tid < TILE_ROWS) {
            int sSorted = rowStart + (tid < rows ? tid : 0);
            int sSource = gather != 0 ? sortedToken.get(sSorted) : sSorted;
            sA[buf * TILE_ROWS + tid] = dA.get(sSource * kBlocks + round);
        }
    }

    /**
     * Quants {@code 2 kRow} and {@code 2 kRow + 1} of 32-block {@code blk} of the Q6_K row at byte
     * {@code rowOffset}, minus 32, as two int8 lanes of a 16-bit half-word.
     */
    private static int pairQ6_K(ByteArray w, int rowOffset, int blk, int kRow) {
        int inSuper = blk & 7;
        int half = inSuper >> 2;
        int group = inSuper & 3;
        int superOffset = rowOffset + (blk >> 3) * 210;
        int low = halfBits(w, superOffset + half * 64 + (group & 1) * 32 + (kRow << 1));
        int high = halfBits(w, superOffset + 128 + half * 32 + (kRow << 1));
        int nibble = (group >> 1) << 2;
        int bits = group << 1;
        int v0 = (((low >> nibble) & 0xF) | (((high >> bits) & 3) << 4)) - 32;
        int v1 = (((low >> (8 + nibble)) & 0xF) | (((high >> (8 + bits)) & 3) << 4)) - 32;
        return (v0 & 0xFF) | ((v1 & 0xFF) << 8);
    }

    /** The scale of sixteen-wide sub-block {@code sub} (0 or 1) of 32-block {@code blk}. */
    private static float scaleQ6_K(ByteArray w, int rowOffset, int blk, int sub) {
        int inSuper = blk & 7;
        int superOffset = rowOffset + (blk >> 3) * 210;
        int index = (inSuper >> 2) * 8 + (inSuper & 3) * 2 + sub;
        return w.getHalfFloat(superOffset + 208).getFloat32() * w.get(superOffset + 192 + index);
    }

    /**
     * One round of a Q6_K weight tile: real 32-block {@code round} staged as two virtual blocks,
     * the first holding its quants at k below 16 and zeros above, the second the rest, each with
     * its own sub-block's scale. One MMA over each is then a sixteen-wide dot product.
     */
    private static void stageBQ6_K(
            int[] bTile,
            float[] sW,
            ByteArray w,
            int firstRow,
            int rowBytes,
            int round,
            int buf,
            int tid) {
        int kRow = tid & 15;
        int colPair = (tid >> 4) & 15;
        int slot = ((colPair >> 2) << 6) + (kRow << 2) + (colPair & 3);
        int row = firstRow + (colPair << 1);
        int dst = buf * 2 * B_WORDS + slot;
        for (int s = 0; s < 8; s++) {
            int virtual = s >> 2;
            int keep = -(1 - ((kRow >> 3) ^ virtual));
            int rowOffset = (row + (s & 3) * 32) * rowBytes;
            bTile[dst + virtual * B_WORDS + (s & 3) * 256] =
                    (pairQ6_K(w, rowOffset, round, kRow)
                                    | (pairQ6_K(w, rowOffset + rowBytes, round, kRow) << 16))
                            & keep;
        }
        int b = tid >> 7;
        int col = tid & 127;
        sW[buf * 256 + b * 128 + col] = scaleQ6_K(w, (firstRow + col) * rowBytes, round, b);
    }

    /**
     * {@link #groupedGateUpQ8_0} over stacked Q6_K experts: one real 32-block of k a round, as two
     * zero-padded virtual blocks ({@link #stageBQ6_K}) against the same activation block.
     */
    public static void groupedGateUpQ6_K(
            KernelContext ctx,
            ByteArray a8,
            FloatArray dA,
            IntArray sortedToken,
            IntArray tiles,
            ByteArray gateExperts,
            ByteArray upExperts,
            FloatArray hidden,
            int dim,
            int hiddenDim) {
        int tid = ctx.localIdx;
        int tile = ctx.groupIdy;
        int blockCol = TILE_COLS * ctx.groupIdx;
        if (tile < tiles.get(0) && blockCol < hiddenDim) {
            int expert = tiles.get(1 + 3 * tile);
            int rowStart = tiles.get(2 + 3 * tile);
            int rows = tiles.get(3 + 3 * tile);
            int warp = tid >> 5;
            int lane = tid & 31;
            int rounds = dim / QK;
            int rowBytes = (dim / 256) * 210;
            int firstRow = expert * hiddenDim + blockCol;

            int[] aTile = ctx.allocateIntLocalArray(2 * A_WORDS);
            int[] gTile = ctx.allocateIntLocalArray(2 * 2 * B_WORDS);
            int[] uTile = ctx.allocateIntLocalArray(2 * 2 * B_WORDS);
            float[] sA = ctx.allocateFloatLocalArray(2 * TILE_ROWS);
            float[] sG = ctx.allocateFloatLocalArray(2 * 256);
            float[] sU = ctx.allocateFloatLocalArray(2 * 256);

            float[] gate = new float[SUB_TILES * 8];
            float[] up = new float[SUB_TILES * 8];
            for (int i = 0; i < SUB_TILES * 8; i++) {
                gate[i] = 0.0f;
                up[i] = 0.0f;
            }
            int rowInWarp = lane >> 2;
            int colInWarp = (lane & 3) << 1;
            int activeSub = (rows + 15) >> 4;

            stageA1(ctx, aTile, sA, a8, dA, sortedToken, 1, rowStart, rows, 0, 0, dim, tid);
            stageBQ6_K(gTile, sG, gateExperts, firstRow, rowBytes, 0, 0, tid);
            stageBQ6_K(uTile, sU, upExperts, firstRow, rowBytes, 0, 0, tid);
            ctx.asyncCopyCommit();
            ctx.asyncCopyWaitGroup(0);
            ctx.localBarrier();

            for (int round = 0; round < rounds; round++) {
                int buf = round & 1;
                int next = 1 - buf;
                if (round + 1 < rounds) {
                    stageA1(
                            ctx,
                            aTile,
                            sA,
                            a8,
                            dA,
                            sortedToken,
                            1,
                            rowStart,
                            rows,
                            round + 1,
                            next,
                            dim,
                            tid);
                    ctx.asyncCopyCommit();
                    stageBQ6_K(gTile, sG, gateExperts, firstRow, rowBytes, round + 1, next, tid);
                    stageBQ6_K(uTile, sU, upExperts, firstRow, rowBytes, round + 1, next, tid);
                }
                for (int b = 0; b < 2; b++) {
                    for (int j = 0; j < 2; j++) {
                        int bOff = (buf * 2 + b) * B_WORDS * 4 + (warp * 2 + j) * 256;
                        int sCol = buf * 256 + b * 128 + warp * 16 + j * 8 + colInWarp;
                        byte[] fg = ctx.mmaLoadBInt8(gTile, 32, bOff);
                        byte[] fu = ctx.mmaLoadBInt8(uTile, 32, bOff);
                        float g0 = sG[sCol];
                        float g1 = sG[sCol + 1];
                        float u0 = sU[sCol];
                        float u1 = sU[sCol + 1];
                        for (int t = 0; t < SUB_TILES; t++) {
                            if (t < activeSub) {
                                byte[] fa =
                                        ctx.mmaLoadAInt8(aTile, 32, buf * A_WORDS * 4 + t * 512);
                                int sRow = buf * TILE_ROWS + t * 16 + rowInWarp;
                                float dA0 = sA[sRow];
                                float dA1 = sA[sRow + 8];
                                int[] dg =
                                        ctx.mmaInt8(
                                                fa, fg, ctx.mmaFragmentInt(0), MMAShape.M16N8K32);
                                int[] du =
                                        ctx.mmaInt8(
                                                fa, fu, ctx.mmaFragmentInt(0), MMAShape.M16N8K32);
                                int o = t * 8 + j * 4;
                                gate[o] += (float) dg[0] * dA0 * g0;
                                gate[o + 1] += (float) dg[1] * dA0 * g1;
                                gate[o + 2] += (float) dg[2] * dA1 * g0;
                                gate[o + 3] += (float) dg[3] * dA1 * g1;
                                up[o] += (float) du[0] * dA0 * u0;
                                up[o + 1] += (float) du[1] * dA0 * u1;
                                up[o + 2] += (float) du[2] * dA1 * u0;
                                up[o + 3] += (float) du[3] * dA1 * u1;
                            }
                        }
                    }
                }
                if (round + 1 < rounds) {
                    ctx.asyncCopyWaitGroup(0);
                }
                ctx.localBarrier();
            }

            for (int t = 0; t < SUB_TILES; t++) {
                for (int j = 0; j < 2; j++) {
                    int col = blockCol + warp * 16 + j * 8 + colInWarp;
                    for (int e = 0; e < 4; e++) {
                        int row = t * 16 + rowInWarp + 8 * (e >> 1);
                        if (row < rows) {
                            float g = gate[t * 8 + j * 4 + e];
                            hidden.set(
                                    (rowStart + row) * hiddenDim + col + (e & 1),
                                    g / (1.0f + TornadoMath.exp(-g)) * up[t * 8 + j * 4 + e]);
                        }
                    }
                }
            }
        }
    }

    /** {@link #groupedDownQ8_0} over stacked Q6_K experts, staged as {@link #groupedGateUpQ6_K}. */
    public static void groupedDownQ6_K(
            KernelContext ctx,
            ByteArray h8,
            FloatArray dH,
            IntArray tiles,
            ByteArray downExperts,
            FloatArray out,
            int dim,
            int hiddenDim) {
        int tid = ctx.localIdx;
        int tile = ctx.groupIdy;
        int blockCol = TILE_COLS * ctx.groupIdx;
        if (tile < tiles.get(0) && blockCol < dim) {
            int expert = tiles.get(1 + 3 * tile);
            int rowStart = tiles.get(2 + 3 * tile);
            int rows = tiles.get(3 + 3 * tile);
            int warp = tid >> 5;
            int lane = tid & 31;
            int rounds = hiddenDim / QK;
            int rowBytes = (hiddenDim / 256) * 210;
            int firstRow = expert * dim + blockCol;

            int[] aTile = ctx.allocateIntLocalArray(2 * A_WORDS);
            int[] bTile = ctx.allocateIntLocalArray(2 * 2 * B_WORDS);
            float[] sA = ctx.allocateFloatLocalArray(2 * TILE_ROWS);
            float[] sW = ctx.allocateFloatLocalArray(2 * 256);

            float[] acc = new float[SUB_TILES * 8];
            for (int i = 0; i < SUB_TILES * 8; i++) {
                acc[i] = 0.0f;
            }
            int rowInWarp = lane >> 2;
            int colInWarp = (lane & 3) << 1;
            int activeSub = (rows + 15) >> 4;

            stageA1(ctx, aTile, sA, h8, dH, tiles, 0, rowStart, rows, 0, 0, hiddenDim, tid);
            stageBQ6_K(bTile, sW, downExperts, firstRow, rowBytes, 0, 0, tid);
            ctx.asyncCopyCommit();
            ctx.asyncCopyWaitGroup(0);
            ctx.localBarrier();

            for (int round = 0; round < rounds; round++) {
                int buf = round & 1;
                int next = 1 - buf;
                if (round + 1 < rounds) {
                    stageA1(
                            ctx, aTile, sA, h8, dH, tiles, 0, rowStart, rows, round + 1, next,
                            hiddenDim, tid);
                    ctx.asyncCopyCommit();
                    stageBQ6_K(bTile, sW, downExperts, firstRow, rowBytes, round + 1, next, tid);
                }
                for (int b = 0; b < 2; b++) {
                    for (int j = 0; j < 2; j++) {
                        int bOff = (buf * 2 + b) * B_WORDS * 4 + (warp * 2 + j) * 256;
                        int sCol = buf * 256 + b * 128 + warp * 16 + j * 8 + colInWarp;
                        byte[] fb = ctx.mmaLoadBInt8(bTile, 32, bOff);
                        float w0 = sW[sCol];
                        float w1 = sW[sCol + 1];
                        for (int t = 0; t < SUB_TILES; t++) {
                            if (t < activeSub) {
                                byte[] fa =
                                        ctx.mmaLoadAInt8(aTile, 32, buf * A_WORDS * 4 + t * 512);
                                int sRow = buf * TILE_ROWS + t * 16 + rowInWarp;
                                float dA0 = sA[sRow];
                                float dA1 = sA[sRow + 8];
                                int[] d =
                                        ctx.mmaInt8(
                                                fa, fb, ctx.mmaFragmentInt(0), MMAShape.M16N8K32);
                                int o = t * 8 + j * 4;
                                acc[o] += (float) d[0] * dA0 * w0;
                                acc[o + 1] += (float) d[1] * dA0 * w1;
                                acc[o + 2] += (float) d[2] * dA1 * w0;
                                acc[o + 3] += (float) d[3] * dA1 * w1;
                            }
                        }
                    }
                }
                if (round + 1 < rounds) {
                    ctx.asyncCopyWaitGroup(0);
                }
                ctx.localBarrier();
            }

            for (int t = 0; t < SUB_TILES; t++) {
                for (int j = 0; j < 2; j++) {
                    int col = blockCol + warp * 16 + j * 8 + colInWarp;
                    for (int e = 0; e < 4; e++) {
                        int row = t * 16 + rowInWarp + 8 * (e >> 1);
                        if (row < rows) {
                            out.set((rowStart + row) * dim + col + (e & 1), acc[t * 8 + j * 4 + e]);
                        }
                    }
                }
            }
        }
    }

    /**
     * {@code residual[t][c] += sum over slots of weight[t][slot] * routed[position(t, slot)][c] +
     * sharedGate[t] * shared[t][c]}, the slots in order, for the active tokens. Worker: {@code
     * batch * dim} lanes, local 256.
     */
    public static void combine(
            KernelContext context,
            FloatArray routed,
            IntArray position,
            FloatArray weights,
            FloatArray shared,
            FloatArray sharedGate,
            FloatArray residual,
            IntArray batchInfo,
            int dim,
            int used) {
        int i = context.globalIdx;
        int token = i / dim;
        if (token < batchInfo.get(1)) {
            int c = i - token * dim;
            float sum = 0.0f;
            for (int slot = 0; slot < used; slot++) {
                int a = token * used + slot;
                sum += weights.get(a) * routed.get(position.get(a) * dim + c);
            }
            sum += sharedGate.get(token) * shared.get(i);
            residual.set(i, residual.get(i) + sum);
        }
    }
}

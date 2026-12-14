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
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;
import uk.ac.manchester.tornado.api.types.matrix.MatrixFragmentA;
import uk.ac.manchester.tornado.api.types.matrix.MatrixFragmentAcc;
import uk.ac.manchester.tornado.api.types.matrix.MatrixFragmentB;
import uk.ac.manchester.tornado.api.types.vectors.Half4;

// @formatter:off
/**
 * Grouped expert GEMMs for a batched mixture-of-experts prefill on matrix fragments ({@link
 * KernelContext#fragmentMultiplyAccumulate}), the device's own matrix instructions in their own
 * register layout, where {@link GroupedExpertMmaKernels} rebuilds the PTX {@code m16n8k16} layout
 * around them. One work-group per expert tile of {@code Qwen35MoeBatchKernels.groupByExpert} (at
 * most 64 rows) and 128 outputs: eight 32-lane fragment groups, each 32 rows by 32 outputs, two by
 * two accumulators, in 32-deep steps over two local-memory stages, as {@link FragmentGemmKernels}
 * steps. Each step is one Q8_0 block per weight row: its codes enter the multiplies as
 * halves, which hold them exactly, and each block's sums are scaled in FP32 by the row's scale.
 */
// @formatter:on
public final class FragmentExpertKernels {

    /** Rows of an expert tile, outputs of a work-group, the depth of a step, local row halves. */
    private static final int TILE_ROWS = 64;

    private static final int TILE_COLS = 128;
    private static final int STEP = 32;
    private static final int ROW_HALVES = STEP + 8;

    /** Halves of one stage of A (64 rows) and of B (128 rows). */
    private static final int A_STAGE = TILE_ROWS * ROW_HALVES;

    private static final int B_STAGE = TILE_COLS * ROW_HALVES;

    /** The fragment edge. */
    private static final int F = 16;

    /** Lanes of a work-group: eight fragment groups of 32. */
    public static final int LOCAL = 256;

    private FragmentExpertKernels() {}

    /** Whether {@link #groupedQ8} takes {@code n} inputs to {@code d} outputs. */
    public static boolean fits(int n, int d) {
        return n % STEP == 0 && d % TILE_COLS == 0;
    }

    /**
     * Work-groups of {@link #groupedQ8} and {@link #groupedMXFP4} over {@code maxTiles} tiles and
     * {@code d} outputs.
     */
    public static int workgroups(int maxTiles, int d) {
        return maxTiles * ((d + TILE_COLS - 1) / TILE_COLS);
    }

    private static void put4(HalfFloat[] tile, int dst, Half4 h) {
        tile[dst] = h.getX();
        tile[dst + 1] = h.getY();
        tile[dst + 2] = h.getZ();
        tile[dst + 3] = h.getW();
    }

    // @formatter:off
    /**
     * The grouped expert GEMM over stacked Q8_0 experts {@code w} ({@code [experts][d][n]}): for
     * tile {@code t} of {@code tiles} ({@code count, (expert, first, rows)...}), output row {@code
     * first + i} ({@code i < rows}) is {@code w[expert] . input16[src]}, {@code src = sortedToken[first
     * + i]} when {@code gather} is 1, {@code first + i} otherwise. Rows of a tile past {@code rows}
     * repeat its last row and are not stored. With {@code accumulate} 1 the products are added to
     * the output rows, else they replace them. Requires {@code n % 32 == 0}; a last work-group
     * past {@code d} reads the last weight row again and stores nothing past it. Worker: {@link
     * #workgroups} work-groups of {@link #LOCAL} lanes.
     */
    // @formatter:on
    public static void groupedQ8(
            KernelContext ctx,
            HalfFloatArray input16,
            FloatArray outputBatch,
            ByteArray w,
            IntArray tiles,
            IntArray sortedToken,
            int gather,
            int n,
            int d,
            int accumulate) {
        int colBlocks = (d + TILE_COLS - 1) / TILE_COLS;
        int tile = ctx.groupIdx / colBlocks;
        if (tile < tiles.get(0)) {
            int tid = ctx.localIdx;
            int blockCol = (ctx.groupIdx - tile * colBlocks) * TILE_COLS;
            int expert = tiles.get(1 + 3 * tile);
            int first = tiles.get(2 + 3 * tile);
            int rows = tiles.get(3 + 3 * tile);
            HalfFloat[] aTile = ctx.allocateHalfFloatLocalArray(2 * A_STAGE);
            HalfFloat[] bTile = ctx.allocateHalfFloatLocalArray(2 * B_STAGE);
            float[] colScale = ctx.allocateFloatLocalArray(2 * TILE_COLS);
            int r0 = tid >> 2;
            int r1 = r0 + 64;
            int chunk = (tid & 3) << 3;
            int local = TornadoMath.min(r0, rows - 1);
            int src = gather != 0 ? sortedToken.get(first + local) : first + local;
            int gA = src * n + chunk;
            int blocksPerRow = n >> 5;
            int wRow = expert * d;
            int blk0 = (wRow + TornadoMath.min(blockCol + r0, d - 1)) * blocksPerRow;
            int blk1 = (wRow + TornadoMath.min(blockCol + r1, d - 1)) * blocksPerRow;
            int s0 = r0 * ROW_HALVES + chunk;
            int s1 = r1 * ROW_HALVES + chunk;
            float sc0 = 0.0f;
            float sc1 = 0.0f;
            int q00 = 0;
            int q01 = 0;
            int q02 = 0;
            int q03 = 0;
            int q04 = 0;
            int q05 = 0;
            int q06 = 0;
            int q07 = 0;
            int q10 = 0;
            int q11 = 0;
            int q12 = 0;
            int q13 = 0;
            int q14 = 0;
            int q15 = 0;
            int q16 = 0;
            int q17 = 0;
            // The first step into stage 0.
            put4(aTile, s0, input16.getHalf4(gA));
            put4(aTile, s0 + 4, input16.getHalf4(gA + 4));
            int o0 = blk0 * 34;
            int o1 = blk1 * 34;
            sc0 = w.getHalfFloat(o0).getFloat32();
            q00 = w.get(o0 + 2 + chunk + 0);
            q01 = w.get(o0 + 2 + chunk + 1);
            q02 = w.get(o0 + 2 + chunk + 2);
            q03 = w.get(o0 + 2 + chunk + 3);
            q04 = w.get(o0 + 2 + chunk + 4);
            q05 = w.get(o0 + 2 + chunk + 5);
            q06 = w.get(o0 + 2 + chunk + 6);
            q07 = w.get(o0 + 2 + chunk + 7);
            sc1 = w.getHalfFloat(o1).getFloat32();
            q10 = w.get(o1 + 2 + chunk + 0);
            q11 = w.get(o1 + 2 + chunk + 1);
            q12 = w.get(o1 + 2 + chunk + 2);
            q13 = w.get(o1 + 2 + chunk + 3);
            q14 = w.get(o1 + 2 + chunk + 4);
            q15 = w.get(o1 + 2 + chunk + 5);
            q16 = w.get(o1 + 2 + chunk + 6);
            q17 = w.get(o1 + 2 + chunk + 7);
            bTile[s0 + 0] = new HalfFloat((float) q00);
            bTile[s0 + 1] = new HalfFloat((float) q01);
            bTile[s0 + 2] = new HalfFloat((float) q02);
            bTile[s0 + 3] = new HalfFloat((float) q03);
            bTile[s0 + 4] = new HalfFloat((float) q04);
            bTile[s0 + 5] = new HalfFloat((float) q05);
            bTile[s0 + 6] = new HalfFloat((float) q06);
            bTile[s0 + 7] = new HalfFloat((float) q07);
            bTile[s1 + 0] = new HalfFloat((float) q10);
            bTile[s1 + 1] = new HalfFloat((float) q11);
            bTile[s1 + 2] = new HalfFloat((float) q12);
            bTile[s1 + 3] = new HalfFloat((float) q13);
            bTile[s1 + 4] = new HalfFloat((float) q14);
            bTile[s1 + 5] = new HalfFloat((float) q15);
            bTile[s1 + 6] = new HalfFloat((float) q16);
            bTile[s1 + 7] = new HalfFloat((float) q17);
            if ((tid & 3) == 0) {
                colScale[r0] = sc0;
                colScale[r1] = sc1;
            }
            ctx.localBarrier();

            int g = ctx.fragmentGroupId();
            int gr = (g >> 2) * 32;
            int gc = (g & 3) * 32;
            MatrixFragmentAcc c00 = ctx.fragmentZero();
            MatrixFragmentAcc c01 = ctx.fragmentZero();
            MatrixFragmentAcc c10 = ctx.fragmentZero();
            MatrixFragmentAcc c11 = ctx.fragmentZero();
            int steps = n / STEP;
            for (int step = 0; step < steps; step++) {
                int stage = step & 1;
                // The next step's operands, in registers while this step multiplies. The last step
                // loads its own again and stores them into a stage nothing reads afterwards.
                int nextStep = TornadoMath.min(step + 1, steps - 1);
                int kOff = nextStep * STEP;
                Half4 pa0 = input16.getHalf4(gA + kOff);
                Half4 pa1 = input16.getHalf4(gA + kOff + 4);
                o0 = (blk0 + nextStep) * 34;
                o1 = (blk1 + nextStep) * 34;
                sc0 = w.getHalfFloat(o0).getFloat32();
                q00 = w.get(o0 + 2 + chunk + 0);
                q01 = w.get(o0 + 2 + chunk + 1);
                q02 = w.get(o0 + 2 + chunk + 2);
                q03 = w.get(o0 + 2 + chunk + 3);
                q04 = w.get(o0 + 2 + chunk + 4);
                q05 = w.get(o0 + 2 + chunk + 5);
                q06 = w.get(o0 + 2 + chunk + 6);
                q07 = w.get(o0 + 2 + chunk + 7);
                sc1 = w.getHalfFloat(o1).getFloat32();
                q10 = w.get(o1 + 2 + chunk + 0);
                q11 = w.get(o1 + 2 + chunk + 1);
                q12 = w.get(o1 + 2 + chunk + 2);
                q13 = w.get(o1 + 2 + chunk + 3);
                q14 = w.get(o1 + 2 + chunk + 4);
                q15 = w.get(o1 + 2 + chunk + 5);
                q16 = w.get(o1 + 2 + chunk + 6);
                q17 = w.get(o1 + 2 + chunk + 7);
                ctx.schedulingBarrier();
                int aBase = stage * TILE_ROWS;
                int bBase = stage * TILE_COLS;
                MatrixFragmentAcc s00 = ctx.fragmentZero();
                MatrixFragmentAcc s01 = ctx.fragmentZero();
                MatrixFragmentAcc s10 = ctx.fragmentZero();
                MatrixFragmentAcc s11 = ctx.fragmentZero();
                for (int kk = 0; kk < STEP; kk += F) {
                    MatrixFragmentA a0 = ctx.fragmentLoadA(aTile, aBase + gr, kk, ROW_HALVES);
                    MatrixFragmentA a1 = ctx.fragmentLoadA(aTile, aBase + gr + F, kk, ROW_HALVES);
                    MatrixFragmentB b0 = ctx.fragmentLoadBKMajor(bTile, bBase + gc, kk, ROW_HALVES);
                    MatrixFragmentB b1 =
                            ctx.fragmentLoadBKMajor(bTile, bBase + gc + F, kk, ROW_HALVES);
                    s00 = ctx.fragmentMultiplyAccumulate(a0, b0, s00);
                    s01 = ctx.fragmentMultiplyAccumulate(a0, b1, s01);
                    s10 = ctx.fragmentMultiplyAccumulate(a1, b0, s10);
                    s11 = ctx.fragmentMultiplyAccumulate(a1, b1, s11);
                }
                // The block's sums, scaled in FP32 by each column's scale.
                int sBase = stage * TILE_COLS + gc;
                for (int e = 0; e < ctx.fragmentElements(); e++) {
                    float scl0 = colScale[sBase + ctx.fragmentColOf(e)];
                    float scl1 = colScale[sBase + F + ctx.fragmentColOf(e)];
                    c00 = ctx.fragmentSet(c00, e, ctx.fragmentGet(c00, e) + scl0 * ctx.fragmentGet(s00, e));
                    c01 = ctx.fragmentSet(c01, e, ctx.fragmentGet(c01, e) + scl1 * ctx.fragmentGet(s01, e));
                    c10 = ctx.fragmentSet(c10, e, ctx.fragmentGet(c10, e) + scl0 * ctx.fragmentGet(s10, e));
                    c11 = ctx.fragmentSet(c11, e, ctx.fragmentGet(c11, e) + scl1 * ctx.fragmentGet(s11, e));
                }
                // The other stage was last read in the previous step, before its closing barrier.
                int nextA = (1 - stage) * A_STAGE;
                int nextB = (1 - stage) * B_STAGE;
                put4(aTile, nextA + s0, pa0);
                put4(aTile, nextA + s0 + 4, pa1);
                bTile[nextB + s0 + 0] = new HalfFloat((float) q00);
                bTile[nextB + s0 + 1] = new HalfFloat((float) q01);
                bTile[nextB + s0 + 2] = new HalfFloat((float) q02);
                bTile[nextB + s0 + 3] = new HalfFloat((float) q03);
                bTile[nextB + s0 + 4] = new HalfFloat((float) q04);
                bTile[nextB + s0 + 5] = new HalfFloat((float) q05);
                bTile[nextB + s0 + 6] = new HalfFloat((float) q06);
                bTile[nextB + s0 + 7] = new HalfFloat((float) q07);
                bTile[nextB + s1 + 0] = new HalfFloat((float) q10);
                bTile[nextB + s1 + 1] = new HalfFloat((float) q11);
                bTile[nextB + s1 + 2] = new HalfFloat((float) q12);
                bTile[nextB + s1 + 3] = new HalfFloat((float) q13);
                bTile[nextB + s1 + 4] = new HalfFloat((float) q14);
                bTile[nextB + s1 + 5] = new HalfFloat((float) q15);
                bTile[nextB + s1 + 6] = new HalfFloat((float) q16);
                bTile[nextB + s1 + 7] = new HalfFloat((float) q17);
                if ((tid & 3) == 0) {
                    colScale[(1 - stage) * TILE_COLS + r0] = sc0;
                    colScale[(1 - stage) * TILE_COLS + r1] = sc1;
                }
                ctx.localBarrier();
            }
            // Only the tile's own rows: the rows past it belong to the next tile.
            int col = blockCol + gc;
            for (int e = 0; e < ctx.fragmentElements(); e++) {
                int r = gr + ctx.fragmentRowOf(e);
                int c = col + ctx.fragmentColOf(e);
                if (r < rows && c < d) {
                    int i0 = (first + r) * d + c;
                    float p0 = accumulate != 0 ? outputBatch.get(i0) : 0.0f;
                    outputBatch.set(i0, p0 + ctx.fragmentGet(c00, e));
                }
                if (r < rows && c + F < d) {
                    int i0 = (first + r) * d + c + F;
                    float p1 = accumulate != 0 ? outputBatch.get(i0) : 0.0f;
                    outputBatch.set(i0, p1 + ctx.fragmentGet(c01, e));
                }
                if (r + F < rows && c < d) {
                    int i1 = (first + r + F) * d + c;
                    float p2 = accumulate != 0 ? outputBatch.get(i1) : 0.0f;
                    outputBatch.set(i1, p2 + ctx.fragmentGet(c10, e));
                }
                if (r + F < rows && c + F < d) {
                    int i1 = (first + r + F) * d + c + F;
                    float p3 = accumulate != 0 ? outputBatch.get(i1) : 0.0f;
                    outputBatch.set(i1, p3 + ctx.fragmentGet(c11, e));
                }
            }
        }
    }

    /** Byte {@code b} of {@code w} (read as ints). */
    private static int byteAt(IntArray w, int b) {
        return (w.get(b >> 2) >>> ((b & 3) << 3)) & 0xFF;
    }

    /**
     * Four MXFP4 codes into {@code tile} from {@code dst}: the nibbles at bit {@code shift} of the
     * bytes of {@code word}, through {@code lut}, twice their E2M1 values as halves.
     */
    private static void putFp4(HalfFloat[] tile, int dst, HalfFloat[] lut, int word, int shift) {
        tile[dst] = lut[(word >>> shift) & 15];
        tile[dst + 1] = lut[(word >>> (8 + shift)) & 15];
        tile[dst + 2] = lut[(word >>> (16 + shift)) & 15];
        tile[dst + 3] = lut[(word >>> (24 + shift)) & 15];
    }

    // @formatter:off
    /**
     * {@link #groupedQ8} over stacked MXFP4 experts {@code w} ({@code [experts][d][n]} in 17-byte
     * blocks of 32: the E8M0 exponent, then sixteen bytes whose low nibbles are the block's first
     * sixteen codes and high nibbles the rest, read as ints), with each output's bias {@code
     * bias[expert][c]} added. A step is one block per weight row: its codes enter the multiplies
     * as twice their E2M1 values, exactly, and each block's sums are scaled in FP32 by half its
     * scale. With {@code swiglu} 1 an output is gpt-oss's clamped SwiGLU of {@code gate} at the
     * same index and the biased product, else the biased product. Requires {@code n % 32 == 0}.
     * Worker: {@link #workgroups} work-groups of {@link #LOCAL} lanes.
     */
    // @formatter:on
    public static void groupedMXFP4(
            KernelContext ctx,
            HalfFloatArray input16,
            FloatArray outputBatch,
            IntArray w,
            FloatArray bias,
            IntArray tiles,
            IntArray sortedToken,
            int gather,
            int n,
            int d,
            FloatArray gate,
            int swiglu) {
        int colBlocks = (d + TILE_COLS - 1) / TILE_COLS;
        int tile = ctx.groupIdx / colBlocks;
        if (tile < tiles.get(0)) {
            int tid = ctx.localIdx;
            int blockCol = (ctx.groupIdx - tile * colBlocks) * TILE_COLS;
            int expert = tiles.get(1 + 3 * tile);
            int first = tiles.get(2 + 3 * tile);
            int rows = tiles.get(3 + 3 * tile);
            HalfFloat[] aTile = ctx.allocateHalfFloatLocalArray(2 * A_STAGE);
            HalfFloat[] bTile = ctx.allocateHalfFloatLocalArray(2 * B_STAGE);
            float[] colScale = ctx.allocateFloatLocalArray(2 * TILE_COLS);
            // Twice the E2M1 value of each nibble, which halves hold exactly.
            HalfFloat[] lut = ctx.allocateHalfFloatLocalArray(16);
            if (tid < 16) {
                lut[tid] = new HalfFloat(GptOssKernels.fp4(tid));
            }
            ctx.localBarrier();
            int r0 = tid >> 2;
            int r1 = r0 + 64;
            int chunk = (tid & 3) << 3;
            int local = TornadoMath.min(r0, rows - 1);
            int src = gather != 0 ? sortedToken.get(first + local) : first + local;
            int gA = src * n + chunk;
            int blocksPerRow = n >> 5;
            int wRow = expert * d;
            int blk0 = (wRow + TornadoMath.min(blockCol + r0, d - 1)) * blocksPerRow;
            int blk1 = (wRow + TornadoMath.min(blockCol + r1, d - 1)) * blocksPerRow;
            // A lane's eight codes: bytes (chunk & 15) .. + 7 of the block, low nibbles for the
            // block's first sixteen, high ones for the rest.
            int codeByte = 1 + (chunk & 15);
            int shift = chunk < 16 ? 0 : 4;
            int last = w.getSize() - 1;
            int s0 = r0 * ROW_HALVES + chunk;
            int s1 = r1 * ROW_HALVES + chunk;
            // The first step into stage 0.
            put4(aTile, s0, input16.getHalf4(gA));
            put4(aTile, s0 + 4, input16.getHalf4(gA + 4));
            int o0 = blk0 * 17;
            int o1 = blk1 * 17;
            int i0 = (o0 + codeByte) >> 2;
            int i1 = (o1 + codeByte) >> 2;
            int f0 = ((o0 + codeByte) & 3) << 3;
            int f1 = ((o1 + codeByte) & 3) << 3;
            int u0 = w.get(i0);
            int u1 = w.get(i0 + 1);
            int u2 = w.get(TornadoMath.min(i0 + 2, last));
            int v0 = w.get(i1);
            int v1 = w.get(i1 + 1);
            int v2 = w.get(TornadoMath.min(i1 + 2, last));
            int x0 = GptOssKernels.funnel(u0, u1, f0);
            int x1 = GptOssKernels.funnel(u1, u2, f0);
            int y0 = GptOssKernels.funnel(v0, v1, f1);
            int y1 = GptOssKernels.funnel(v1, v2, f1);
            float sc0 = GptOssKernels.e8m0Half(byteAt(w, o0));
            float sc1 = GptOssKernels.e8m0Half(byteAt(w, o1));
            putFp4(bTile, s0, lut, x0, shift);
            putFp4(bTile, s0 + 4, lut, x1, shift);
            putFp4(bTile, s1, lut, y0, shift);
            putFp4(bTile, s1 + 4, lut, y1, shift);
            if ((tid & 3) == 0) {
                colScale[r0] = sc0;
                colScale[r1] = sc1;
            }
            ctx.localBarrier();

            int g = ctx.fragmentGroupId();
            int gr = (g >> 2) * 32;
            int gc = (g & 3) * 32;
            MatrixFragmentAcc c00 = ctx.fragmentZero();
            MatrixFragmentAcc c01 = ctx.fragmentZero();
            MatrixFragmentAcc c10 = ctx.fragmentZero();
            MatrixFragmentAcc c11 = ctx.fragmentZero();
            int steps = n / STEP;
            for (int step = 0; step < steps; step++) {
                int stage = step & 1;
                int nextStep = TornadoMath.min(step + 1, steps - 1);
                int kOff = nextStep * STEP;
                Half4 pa0 = input16.getHalf4(gA + kOff);
                Half4 pa1 = input16.getHalf4(gA + kOff + 4);
                o0 = (blk0 + nextStep) * 17;
                o1 = (blk1 + nextStep) * 17;
                i0 = (o0 + codeByte) >> 2;
                i1 = (o1 + codeByte) >> 2;
                f0 = ((o0 + codeByte) & 3) << 3;
                f1 = ((o1 + codeByte) & 3) << 3;
                u0 = w.get(i0);
                u1 = w.get(i0 + 1);
                u2 = w.get(TornadoMath.min(i0 + 2, last));
                v0 = w.get(i1);
                v1 = w.get(i1 + 1);
                v2 = w.get(TornadoMath.min(i1 + 2, last));
                x0 = GptOssKernels.funnel(u0, u1, f0);
                x1 = GptOssKernels.funnel(u1, u2, f0);
                y0 = GptOssKernels.funnel(v0, v1, f1);
                y1 = GptOssKernels.funnel(v1, v2, f1);
                sc0 = GptOssKernels.e8m0Half(byteAt(w, o0));
                sc1 = GptOssKernels.e8m0Half(byteAt(w, o1));
                ctx.schedulingBarrier();
                int aBase = stage * TILE_ROWS;
                int bBase = stage * TILE_COLS;
                MatrixFragmentAcc s00 = ctx.fragmentZero();
                MatrixFragmentAcc s01 = ctx.fragmentZero();
                MatrixFragmentAcc s10 = ctx.fragmentZero();
                MatrixFragmentAcc s11 = ctx.fragmentZero();
                for (int kk = 0; kk < STEP; kk += F) {
                    MatrixFragmentA a0 = ctx.fragmentLoadA(aTile, aBase + gr, kk, ROW_HALVES);
                    MatrixFragmentA a1 = ctx.fragmentLoadA(aTile, aBase + gr + F, kk, ROW_HALVES);
                    MatrixFragmentB b0 = ctx.fragmentLoadBKMajor(bTile, bBase + gc, kk, ROW_HALVES);
                    MatrixFragmentB b1 =
                            ctx.fragmentLoadBKMajor(bTile, bBase + gc + F, kk, ROW_HALVES);
                    s00 = ctx.fragmentMultiplyAccumulate(a0, b0, s00);
                    s01 = ctx.fragmentMultiplyAccumulate(a0, b1, s01);
                    s10 = ctx.fragmentMultiplyAccumulate(a1, b0, s10);
                    s11 = ctx.fragmentMultiplyAccumulate(a1, b1, s11);
                }
                int sBase = stage * TILE_COLS + gc;
                for (int e = 0; e < ctx.fragmentElements(); e++) {
                    float scl0 = colScale[sBase + ctx.fragmentColOf(e)];
                    float scl1 = colScale[sBase + F + ctx.fragmentColOf(e)];
                    c00 = ctx.fragmentSet(c00, e, ctx.fragmentGet(c00, e) + scl0 * ctx.fragmentGet(s00, e));
                    c01 = ctx.fragmentSet(c01, e, ctx.fragmentGet(c01, e) + scl1 * ctx.fragmentGet(s01, e));
                    c10 = ctx.fragmentSet(c10, e, ctx.fragmentGet(c10, e) + scl0 * ctx.fragmentGet(s10, e));
                    c11 = ctx.fragmentSet(c11, e, ctx.fragmentGet(c11, e) + scl1 * ctx.fragmentGet(s11, e));
                }
                int nextA = (1 - stage) * A_STAGE;
                int nextB = (1 - stage) * B_STAGE;
                put4(aTile, nextA + s0, pa0);
                put4(aTile, nextA + s0 + 4, pa1);
                putFp4(bTile, nextB + s0, lut, x0, shift);
                putFp4(bTile, nextB + s0 + 4, lut, x1, shift);
                putFp4(bTile, nextB + s1, lut, y0, shift);
                putFp4(bTile, nextB + s1 + 4, lut, y1, shift);
                if ((tid & 3) == 0) {
                    colScale[(1 - stage) * TILE_COLS + r0] = sc0;
                    colScale[(1 - stage) * TILE_COLS + r1] = sc1;
                }
                ctx.localBarrier();
            }
            int col = blockCol + gc;
            for (int e = 0; e < ctx.fragmentElements(); e++) {
                int r = gr + ctx.fragmentRowOf(e);
                int c = col + ctx.fragmentColOf(e);
                if (r < rows && c < d) {
                    storeMx(outputBatch, gate, swiglu, (first + r) * d + c,
                            ctx.fragmentGet(c00, e) + bias.get(wRow + c));
                }
                if (r < rows && c + F < d) {
                    storeMx(outputBatch, gate, swiglu, (first + r) * d + c + F,
                            ctx.fragmentGet(c01, e) + bias.get(wRow + c + F));
                }
                if (r + F < rows && c < d) {
                    storeMx(outputBatch, gate, swiglu, (first + r + F) * d + c,
                            ctx.fragmentGet(c10, e) + bias.get(wRow + c));
                }
                if (r + F < rows && c + F < d) {
                    storeMx(outputBatch, gate, swiglu, (first + r + F) * d + c + F,
                            ctx.fragmentGet(c11, e) + bias.get(wRow + c + F));
                }
            }
        }
    }

    /** {@code v}, or with {@code swiglu} 1 the SwiGLU of {@code gate[i]} and {@code v}, at {@code i}. */
    private static void storeMx(FloatArray out, FloatArray gate, int swiglu, int i, float v) {
        out.set(i, swiglu != 0 ? GptOssKernels.swiglu(gate.get(i), v) : v);
    }
}

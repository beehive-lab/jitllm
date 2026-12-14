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
 * The batched-prefill GEMM on matrix fragments ({@link KernelContext#fragmentMultiplyAccumulate}):
 * the device's own matrix instructions in their own register layout, where the {@code mma} kernels
 * of {@link TransformerBatchPrefillKernels} rebuild the PTX {@code m16n8k16} layout around them. On
 * RDNA 4 that rebuild costs dozens of lane shuffles per instruction.
 *
 * <p>A work-group of eight 32-lane fragment groups computes a 128 x 128 tile of the output, each
 * group a 64 x 32 sub-tile, four by two accumulators, in 32-deep steps over two local-memory
 * stages. Each step loads the next step's 128 x 32 tiles of A and B from global memory into
 * registers first, multiplies the current stage, then stores the registers into the other stage:
 * one barrier per step. HIP has no asynchronous copy into local memory, so a copy issued straight
 * into the next stage waits out the load before the multiplies start; the registers carry it over
 * them instead. A {@link KernelContext#schedulingBarrier} after the loads keeps the device compiler
 * from sinking them back next to their stores. Local rows are 40 halves, so that the fragment loads
 * of a group do not meet in the same banks.
 */
// @formatter:on
public final class FragmentGemmKernels {

    /** The output tile of a work-group, the depth of a step, and the local row in halves. */
    private static final int TILE = 128;

    private static final int STEP = 32;
    private static final int ROW_HALVES = STEP + 8;

    /** Halves of one stage of one operand: a 128-row tile. */
    private static final int STAGE = TILE * ROW_HALVES;

    /** The fragment edge. */
    private static final int F = 16;

    /** Lanes of a work-group: eight fragment groups of 32. */
    public static final int LOCAL = 256;

    private FragmentGemmKernels() {}

    // @formatter:off
    /**
     * {@code C[z][row][cOffset + col] = A[row][kz] . B[col][kz]}: A {@code [M][K]} and B {@code
     * [N][K]} row-major FP16, {@code C} FP32 with rows {@code ldc} apart, over the {@code z}-th of
     * {@code slices} equal parts of the depth (partial products for {@link
     * Gemma4BatchPrefillKernels#splitKReduce} when {@code slices > 1}, rows {@code M} apart per
     * slice). Requires {@code M % 128 == 0}, {@code N % 128 == 0}, {@code (K / slices) % 32 == 0}
     * and a fragment group of 32 lanes. Worker: {@code WorkerGrid3D((M/128)*256, N/128, slices)},
     * local (256,1,1).
     */
    // @formatter:on
    public static void gemm(
            KernelContext ctx,
            HalfFloatArray A,
            HalfFloatArray B,
            FloatArray C,
            int M,
            int N,
            int K,
            int slices,
            int ldc,
            int cOffset) {
        int blockRow = TILE * ctx.groupIdx;
        int blockCol = TILE * ctx.groupIdy;
        if (blockRow < M && blockCol < N) {
            int tid = ctx.localIdx;
            HalfFloat[] aTile = ctx.allocateHalfFloatLocalArray(2 * STAGE);
            HalfFloat[] bTile = ctx.allocateHalfFloatLocalArray(2 * STAGE);
            // Each lane moves eight halves of each operand per step from rows r and r + 64.
            int r0 = tid >> 2;
            int r1 = r0 + 64;
            int chunk = (tid & 3) << 3;
            int kSlice = K / slices;
            int kBase = ctx.groupIdz * kSlice;
            int gA0 = (blockRow + r0) * K + kBase + chunk;
            int gA1 = (blockRow + r1) * K + kBase + chunk;
            int gB0 = (blockCol + r0) * K + kBase + chunk;
            int gB1 = (blockCol + r1) * K + kBase + chunk;
            int s0 = r0 * ROW_HALVES + chunk;
            int s1 = r1 * ROW_HALVES + chunk;
            // The first step into stage 0.
            copy8(aTile, s0, A, gA0);
            copy8(aTile, s1, A, gA1);
            copy8(bTile, s0, B, gB0);
            copy8(bTile, s1, B, gB1);
            ctx.localBarrier();

            int g = ctx.fragmentGroupId();
            int gr = (g >> 2) * 64;
            int gc = (g & 3) * 32;
            MatrixFragmentAcc c00 = ctx.fragmentZero();
            MatrixFragmentAcc c01 = ctx.fragmentZero();
            MatrixFragmentAcc c10 = ctx.fragmentZero();
            MatrixFragmentAcc c11 = ctx.fragmentZero();
            MatrixFragmentAcc c20 = ctx.fragmentZero();
            MatrixFragmentAcc c21 = ctx.fragmentZero();
            MatrixFragmentAcc c30 = ctx.fragmentZero();
            MatrixFragmentAcc c31 = ctx.fragmentZero();
            int steps = kSlice / STEP;
            for (int step = 0; step < steps; step++) {
                int stage = step & 1;
                // The next step's operands, in registers while this step multiplies. The last step
                // loads its own again and stores them into a stage nothing reads afterwards.
                int kOff = TornadoMath.min(step + 1, steps - 1) * STEP;
                Half4 pa0 = A.getHalf4(gA0 + kOff);
                Half4 pa1 = A.getHalf4(gA0 + kOff + 4);
                Half4 pa2 = A.getHalf4(gA1 + kOff);
                Half4 pa3 = A.getHalf4(gA1 + kOff + 4);
                Half4 pb0 = B.getHalf4(gB0 + kOff);
                Half4 pb1 = B.getHalf4(gB0 + kOff + 4);
                Half4 pb2 = B.getHalf4(gB1 + kOff);
                Half4 pb3 = B.getHalf4(gB1 + kOff + 4);
                ctx.schedulingBarrier();
                int base = stage * TILE;
                for (int kk = 0; kk < STEP; kk += F) {
                    MatrixFragmentA a0 = ctx.fragmentLoadA(aTile, base + gr, kk, ROW_HALVES);
                    MatrixFragmentA a1 = ctx.fragmentLoadA(aTile, base + gr + F, kk, ROW_HALVES);
                    MatrixFragmentA a2 =
                            ctx.fragmentLoadA(aTile, base + gr + 2 * F, kk, ROW_HALVES);
                    MatrixFragmentA a3 =
                            ctx.fragmentLoadA(aTile, base + gr + 3 * F, kk, ROW_HALVES);
                    MatrixFragmentB b0 = ctx.fragmentLoadBKMajor(bTile, base + gc, kk, ROW_HALVES);
                    MatrixFragmentB b1 =
                            ctx.fragmentLoadBKMajor(bTile, base + gc + F, kk, ROW_HALVES);
                    c00 = ctx.fragmentMultiplyAccumulate(a0, b0, c00);
                    c01 = ctx.fragmentMultiplyAccumulate(a0, b1, c01);
                    c10 = ctx.fragmentMultiplyAccumulate(a1, b0, c10);
                    c11 = ctx.fragmentMultiplyAccumulate(a1, b1, c11);
                    c20 = ctx.fragmentMultiplyAccumulate(a2, b0, c20);
                    c21 = ctx.fragmentMultiplyAccumulate(a2, b1, c21);
                    c30 = ctx.fragmentMultiplyAccumulate(a3, b0, c30);
                    c31 = ctx.fragmentMultiplyAccumulate(a3, b1, c31);
                }
                // The other stage was last read in the previous step, before its closing barrier.
                int next = (1 - stage) * STAGE;
                put4(aTile, next + s0, pa0);
                put4(aTile, next + s0 + 4, pa1);
                put4(aTile, next + s1, pa2);
                put4(aTile, next + s1 + 4, pa3);
                put4(bTile, next + s0, pb0);
                put4(bTile, next + s0 + 4, pb1);
                put4(bTile, next + s1, pb2);
                put4(bTile, next + s1 + 4, pb3);
                ctx.localBarrier();
            }
            int row = ctx.groupIdz * M + blockRow + gr;
            int col = cOffset + blockCol + gc;
            ctx.fragmentStore(c00, C, row, col, ldc);
            ctx.fragmentStore(c01, C, row, col + F, ldc);
            ctx.fragmentStore(c10, C, row + F, col, ldc);
            ctx.fragmentStore(c11, C, row + F, col + F, ldc);
            ctx.fragmentStore(c20, C, row + 2 * F, col, ldc);
            ctx.fragmentStore(c21, C, row + 2 * F, col + F, ldc);
            ctx.fragmentStore(c30, C, row + 3 * F, col, ldc);
            ctx.fragmentStore(c31, C, row + 3 * F, col + F, ldc);
        }
    }

    // @formatter:off
    /**
     * {@link #gemm} with B as Q8_0 weights decoded in the kernel: B's rows are the rows of up to
     * three Q8_0 tensors stacked, {@code B0}'s first {@code n0}, then {@code B1}'s {@code n1},
     * then {@code B2}'s (pass the same tensor again for unused ones). Each 32-deep step is one Q8_0
     * block of each row: a lane loads its eight codes and the block's scale into registers with the
     * next step's A, and after the multiplies writes {@code fp16(scale * code)} into the other
     * stage, the half {@link TransformerBatchPrefillKernels#dequantizeQ8_0ToFP16} writes, so the
     * product is bit-identical to decoding the weights first and multiplying with {@link #gemm},
     * while reading 34 bytes per 32 weights rather than 64. Requires {@link #gemm}'s shapes, and
     * {@code n0} and {@code n1} multiples of 128 so that a tile's rows come from one tensor.
     * Worker: {@link #gemm}'s.
     */
    // @formatter:on
    public static void gemmQ8(
            KernelContext ctx,
            HalfFloatArray A,
            ByteArray B0,
            ByteArray B1,
            ByteArray B2,
            int n0,
            int n1,
            FloatArray C,
            int M,
            int N,
            int K,
            int slices,
            int ldc,
            int cOffset) {
        int blockRow = TILE * ctx.groupIdx;
        int blockCol = TILE * ctx.groupIdy;
        if (blockRow < M && blockCol < N) {
            int tid = ctx.localIdx;
            HalfFloat[] aTile = ctx.allocateHalfFloatLocalArray(2 * STAGE);
            HalfFloat[] bTile = ctx.allocateHalfFloatLocalArray(2 * STAGE);
            int r0 = tid >> 2;
            int r1 = r0 + 64;
            int chunk = (tid & 3) << 3;
            int kSlice = K / slices;
            int kBase = ctx.groupIdz * kSlice;
            int gA0 = (blockRow + r0) * K + kBase + chunk;
            int gA1 = (blockRow + r1) * K + kBase + chunk;
            // The tensor this tile's rows come from, and the tile's first row within it.
            int t = blockCol < n0 ? 0 : (blockCol < n0 + n1 ? 1 : 2);
            int tileRow = blockCol - (t == 0 ? 0 : (t == 1 ? n0 : n0 + n1));
            int blocksPerRow = K >> 5;
            int blk0 = (tileRow + r0) * blocksPerRow + (kBase >> 5);
            int blk1 = (tileRow + r1) * blocksPerRow + (kBase >> 5);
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
            copy8(aTile, s0, A, gA0);
            copy8(aTile, s1, A, gA1);
            int o0 = blk0 * 34;
            int o1 = blk1 * 34;
            if (t == 0) {
                sc0 = B0.getHalfFloat(o0).getFloat32();
                q00 = B0.get(o0 + 2 + chunk + 0);
                q01 = B0.get(o0 + 2 + chunk + 1);
                q02 = B0.get(o0 + 2 + chunk + 2);
                q03 = B0.get(o0 + 2 + chunk + 3);
                q04 = B0.get(o0 + 2 + chunk + 4);
                q05 = B0.get(o0 + 2 + chunk + 5);
                q06 = B0.get(o0 + 2 + chunk + 6);
                q07 = B0.get(o0 + 2 + chunk + 7);
                sc1 = B0.getHalfFloat(o1).getFloat32();
                q10 = B0.get(o1 + 2 + chunk + 0);
                q11 = B0.get(o1 + 2 + chunk + 1);
                q12 = B0.get(o1 + 2 + chunk + 2);
                q13 = B0.get(o1 + 2 + chunk + 3);
                q14 = B0.get(o1 + 2 + chunk + 4);
                q15 = B0.get(o1 + 2 + chunk + 5);
                q16 = B0.get(o1 + 2 + chunk + 6);
                q17 = B0.get(o1 + 2 + chunk + 7);
            } else if (t == 1) {
                sc0 = B1.getHalfFloat(o0).getFloat32();
                q00 = B1.get(o0 + 2 + chunk + 0);
                q01 = B1.get(o0 + 2 + chunk + 1);
                q02 = B1.get(o0 + 2 + chunk + 2);
                q03 = B1.get(o0 + 2 + chunk + 3);
                q04 = B1.get(o0 + 2 + chunk + 4);
                q05 = B1.get(o0 + 2 + chunk + 5);
                q06 = B1.get(o0 + 2 + chunk + 6);
                q07 = B1.get(o0 + 2 + chunk + 7);
                sc1 = B1.getHalfFloat(o1).getFloat32();
                q10 = B1.get(o1 + 2 + chunk + 0);
                q11 = B1.get(o1 + 2 + chunk + 1);
                q12 = B1.get(o1 + 2 + chunk + 2);
                q13 = B1.get(o1 + 2 + chunk + 3);
                q14 = B1.get(o1 + 2 + chunk + 4);
                q15 = B1.get(o1 + 2 + chunk + 5);
                q16 = B1.get(o1 + 2 + chunk + 6);
                q17 = B1.get(o1 + 2 + chunk + 7);
            } else {
                sc0 = B2.getHalfFloat(o0).getFloat32();
                q00 = B2.get(o0 + 2 + chunk + 0);
                q01 = B2.get(o0 + 2 + chunk + 1);
                q02 = B2.get(o0 + 2 + chunk + 2);
                q03 = B2.get(o0 + 2 + chunk + 3);
                q04 = B2.get(o0 + 2 + chunk + 4);
                q05 = B2.get(o0 + 2 + chunk + 5);
                q06 = B2.get(o0 + 2 + chunk + 6);
                q07 = B2.get(o0 + 2 + chunk + 7);
                sc1 = B2.getHalfFloat(o1).getFloat32();
                q10 = B2.get(o1 + 2 + chunk + 0);
                q11 = B2.get(o1 + 2 + chunk + 1);
                q12 = B2.get(o1 + 2 + chunk + 2);
                q13 = B2.get(o1 + 2 + chunk + 3);
                q14 = B2.get(o1 + 2 + chunk + 4);
                q15 = B2.get(o1 + 2 + chunk + 5);
                q16 = B2.get(o1 + 2 + chunk + 6);
                q17 = B2.get(o1 + 2 + chunk + 7);
            }
            bTile[s0 + 0] = new HalfFloat(sc0 * q00);
            bTile[s0 + 1] = new HalfFloat(sc0 * q01);
            bTile[s0 + 2] = new HalfFloat(sc0 * q02);
            bTile[s0 + 3] = new HalfFloat(sc0 * q03);
            bTile[s0 + 4] = new HalfFloat(sc0 * q04);
            bTile[s0 + 5] = new HalfFloat(sc0 * q05);
            bTile[s0 + 6] = new HalfFloat(sc0 * q06);
            bTile[s0 + 7] = new HalfFloat(sc0 * q07);
            bTile[s1 + 0] = new HalfFloat(sc1 * q10);
            bTile[s1 + 1] = new HalfFloat(sc1 * q11);
            bTile[s1 + 2] = new HalfFloat(sc1 * q12);
            bTile[s1 + 3] = new HalfFloat(sc1 * q13);
            bTile[s1 + 4] = new HalfFloat(sc1 * q14);
            bTile[s1 + 5] = new HalfFloat(sc1 * q15);
            bTile[s1 + 6] = new HalfFloat(sc1 * q16);
            bTile[s1 + 7] = new HalfFloat(sc1 * q17);
            ctx.localBarrier();

            int g = ctx.fragmentGroupId();
            int gr = (g >> 2) * 64;
            int gc = (g & 3) * 32;
            MatrixFragmentAcc c00 = ctx.fragmentZero();
            MatrixFragmentAcc c01 = ctx.fragmentZero();
            MatrixFragmentAcc c10 = ctx.fragmentZero();
            MatrixFragmentAcc c11 = ctx.fragmentZero();
            MatrixFragmentAcc c20 = ctx.fragmentZero();
            MatrixFragmentAcc c21 = ctx.fragmentZero();
            MatrixFragmentAcc c30 = ctx.fragmentZero();
            MatrixFragmentAcc c31 = ctx.fragmentZero();
            int steps = kSlice / STEP;
            for (int step = 0; step < steps; step++) {
                int stage = step & 1;
                int nextStep = TornadoMath.min(step + 1, steps - 1);
                int kOff = nextStep * STEP;
                Half4 pa0 = A.getHalf4(gA0 + kOff);
                Half4 pa1 = A.getHalf4(gA0 + kOff + 4);
                Half4 pa2 = A.getHalf4(gA1 + kOff);
                Half4 pa3 = A.getHalf4(gA1 + kOff + 4);
                o0 = (blk0 + nextStep) * 34;
                o1 = (blk1 + nextStep) * 34;
                if (t == 0) {
                    sc0 = B0.getHalfFloat(o0).getFloat32();
                    q00 = B0.get(o0 + 2 + chunk + 0);
                    q01 = B0.get(o0 + 2 + chunk + 1);
                    q02 = B0.get(o0 + 2 + chunk + 2);
                    q03 = B0.get(o0 + 2 + chunk + 3);
                    q04 = B0.get(o0 + 2 + chunk + 4);
                    q05 = B0.get(o0 + 2 + chunk + 5);
                    q06 = B0.get(o0 + 2 + chunk + 6);
                    q07 = B0.get(o0 + 2 + chunk + 7);
                    sc1 = B0.getHalfFloat(o1).getFloat32();
                    q10 = B0.get(o1 + 2 + chunk + 0);
                    q11 = B0.get(o1 + 2 + chunk + 1);
                    q12 = B0.get(o1 + 2 + chunk + 2);
                    q13 = B0.get(o1 + 2 + chunk + 3);
                    q14 = B0.get(o1 + 2 + chunk + 4);
                    q15 = B0.get(o1 + 2 + chunk + 5);
                    q16 = B0.get(o1 + 2 + chunk + 6);
                    q17 = B0.get(o1 + 2 + chunk + 7);
                } else if (t == 1) {
                    sc0 = B1.getHalfFloat(o0).getFloat32();
                    q00 = B1.get(o0 + 2 + chunk + 0);
                    q01 = B1.get(o0 + 2 + chunk + 1);
                    q02 = B1.get(o0 + 2 + chunk + 2);
                    q03 = B1.get(o0 + 2 + chunk + 3);
                    q04 = B1.get(o0 + 2 + chunk + 4);
                    q05 = B1.get(o0 + 2 + chunk + 5);
                    q06 = B1.get(o0 + 2 + chunk + 6);
                    q07 = B1.get(o0 + 2 + chunk + 7);
                    sc1 = B1.getHalfFloat(o1).getFloat32();
                    q10 = B1.get(o1 + 2 + chunk + 0);
                    q11 = B1.get(o1 + 2 + chunk + 1);
                    q12 = B1.get(o1 + 2 + chunk + 2);
                    q13 = B1.get(o1 + 2 + chunk + 3);
                    q14 = B1.get(o1 + 2 + chunk + 4);
                    q15 = B1.get(o1 + 2 + chunk + 5);
                    q16 = B1.get(o1 + 2 + chunk + 6);
                    q17 = B1.get(o1 + 2 + chunk + 7);
                } else {
                    sc0 = B2.getHalfFloat(o0).getFloat32();
                    q00 = B2.get(o0 + 2 + chunk + 0);
                    q01 = B2.get(o0 + 2 + chunk + 1);
                    q02 = B2.get(o0 + 2 + chunk + 2);
                    q03 = B2.get(o0 + 2 + chunk + 3);
                    q04 = B2.get(o0 + 2 + chunk + 4);
                    q05 = B2.get(o0 + 2 + chunk + 5);
                    q06 = B2.get(o0 + 2 + chunk + 6);
                    q07 = B2.get(o0 + 2 + chunk + 7);
                    sc1 = B2.getHalfFloat(o1).getFloat32();
                    q10 = B2.get(o1 + 2 + chunk + 0);
                    q11 = B2.get(o1 + 2 + chunk + 1);
                    q12 = B2.get(o1 + 2 + chunk + 2);
                    q13 = B2.get(o1 + 2 + chunk + 3);
                    q14 = B2.get(o1 + 2 + chunk + 4);
                    q15 = B2.get(o1 + 2 + chunk + 5);
                    q16 = B2.get(o1 + 2 + chunk + 6);
                    q17 = B2.get(o1 + 2 + chunk + 7);
                }
                ctx.schedulingBarrier();
                int base = stage * TILE;
                for (int kk = 0; kk < STEP; kk += F) {
                    MatrixFragmentA a0 = ctx.fragmentLoadA(aTile, base + gr, kk, ROW_HALVES);
                    MatrixFragmentA a1 = ctx.fragmentLoadA(aTile, base + gr + F, kk, ROW_HALVES);
                    MatrixFragmentA a2 =
                            ctx.fragmentLoadA(aTile, base + gr + 2 * F, kk, ROW_HALVES);
                    MatrixFragmentA a3 =
                            ctx.fragmentLoadA(aTile, base + gr + 3 * F, kk, ROW_HALVES);
                    MatrixFragmentB b0 = ctx.fragmentLoadBKMajor(bTile, base + gc, kk, ROW_HALVES);
                    MatrixFragmentB b1 =
                            ctx.fragmentLoadBKMajor(bTile, base + gc + F, kk, ROW_HALVES);
                    c00 = ctx.fragmentMultiplyAccumulate(a0, b0, c00);
                    c01 = ctx.fragmentMultiplyAccumulate(a0, b1, c01);
                    c10 = ctx.fragmentMultiplyAccumulate(a1, b0, c10);
                    c11 = ctx.fragmentMultiplyAccumulate(a1, b1, c11);
                    c20 = ctx.fragmentMultiplyAccumulate(a2, b0, c20);
                    c21 = ctx.fragmentMultiplyAccumulate(a2, b1, c21);
                    c30 = ctx.fragmentMultiplyAccumulate(a3, b0, c30);
                    c31 = ctx.fragmentMultiplyAccumulate(a3, b1, c31);
                }
                int next = (1 - stage) * STAGE;
                put4(aTile, next + s0, pa0);
                put4(aTile, next + s0 + 4, pa1);
                put4(aTile, next + s1, pa2);
                put4(aTile, next + s1 + 4, pa3);
                bTile[next + s0 + 0] = new HalfFloat(sc0 * q00);
                bTile[next + s0 + 1] = new HalfFloat(sc0 * q01);
                bTile[next + s0 + 2] = new HalfFloat(sc0 * q02);
                bTile[next + s0 + 3] = new HalfFloat(sc0 * q03);
                bTile[next + s0 + 4] = new HalfFloat(sc0 * q04);
                bTile[next + s0 + 5] = new HalfFloat(sc0 * q05);
                bTile[next + s0 + 6] = new HalfFloat(sc0 * q06);
                bTile[next + s0 + 7] = new HalfFloat(sc0 * q07);
                bTile[next + s1 + 0] = new HalfFloat(sc1 * q10);
                bTile[next + s1 + 1] = new HalfFloat(sc1 * q11);
                bTile[next + s1 + 2] = new HalfFloat(sc1 * q12);
                bTile[next + s1 + 3] = new HalfFloat(sc1 * q13);
                bTile[next + s1 + 4] = new HalfFloat(sc1 * q14);
                bTile[next + s1 + 5] = new HalfFloat(sc1 * q15);
                bTile[next + s1 + 6] = new HalfFloat(sc1 * q16);
                bTile[next + s1 + 7] = new HalfFloat(sc1 * q17);
                ctx.localBarrier();
            }
            int row = ctx.groupIdz * M + blockRow + gr;
            int col = cOffset + blockCol + gc;
            ctx.fragmentStore(c00, C, row, col, ldc);
            ctx.fragmentStore(c01, C, row, col + F, ldc);
            ctx.fragmentStore(c10, C, row + F, col, ldc);
            ctx.fragmentStore(c11, C, row + F, col + F, ldc);
            ctx.fragmentStore(c20, C, row + 2 * F, col, ldc);
            ctx.fragmentStore(c21, C, row + 2 * F, col + F, ldc);
            ctx.fragmentStore(c30, C, row + 3 * F, col, ldc);
            ctx.fragmentStore(c31, C, row + 3 * F, col + F, ldc);
        }
    }

    // @formatter:off
    /**
     * {@link BatchMmaKernels#gemmMMAStrided} on matrix fragments, with its arguments and its
     * meaning: problem {@code z = groupIdz} computes {@code C[r][(z + zOffsetC) * cBatchCols + c] =
     * A[r] . B[c]}, {@code A[r]} at {@code (z + zOffsetA) * aBatch + r * lda}, {@code B[c]} at
     * {@code ((z + zOffsetB) / groupB) * bBatch + c * ldb}, N and K optionally bounded by the chunk's
     * last position rounded up to 128. The tiling is {@link #gemm}'s. Requires {@code M % 128 ==
     * 0}, {@code N % 128 == 0}, {@code K % 32 == 0}, and {@code lda}, {@code ldb} and the batch
     * offsets multiples of four. Worker: {@code WorkerGrid3D((M/128)*256, N/128, batches)}, local
     * (256,1,1).
     */
    // @formatter:on
    public static void gemmStrided(
            KernelContext ctx,
            HalfFloatArray A,
            HalfFloatArray B,
            FloatArray C,
            int M,
            int N,
            int K,
            int lda,
            int ldb,
            int ldc,
            int aBatch,
            int bBatch,
            int cBatchCols,
            IntArray batchInfo,
            int boundN,
            int boundK,
            int zOffsetA,
            int zOffsetB,
            int groupB,
            int zOffsetC) {
        // With a bound set, N or K stops at the chunk's last position rounded up to whole tiles.
        int filled = ((batchInfo.get(0) + batchInfo.get(1) + 127) / 128) * 128;
        int limitN = boundN * TornadoMath.min(N, filled) + (1 - boundN) * N;
        int limitK = boundK * TornadoMath.min(K, filled) + (1 - boundK) * K;
        int blockRow = TILE * ctx.groupIdx;
        int blockCol = TILE * ctx.groupIdy;
        if (blockRow < M && blockCol < limitN) {
            int tid = ctx.localIdx;
            HalfFloat[] aTile = ctx.allocateHalfFloatLocalArray(2 * STAGE);
            HalfFloat[] bTile = ctx.allocateHalfFloatLocalArray(2 * STAGE);
            // Each lane moves eight halves of each operand per step from rows r and r + 64.
            int r0 = tid >> 2;
            int r1 = r0 + 64;
            int chunk = (tid & 3) << 3;
            int z = ctx.groupIdz;
            int aBase = (z + zOffsetA) * aBatch;
            int bBase = ((z + zOffsetB) / groupB) * bBatch;
            int gA0 = aBase + (blockRow + r0) * lda + chunk;
            int gA1 = aBase + (blockRow + r1) * lda + chunk;
            int gB0 = bBase + (blockCol + r0) * ldb + chunk;
            int gB1 = bBase + (blockCol + r1) * ldb + chunk;
            int s0 = r0 * ROW_HALVES + chunk;
            int s1 = r1 * ROW_HALVES + chunk;
            // The first step into stage 0.
            copy8(aTile, s0, A, gA0);
            copy8(aTile, s1, A, gA1);
            copy8(bTile, s0, B, gB0);
            copy8(bTile, s1, B, gB1);
            ctx.localBarrier();

            int g = ctx.fragmentGroupId();
            int gr = (g >> 2) * 64;
            int gc = (g & 3) * 32;
            MatrixFragmentAcc c00 = ctx.fragmentZero();
            MatrixFragmentAcc c01 = ctx.fragmentZero();
            MatrixFragmentAcc c10 = ctx.fragmentZero();
            MatrixFragmentAcc c11 = ctx.fragmentZero();
            MatrixFragmentAcc c20 = ctx.fragmentZero();
            MatrixFragmentAcc c21 = ctx.fragmentZero();
            MatrixFragmentAcc c30 = ctx.fragmentZero();
            MatrixFragmentAcc c31 = ctx.fragmentZero();
            int steps = limitK / STEP;
            for (int step = 0; step < steps; step++) {
                int stage = step & 1;
                // The next step's operands, in registers while this step multiplies. The last step
                // loads its own again and stores them into a stage nothing reads afterwards.
                int kOff = TornadoMath.min(step + 1, steps - 1) * STEP;
                Half4 pa0 = A.getHalf4(gA0 + kOff);
                Half4 pa1 = A.getHalf4(gA0 + kOff + 4);
                Half4 pa2 = A.getHalf4(gA1 + kOff);
                Half4 pa3 = A.getHalf4(gA1 + kOff + 4);
                Half4 pb0 = B.getHalf4(gB0 + kOff);
                Half4 pb1 = B.getHalf4(gB0 + kOff + 4);
                Half4 pb2 = B.getHalf4(gB1 + kOff);
                Half4 pb3 = B.getHalf4(gB1 + kOff + 4);
                ctx.schedulingBarrier();
                int base = stage * TILE;
                for (int kk = 0; kk < STEP; kk += F) {
                    MatrixFragmentA a0 = ctx.fragmentLoadA(aTile, base + gr, kk, ROW_HALVES);
                    MatrixFragmentA a1 = ctx.fragmentLoadA(aTile, base + gr + F, kk, ROW_HALVES);
                    MatrixFragmentA a2 =
                            ctx.fragmentLoadA(aTile, base + gr + 2 * F, kk, ROW_HALVES);
                    MatrixFragmentA a3 =
                            ctx.fragmentLoadA(aTile, base + gr + 3 * F, kk, ROW_HALVES);
                    MatrixFragmentB b0 = ctx.fragmentLoadBKMajor(bTile, base + gc, kk, ROW_HALVES);
                    MatrixFragmentB b1 =
                            ctx.fragmentLoadBKMajor(bTile, base + gc + F, kk, ROW_HALVES);
                    c00 = ctx.fragmentMultiplyAccumulate(a0, b0, c00);
                    c01 = ctx.fragmentMultiplyAccumulate(a0, b1, c01);
                    c10 = ctx.fragmentMultiplyAccumulate(a1, b0, c10);
                    c11 = ctx.fragmentMultiplyAccumulate(a1, b1, c11);
                    c20 = ctx.fragmentMultiplyAccumulate(a2, b0, c20);
                    c21 = ctx.fragmentMultiplyAccumulate(a2, b1, c21);
                    c30 = ctx.fragmentMultiplyAccumulate(a3, b0, c30);
                    c31 = ctx.fragmentMultiplyAccumulate(a3, b1, c31);
                }
                // The other stage was last read in the previous step, before its closing barrier.
                int next = (1 - stage) * STAGE;
                put4(aTile, next + s0, pa0);
                put4(aTile, next + s0 + 4, pa1);
                put4(aTile, next + s1, pa2);
                put4(aTile, next + s1 + 4, pa3);
                put4(bTile, next + s0, pb0);
                put4(bTile, next + s0 + 4, pb1);
                put4(bTile, next + s1, pb2);
                put4(bTile, next + s1 + 4, pb3);
                ctx.localBarrier();
            }
            int row = blockRow + gr;
            int col = (z + zOffsetC) * cBatchCols + blockCol + gc;
            ctx.fragmentStore(c00, C, row, col, ldc);
            ctx.fragmentStore(c01, C, row, col + F, ldc);
            ctx.fragmentStore(c10, C, row + F, col, ldc);
            ctx.fragmentStore(c11, C, row + F, col + F, ldc);
            ctx.fragmentStore(c20, C, row + 2 * F, col, ldc);
            ctx.fragmentStore(c21, C, row + 2 * F, col + F, ldc);
            ctx.fragmentStore(c30, C, row + 3 * F, col, ldc);
            ctx.fragmentStore(c31, C, row + 3 * F, col + F, ldc);
        }
    }

    /** Eight halves of {@code src} from {@code srcIndex} into {@code tile} from {@code dst}. */
    private static void copy8(HalfFloat[] tile, int dst, HalfFloatArray src, int srcIndex) {
        put4(tile, dst, src.getHalf4(srcIndex));
        put4(tile, dst + 4, src.getHalf4(srcIndex + 4));
    }

    /** Four halves into {@code tile} from {@code dst}. */
    private static void put4(HalfFloat[] tile, int dst, Half4 h) {
        tile[dst] = h.getX();
        tile[dst + 1] = h.getY();
        tile[dst + 2] = h.getZ();
        tile[dst + 3] = h.getW();
    }
}

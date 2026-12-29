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
import uk.ac.manchester.tornado.api.types.matrix.Matrix8x8Float;
import uk.ac.manchester.tornado.api.types.matrix.Matrix8x8Half;
import uk.ac.manchester.tornado.api.types.vectors.Half4;

// @formatter:off
/**
 * A chunk's global attention on Metal as matrix products: the scores of every query against the
 * keys so far, a softmax, and the probabilities against the values.
 */
// @formatter:on
public final class MetalGemmAttentionKernels {

    private MetalGemmAttentionKernels() {}

    /** Threads per workgroup of {@link #gemmHalfFP16Spanned}. */
    public static final int THREADS = TransformerBatchPrefillSimdgroupKernels.THREADS;

    // @formatter:off
    /**
     * {@link TransformerBatchPrefillSimdgroupKernels#batchedGemmHalfFP16Strided} over operands
     * inside larger arrays, and only as far as the prompt has reached: {@code out[t][r] = sum over
     * k of x[t * ldx + xOff + k] * w[r * ldw + wOff + k]}. {@code span} is the chunk's {@code
     * [start position, active rows]}; their sum, rounded up to 64, bounds the columns {@code r}
     * when {@code spanD} is one and the depth {@code k} when {@code spanN} is one, each of which is
     * zero otherwise. Grid: {@code ceil(d / 64) * ceil(batch / 64)} workgroups of {@value #THREADS}
     * threads; {@code n} a multiple of 64.
     */
    // @formatter:on
    public static void gemmHalfFP16Spanned(
            KernelContext context,
            IntArray span,
            HalfFloatArray inputBatch,
            FloatArray outputBatch,
            HalfFloatArray w,
            int n,
            int d,
            int batch,
            int ldo,
            int off,
            int ldx,
            int xOff,
            int ldw,
            int wOff,
            int spanD,
            int spanN) {
        float[] xs =
                context.allocateFloatLocalArray(64 * TransformerBatchPrefillSimdgroupKernels.LDS);
        HalfFloat[] ws =
                context.allocateHalfFloatLocalArray(
                        64 * TransformerBatchPrefillSimdgroupKernels.LDS);
        float[] xs1 =
                context.allocateFloatLocalArray(64 * TransformerBatchPrefillSimdgroupKernels.LDS);
        HalfFloat[] ws1 =
                context.allocateHalfFloatLocalArray(
                        64 * TransformerBatchPrefillSimdgroupKernels.LDS);
        int tid = context.localIdx;
        int sg = tid >> 5;
        int lane = tid & 31;
        int kk0 = tid & 31;
        int rr0 = tid >> 5;
        int vr = tid >> 3;
        int vc = (tid & 7) << 2;
        int sgRow = (sg >> 2) << 5;
        int sgCol = (sg & 3) * 16;
        int rowTiles = (d + 63) >> 6;
        int grp = context.groupIdx;
        int r0 = (grp % rowTiles) << 6;
        int b0 = (grp / rowTiles) << 6;
        int spanned = ((span.get(0) + span.get(1) + 63) >> 6) << 6;
        int dSpan = TornadoMath.min(d, spanD * spanned + (1 - spanD) * d);
        int nSpan = TornadoMath.min(n, spanN * spanned + (1 - spanN) * n);
        if (r0 >= dSpan) {
            return; // a tile of columns past the span: the whole workgroup leaves together
        }
        boolean full = b0 + 64 <= batch && r0 + 64 <= d;
        Matrix8x8Float c00 = context.simdgroupMatrixZero();
        Matrix8x8Float c01 = context.simdgroupMatrixZero();
        Matrix8x8Float c10 = context.simdgroupMatrixZero();
        Matrix8x8Float c11 = context.simdgroupMatrixZero();
        Matrix8x8Float c20 = context.simdgroupMatrixZero();
        Matrix8x8Float c21 = context.simdgroupMatrixZero();
        Matrix8x8Float c30 = context.simdgroupMatrixZero();
        Matrix8x8Float c31 = context.simdgroupMatrixZero();
        float px0_0;
        float px0_1;
        float px0_2;
        float px0_3;
        float px1_0;
        float px1_1;
        float px1_2;
        float px1_3;
        float pw0_0;
        float pw0_1;
        float pw0_2;
        float pw0_3;
        float pw1_0;
        float pw1_1;
        float pw1_2;
        float pw1_3;
        Half4 hx00 =
                inputBatch.getHalf4(TornadoMath.min(b0 + vr + 0, batch - 1) * ldx + xOff + 0 + vc);
        px0_0 = hx00.getX().getFloat32();
        px0_1 = hx00.getY().getFloat32();
        px0_2 = hx00.getZ().getFloat32();
        px0_3 = hx00.getW().getFloat32();
        Half4 hx01 =
                inputBatch.getHalf4(TornadoMath.min(b0 + vr + 32, batch - 1) * ldx + xOff + 0 + vc);
        px1_0 = hx01.getX().getFloat32();
        px1_1 = hx01.getY().getFloat32();
        px1_2 = hx01.getZ().getFloat32();
        px1_3 = hx01.getW().getFloat32();
        Half4 hw00 = w.getHalf4((TornadoMath.min(r0 + vr + 0, d - 1)) * ldw + wOff + 0 + vc);
        pw0_0 = hw00.getX().getFloat32();
        pw0_1 = hw00.getY().getFloat32();
        pw0_2 = hw00.getZ().getFloat32();
        pw0_3 = hw00.getW().getFloat32();
        Half4 hw01 = w.getHalf4((TornadoMath.min(r0 + vr + 32, d - 1)) * ldw + wOff + 0 + vc);
        pw1_0 = hw01.getX().getFloat32();
        pw1_1 = hw01.getY().getFloat32();
        pw1_2 = hw01.getZ().getFloat32();
        pw1_3 = hw01.getW().getFloat32();
        xs[(vr + 0) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 0] = px0_0;
        xs[(vr + 0) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 1] = px0_1;
        xs[(vr + 0) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 2] = px0_2;
        xs[(vr + 0) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 3] = px0_3;
        xs[(vr + 32) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 0] = px1_0;
        xs[(vr + 32) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 1] = px1_1;
        xs[(vr + 32) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 2] = px1_2;
        xs[(vr + 32) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 3] = px1_3;
        ws[(vr + 0) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 0] = new HalfFloat(pw0_0);
        ws[(vr + 0) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 1] = new HalfFloat(pw0_1);
        ws[(vr + 0) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 2] = new HalfFloat(pw0_2);
        ws[(vr + 0) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 3] = new HalfFloat(pw0_3);
        ws[(vr + 32) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 0] = new HalfFloat(pw1_0);
        ws[(vr + 32) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 1] = new HalfFloat(pw1_1);
        ws[(vr + 32) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 2] = new HalfFloat(pw1_2);
        ws[(vr + 32) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 3] = new HalfFloat(pw1_3);
        context.localBarrier();
        for (int k0 = 0; k0 < nSpan; k0 += 64) {
            Half4 hxk0320 =
                    inputBatch.getHalf4(
                            TornadoMath.min(b0 + vr + 0, batch - 1) * ldx + xOff + k0 + 32 + vc);
            px0_0 = hxk0320.getX().getFloat32();
            px0_1 = hxk0320.getY().getFloat32();
            px0_2 = hxk0320.getZ().getFloat32();
            px0_3 = hxk0320.getW().getFloat32();
            Half4 hxk0321 =
                    inputBatch.getHalf4(
                            TornadoMath.min(b0 + vr + 32, batch - 1) * ldx + xOff + k0 + 32 + vc);
            px1_0 = hxk0321.getX().getFloat32();
            px1_1 = hxk0321.getY().getFloat32();
            px1_2 = hxk0321.getZ().getFloat32();
            px1_3 = hxk0321.getW().getFloat32();
            Half4 hwk0320 =
                    w.getHalf4((TornadoMath.min(r0 + vr + 0, d - 1)) * ldw + wOff + k0 + 32 + vc);
            pw0_0 = hwk0320.getX().getFloat32();
            pw0_1 = hwk0320.getY().getFloat32();
            pw0_2 = hwk0320.getZ().getFloat32();
            pw0_3 = hwk0320.getW().getFloat32();
            Half4 hwk0321 =
                    w.getHalf4((TornadoMath.min(r0 + vr + 32, d - 1)) * ldw + wOff + k0 + 32 + vc);
            pw1_0 = hwk0321.getX().getFloat32();
            pw1_1 = hwk0321.getY().getFloat32();
            pw1_2 = hwk0321.getZ().getFloat32();
            pw1_3 = hwk0321.getW().getFloat32();
            for (int kk = 0; kk < 32; kk += 8) {
                Matrix8x8Float x0 =
                        context.simdgroupMatrixLoad(
                                xs,
                                (sgRow + 0) * TransformerBatchPrefillSimdgroupKernels.LDS + kk,
                                TransformerBatchPrefillSimdgroupKernels.LDS);
                Matrix8x8Float x1 =
                        context.simdgroupMatrixLoad(
                                xs,
                                (sgRow + 8) * TransformerBatchPrefillSimdgroupKernels.LDS + kk,
                                TransformerBatchPrefillSimdgroupKernels.LDS);
                Matrix8x8Float x2 =
                        context.simdgroupMatrixLoad(
                                xs,
                                (sgRow + 16) * TransformerBatchPrefillSimdgroupKernels.LDS + kk,
                                TransformerBatchPrefillSimdgroupKernels.LDS);
                Matrix8x8Float x3 =
                        context.simdgroupMatrixLoad(
                                xs,
                                (sgRow + 24) * TransformerBatchPrefillSimdgroupKernels.LDS + kk,
                                TransformerBatchPrefillSimdgroupKernels.LDS);
                Matrix8x8Half cw0 =
                        context.simdgroupMatrixLoadTransposed(
                                ws,
                                (sgCol + 0) * TransformerBatchPrefillSimdgroupKernels.LDS + kk,
                                TransformerBatchPrefillSimdgroupKernels.LDS);
                Matrix8x8Half cw1 =
                        context.simdgroupMatrixLoadTransposed(
                                ws,
                                (sgCol + 8) * TransformerBatchPrefillSimdgroupKernels.LDS + kk,
                                TransformerBatchPrefillSimdgroupKernels.LDS);
                c00 = context.simdgroupMatrixMultiplyAccumulate(x0, cw0, c00);
                c01 = context.simdgroupMatrixMultiplyAccumulate(x0, cw1, c01);
                c10 = context.simdgroupMatrixMultiplyAccumulate(x1, cw0, c10);
                c11 = context.simdgroupMatrixMultiplyAccumulate(x1, cw1, c11);
                c20 = context.simdgroupMatrixMultiplyAccumulate(x2, cw0, c20);
                c21 = context.simdgroupMatrixMultiplyAccumulate(x2, cw1, c21);
                c30 = context.simdgroupMatrixMultiplyAccumulate(x3, cw0, c30);
                c31 = context.simdgroupMatrixMultiplyAccumulate(x3, cw1, c31);
            }
            xs1[(vr + 0) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 0] = px0_0;
            xs1[(vr + 0) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 1] = px0_1;
            xs1[(vr + 0) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 2] = px0_2;
            xs1[(vr + 0) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 3] = px0_3;
            xs1[(vr + 32) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 0] = px1_0;
            xs1[(vr + 32) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 1] = px1_1;
            xs1[(vr + 32) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 2] = px1_2;
            xs1[(vr + 32) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 3] = px1_3;
            ws1[(vr + 0) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 0] =
                    new HalfFloat(pw0_0);
            ws1[(vr + 0) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 1] =
                    new HalfFloat(pw0_1);
            ws1[(vr + 0) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 2] =
                    new HalfFloat(pw0_2);
            ws1[(vr + 0) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 3] =
                    new HalfFloat(pw0_3);
            ws1[(vr + 32) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 0] =
                    new HalfFloat(pw1_0);
            ws1[(vr + 32) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 1] =
                    new HalfFloat(pw1_1);
            ws1[(vr + 32) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 2] =
                    new HalfFloat(pw1_2);
            ws1[(vr + 32) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 3] =
                    new HalfFloat(pw1_3);
            context.localBarrier();
            if (k0 + 64 < nSpan) {
                Half4 hxk0640 =
                        inputBatch.getHalf4(
                                TornadoMath.min(b0 + vr + 0, batch - 1) * ldx
                                        + xOff
                                        + k0
                                        + 64
                                        + vc);
                px0_0 = hxk0640.getX().getFloat32();
                px0_1 = hxk0640.getY().getFloat32();
                px0_2 = hxk0640.getZ().getFloat32();
                px0_3 = hxk0640.getW().getFloat32();
                Half4 hxk0641 =
                        inputBatch.getHalf4(
                                TornadoMath.min(b0 + vr + 32, batch - 1) * ldx
                                        + xOff
                                        + k0
                                        + 64
                                        + vc);
                px1_0 = hxk0641.getX().getFloat32();
                px1_1 = hxk0641.getY().getFloat32();
                px1_2 = hxk0641.getZ().getFloat32();
                px1_3 = hxk0641.getW().getFloat32();
                Half4 hwk0640 =
                        w.getHalf4(
                                (TornadoMath.min(r0 + vr + 0, d - 1)) * ldw + wOff + k0 + 64 + vc);
                pw0_0 = hwk0640.getX().getFloat32();
                pw0_1 = hwk0640.getY().getFloat32();
                pw0_2 = hwk0640.getZ().getFloat32();
                pw0_3 = hwk0640.getW().getFloat32();
                Half4 hwk0641 =
                        w.getHalf4(
                                (TornadoMath.min(r0 + vr + 32, d - 1)) * ldw + wOff + k0 + 64 + vc);
                pw1_0 = hwk0641.getX().getFloat32();
                pw1_1 = hwk0641.getY().getFloat32();
                pw1_2 = hwk0641.getZ().getFloat32();
                pw1_3 = hwk0641.getW().getFloat32();
            }
            for (int kk = 0; kk < 32; kk += 8) {
                Matrix8x8Float x0 =
                        context.simdgroupMatrixLoad(
                                xs1,
                                (sgRow + 0) * TransformerBatchPrefillSimdgroupKernels.LDS + kk,
                                TransformerBatchPrefillSimdgroupKernels.LDS);
                Matrix8x8Float x1 =
                        context.simdgroupMatrixLoad(
                                xs1,
                                (sgRow + 8) * TransformerBatchPrefillSimdgroupKernels.LDS + kk,
                                TransformerBatchPrefillSimdgroupKernels.LDS);
                Matrix8x8Float x2 =
                        context.simdgroupMatrixLoad(
                                xs1,
                                (sgRow + 16) * TransformerBatchPrefillSimdgroupKernels.LDS + kk,
                                TransformerBatchPrefillSimdgroupKernels.LDS);
                Matrix8x8Float x3 =
                        context.simdgroupMatrixLoad(
                                xs1,
                                (sgRow + 24) * TransformerBatchPrefillSimdgroupKernels.LDS + kk,
                                TransformerBatchPrefillSimdgroupKernels.LDS);
                Matrix8x8Half cw0 =
                        context.simdgroupMatrixLoadTransposed(
                                ws1,
                                (sgCol + 0) * TransformerBatchPrefillSimdgroupKernels.LDS + kk,
                                TransformerBatchPrefillSimdgroupKernels.LDS);
                Matrix8x8Half cw1 =
                        context.simdgroupMatrixLoadTransposed(
                                ws1,
                                (sgCol + 8) * TransformerBatchPrefillSimdgroupKernels.LDS + kk,
                                TransformerBatchPrefillSimdgroupKernels.LDS);
                c00 = context.simdgroupMatrixMultiplyAccumulate(x0, cw0, c00);
                c01 = context.simdgroupMatrixMultiplyAccumulate(x0, cw1, c01);
                c10 = context.simdgroupMatrixMultiplyAccumulate(x1, cw0, c10);
                c11 = context.simdgroupMatrixMultiplyAccumulate(x1, cw1, c11);
                c20 = context.simdgroupMatrixMultiplyAccumulate(x2, cw0, c20);
                c21 = context.simdgroupMatrixMultiplyAccumulate(x2, cw1, c21);
                c30 = context.simdgroupMatrixMultiplyAccumulate(x3, cw0, c30);
                c31 = context.simdgroupMatrixMultiplyAccumulate(x3, cw1, c31);
            }
            if (k0 + 64 < nSpan) {
                xs[(vr + 0) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 0] = px0_0;
                xs[(vr + 0) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 1] = px0_1;
                xs[(vr + 0) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 2] = px0_2;
                xs[(vr + 0) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 3] = px0_3;
                xs[(vr + 32) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 0] = px1_0;
                xs[(vr + 32) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 1] = px1_1;
                xs[(vr + 32) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 2] = px1_2;
                xs[(vr + 32) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 3] = px1_3;
                ws[(vr + 0) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 0] =
                        new HalfFloat(pw0_0);
                ws[(vr + 0) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 1] =
                        new HalfFloat(pw0_1);
                ws[(vr + 0) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 2] =
                        new HalfFloat(pw0_2);
                ws[(vr + 0) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 3] =
                        new HalfFloat(pw0_3);
                ws[(vr + 32) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 0] =
                        new HalfFloat(pw1_0);
                ws[(vr + 32) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 1] =
                        new HalfFloat(pw1_1);
                ws[(vr + 32) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 2] =
                        new HalfFloat(pw1_2);
                ws[(vr + 32) * TransformerBatchPrefillSimdgroupKernels.LDS + vc + 3] =
                        new HalfFloat(pw1_3);
            }
            context.localBarrier();
        }
        if (full) {
            context.simdgroupMatrixStore(
                    c00, outputBatch, (b0 + sgRow + 0) * ldo + off + r0 + sgCol + 0, ldo);
            context.simdgroupMatrixStore(
                    c01, outputBatch, (b0 + sgRow + 0) * ldo + off + r0 + sgCol + 8, ldo);
            context.simdgroupMatrixStore(
                    c10, outputBatch, (b0 + sgRow + 8) * ldo + off + r0 + sgCol + 0, ldo);
            context.simdgroupMatrixStore(
                    c11, outputBatch, (b0 + sgRow + 8) * ldo + off + r0 + sgCol + 8, ldo);
            context.simdgroupMatrixStore(
                    c20, outputBatch, (b0 + sgRow + 16) * ldo + off + r0 + sgCol + 0, ldo);
            context.simdgroupMatrixStore(
                    c21, outputBatch, (b0 + sgRow + 16) * ldo + off + r0 + sgCol + 8, ldo);
            context.simdgroupMatrixStore(
                    c30, outputBatch, (b0 + sgRow + 24) * ldo + off + r0 + sgCol + 0, ldo);
            context.simdgroupMatrixStore(
                    c31, outputBatch, (b0 + sgRow + 24) * ldo + off + r0 + sgCol + 8, ldo);
        } else {
            context.simdgroupMatrixStore(c00, xs, sg << 6, 8);
            context.localBarrier();
            for (int e = lane; e < 64; e += 32) {
                int t = b0 + sgRow + 0 + (e >> 3);
                int r = r0 + sgCol + 0 + (e & 7);
                if (t < batch && r < d) {
                    outputBatch.set(t * ldo + off + r, xs[(sg << 6) + e]);
                }
            }
            context.localBarrier();
            context.simdgroupMatrixStore(c01, xs, sg << 6, 8);
            context.localBarrier();
            for (int e = lane; e < 64; e += 32) {
                int t = b0 + sgRow + 0 + (e >> 3);
                int r = r0 + sgCol + 8 + (e & 7);
                if (t < batch && r < d) {
                    outputBatch.set(t * ldo + off + r, xs[(sg << 6) + e]);
                }
            }
            context.localBarrier();
            context.simdgroupMatrixStore(c10, xs, sg << 6, 8);
            context.localBarrier();
            for (int e = lane; e < 64; e += 32) {
                int t = b0 + sgRow + 8 + (e >> 3);
                int r = r0 + sgCol + 0 + (e & 7);
                if (t < batch && r < d) {
                    outputBatch.set(t * ldo + off + r, xs[(sg << 6) + e]);
                }
            }
            context.localBarrier();
            context.simdgroupMatrixStore(c11, xs, sg << 6, 8);
            context.localBarrier();
            for (int e = lane; e < 64; e += 32) {
                int t = b0 + sgRow + 8 + (e >> 3);
                int r = r0 + sgCol + 8 + (e & 7);
                if (t < batch && r < d) {
                    outputBatch.set(t * ldo + off + r, xs[(sg << 6) + e]);
                }
            }
            context.localBarrier();
            context.simdgroupMatrixStore(c20, xs, sg << 6, 8);
            context.localBarrier();
            for (int e = lane; e < 64; e += 32) {
                int t = b0 + sgRow + 16 + (e >> 3);
                int r = r0 + sgCol + 0 + (e & 7);
                if (t < batch && r < d) {
                    outputBatch.set(t * ldo + off + r, xs[(sg << 6) + e]);
                }
            }
            context.localBarrier();
            context.simdgroupMatrixStore(c21, xs, sg << 6, 8);
            context.localBarrier();
            for (int e = lane; e < 64; e += 32) {
                int t = b0 + sgRow + 16 + (e >> 3);
                int r = r0 + sgCol + 8 + (e & 7);
                if (t < batch && r < d) {
                    outputBatch.set(t * ldo + off + r, xs[(sg << 6) + e]);
                }
            }
            context.localBarrier();
            context.simdgroupMatrixStore(c30, xs, sg << 6, 8);
            context.localBarrier();
            for (int e = lane; e < 64; e += 32) {
                int t = b0 + sgRow + 24 + (e >> 3);
                int r = r0 + sgCol + 0 + (e & 7);
                if (t < batch && r < d) {
                    outputBatch.set(t * ldo + off + r, xs[(sg << 6) + e]);
                }
            }
            context.localBarrier();
            context.simdgroupMatrixStore(c31, xs, sg << 6, 8);
            context.localBarrier();
            for (int e = lane; e < 64; e += 32) {
                int t = b0 + sgRow + 24 + (e >> 3);
                int r = r0 + sgCol + 8 + (e & 7);
                if (t < batch && r < d) {
                    outputBatch.set(t * ldo + off + r, xs[(sg << 6) + e]);
                }
            }
            context.localBarrier();
        }
    }
}

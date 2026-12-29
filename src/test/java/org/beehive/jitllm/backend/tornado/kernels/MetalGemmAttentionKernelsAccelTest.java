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

import static org.junit.Assert.assertEquals;
import static org.junit.Assume.assumeTrue;

import org.beehive.jitllm.backend.tornado.scheduling.BatchPrefillGemmPolicy;
import org.junit.Test;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.WorkerGrid1D;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.types.HalfFloat;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

// @formatter:off
/**
 * {@link MetalGemmAttentionKernels#gemmHalfFP16Spanned} against a host reference: operands inside
 * larger arrays, and the two bounds the attention uses, on the columns (the scores, which stop at
 * the last position so far) and on the depth (the weighted values, which sum no further).
 *
 * <p>Operands are small multiples of a quarter, so every product and partial sum is exact in {@code
 * float} and the products must match the reference bit for bit. Whatever lies outside an operand is
 * a value that would show in the result if it were read, and the output starts as a marker that
 * must survive wherever the kernel has no business writing.
 */
// @formatter:on
public class MetalGemmAttentionKernelsAccelTest {

    private static final float UNTOUCHED = -12345.5f;

    /** Outside every operand: an odd multiple of a quarter no operand takes. */
    private static final float OUTSIDE = 7.75f;

    private static float x(int row, int k) {
        return (((row * 7 + k * 3) % 9) - 4) * 0.25f;
    }

    private static float w(int row, int k) {
        return (((row * 5 + k * 11) % 7) - 3) * 0.25f;
    }

    private static HalfFloatArray filled(int size) {
        HalfFloatArray a = new HalfFloatArray(size);
        for (int i = 0; i < size; i++) {
            a.set(i, new HalfFloat(OUTSIDE));
        }
        return a;
    }

    // @formatter:off
    /**
     * Runs the kernel over {@code x[batch][n]} at {@code xOff} in rows of {@code ldx} and {@code
     * w[d][n]} at {@code wOff} in rows of {@code ldw}, with the chunk at {@code start} for {@code
     * active} rows, and checks every element of an output of {@code ldo} columns written from
     * {@code off}: the product over the spanned depth inside the spanned columns, the marker
     * everywhere else.
     */
    // @formatter:on
    private static void check(
            String name,
            int n,
            int d,
            int batch,
            int ldx,
            int xOff,
            int ldw,
            int wOff,
            int ldo,
            int off,
            int start,
            int active,
            boolean spanColumns,
            boolean spanDepth) {
        assumeTrue("SIMD-group matrices are Metal only", BatchPrefillGemmPolicy.tiled());
        HalfFloatArray xs = filled(batch * ldx);
        for (int b = 0; b < batch; b++) {
            for (int k = 0; k < n; k++) {
                xs.set(b * ldx + xOff + k, new HalfFloat(x(b, k)));
            }
        }
        HalfFloatArray ws = filled(d * ldw);
        for (int r = 0; r < d; r++) {
            for (int k = 0; k < n; k++) {
                ws.set(r * ldw + wOff + k, new HalfFloat(w(r, k)));
            }
        }
        FloatArray out = new FloatArray(batch * ldo);
        out.init(UNTOUCHED);
        IntArray span = new IntArray(3);
        span.set(0, start);
        span.set(1, active);

        TaskGraph graph =
                new TaskGraph(name)
                        .transferToDevice(DataTransferMode.FIRST_EXECUTION, span, xs, ws, out)
                        .task(
                                "t",
                                MetalGemmAttentionKernels::gemmHalfFP16Spanned,
                                new KernelContext(),
                                span,
                                xs,
                                out,
                                ws,
                                n,
                                d,
                                batch,
                                ldo,
                                off,
                                ldx,
                                xOff,
                                ldw,
                                wOff,
                                spanColumns ? 1 : 0,
                                spanDepth ? 1 : 0)
                        .transferToHost(DataTransferMode.EVERY_EXECUTION, out);
        WorkerGrid1D worker =
                new WorkerGrid1D(
                        ((d + 63) / 64) * ((batch + 63) / 64) * MetalGemmAttentionKernels.THREADS);
        worker.setLocalWork(MetalGemmAttentionKernels.THREADS, 1, 1);
        GridScheduler scheduler = new GridScheduler();
        scheduler.addWorkerGrid(name + ".t", worker);
        try (TornadoExecutionPlan plan = new TornadoExecutionPlan(graph.snapshot())) {
            plan.withGridScheduler(scheduler).execute();
        } catch (Exception e) {
            throw new IllegalStateException(e);
        }

        int spanned = (start + active + 63) / 64 * 64;
        int columns = spanColumns ? Math.min(d, spanned) : d;
        int depth = spanDepth ? Math.min(n, spanned) : n;
        for (int b = 0; b < batch; b++) {
            for (int c = 0; c < ldo; c++) {
                float expected = UNTOUCHED;
                if (c >= off && c < off + columns) {
                    expected = 0.0f;
                    for (int k = 0; k < depth; k++) {
                        expected += x(b, k) * w(c - off, k);
                    }
                }
                assertEquals(
                        name + " row " + b + " column " + c, expected, out.get(b * ldo + c), 0.0f);
            }
        }
    }

    /** Without a span it is the strided product, for whole tiles and for ones that end inside. */
    @Test
    public void wholeOperands() {
        check("spannedWhole", 128, 128, 64, 128, 0, 128, 0, 128, 0, 0, 0, false, false);
        check("spannedRagged", 192, 100, 70, 192, 0, 192, 0, 100, 0, 0, 0, false, false);
    }

    /** Operands that sit inside wider rows, and an output written from a column of a wider one. */
    @Test
    public void operandsInsideLargerArrays() {
        check("spannedOffsets", 128, 128, 64, 384, 256, 200, 64, 300, 100, false, false);
    }

    private static void check(
            String name,
            int n,
            int d,
            int batch,
            int ldx,
            int xOff,
            int ldw,
            int wOff,
            int ldo,
            int off,
            boolean spanColumns,
            boolean spanDepth) {
        check(name, n, d, batch, ldx, xOff, ldw, wOff, ldo, off, 0, 0, spanColumns, spanDepth);
    }

    // @formatter:off
    /**
     * The scores: queries of one head inside the packed rows against the keys of 512 positions, of
     * which the prompt has reached 150. The columns stop at 192, the next multiple of 64; the rest
     * of the scores keep what they held.
     */
    // @formatter:on
    @Test
    public void columnsStopWhereThePromptHasReached() {
        check("spannedColumns", 128, 512, 64, 512, 128, 128, 0, 512, 0, 100, 50, true, false);
    }

    /** A span past the last column bounds nothing: every column is written. */
    @Test
    public void aSpanPastTheColumnsWritesThemAll() {
        check("spannedColumnsAll", 128, 256, 64, 128, 0, 128, 0, 256, 0, 400, 64, true, false);
    }

    // @formatter:off
    /**
     * The weighted values: probabilities over 512 positions against transposed values, the prompt
     * at 150. Only the first 192 positions are summed, though the rest hold values that are not
     * zero; the output is one head's columns of the packed rows.
     */
    // @formatter:on
    @Test
    public void depthStopsWhereThePromptHasReached() {
        check("spannedDepth", 512, 128, 64, 512, 0, 512, 0, 512, 256, 100, 50, false, true);
    }
}

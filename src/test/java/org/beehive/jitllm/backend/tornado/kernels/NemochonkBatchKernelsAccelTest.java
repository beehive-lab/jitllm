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
import static org.junit.Assert.assertTrue;
import static org.junit.Assume.assumeTrue;

import java.util.Arrays;
import java.util.Random;
import org.beehive.jitllm.backend.tornado.TensorCoreSupport;
import org.junit.Test;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.WorkerGrid;
import uk.ac.manchester.tornado.api.WorkerGrid1D;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.types.HalfFloat;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

/**
 * The {@code nemochonk} batched prefill's kernels over a chunk of rows, some of them padding: the
 * stream reads and writes, the narrow projections and per-head norms against a host evaluation in
 * double precision, the delta product and the routing against the single-token kernels run one row
 * at a time, and the experts grouped by expert against the host.
 */
public class NemochonkBatchKernelsAccelTest {

    private static final double TOLERANCE = 2e-4;

    /** Rows the arrays hold. */
    private static final int ROWS = 8;

    /** Rows the chunk fills; the rest are padding no kernel may write. */
    private static final int ACTIVE = 5;

    private static FloatArray gaussian(int n, Random rng, float scale) {
        FloatArray a = new FloatArray(n);
        for (int i = 0; i < n; i++) {
            a.set(i, (float) rng.nextGaussian() * scale);
        }
        return a;
    }

    private static IntArray batchInfo() {
        IntArray info = new IntArray(3);
        info.set(0, 0);
        info.set(1, ACTIVE);
        info.set(2, 0);
        return info;
    }

    private static WorkerGrid lanes(int n, int local) {
        WorkerGrid g = new WorkerGrid1D((n + local - 1) / local * local);
        g.setLocalWork(local, 1, 1);
        return g;
    }

    private static WorkerGrid groups(int count, int local) {
        WorkerGrid g = new WorkerGrid1D(count * local);
        g.setLocalWork(local, 1, 1);
        return g;
    }

    private static void run(TaskGraph g, GridScheduler s) throws Exception {
        try (TornadoExecutionPlan plan = new TornadoExecutionPlan(g.snapshot())) {
            plan.withGridScheduler(s).execute();
        }
    }

    private static void assertClose(String what, double expected, float actual) {
        assertEquals(what, expected, actual, TOLERANCE * Math.max(1.0, Math.abs(expected)));
    }

    /** An FP16 copy is its FP32 value rounded once: within half a unit in the last place. */
    private static void assertHalf(String what, float value, HalfFloat half) {
        assertEquals(what, value, half.getFloat32(), 1e-3 * Math.max(1e-3, Math.abs(value)));
    }

    private static void assertPadding(String what, FloatArray a, int width) {
        for (int i = ACTIVE * width; i < ROWS * width; i++) {
            assertEquals(what + ": padding row written at " + i, 0f, a.get(i), 0f);
        }
    }

    private static double rms(double[] v, int from, int n, double eps) {
        double ss = 0;
        for (int i = 0; i < n; i++) {
            ss += v[from + i] * v[from + i];
        }
        return 1.0 / Math.sqrt(ss / n + eps);
    }

    @Test
    public void theStreamsOfEveryRowAreInitializedReadAndWrittenAsTheHostDoes() throws Exception {
        int dim = 512, count = 3;
        float eps = 1e-5f;
        Random rng = new Random(11);
        FloatArray x = gaussian(ROWS * dim, rng, 1f);
        FloatArray read = gaussian(count, rng, 0.7f);
        FloatArray norm = gaussian(dim, rng, 0.5f);
        FloatArray mix = gaussian(count * count, rng, 0.6f);
        FloatArray write = gaussian(count, rng, 0.8f);
        FloatArray y = gaussian(ROWS * dim, rng, 0.3f);
        FloatArray streams = new FloatArray(ROWS * count * dim);
        FloatArray next = new FloatArray(ROWS * count * dim);
        FloatArray out = new FloatArray(ROWS * dim);
        HalfFloatArray outHalf = new HalfFloatArray(ROWS * dim);
        IntArray info = batchInfo();

        TaskGraph g =
                new TaskGraph("s")
                        .transferToDevice(
                                DataTransferMode.EVERY_EXECUTION,
                                x,
                                read,
                                norm,
                                mix,
                                write,
                                y,
                                streams,
                                next,
                                out,
                                outHalf,
                                info)
                        .task(
                                "init",
                                NemochonkBatchKernels::streamsInit,
                                new KernelContext(),
                                x,
                                streams,
                                info,
                                dim,
                                count)
                        .task(
                                "write",
                                NemochonkBatchKernels::streamWriteRows,
                                new KernelContext(),
                                streams,
                                next,
                                mix,
                                write,
                                y,
                                info,
                                dim,
                                count)
                        .task(
                                "read",
                                NemochonkBatchKernels::streamReadRows,
                                new KernelContext(),
                                streams,
                                read,
                                norm,
                                out,
                                outHalf,
                                info,
                                dim,
                                count,
                                eps)
                        .transferToHost(DataTransferMode.EVERY_EXECUTION, streams, out, outHalf);
        GridScheduler s = new GridScheduler();
        s.addWorkerGrid("s.init", lanes(ROWS * dim, 128));
        s.addWorkerGrid("s.write", lanes(ROWS * dim, 128));
        s.addWorkerGrid("s.read", groups(ROWS, NemochonkBatchKernels.GROUP));
        run(g, s);

        for (int r = 0; r < ACTIVE; r++) {
            double[] written = new double[count * dim];
            for (int m = 0; m < count; m++) {
                for (int i = 0; i < dim; i++) {
                    double v = 0;
                    for (int k = 0; k < count; k++) {
                        v += mix.get(m * count + k) * x.get(r * dim + i);
                    }
                    written[m * dim + i] = v + write.get(m) * y.get(r * dim + i);
                    assertClose(
                            "row " + r + " stream " + m,
                            written[m * dim + i],
                            streams.get(r * count * dim + m * dim + i));
                }
            }
            double[] summed = new double[dim];
            for (int i = 0; i < dim; i++) {
                for (int m = 0; m < count; m++) {
                    summed[i] += read.get(m) * written[m * dim + i];
                }
            }
            double inv = rms(summed, 0, dim, eps);
            for (int i = 0; i < dim; i++) {
                double expected = norm.get(i) * inv * summed[i];
                assertClose("row " + r + " read", expected, out.get(r * dim + i));
                assertHalf(
                        "row " + r + " read in FP16",
                        out.get(r * dim + i),
                        outHalf.get(r * dim + i));
            }
        }
        assertPadding("streams", streams, count * dim);
        assertPadding("read", out, dim);
    }

    @Test
    public void theNarrowProjectionsAndPerHeadNormsOfEveryRowMatchTheHost() throws Exception {
        int cols = 256, outputs = 24, heads = 6, headDim = 64, normedHeads = 3, stride = 512;
        int span = Math.max(heads, 3 * heads);
        float eps = 1e-6f, rmsEps = 1e-5f;
        Random rng = new Random(13);
        FloatArray x = gaussian(ROWS * cols, rng, 0.5f);
        HalfFloatArray w16 = new HalfFloatArray(outputs * cols);
        FloatArray w32 = gaussian(outputs * cols, rng, 0.2f);
        for (int i = 0; i < outputs * cols; i++) {
            w16.set(i, new HalfFloat(w32.get(i)));
        }
        FloatArray projected16 = new FloatArray(ROWS * outputs);
        FloatArray projected32 = new FloatArray(ROWS * outputs);
        FloatArray conv = gaussian(ROWS * stride, rng, 0.3f);
        FloatArray convBefore = new FloatArray(ROWS * stride);
        for (int i = 0; i < ROWS * stride; i++) {
            convBefore.set(i, conv.get(i));
        }
        FloatArray values = gaussian(ROWS * heads * headDim, rng, 0.4f);
        FloatArray valuesBefore = new FloatArray(ROWS * heads * headDim);
        for (int i = 0; i < ROWS * heads * headDim; i++) {
            valuesBefore.set(i, values.get(i));
        }
        FloatArray gate = gaussian(ROWS * heads * headDim, rng, 1f);
        FloatArray gateWeight = gaussian(heads * headDim, rng, 0.5f);
        HalfFloatArray gatedHalf = new HalfFloatArray(ROWS * heads * headDim);
        FloatArray decay = gaussian(ROWS * heads, rng, 2f);
        FloatArray decayBefore = new FloatArray(ROWS * heads);
        for (int i = 0; i < ROWS * heads; i++) {
            decayBefore.set(i, decay.get(i));
        }
        FloatArray dtBias = gaussian(heads, rng, 1f);
        FloatArray a = gaussian(heads, rng, 0.5f);
        FloatArray beta = gaussian(ROWS * 3 * heads, rng, 2f);
        FloatArray betaBefore = new FloatArray(ROWS * 3 * heads);
        for (int i = 0; i < ROWS * 3 * heads; i++) {
            betaBefore.set(i, beta.get(i));
        }
        float decayMin = -3f;
        IntArray info = batchInfo();

        TaskGraph g =
                new TaskGraph("n")
                        .transferToDevice(
                                DataTransferMode.EVERY_EXECUTION,
                                x,
                                w16,
                                w32,
                                projected16,
                                projected32,
                                conv,
                                values,
                                gate,
                                gateWeight,
                                gatedHalf,
                                decay,
                                dtBias,
                                a,
                                beta,
                                info)
                        .task(
                                "f16",
                                NemochonkBatchKernels::matVecRows,
                                new KernelContext(),
                                x,
                                w16,
                                projected16,
                                info,
                                cols,
                                outputs)
                        .task(
                                "f32",
                                NemochonkBatchKernels::matVecRowsF32,
                                new KernelContext(),
                                x,
                                w32,
                                projected32,
                                info,
                                cols,
                                outputs)
                        .task(
                                "l2",
                                NemochonkBatchKernels::l2NormRows,
                                new KernelContext(),
                                conv,
                                info,
                                normedHeads,
                                128,
                                stride,
                                eps)
                        .task(
                                "gate",
                                NemochonkBatchKernels::gateNormRows,
                                new KernelContext(),
                                values,
                                gate,
                                gateWeight,
                                gatedHalf,
                                info,
                                heads,
                                headDim,
                                rmsEps)
                        .task(
                                "decay",
                                NemochonkBatchKernels::decayAndBetaRows,
                                new KernelContext(),
                                decay,
                                dtBias,
                                a,
                                beta,
                                info,
                                heads,
                                3 * heads,
                                span,
                                decayMin,
                                1)
                        .transferToHost(
                                DataTransferMode.EVERY_EXECUTION,
                                projected16,
                                projected32,
                                conv,
                                values,
                                gatedHalf,
                                decay,
                                beta);
        GridScheduler s = new GridScheduler();
        s.addWorkerGrid("n.f16", lanes(ROWS * outputs * 32, NemochonkBatchKernels.GROUP));
        s.addWorkerGrid(
                "n.f32",
                groups(
                        ROWS
                                / NemochonkBatchKernels.ROUTER_ROWS
                                * (outputs / NemochonkBatchKernels.ROUTER_OUTPUTS),
                        NemochonkBatchKernels.GROUP));
        s.addWorkerGrid("n.l2", lanes(ROWS * normedHeads * 32, NemochonkBatchKernels.GROUP));
        s.addWorkerGrid("n.gate", lanes(ROWS * heads * 32, NemochonkBatchKernels.GROUP));
        s.addWorkerGrid("n.decay", lanes(ROWS * span, 128));
        run(g, s);

        for (int r = 0; r < ACTIVE; r++) {
            for (int o = 0; o < outputs; o++) {
                double e16 = 0, e32 = 0;
                for (int c = 0; c < cols; c++) {
                    e16 += w16.get(o * cols + c).getFloat32() * x.get(r * cols + c);
                    e32 += w32.get(o * cols + c) * x.get(r * cols + c);
                }
                assertClose("F16 row " + r, e16, projected16.get(r * outputs + o));
                assertClose("F32 row " + r, e32, projected32.get(r * outputs + o));
            }
            for (int h = 0; h < normedHeads; h++) {
                int base = r * stride + h * 128;
                double ss = 0;
                for (int i = 0; i < 128; i++) {
                    ss += convBefore.get(base + i) * convBefore.get(base + i);
                }
                double inv = 1.0 / Math.sqrt(ss + eps);
                for (int i = 0; i < 128; i++) {
                    assertClose("l2 row " + r, convBefore.get(base + i) * inv, conv.get(base + i));
                }
            }
            for (int i = normedHeads * 128; i < stride; i++) {
                assertEquals(
                        "the values past the normed heads are untouched",
                        convBefore.get(r * stride + i),
                        conv.get(r * stride + i),
                        0f);
            }
            for (int h = 0; h < heads; h++) {
                int base = (r * heads + h) * headDim;
                double[] gated = new double[headDim];
                for (int i = 0; i < headDim; i++) {
                    double z = gate.get(base + i);
                    gated[i] = valuesBefore.get(base + i) * (z / (1 + Math.exp(-z)));
                }
                double inv = rms(gated, 0, headDim, rmsEps);
                for (int i = 0; i < headDim; i++) {
                    double expected = gateWeight.get(h * headDim + i) * inv * gated[i];
                    assertClose("gated row " + r, expected, values.get(base + i));
                    assertHalf(
                            "gated row " + r + " in FP16",
                            values.get(base + i),
                            gatedHalf.get(base + i));
                }
            }
            for (int h = 0; h < heads; h++) {
                double z = decayBefore.get(r * heads + h) + dtBias.get(h);
                double soft = z > 20 ? z : Math.log1p(Math.exp(z));
                double log = Math.min(Math.max(soft * a.get(h), decayMin), 0.0);
                assertClose("decay row " + r, Math.exp(log), decay.get(r * heads + h));
            }
            for (int i = 0; i < 3 * heads; i++) {
                double expected = 1.0 / (1.0 + Math.exp(-betaBefore.get(r * 3 * heads + i)));
                assertClose("beta row " + r, expected, beta.get(r * 3 * heads + i));
            }
        }
        assertPadding("F16 projection", projected16, outputs);
        assertPadding("F32 projection", projected32, outputs);
        for (int i = ACTIVE * heads; i < ROWS * heads; i++) {
            assertEquals("padding decay untouched", decayBefore.get(i), decay.get(i), 0f);
        }
    }

    /**
     * The scan over the chunk is the single-token kernel run once per row: the same read-outs and
     * the same final state, from a state that is not zero, at a slice past the first block's.
     */
    @Test
    public void theDeltaProductScanIsTheSingleTokenKernelRowByRow() throws Exception {
        int heads = 4, keyDim = 128, valueDim = 64, steps = 3;
        int keyWidth = heads * keyDim, valueWidth = heads * valueDim;
        int channels = keyWidth + steps * (keyWidth + valueWidth);
        int stateSize = heads * keyDim * valueDim;
        int offset = stateSize;
        float queryScale = (float) (1.0 / Math.sqrt(keyDim));
        Random rng = new Random(17);

        FloatArray qkv = gaussian(ROWS * channels, rng, 0.09f);
        FloatArray decay = new FloatArray(ROWS * heads);
        FloatArray beta = new FloatArray(ROWS * steps * heads);
        for (int i = 0; i < ROWS * heads; i++) {
            decay.set(i, 0.5f + 0.45f * rng.nextFloat());
        }
        for (int i = 0; i < ROWS * steps * heads; i++) {
            beta.set(i, rng.nextFloat());
        }
        FloatArray initial = gaussian(2 * stateSize, rng, 0.05f);
        FloatArray scanned = new FloatArray(2 * stateSize);
        FloatArray single = new FloatArray(2 * stateSize);
        for (int i = 0; i < 2 * stateSize; i++) {
            scanned.set(i, initial.get(i));
            single.set(i, initial.get(i));
        }
        FloatArray out = new FloatArray(ROWS * valueWidth);
        IntArray info = batchInfo();

        int columns = NemochonkKernels.DELTA_COLUMNS;
        int tiles = (valueDim + columns - 1) / columns;
        TaskGraph g =
                new TaskGraph("scan")
                        .transferToDevice(
                                DataTransferMode.EVERY_EXECUTION, qkv, decay, beta, scanned, info)
                        .task(
                                "update",
                                NemochonkBatchKernels::deltaProductScan,
                                new KernelContext(),
                                qkv,
                                decay,
                                beta,
                                scanned,
                                out,
                                info,
                                heads,
                                keyDim,
                                valueDim,
                                steps,
                                offset,
                                queryScale)
                        .transferToHost(DataTransferMode.EVERY_EXECUTION, scanned, out);
        GridScheduler s = new GridScheduler();
        s.addWorkerGrid(
                "scan.update",
                groups(
                        NemochonkBatchKernels.scanWorkgroups(heads, valueDim),
                        NemochonkBatchKernels.SCAN_LANES));
        run(g, s);

        for (int r = 0; r < ACTIVE; r++) {
            FloatArray rowQkv = new FloatArray(channels);
            FloatArray rowDecay = new FloatArray(heads);
            FloatArray rowBeta = new FloatArray(steps * heads);
            for (int i = 0; i < channels; i++) {
                rowQkv.set(i, qkv.get(r * channels + i));
            }
            for (int i = 0; i < heads; i++) {
                rowDecay.set(i, decay.get(r * heads + i));
            }
            for (int i = 0; i < steps * heads; i++) {
                rowBeta.set(i, beta.get(r * steps * heads + i));
            }
            FloatArray rowOut = new FloatArray(valueWidth);
            TaskGraph one =
                    new TaskGraph("one")
                            .transferToDevice(
                                    DataTransferMode.EVERY_EXECUTION,
                                    rowQkv,
                                    rowDecay,
                                    rowBeta,
                                    single)
                            .task(
                                    "update",
                                    NemochonkKernels::deltaProduct,
                                    new KernelContext(),
                                    rowQkv,
                                    rowDecay,
                                    rowBeta,
                                    single,
                                    rowOut,
                                    heads,
                                    keyDim,
                                    valueDim,
                                    steps,
                                    offset,
                                    queryScale)
                            .transferToHost(DataTransferMode.EVERY_EXECUTION, single, rowOut);
            GridScheduler os = new GridScheduler();
            os.addWorkerGrid(
                    "one.update",
                    groups(
                            heads * tiles,
                            NemochonkKernels.DELTA_COLUMNS * NemochonkKernels.DELTA_CHUNKS));
            run(one, os);
            for (int j = 0; j < valueWidth; j++) {
                assertClose("row " + r + " read-out", rowOut.get(j), out.get(r * valueWidth + j));
            }
        }
        for (int i = 0; i < 2 * stateSize; i++) {
            assertClose("state " + i, single.get(i), scanned.get(i));
        }
        assertPadding("read-out", out, valueWidth);
    }

    /** Each row's choices are the single-token router's on that row's logits, exactly. */
    @Test
    public void everyRowIsRoutedAsTheSingleTokenRouterRoutesIt() throws Exception {
        int experts = 512, used = 10;
        float scale = 2.5f;
        Random rng = new Random(19);
        FloatArray logits = gaussian(ROWS * experts, rng, 2f);
        FloatArray bias = gaussian(experts, rng, 0.1f);
        IntArray ids = new IntArray(ROWS * used);
        FloatArray weights = new FloatArray(ROWS * used);
        IntArray info = batchInfo();
        TaskGraph g =
                new TaskGraph("route")
                        .transferToDevice(
                                DataTransferMode.EVERY_EXECUTION, logits, bias, ids, weights, info)
                        .task(
                                "select",
                                NemochonkBatchKernels::routerTopKSigmoidRows,
                                new KernelContext(),
                                logits,
                                bias,
                                ids,
                                weights,
                                info,
                                experts,
                                used,
                                1,
                                scale)
                        .transferToHost(DataTransferMode.EVERY_EXECUTION, ids, weights);
        GridScheduler s = new GridScheduler();
        s.addWorkerGrid("route.select", groups(ROWS, NemochonkBatchKernels.GROUP));
        run(g, s);

        for (int r = 0; r < ACTIVE; r++) {
            FloatArray rowLogits = new FloatArray(experts);
            for (int e = 0; e < experts; e++) {
                rowLogits.set(e, logits.get(r * experts + e));
            }
            IntArray rowIds = new IntArray(used);
            FloatArray rowWeights = new FloatArray(used);
            TaskGraph one =
                    new TaskGraph("one")
                            .transferToDevice(DataTransferMode.EVERY_EXECUTION, rowLogits, bias)
                            .task(
                                    "select",
                                    RoutedExpertKernels::routerTopKSigmoid,
                                    new KernelContext(),
                                    rowLogits,
                                    bias,
                                    rowIds,
                                    rowWeights,
                                    experts,
                                    used,
                                    1,
                                    scale)
                            .transferToHost(DataTransferMode.EVERY_EXECUTION, rowIds, rowWeights);
            GridScheduler os = new GridScheduler();
            os.addWorkerGrid("one.select", groups(1, RoutedExpertKernels.GROUP));
            run(one, os);
            for (int k = 0; k < used; k++) {
                assertEquals("row " + r + " choice " + k, rowIds.get(k), ids.get(r * used + k));
                assertEquals(
                        "row " + r + " weight " + k,
                        rowWeights.get(k),
                        weights.get(r * used + k),
                        0f);
            }
        }
        for (int i = ACTIVE * used; i < ROWS * used; i++) {
            assertEquals("padding choice untouched", 0, ids.get(i));
        }
    }

    private static double[] mxfp4(byte[] bytes, int rows, int cols, Random rng) {
        double[] decoded = new double[rows * cols];
        int blocks = cols / 32;
        for (int r = 0; r < rows; r++) {
            for (int b = 0; b < blocks; b++) {
                int at = (r * blocks + b) * 17;
                int exponent = 118 + rng.nextInt(10);
                bytes[at] = (byte) exponent;
                double scale = GptOssKernelsHostView.e8m0Half(exponent);
                for (int j = 0; j < 16; j++) {
                    int lo = rng.nextInt(16);
                    int hi = rng.nextInt(16);
                    bytes[at + 1 + j] = (byte) (lo | (hi << 4));
                    decoded[r * cols + b * 32 + j] = GptOssKernelsHostView.fp4(lo) * scale;
                    decoded[r * cols + b * 32 + j + 16] = GptOssKernelsHostView.fp4(hi) * scale;
                }
            }
        }
        return decoded;
    }

    private static IntArray ints(byte[] bytes) {
        IntArray ints = new IntArray(bytes.length / 4 + 2);
        for (int i = 0; i < bytes.length; i++) {
            int word = ints.get(i >> 2) | ((bytes[i] & 0xFF) << ((i & 3) << 3));
            ints.set(i >> 2, word);
        }
        return ints;
    }

    /**
     * The chunk's assignments sorted by expert, some experts chosen by several rows and some by
     * none, then each assignment's up and down rows on tensor cores and each row's normed weighted
     * sum.
     */
    @Test
    public void theExpertsGroupedByExpertMatchTheHost() throws Exception {
        int[][] choices = {{5, 0, 3}, {3, 5, 1}, {0, 4, 5}, {5, 1, 3}, {4, 3, 0}};
        checkExperts(ROWS, choices, 8, 23);
    }

    /**
     * One expert chosen by every row of a wide chunk: its assignments span several tiles and both
     * halves of each, the others' a part of one.
     */
    @Test
    public void anExpertChosenByEveryRowSpansSeveralTiles() throws Exception {
        int rows = 256;
        int[][] choices = new int[200][];
        for (int r = 0; r < choices.length; r++) {
            choices[r] = new int[] {5, r % 5, 6 + (r % 2)};
        }
        checkExperts(rows, choices, 8, 29);
    }

    /**
     * Runs the grouping, the experts' up projection, its activation, the down projection and the
     * combine over {@code choices.length} active rows of {@code rows}, and checks every stage
     * against the host. Rows past the active ones choose expert 7, which no kernel may act on.
     */
    private static void checkExperts(int rows, int[][] choices, int experts, long seed)
            throws Exception {
        assumeTrue("CUDA only (tensor cores)", TensorCoreSupport.isTensorCoreCapableBackend());
        int active = choices.length;
        int used = choices[0].length;
        int latent = 256, hidden = 512;
        float limit = 16f, eps = 1e-5f;
        Random rng = new Random(seed);
        byte[] upBytes = new byte[experts * hidden * latent / 32 * 17];
        byte[] downBytes = new byte[experts * latent * hidden / 32 * 17];
        double[] upW = mxfp4(upBytes, experts * hidden, latent, rng);
        double[] downW = mxfp4(downBytes, experts * latent, hidden, rng);
        IntArray up = ints(upBytes);
        IntArray down = ints(downBytes);
        IntArray ids = new IntArray(rows * used);
        FloatArray weights = new FloatArray(rows * used);
        for (int i = 0; i < rows * used; i++) {
            ids.set(i, 7);
        }
        for (int r = 0; r < active; r++) {
            for (int k = 0; k < used; k++) {
                ids.set(r * used + k, choices[r][k]);
                weights.set(r * used + k, 0.2f + 0.1f * k + 0.05f * (r % 7));
            }
        }
        FloatArray x = gaussian(rows * latent, rng, 0.2f);
        HalfFloatArray xHalf = new HalfFloatArray(rows * latent);
        for (int i = 0; i < x.getSize(); i++) {
            xHalf.set(i, new HalfFloat(x.get(i)));
        }
        FloatArray norm = gaussian(latent, rng, 0.5f);
        int maxTiles = Qwen35MoeBatchKernels.maxTiles(rows * used, experts);
        IntArray sortedToken = new IntArray(rows * used);
        IntArray position = new IntArray(rows * used);
        IntArray tiles = new IntArray(1 + 3 * maxTiles);
        FloatArray hiddenOut = new FloatArray(rows * used * hidden);
        HalfFloatArray hiddenHalf = new HalfFloatArray(rows * used * hidden);
        FloatArray expertOut = new FloatArray(rows * used * latent);
        FloatArray sum = new FloatArray(rows * latent);
        HalfFloatArray sumHalf = new HalfFloatArray(rows * latent);
        IntArray info = new IntArray(3);
        info.set(1, active);

        TaskGraph g =
                new TaskGraph("moe" + rows)
                        .transferToDevice(
                                DataTransferMode.EVERY_EXECUTION,
                                up,
                                down,
                                ids,
                                weights,
                                xHalf,
                                norm,
                                sortedToken,
                                position,
                                tiles,
                                hiddenOut,
                                hiddenHalf,
                                expertOut,
                                sum,
                                sumHalf,
                                info)
                        .task(
                                "group",
                                Qwen35MoeBatchKernels::groupByExpert,
                                new KernelContext(),
                                ids,
                                info,
                                sortedToken,
                                position,
                                tiles,
                                experts,
                                used,
                                rows)
                        .task(
                                "up",
                                GroupedExpertMmaKernels::groupedExpertMmaMXFP4,
                                new KernelContext(),
                                xHalf,
                                hiddenOut,
                                up,
                                tiles,
                                sortedToken,
                                1,
                                latent,
                                hidden)
                        .task(
                                "relu",
                                NemochonkBatchKernels::squaredReluToHalf,
                                new KernelContext(),
                                hiddenOut,
                                hiddenHalf,
                                info,
                                used * hidden,
                                limit)
                        .task(
                                "down",
                                GroupedExpertMmaKernels::groupedExpertMmaMXFP4,
                                new KernelContext(),
                                hiddenHalf,
                                expertOut,
                                down,
                                tiles,
                                sortedToken,
                                0,
                                hidden,
                                latent)
                        .task(
                                "combine",
                                NemochonkBatchKernels::combineNormRows,
                                new KernelContext(),
                                expertOut,
                                position,
                                weights,
                                norm,
                                sum,
                                sumHalf,
                                info,
                                latent,
                                used,
                                eps)
                        .transferToHost(
                                DataTransferMode.EVERY_EXECUTION,
                                sortedToken,
                                position,
                                tiles,
                                hiddenOut,
                                hiddenHalf,
                                expertOut,
                                sum,
                                sumHalf);
        String name = "moe" + rows;
        GridScheduler s = new GridScheduler();
        s.addWorkerGrid(name + ".group", groups(1, Qwen35MoeBatchKernels.GROUP_THREADS));
        s.addWorkerGrid(
                name + ".up",
                groups(
                        GroupedExpertMmaKernels.splitWorkgroups(maxTiles, hidden),
                        GroupedExpertMmaKernels.THREADS));
        s.addWorkerGrid(name + ".relu", lanes(rows * used * hidden, 128));
        s.addWorkerGrid(
                name + ".down",
                groups(
                        GroupedExpertMmaKernels.splitWorkgroups(maxTiles, latent),
                        GroupedExpertMmaKernels.THREADS));
        s.addWorkerGrid(name + ".combine", groups(rows, NemochonkBatchKernels.GROUP));
        run(g, s);

        // The grouping: every assignment has its own sorted row, which holds its token, and every
        // row of a tile belongs to the tile's expert.
        int assignments = active * used;
        int[] assignmentOf = new int[assignments];
        Arrays.fill(assignmentOf, -1);
        for (int a = 0; a < assignments; a++) {
            int row = position.get(a);
            assertTrue("sorted row of " + a, row >= 0 && row < assignments);
            assertEquals("second assignment at sorted row " + row, -1, assignmentOf[row]);
            assignmentOf[row] = a;
            assertEquals("token of sorted row " + row, a / used, sortedToken.get(row));
        }
        int covered = 0;
        for (int t = 0; t < tiles.get(0); t++) {
            int e = tiles.get(1 + 3 * t);
            int first = tiles.get(2 + 3 * t);
            int count = tiles.get(3 + 3 * t);
            assertTrue("tile " + t + " rows", count >= 1 && count <= 64);
            for (int row = first; row < first + count; row++) {
                assertEquals("expert of sorted row " + row, e, ids.get(assignmentOf[row]));
            }
            covered += count;
        }
        assertEquals("every assignment tiled", assignments, covered);

        for (int r = 0; r < active; r++) {
            double[] summed = new double[latent];
            for (int k = 0; k < used; k++) {
                int a = r * used + k;
                int row = position.get(a);
                int e = ids.get(a);
                // Each stage against its own input as the device holds it: the operands enter
                // the MMA in FP16, the latent row and then the activated hidden row.
                double[] h = new double[hidden];
                for (int o = 0; o < hidden; o++) {
                    double v = 0;
                    for (int c = 0; c < latent; c++) {
                        float xc = xHalf.get(r * latent + c).getFloat32();
                        v += upW[(e * hidden + o) * latent + c] * xc;
                    }
                    float u = hiddenOut.get(row * hidden + o);
                    assertClose("up of " + a, v, u);
                    double clamped = Math.max(limit * Math.tanh(u / limit), 0);
                    HalfFloat activated = hiddenHalf.get(row * hidden + o);
                    assertHalf("activated hidden of " + a, (float) (clamped * clamped), activated);
                    h[o] = activated.getFloat32();
                }
                for (int o = 0; o < latent; o++) {
                    double v = 0;
                    for (int c = 0; c < hidden; c++) {
                        v += downW[(e * latent + o) * hidden + c] * h[c];
                    }
                    assertClose("down of " + a, v, expertOut.get(row * latent + o));
                    summed[o] += weights.get(a) * v;
                }
            }
            double inv = rms(summed, 0, latent, eps);
            for (int c = 0; c < latent; c++) {
                assertClose(
                        "sum of row " + r, norm.get(c) * inv * summed[c], sum.get(r * latent + c));
                assertHalf(
                        "sum of row " + r + " in FP16",
                        sum.get(r * latent + c),
                        sumHalf.get(r * latent + c));
            }
        }
        // Nothing past the active assignments and rows is written.
        for (int i = assignments * hidden; i < rows * used * hidden; i++) {
            assertEquals("padding hidden written at " + i, 0f, hiddenOut.get(i), 0f);
        }
        for (int i = assignments * latent; i < rows * used * latent; i++) {
            assertEquals("padding expert out written at " + i, 0f, expertOut.get(i), 0f);
        }
        for (int i = active * latent; i < rows * latent; i++) {
            assertEquals("padding sum written at " + i, 0f, sum.get(i), 0f);
        }
    }
}

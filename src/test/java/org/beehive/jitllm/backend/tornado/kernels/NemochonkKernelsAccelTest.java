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

import java.util.Random;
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
 * The {@code nemochonk} decode kernels, each against a host evaluation in double precision of what
 * the host reference computes: the residual streams, the rectangular multi-step delta product over
 * two tokens, the gated norm, the decay, the offset projection and the latent MXFP4 experts.
 */
public class NemochonkKernelsAccelTest {

    private static final double TOLERANCE = 2e-4;

    private static FloatArray gaussian(int n, Random rng, float scale) {
        FloatArray a = new FloatArray(n);
        for (int i = 0; i < n; i++) {
            a.set(i, (float) rng.nextGaussian() * scale);
        }
        return a;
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

    private static void assertAll(String what, double[] expected, FloatArray actual, int offset) {
        for (int i = 0; i < expected.length; i++) {
            assertClose(what + "[" + i + "]", expected[i], actual.get(offset + i));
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
    public void theStreamsAreReadWrittenAndSummedAsTheHostDoes() throws Exception {
        int dim = 3072, n = 3;
        float eps = 1e-5f;
        Random rng = new Random(1);
        FloatArray streams = gaussian(n * dim, rng, 1f);
        FloatArray next = new FloatArray(n * dim);
        FloatArray read = gaussian(n, rng, 0.7f);
        FloatArray norm = gaussian(dim, rng, 0.3f);
        FloatArray mix = gaussian(n * n, rng, 0.6f);
        FloatArray write = gaussian(n, rng, 0.8f);
        FloatArray y = gaussian(dim, rng, 1f);
        FloatArray x = new FloatArray(dim);
        FloatArray head = new FloatArray(dim);

        double[] s0 = new double[n * dim];
        for (int i = 0; i < n * dim; i++) {
            s0[i] = streams.get(i);
        }
        double[] mixed = new double[dim];
        for (int i = 0; i < dim; i++) {
            for (int s = 0; s < n; s++) {
                mixed[i] += read.get(s) * s0[s * dim + i];
            }
        }
        double inv = rms(mixed, 0, dim, eps);
        double[] expectedX = new double[dim];
        for (int i = 0; i < dim; i++) {
            expectedX[i] = norm.get(i) * inv * mixed[i];
        }
        double[] s1 = new double[n * dim];
        for (int m = 0; m < n; m++) {
            for (int i = 0; i < dim; i++) {
                double v = write.get(m) * y.get(i);
                for (int k = 0; k < n; k++) {
                    v += mix.get(m * n + k) * s0[k * dim + i];
                }
                s1[m * dim + i] = v;
            }
        }
        double[] expectedHead = new double[dim];
        for (int i = 0; i < dim; i++) {
            for (int s = 0; s < n; s++) {
                expectedHead[i] += read.get(s) * s1[s * dim + i];
            }
        }

        TaskGraph g =
                new TaskGraph("streams")
                        .transferToDevice(
                                DataTransferMode.EVERY_EXECUTION,
                                streams,
                                next,
                                read,
                                norm,
                                mix,
                                write,
                                y)
                        .task(
                                "read",
                                NemochonkKernels::streamRead,
                                new KernelContext(),
                                streams,
                                read,
                                norm,
                                x,
                                dim,
                                n,
                                eps)
                        .task(
                                "write",
                                NemochonkKernels::streamWrite,
                                new KernelContext(),
                                streams,
                                next,
                                mix,
                                write,
                                y,
                                dim,
                                n)
                        .task(
                                "sum",
                                NemochonkKernels::streamSum,
                                new KernelContext(),
                                streams,
                                read,
                                head,
                                dim,
                                n)
                        .transferToHost(DataTransferMode.EVERY_EXECUTION, x, streams, head);
        GridScheduler s = new GridScheduler();
        s.addWorkerGrid("streams.read", groups(1, NemochonkKernels.GROUP));
        s.addWorkerGrid("streams.write", lanes(dim, 128));
        s.addWorkerGrid("streams.sum", lanes(dim, 128));
        run(g, s);

        assertAll("read", expectedX, x, 0);
        assertAll("write", s1, streams, 0);
        assertAll("head", expectedHead, head, 0);
    }

    /** Two tokens of three updates each, so the second starts from the state the first left. */
    @Test
    public void theDeltaProductRunsEveryStepOnTheRectangularState() throws Exception {
        int heads = 4, keyDim = 128, valueDim = 64, steps = 3, tokens = 2;
        int keyWidth = heads * keyDim, valueWidth = heads * valueDim;
        int channels = keyWidth + steps * (keyWidth + valueWidth);
        int stateSize = heads * keyDim * valueDim;
        int offset = stateSize; // the second recurrent block's slice
        float queryScale = (float) (1.0 / Math.sqrt(keyDim));
        Random rng = new Random(2);

        FloatArray state = new FloatArray(2 * stateSize);
        double[] reference = new double[stateSize];
        FloatArray out = new FloatArray(valueWidth);
        double[] expected = new double[valueWidth];
        for (int token = 0; token < tokens; token++) {
            FloatArray qkv = gaussian(channels, rng, 0.09f);
            FloatArray decay = new FloatArray(heads);
            FloatArray beta = new FloatArray(steps * heads);
            for (int h = 0; h < heads; h++) {
                decay.set(h, 0.5f + 0.45f * rng.nextFloat());
            }
            for (int i = 0; i < steps * heads; i++) {
                beta.set(i, rng.nextFloat());
            }

            for (int h = 0; h < heads; h++) {
                for (int t = 0; t < steps; t++) {
                    double g = t == 0 ? decay.get(h) : 1.0;
                    int kBase = keyWidth + t * keyWidth + h * keyDim;
                    int vBase = keyWidth * (1 + steps) + t * valueWidth + h * valueDim;
                    double b = beta.get(t * heads + h);
                    for (int j = 0; j < valueDim; j++) {
                        double prediction = 0;
                        for (int i = 0; i < keyDim; i++) {
                            int e = (h * keyDim + i) * valueDim + j;
                            reference[e] *= g;
                            prediction += reference[e] * qkv.get(kBase + i);
                        }
                        double delta = (qkv.get(vBase + j) - prediction) * b;
                        for (int i = 0; i < keyDim; i++) {
                            reference[(h * keyDim + i) * valueDim + j] +=
                                    qkv.get(kBase + i) * delta;
                        }
                    }
                }
                for (int j = 0; j < valueDim; j++) {
                    double o = 0;
                    for (int i = 0; i < keyDim; i++) {
                        o +=
                                reference[(h * keyDim + i) * valueDim + j]
                                        * qkv.get(h * keyDim + i)
                                        * queryScale;
                    }
                    expected[h * valueDim + j] = o;
                }
            }

            int columns = NemochonkKernels.DELTA_COLUMNS;
            int tiles = (valueDim + columns - 1) / columns;
            TaskGraph g =
                    new TaskGraph("dp")
                            .transferToDevice(
                                    DataTransferMode.EVERY_EXECUTION, qkv, decay, beta, state)
                            .task(
                                    "update",
                                    NemochonkKernels::deltaProduct,
                                    new KernelContext(),
                                    qkv,
                                    decay,
                                    beta,
                                    state,
                                    out,
                                    heads,
                                    keyDim,
                                    valueDim,
                                    steps,
                                    offset,
                                    queryScale)
                            .transferToHost(DataTransferMode.EVERY_EXECUTION, state, out);
            GridScheduler s = new GridScheduler();
            s.addWorkerGrid(
                    "dp.update",
                    groups(
                            heads * tiles,
                            NemochonkKernels.DELTA_COLUMNS * NemochonkKernels.DELTA_CHUNKS));
            run(g, s);

            assertAll("token " + token + " out", expected, out, 0);
            assertAll("token " + token + " state", reference, state, offset);
            for (int i = 0; i < offset; i++) {
                assertEquals("the other block's slice is untouched", 0f, state.get(i), 0f);
            }
        }
    }

    @Test
    public void theGateNormDecayAndClampedReluMatchTheHost() throws Exception {
        int heads = 24, headDim = 64, steps = 3, n = 5000;
        float eps = 1e-5f, decayMin = -2f, limit = 16f;
        Random rng = new Random(3);
        FloatArray values = gaussian(heads * headDim, rng, 1f);
        FloatArray gate = gaussian(heads * headDim, rng, 1.5f);
        FloatArray weight = gaussian(heads * headDim, rng, 0.5f);
        FloatArray decay = gaussian(heads, rng, 4f);
        decay.set(0, 30f); // past softplus's linear threshold
        FloatArray dtBias = gaussian(heads, rng, 1f);
        FloatArray a = new FloatArray(heads);
        for (int h = 0; h < heads; h++) {
            a.set(h, (float) -Math.exp(rng.nextGaussian()));
        }
        FloatArray beta = gaussian(steps * heads, rng, 2f);
        FloatArray relu = gaussian(n, rng, 12f);

        double[] gated = new double[heads * headDim];
        double[] expectedValues = new double[heads * headDim];
        for (int e = 0; e < heads * headDim; e++) {
            double z = gate.get(e);
            gated[e] = values.get(e) * (z / (1 + Math.exp(-z)));
        }
        for (int h = 0; h < heads; h++) {
            double inv = rms(gated, h * headDim, headDim, eps);
            for (int i = 0; i < headDim; i++) {
                int e = h * headDim + i;
                expectedValues[e] = weight.get(e) * inv * gated[e];
            }
        }
        double[] expectedDecay = new double[heads];
        for (int h = 0; h < heads; h++) {
            double z = decay.get(h) + dtBias.get(h);
            double sp = z > 20 ? z : Math.log1p(Math.exp(z));
            double g = Math.min(Math.max(sp * a.get(h), decayMin), 0);
            expectedDecay[h] = Math.exp(g);
        }
        double[] expectedBeta = new double[steps * heads];
        for (int i = 0; i < steps * heads; i++) {
            expectedBeta[i] = 1 / (1 + Math.exp(-beta.get(i)));
        }
        double[] expectedRelu = new double[n];
        for (int i = 0; i < n; i++) {
            double r = Math.max(limit * Math.tanh(relu.get(i) / limit), 0);
            expectedRelu[i] = r * r;
        }

        TaskGraph g =
                new TaskGraph("misc")
                        .transferToDevice(
                                DataTransferMode.EVERY_EXECUTION,
                                values,
                                gate,
                                weight,
                                decay,
                                dtBias,
                                a,
                                beta,
                                relu)
                        .task(
                                "norm",
                                NemochonkKernels::gateThenNorm,
                                new KernelContext(),
                                values,
                                gate,
                                weight,
                                heads,
                                headDim,
                                eps)
                        .task(
                                "decay",
                                NemochonkKernels::decayAndBeta,
                                new KernelContext(),
                                decay,
                                dtBias,
                                a,
                                beta,
                                heads,
                                steps * heads,
                                decayMin,
                                1)
                        .task(
                                "relu",
                                NemochonkKernels::squaredRelu,
                                new KernelContext(),
                                relu,
                                n,
                                limit)
                        .transferToHost(
                                DataTransferMode.EVERY_EXECUTION, values, decay, beta, relu);
        GridScheduler s = new GridScheduler();
        s.addWorkerGrid("misc.norm", groups(heads, NemochonkKernels.GROUP));
        s.addWorkerGrid("misc.decay", lanes(steps * heads, 32));
        s.addWorkerGrid("misc.relu", lanes(n, 128));
        run(g, s);

        assertAll("gated norm", expectedValues, values, 0);
        assertAll("decay", expectedDecay, decay, 0);
        assertAll("beta", expectedBeta, beta, 0);
        assertAll("relu", expectedRelu, relu, 0);
    }

    @Test
    public void aProjectionLandsAtItsOffset() throws Exception {
        int cols = 3072, rows = 700, offset = 300, local = 128;
        Random rng = new Random(4);
        FloatArray x = gaussian(cols, rng, 1f);
        HalfFloatArray w = new HalfFloatArray(rows * cols);
        double[] expected = new double[rows];
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                HalfFloat h = new HalfFloat((float) rng.nextGaussian() * 0.02f);
                w.set(r * cols + c, h);
                expected[r] += h.getFloat32() * x.get(c);
            }
        }
        FloatArray out = new FloatArray(offset + rows + 5);
        out.init(-7f);

        TaskGraph g =
                new TaskGraph("mv")
                        .transferToDevice(DataTransferMode.EVERY_EXECUTION, x, w, out)
                        .task(
                                "mv",
                                NemochonkKernels::matVec,
                                new KernelContext(),
                                x,
                                out,
                                w,
                                cols,
                                rows,
                                offset,
                                local)
                        .transferToHost(DataTransferMode.EVERY_EXECUTION, out);
        GridScheduler s = new GridScheduler();
        s.addWorkerGrid("mv.mv", groups(rows, local));
        run(g, s);

        assertAll("row", expected, out, offset);
        for (int i = 0; i < offset; i++) {
            assertEquals("before the offset", -7f, out.get(i), 0f);
        }
        for (int i = offset + rows; i < out.getSize(); i++) {
            assertEquals("after the rows", -7f, out.get(i), 0f);
        }
    }

    /** MXFP4 rows as the file stores them: the exponent byte, then 16 bytes of two nibbles. */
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

    @Test
    public void theLatentExpertsMatchTheHost() throws Exception {
        int experts = 6, used = 3, latent = 256, hidden = 512;
        float limit = 16f, eps = 1e-5f;
        Random rng = new Random(5);
        byte[] upBytes = new byte[experts * hidden * latent / 32 * 17];
        byte[] downBytes = new byte[experts * latent * hidden / 32 * 17];
        double[] upW = mxfp4(upBytes, experts * hidden, latent, rng);
        double[] downW = mxfp4(downBytes, experts * latent, hidden, rng);
        IntArray up = ints(upBytes);
        IntArray down = ints(downBytes);
        IntArray selected = new IntArray(used);
        selected.set(0, 5);
        selected.set(1, 0);
        selected.set(2, 3);
        FloatArray weights = new FloatArray(used);
        weights.set(0, 0.5f);
        weights.set(1, 0.3f);
        weights.set(2, 0.2f);
        FloatArray x = gaussian(latent, rng, 0.2f);
        FloatArray norm = gaussian(latent, rng, 0.5f);
        FloatArray hiddenOut = new FloatArray(used * hidden);
        FloatArray expertOut = new FloatArray(used * latent);
        FloatArray sum = new FloatArray(latent);

        double[] expectedHidden = new double[used * hidden];
        double[] expectedOut = new double[used * latent];
        double[] summed = new double[latent];
        for (int slot = 0; slot < used; slot++) {
            int e = selected.get(slot);
            for (int r = 0; r < hidden; r++) {
                double v = 0;
                for (int c = 0; c < latent; c++) {
                    v += upW[(e * hidden + r) * latent + c] * x.get(c);
                }
                double clamped = Math.max(limit * Math.tanh(v / limit), 0);
                expectedHidden[slot * hidden + r] = (float) (clamped * clamped);
            }
            for (int r = 0; r < latent; r++) {
                double v = 0;
                for (int c = 0; c < hidden; c++) {
                    v += downW[(e * latent + r) * hidden + c] * expectedHidden[slot * hidden + c];
                }
                expectedOut[slot * latent + r] = v;
                summed[r] += weights.get(slot) * v;
            }
        }
        double inv = rms(summed, 0, latent, eps);
        double[] expectedSum = new double[latent];
        for (int c = 0; c < latent; c++) {
            expectedSum[c] = norm.get(c) * inv * summed[c];
        }

        int rows = NemochonkKernels.EXPERT_ROWS;
        TaskGraph g =
                new TaskGraph("moe")
                        .transferToDevice(
                                DataTransferMode.EVERY_EXECUTION,
                                up,
                                down,
                                selected,
                                weights,
                                x,
                                norm)
                        .task(
                                "up",
                                NemochonkKernels::expertsUp,
                                new KernelContext(),
                                x,
                                selected,
                                up,
                                hiddenOut,
                                latent,
                                hidden,
                                used,
                                limit)
                        .task(
                                "down",
                                NemochonkKernels::expertsDown,
                                new KernelContext(),
                                hiddenOut,
                                selected,
                                down,
                                expertOut,
                                latent,
                                hidden,
                                used)
                        .task(
                                "combine",
                                NemochonkKernels::expertsCombineNorm,
                                new KernelContext(),
                                expertOut,
                                weights,
                                norm,
                                sum,
                                latent,
                                used,
                                eps)
                        .transferToHost(
                                DataTransferMode.EVERY_EXECUTION, hiddenOut, expertOut, sum);
        GridScheduler s = new GridScheduler();
        s.addWorkerGrid(
                "moe.up", groups((used * hidden + rows - 1) / rows, NemochonkKernels.GROUP));
        s.addWorkerGrid("moe.down", groups(used * latent / rows, NemochonkKernels.GROUP));
        s.addWorkerGrid("moe.combine", groups(1, NemochonkKernels.GROUP));
        run(g, s);

        assertAll("hidden", expectedHidden, hiddenOut, 0);
        assertAll("expert out", expectedOut, expertOut, 0);
        assertAll("routed sum", expectedSum, sum, 0);
    }
}

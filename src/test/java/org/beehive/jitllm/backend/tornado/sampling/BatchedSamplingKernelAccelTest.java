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
package org.beehive.jitllm.backend.tornado.sampling;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import java.util.Random;
import org.beehive.jitllm.backend.tornado.kernels.BatchedSamplingKernels;
import org.beehive.jitllm.backend.tornado.kernels.TransformerBatchPrefillKernels;
import org.beehive.jitllm.inference.Logits;
import org.beehive.jitllm.inference.sampler.ProcessingSampler;
import org.beehive.jitllm.inference.sampler.SamplingParams;
import org.beehive.jitllm.runtime.batch.SlotSampling;
import org.beehive.jitllm.tensor.standard.ArrayFloatTensor;
import org.junit.Test;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.WorkerGrid1D;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

/**
 * Class B: the device sampler on the accelerator, over fixed logits rows, scored against the CPU:
 * its draws against {@code ProcessingSampler}'s distribution (chi-square), its tokens against its
 * host twin {@link ThresholdSampler}, greedy rows against the argmax, and its cost against the
 * argmax alone.
 *
 * <p>Needs no model and no tensor cores: the two kernels are plain KernelContext code, so this runs
 * on whichever backend the suite selects, OpenCL included.
 */
public class BatchedSamplingKernelAccelTest {

    /** Llama 3's vocabulary: five id digits, and the row length the engine sees. */
    private static final int LLAMA_VOCAB = 128_256;

    /** One plan: argmax then sample, as the batched logits graph runs them. */
    private static final class Rig implements AutoCloseable {
        final int rows;
        final int vocab;
        final FloatArray logits;
        final IntArray tokens;
        final FloatArray floats;
        final IntArray ints;
        final TornadoExecutionPlan plan;
        final GridScheduler scheduler;

        Rig(String name, int rows, int vocab, boolean withSampler) {
            this(name, rows, vocab, withSampler, true);
        }

        /** {@code logitsEveryRun} false uploads the logits once, as the engine never does. */
        Rig(String name, int rows, int vocab, boolean withSampler, boolean logitsEveryRun) {
            this.rows = rows;
            this.vocab = vocab;
            this.logits = new FloatArray(rows * vocab);
            this.tokens = new IntArray(rows);
            this.floats = new FloatArray(rows * BatchedSamplingKernels.FLOATS_PER_SLOT);
            this.ints = new IntArray(rows * BatchedSamplingKernels.INTS_PER_SLOT);
            KernelContext context = new KernelContext();
            TaskGraph graph =
                    new TaskGraph(name)
                            .transferToDevice(
                                    logitsEveryRun
                                            ? DataTransferMode.EVERY_EXECUTION
                                            : DataTransferMode.FIRST_EXECUTION,
                                    logits)
                            .transferToDevice(DataTransferMode.EVERY_EXECUTION, floats, ints)
                            .task(
                                    "argmax",
                                    TransformerBatchPrefillKernels::batchedArgmaxLogits,
                                    context,
                                    logits,
                                    tokens,
                                    vocab);
            if (withSampler) {
                graph.task(
                        "sample",
                        BatchedSamplingKernels::batchedSampleLogits,
                        context,
                        logits,
                        tokens,
                        floats,
                        ints,
                        vocab,
                        ThresholdSampler.idDigits(vocab));
            }
            graph.transferToHost(DataTransferMode.EVERY_EXECUTION, tokens);
            this.scheduler = new GridScheduler();
            scheduler.addWorkerGrid(name + ".argmax", grid(rows * 256, 256));
            scheduler.addWorkerGrid(
                    name + ".sample",
                    grid(
                            rows * BatchedSamplingKernels.LOCAL_SIZE,
                            BatchedSamplingKernels.LOCAL_SIZE));
            this.plan = new TornadoExecutionPlan(graph.snapshot());
        }

        void row(int r, float[] values) {
            for (int i = 0; i < vocab; i++) {
                logits.set(r * vocab + i, values[i]);
            }
        }

        void params(int r, SlotSampling s) {
            int f = r * BatchedSamplingKernels.FLOATS_PER_SLOT;
            floats.set(f, s.temperature());
            floats.set(f + 1, s.topP());
            floats.set(f + 2, s.minP());
            int i = r * BatchedSamplingKernels.INTS_PER_SLOT;
            ints.set(i, s.topK());
            ints.set(i + 1, (int) s.seed());
            ints.set(i + 2, (int) (s.seed() >>> 32));
            ints.set(i + 3, s.step());
        }

        int[] run() {
            plan.withGridScheduler(scheduler).execute();
            int[] out = new int[rows];
            for (int r = 0; r < rows; r++) {
                out[r] = tokens.get(r);
            }
            return out;
        }

        @Override
        public void close() throws Exception {
            plan.close();
        }
    }

    private static WorkerGrid1D grid(int global, int local) {
        WorkerGrid1D grid = new WorkerGrid1D(global);
        grid.setLocalWork(local, 1, 1);
        return grid;
    }

    private static SlotSampling at(SlotSampling s, long seed, int step) {
        return new SlotSampling(s.temperature(), s.topK(), s.topP(), s.minP(), seed, step);
    }

    /**
     * The device's draws over one fixed row follow ProcessingSampler's distribution, for several
     * settings: each is a chi-square test against the sort-based kept distribution, and the CPU
     * sampler is held to the same test on the same row, so both are measured with one ruler.
     */
    @Test
    public void drawsMatchTheCpuSamplerDistribution() throws Exception {
        int vocab = 256;
        int rows = 64;
        int executions = 400;
        float[] row = ThresholdSamplerTest.row(new Random(2026), vocab, 0);
        SlotSampling[] settings = {
            new SlotSampling(1.0f, 0, 1.0f, 0f, 0L, 0),
            new SlotSampling(0.7f, 20, 1.0f, 0f, 0L, 0),
            new SlotSampling(0.8f, 0, 0.9f, 0f, 0L, 0),
            new SlotSampling(1.2f, 0, 1.0f, 0.05f, 0L, 0),
            new SlotSampling(0.9f, 40, 0.95f, 0.02f, 0L, 0),
        };
        try (Rig rig = new Rig("samplingChi", rows, vocab, true)) {
            for (int r = 0; r < rows; r++) {
                rig.row(r, row);
            }
            for (SlotSampling setting : settings) {
                double[] expected = SamplingStatistics.keptDistribution(row, vocab, setting);
                int[] device = new int[vocab];
                for (int e = 0; e < executions; e++) {
                    for (int r = 0; r < rows; r++) {
                        rig.params(r, at(setting, 77L, e * rows + r));
                    }
                    for (int token : rig.run()) {
                        device[token]++;
                    }
                }
                int[] cpu = new int[vocab];
                ProcessingSampler sampler =
                        new ProcessingSampler(
                                vocab,
                                new SamplingParams(
                                        setting.temperature(),
                                        setting.topP(),
                                        setting.topK(),
                                        setting.minP(),
                                        1f,
                                        0f,
                                        0f,
                                        77L));
                Logits logits = Logits.of(new ArrayFloatTensor(row.clone()));
                for (int n = 0; n < rows * executions; n++) {
                    cpu[sampler.sampleToken(logits)]++;
                }
                double[] onDevice = SamplingStatistics.chiSquare(device, expected);
                double[] onCpu = SamplingStatistics.chiSquare(cpu, expected);
                System.out.printf(
                        "[device-sampling chi2] %s: device %.1f, cpu %.1f, df %d, critical %.1f%n",
                        setting,
                        onDevice[0],
                        onCpu[0],
                        (int) onDevice[1],
                        SamplingStatistics.critical(onDevice[1]));
                assertTrue(
                        setting + " device chi2 " + onDevice[0],
                        onDevice[0] < SamplingStatistics.critical(onDevice[1]));
                assertTrue(
                        setting + " cpu chi2 " + onCpu[0],
                        onCpu[0] < SamplingStatistics.critical(onCpu[1]));
            }
        }
    }

    /**
     * Over the full Llama vocabulary, mixed greedy and sampled rows in one launch: greedy rows are
     * exactly what the argmax-only plan returns (its own tie-breaking included — rows with exact
     * ties are part of the mix), and sampled rows draw the same token as the host twin — same
     * Philox numbers, same kept set — barring a device exp/log rounding that reorders two
     * near-equal race scores.
     */
    @Test
    public void mixedRowsMatchTheHostTwinAndGreedyRowsStayArgmax() throws Exception {
        int rows = 16;
        SlotSampling[] settings = {
            SlotSampling.GREEDY,
            new SlotSampling(0.8f, 0, 0.95f, 0f, 0L, 0),
            new SlotSampling(1.0f, 50, 1.0f, 0f, 0L, 0),
            new SlotSampling(0.7f, 0, 1.0f, 0.05f, 0L, 0),
            new SlotSampling(1.0f, 0, 1.0f, 0f, 0L, 0),
            new SlotSampling(0.6f, 40, 0.9f, 0.02f, 0L, 0),
            new SlotSampling(1.5f, 1, 1.0f, 0f, 0L, 0),
            SlotSampling.GREEDY,
        };
        Random random = new Random(5);
        float[][] values = new float[rows][];
        int sampled = 0;
        int agree = 0;
        for (int r = 0; r < rows; r++) {
            values[r] = ThresholdSamplerTest.row(random, LLAMA_VOCAB, r % 4);
        }
        int[] argmaxOnly;
        try (Rig rig = new Rig("samplingArgmaxOnly", rows, LLAMA_VOCAB, false)) {
            for (int r = 0; r < rows; r++) {
                rig.row(r, values[r]);
            }
            argmaxOnly = rig.run();
        }
        try (Rig rig = new Rig("samplingTwin", rows, LLAMA_VOCAB, true)) {
            for (int r = 0; r < rows; r++) {
                rig.row(r, values[r]);
            }
            for (int run = 0; run < 8; run++) {
                SlotSampling[] used = new SlotSampling[rows];
                for (int r = 0; r < rows; r++) {
                    used[r] = at(settings[(r + run) % settings.length], 1000L + r, run);
                    if (used[r].isGreedy()) {
                        used[r] = SlotSampling.GREEDY;
                    }
                    rig.params(r, used[r]);
                }
                int[] tokens = rig.run();
                for (int r = 0; r < rows; r++) {
                    if (used[r].isGreedy()) {
                        assertEquals(
                                "greedy row " + r + " is the argmax-only plan's token",
                                argmaxOnly[r],
                                tokens[r]);
                    } else {
                        int expected = ThresholdSampler.sample(values[r], LLAMA_VOCAB, used[r]);
                        sampled++;
                        if (expected == tokens[r]) {
                            agree++;
                        } else {
                            System.out.printf(
                                    "[device-sampling twin] row %d %s: device %d host %d%n",
                                    r, used[r], tokens[r], expected);
                        }
                    }
                }
            }
        }
        System.out.printf("[device-sampling twin] %d/%d sampled rows agree%n", agree, sampled);
        assertTrue(agree + "/" + sampled, agree >= sampled * 0.97);
    }

    /**
     * The same seed and step give the same token wherever the row sits and whatever is beside it.
     */
    @Test
    public void aDrawDependsOnItsSeedAndStepNotItsRow() throws Exception {
        int rows = 8;
        float[] row = ThresholdSamplerTest.row(new Random(9), LLAMA_VOCAB, 0);
        SlotSampling target = new SlotSampling(0.9f, 0, 0.95f, 0f, 4242L, 17);
        try (Rig rig = new Rig("samplingRows", rows, LLAMA_VOCAB, true)) {
            Integer first = null;
            Random noise = new Random(1);
            for (int place = 0; place < rows; place++) {
                for (int r = 0; r < rows; r++) {
                    rig.row(r, r == place ? row : ThresholdSamplerTest.row(noise, LLAMA_VOCAB, 1));
                    rig.params(
                            r,
                            r == place
                                    ? target
                                    : new SlotSampling(1f, 10, 0.8f, 0f, noise.nextLong(), r));
                }
                int token = rig.run()[place];
                if (first == null) {
                    first = token;
                }
                assertEquals("row " + place, (int) first, token);
            }
        }
    }

    /** What the sampler adds to the argmax, per launch over the full vocabulary. Reported only. */
    @Test
    public void reportsTheCostOverTheArgmax() throws Exception {
        for (int rows : new int[] {8, 16}) {
            float[][] values = new float[rows][];
            Random random = new Random(rows);
            for (int r = 0; r < rows; r++) {
                values[r] = ThresholdSamplerTest.row(random, LLAMA_VOCAB, 1);
            }
            double argmax = time("costArgmax" + rows, rows, values, null, false);
            double greedy = time("costGreedy" + rows, rows, values, SlotSampling.GREEDY, true);
            double temperature =
                    time(
                            "costT" + rows,
                            rows,
                            values,
                            new SlotSampling(0.8f, 0, 1f, 0f, 1L, 0),
                            true);
            double topP =
                    time(
                            "costP" + rows,
                            rows,
                            values,
                            new SlotSampling(0.8f, 0, 0.95f, 0f, 1L, 0),
                            true);
            double all =
                    time(
                            "costAll" + rows,
                            rows,
                            values,
                            new SlotSampling(0.8f, 50, 0.95f, 0.05f, 1L, 0),
                            true);
            System.out.printf(
                    "[device-sampling cost] B=%d vocab=%d: argmax %.3f ms; +sampler all-greedy %.3f;"
                            + " T=0.8 %.3f; T=0.8 top_p=0.95 %.3f; T=0.8 top_k=50 top_p=0.95"
                            + " min_p=0.05 %.3f (ms per launch incl. upload)%n",
                    rows, LLAMA_VOCAB, argmax, greedy, temperature, topP, all);
        }
    }

    private static double time(
            String name, int rows, float[][] values, SlotSampling setting, boolean sampler)
            throws Exception {
        // The logits stay on the device, as they do in the batched plan, so the time is the
        // kernels' and the small parameter upload's.
        try (Rig rig = new Rig(name, rows, LLAMA_VOCAB, sampler, false)) {
            for (int r = 0; r < rows; r++) {
                rig.row(r, values[r]);
                rig.params(r, setting == null ? SlotSampling.GREEDY : setting);
            }
            for (int i = 0; i < 20; i++) {
                rig.run();
            }
            int iterations = 100;
            long start = System.nanoTime();
            for (int i = 0; i < iterations; i++) {
                rig.run();
            }
            return (System.nanoTime() - start) / 1e6 / iterations;
        }
    }
}

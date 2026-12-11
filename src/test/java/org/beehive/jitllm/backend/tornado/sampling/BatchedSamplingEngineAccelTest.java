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
import static org.junit.Assert.assertNotEquals;
import static org.junit.Assert.assertTrue;
import static org.junit.Assume.assumeTrue;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import org.beehive.jitllm.backend.tornado.TensorCoreSupport;
import org.beehive.jitllm.backend.tornado.batch.TornadoBatchExecutor;
import org.beehive.jitllm.engine.LLMEngine;
import org.beehive.jitllm.engine.RequestHandle;
import org.beehive.jitllm.engine.RequestState;
import org.beehive.jitllm.golden.GoldenFixture;
import org.beehive.jitllm.golden.GoldenFixture.Fixture;
import org.beehive.jitllm.inference.sampler.SamplingParams;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.model.format.ChatFormat;
import org.beehive.jitllm.model.loader.ModelLoader;
import org.beehive.jitllm.runtime.kv.KvCacheManager;
import org.beehive.jitllm.runtime.kv.KvLease;
import org.beehive.jitllm.runtime.kv.KvStorage;
import org.beehive.jitllm.runtime.kv.KvStorageFactories;
import org.beehive.jitllm.runtime.kv.KvStorageRequest;
import org.junit.AfterClass;
import org.junit.BeforeClass;
import org.junit.Test;

/**
 * Class B: on-device sampling through the whole engine on Llama-3.2-1B FP16 — greedy output
 * unchanged by sampled neighbours, a seed that reproduces its tokens whatever shares the batch and
 * whichever slot it lands in, mixed batches that complete, and the step time sampling costs.
 *
 * <p>{@code -Djitllm.samplingTest.batch=B} (default 4) sizes the batch, for measuring the step time
 * at B = 8 and 16.
 */
public class BatchedSamplingEngineAccelTest {

    private static final int BATCH = Integer.getInteger("jitllm.samplingTest.batch", 4);
    private static final int CONTEXT_LENGTH = 256;
    private static final int BLOCK_TOKENS = State.KV_BLOCK_SIZE;
    private static final int NEW_TOKENS = 32;

    private static Model model;
    private static KvCacheManager manager;
    private static TornadoBatchExecutor executor;
    private static LLMEngine engine;
    private static String previousBatch;

    @BeforeClass
    public static void load() throws Exception {
        Path file = GoldenFixture.locate(Fixture.LLAMA_3_2_1B_F16);
        assumeTrue(
                "environment absent: " + GoldenFixture.absentMessage(Fixture.LLAMA_3_2_1B_F16),
                file != null);
        assumeTrue(
                "the engine needs tensor-core MMA", TensorCoreSupport.isTensorCoreCapableBackend());
        previousBatch = System.getProperty("jitllm.prefillBatchSize");
        System.setProperty("jitllm.prefillBatchSize", String.valueOf(BATCH));
        model = ModelLoader.loadModel(file, CONTEXT_LENGTH, true, true);
        int blocksPerSlot = (CONTEXT_LENGTH + BLOCK_TOKENS - 1) / BLOCK_TOKENS;
        manager = KvCacheManager.sizedFor(BATCH, CONTEXT_LENGTH, BLOCK_TOKENS, 2048);
        KvStorage store =
                KvStorageFactories.single()
                        .create(
                                new KvStorageRequest(
                                        BATCH * blocksPerSlot,
                                        blocksPerSlot,
                                        BATCH,
                                        BLOCK_TOKENS,
                                        model.configuration().numberOfLayers(),
                                        model.kvCacheDim(),
                                        true));
        manager.attach(store);
        KvLease planLease = manager.acquire(BLOCK_TOKENS);
        State state = model.createNewState(planLease);
        executor = new TornadoBatchExecutor(model, state, store, BATCH, blocksPerSlot);
        planLease.close();
        engine = new LLMEngine(model, manager, executor, BATCH, 64);
    }

    @AfterClass
    public static void close() throws Exception {
        if (engine != null) {
            engine.close();
            executor.close();
            manager.close();
        }
        if (previousBatch == null) {
            System.clearProperty("jitllm.prefillBatchSize");
        } else {
            System.setProperty("jitllm.prefillBatchSize", previousBatch);
        }
    }

    private record Job(String prompt, SamplingParams params) {}

    private static int[] prompt(String text) {
        ChatFormat format = model.chatFormat();
        List<Integer> tokens = new ArrayList<>();
        tokens.add(format.getBeginOfText());
        tokens.addAll(format.encodeMessage(new ChatFormat.Message(ChatFormat.Role.USER, text)));
        tokens.addAll(format.encodeHeader(new ChatFormat.Message(ChatFormat.Role.ASSISTANT, "")));
        return tokens.stream().mapToInt(Integer::intValue).toArray();
    }

    /** Submits every job at once, in order, and steps until all are done. */
    private static List<List<Integer>> wave(List<Job> jobs) {
        List<RequestHandle> handles = new ArrayList<>();
        for (Job job : jobs) {
            handles.add(engine.addRequest(prompt(job.prompt), NEW_TOKENS, job.params, null));
        }
        int steps = 0;
        while (handles.stream().anyMatch(h -> !h.isTerminal()) && steps < 4096) {
            engine.step();
            steps++;
        }
        List<List<Integer>> out = new ArrayList<>();
        for (RequestHandle handle : handles) {
            assertEquals(RequestState.COMPLETED, handle.state());
            out.add(List.copyOf(handle.tokens()));
        }
        return out;
    }

    private static final String P1 = "Write a short poem about the sea.";
    private static final String P2 = "Name three colours.";
    private static final String P3 = "Tell me a short story about a robot learning to paint.";
    private static final String P4 = "What is the capital of France?";

    private static final SamplingParams SAMPLED_A = SamplingParams.of(0.9f, 0.95f, 7L);
    private static final SamplingParams SAMPLED_B =
            new SamplingParams(1.0f, 0.9f, 40, 0.05f, 1f, 0f, 0f, 8L);

    /** Greedy requests decode the same tokens whether their neighbours are greedy or sampled. */
    @Test
    public void greedyIsUnchangedBySampledNeighbours() {
        List<List<Integer>> alone =
                wave(
                        List.of(
                                new Job(P1, SamplingParams.GREEDY),
                                new Job(P2, SamplingParams.GREEDY)));
        List<Job> mixed = new ArrayList<>();
        mixed.add(new Job(P3, SAMPLED_A));
        mixed.add(new Job(P1, SamplingParams.GREEDY));
        if (BATCH > 2) {
            mixed.add(new Job(P4, SAMPLED_B));
        }
        mixed.add(new Job(P2, SamplingParams.GREEDY));
        List<List<Integer>> beside = wave(mixed);
        assertEquals("P1 greedy", alone.get(0), beside.get(1));
        assertEquals("P2 greedy", alone.get(1), beside.get(beside.size() - 1));
        System.out.println(
                "[device-sampling engine] greedy unchanged beside sampled: " + alone.get(0));
    }

    /**
     * A seeded request draws the same tokens alone, beside other sampled requests, and in another
     * slot; a different seed draws different ones, and neither is the greedy continuation.
     */
    @Test
    public void aSeedReproducesWhateverSharesTheBatch() {
        List<Integer> alone = wave(List.of(new Job(P3, SAMPLED_A))).get(0);

        List<Job> crowd = new ArrayList<>();
        crowd.add(new Job(P1, SAMPLED_B));
        if (BATCH > 2) {
            crowd.add(new Job(P4, SamplingParams.of(1.2f, 0.8f, 99L)));
        }
        crowd.add(new Job(P3, SAMPLED_A)); // a later slot than when it ran alone
        List<List<Integer>> crowded = wave(crowd);
        assertEquals(
                "the same seed, another slot, other neighbours",
                alone,
                crowded.get(crowded.size() - 1));

        List<Integer> otherSeed =
                wave(List.of(new Job(P3, SamplingParams.of(0.9f, 0.95f, 8L)))).get(0);
        List<Integer> greedy = wave(List.of(new Job(P3, SamplingParams.GREEDY))).get(0);
        assertNotEquals("another seed draws other tokens", alone, otherSeed);
        assertNotEquals("sampling is not the argmax", greedy, alone);
        System.out.println("[device-sampling engine] seed 7: " + alone);
        System.out.println("[device-sampling engine] seed 8: " + otherSeed);
    }

    /** Every slot sampled with different settings, alongside greedy, all completing. */
    @Test
    public void aFullMixedBatchCompletes() {
        List<Job> jobs = new ArrayList<>();
        String[] prompts = {P1, P2, P3, P4};
        for (int i = 0; i < BATCH; i++) {
            SamplingParams params =
                    switch (i % 4) {
                        case 0 -> SamplingParams.GREEDY;
                        case 1 -> SAMPLED_A;
                        case 2 -> SAMPLED_B;
                        default -> new SamplingParams(0.7f, 1f, 1, 0f, 1f, 0f, 0f, i);
                    };
            jobs.add(new Job(prompts[i % 4], params));
        }
        List<List<Integer>> out = wave(jobs);
        for (List<Integer> tokens : out) {
            assertTrue("every request produced tokens", !tokens.isEmpty());
        }
        if (BATCH > 3) {
            // top_k = 1 is the argmax whatever the temperature.
            List<Integer> greedyP4 = wave(List.of(new Job(P4, SamplingParams.GREEDY))).get(0);
            assertEquals("top_k=1 is greedy", greedyP4, out.get(3));
        }
    }

    /** The engine step with every slot greedy against every slot sampled. Reported only. */
    @Test
    public void reportsTheStepTimeOfSampling() {
        SamplingParams[] settings = {
            SamplingParams.GREEDY,
            SamplingParams.of(0.8f, 1f, 1L),
            SamplingParams.of(0.8f, 0.95f, 1L),
            new SamplingParams(0.8f, 0.95f, 50, 0.05f, 1f, 0f, 0f, 1L),
        };
        String[] names = {
            "greedy", "T=0.8", "T=0.8 top_p=0.95", "T=0.8 top_k=50 top_p=0.95 min_p=0.05"
        };
        wave(List.of(new Job(P1, settings[2]))); // warm-up
        StringBuilder report = new StringBuilder();
        for (int s = 0; s < settings.length; s++) {
            double best = Double.MAX_VALUE;
            for (int repeat = 0; repeat < 3; repeat++) {
                List<RequestHandle> handles = new ArrayList<>();
                for (int i = 0; i < BATCH; i++) {
                    handles.add(
                            engine.addRequest(
                                    new int[] {model.chatFormat().getBeginOfText()},
                                    64,
                                    settings[s],
                                    null));
                }
                engine.step(); // admission
                long start = System.nanoTime();
                int steps = 0;
                while (steps < 48 && handles.stream().anyMatch(h -> !h.isTerminal())) {
                    engine.step();
                    steps++;
                }
                best = Math.min(best, (System.nanoTime() - start) / 1e6 / steps);
                handles.forEach(engine::cancel);
                while (engine.step() > 0) {}
            }
            report.append(String.format("%s %.2f ms; ", names[s], best));
        }
        System.out.println("[device-sampling step] B=" + BATCH + ": " + report);
    }
}

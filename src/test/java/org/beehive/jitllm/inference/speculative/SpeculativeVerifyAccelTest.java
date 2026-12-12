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
package org.beehive.jitllm.inference.speculative;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;
import static org.junit.Assume.assumeTrue;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import org.beehive.jitllm.Options;
import org.beehive.jitllm.backend.tornado.TornadoBatchPrefillPass;
import org.beehive.jitllm.backend.tornado.TornadoVMMasterPlan;
import org.beehive.jitllm.backend.tornado.TornadoVMMasterPlanBatchPrefillDecode;
import org.beehive.jitllm.golden.GoldenFixture;
import org.beehive.jitllm.golden.GoldenFixture.Fixture;
import org.beehive.jitllm.inference.Logits;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.model.loader.ModelLoader;
import org.junit.Test;

// @formatter:off
/**
 * The speculative verifier against the decode path it stands in for, on a real model.
 *
 * <p>A greedy decode of the prompt's continuation is the reference: at each position, the argmax of
 * the decode logits. The verifier is then run over windows of that same continuation, and row
 * {@code r} of a window must name the reference's next token. A second case drafts wrong tokens
 * after the first row, accepts only that row, and decodes on from there: the decode must still
 * match the reference, which it can only do if the rejected rows' keys and values are never read.
 *
 * <p>The verifier and decode compute the same function through different kernels (FP16 activations
 * and per-row projections against decode's own), so a position whose top two logits are closer than
 * {@link #TIE_MARGIN} plus {@link #RELATIVE_TIE} of the top logit may legitimately go either way.
 * Those positions are counted and reported, not asserted.
 */
// @formatter:on
public class SpeculativeVerifyAccelTest {

    private static final float TIE_MARGIN = 0.25f;

    /**
     * The part of a tie that scales with the logits. Granite-3.3-2B's logits are near 1000, and
     * there a Q8_0 decode, which quantizes its activations, parted from the verifier at margins up
     * to 4.8 (0.5%): a CPU forward pass with FP32 activations chose the verifier's token at each.
     */
    private static final float RELATIVE_TIE = 0.01f;

    /** Whether two tokens {@code margin} apart, the better at {@code top}, nearly tie. */
    private static boolean tie(float margin, float top) {
        return margin < TIE_MARGIN + RELATIVE_TIE * Math.abs(top);
    }

    private static final int DRAFTED = 3;
    private static final int CONTINUATION = 24;

    private static final String PROMPT =
            "The following Java method computes the sum of an array. public static int sum(int[]"
                    + " values) { int total = 0; for (int i = 0; i < values.length; i++) { total"
                    + " += values[i]; } return total; } Rewrite it with a for-each loop.";

    @Test
    public void verifyRowsNameTheTokensDecodeChoosesOnLlamaQ8() throws Exception {
        Path model = GoldenFixture.locate(Fixture.LLAMA_3_2_1B_Q8_0);
        assumeTrue(
                "environment absent: " + GoldenFixture.absentMessage(Fixture.LLAMA_3_2_1B_Q8_0),
                model != null);
        check(model);
    }

    /** Extra models by path, for families and types without a pinned fixture. */
    @Test
    public void verifyRowsNameTheTokensDecodeChoosesOnListedModels() throws Exception {
        String listed = System.getProperty("jitllm.test.speculative.models");
        assumeTrue("no -Djitllm.test.speculative.models", listed != null && !listed.isBlank());
        for (String path : listed.split(",")) {
            check(Path.of(path.trim()));
        }
    }

    private static void check(Path path) throws Exception {
        String previousGpu = System.getProperty("use.tornadovm");
        String previousTokens = System.getProperty(SpeculativeConfig.TOKENS_PROPERTY);
        System.setProperty("use.tornadovm", "true");
        System.setProperty(SpeculativeConfig.TOKENS_PROPERTY, Integer.toString(DRAFTED));
        try {
            Options options =
                    new Options(
                            path, "verify", null, null, false, 0.0f, 1.0f, 42, 1024, false, false,
                            true, true, 512);
            Model model = ModelLoader.loadModel(options);
            State state = model.createNewState();
            TornadoVMMasterPlanBatchPrefillDecode plan =
                    (TornadoVMMasterPlanBatchPrefillDecode)
                            TornadoVMMasterPlan.initializeTornadoVMPlan(state, model);
            try {
                assertEquals(
                        path.getFileName() + ": the plan built no verify family",
                        DRAFTED + 1,
                        plan.verifyRows());
                run(path.getFileName().toString(), model, state, plan);
            } finally {
                plan.freeTornadoExecutionPlan();
            }
        } finally {
            restore("use.tornadovm", previousGpu);
            restore(SpeculativeConfig.TOKENS_PROPERTY, previousTokens);
        }
    }

    private static void run(
            String name, Model model, State state, TornadoVMMasterPlanBatchPrefillDecode plan) {
        List<Integer> prompt = model.tokenizer().encodeAsList(PROMPT);
        int vocabulary = model.configuration().vocabularySize();
        int n = prompt.size();
        int[] head = new int[n - 1];
        for (int i = 0; i < n - 1; i++) {
            head[i] = prompt.get(i);
        }

        // The reference: greedy decode from the last prompt token.
        plan.resetSequenceState();
        TornadoBatchPrefillPass.batchPrefill(model, state, head, 0, head.length, plan);
        List<Integer> sequence = new ArrayList<>(List.of(prompt.get(n - 1)));
        List<Float> margins = new ArrayList<>();
        List<Float> tops = new ArrayList<>();
        for (int step = 0; step < CONTINUATION; step++) {
            int pos = n - 1 + step;
            Logits logits =
                    TornadoBatchPrefillPass.decode(model, state, sequence.get(step), pos, plan);
            float best = Float.NEGATIVE_INFINITY;
            float second = Float.NEGATIVE_INFINITY;
            int argmax = 0;
            for (int i = 0; i < vocabulary; i++) {
                float v = logits.get(i);
                if (v > best) {
                    second = best;
                    best = v;
                    argmax = i;
                } else if (v > second) {
                    second = v;
                }
            }
            sequence.add(argmax);
            margins.add(best - second);
            tops.add(best);
        }

        // Windows of the continuation through the verifier: row r names sequence[w + r + 1].
        int compared = 0;
        int ties = 0;
        for (int w = 0; w + DRAFTED + 1 < sequence.size(); w += DRAFTED + 1) {
            int[] rows = new int[DRAFTED + 1];
            for (int r = 0; r <= DRAFTED; r++) {
                rows[r] = sequence.get(w + r);
            }
            int[] chosen =
                    TornadoBatchPrefillPass.verify(
                            model, state, rows, n - 1 + w, rows.length, plan);
            for (int r = 0; r <= DRAFTED; r++) {
                int expected = sequence.get(w + r + 1);
                if (tie(margins.get(w + r), tops.get(w + r))) {
                    ties++;
                    continue;
                }
                compared++;
                assertEquals(
                        name
                                + ": verify window at "
                                + w
                                + ", row "
                                + r
                                + " (margin "
                                + margins.get(w + r)
                                + ")",
                        expected,
                        chosen[r]);
            }
        }
        assertTrue(name + ": nothing compared", compared > 0);

        // A rejected draft: rows past the first carry wrong tokens, only row 0 is kept, and the
        // decode resumes after it. The wrong rows' keys and values sit past that position.
        int w = 4;
        int[] rows = {sequence.get(w), vocabulary - 1, vocabulary - 2, vocabulary - 3};
        int[] chosen = TornadoBatchPrefillPass.verify(model, state, rows, n - 1 + w, 4, plan);
        if (!tie(margins.get(w), tops.get(w))) {
            assertEquals(
                    name + ": first row of a rejected draft", (int) sequence.get(w + 1), chosen[0]);
        }
        for (int step = w + 1; step < w + 6; step++) {
            Logits logits =
                    TornadoBatchPrefillPass.decode(
                            model, state, sequence.get(step), n - 1 + step, plan);
            int argmax = 0;
            for (int i = 1; i < vocabulary; i++) {
                if (logits.get(i) > logits.get(argmax)) {
                    argmax = i;
                }
            }
            if (!tie(margins.get(step), tops.get(step))) {
                assertEquals(
                        name + ": decode after a rejected draft, step " + step,
                        (int) sequence.get(step + 1),
                        argmax);
            }
        }
        System.out.printf(
                "SPECULATIVE %s: %d verify rows agreed with decode, %d near-ties skipped%n",
                name, compared, ties);
    }

    /**
     * Plain greedy decoding and the speculative loop over the same plan, from the same prompt:
     * where they part, decode's own logits must nearly tie between the two tokens. A part at a wide
     * margin would be a verifier bug, not arithmetic.
     */
    @Test
    public void speculativeAndPlainGreedyPartOnlyAtNearTies() throws Exception {
        String listed = System.getProperty("jitllm.test.speculative.models");
        Path fixture = GoldenFixture.locate(Fixture.LLAMA_3_2_1B_Q8_0);
        List<Path> models = new ArrayList<>();
        if (fixture != null) {
            models.add(fixture);
        }
        if (listed != null && !listed.isBlank()) {
            for (String path : listed.split(",")) {
                models.add(Path.of(path.trim()));
            }
        }
        assumeTrue("no model", !models.isEmpty());
        for (Path path : models) {
            withPlan(path, (model, state, plan) -> compareGreedy(path, model, state, plan));
        }
    }

    private interface PlanUser {
        void use(Model model, State state, TornadoVMMasterPlanBatchPrefillDecode plan);
    }

    private static void withPlan(Path path, PlanUser user) throws Exception {
        String previousGpu = System.getProperty("use.tornadovm");
        String previousTokens = System.getProperty(SpeculativeConfig.TOKENS_PROPERTY);
        System.setProperty("use.tornadovm", "true");
        System.setProperty(SpeculativeConfig.TOKENS_PROPERTY, Integer.toString(DRAFTED));
        try {
            Options options =
                    new Options(
                            path, "verify", null, null, false, 0.0f, 1.0f, 42, 1024, false, false,
                            true, true, 512);
            Model model = ModelLoader.loadModel(options);
            State state = model.createNewState();
            TornadoVMMasterPlanBatchPrefillDecode plan =
                    (TornadoVMMasterPlanBatchPrefillDecode)
                            TornadoVMMasterPlan.initializeTornadoVMPlan(state, model);
            try {
                user.use(model, state, plan);
            } finally {
                plan.freeTornadoExecutionPlan();
            }
        } finally {
            restore("use.tornadovm", previousGpu);
            restore(SpeculativeConfig.TOKENS_PROPERTY, previousTokens);
        }
    }

    private static final int GENERATED = 300;

    private static void compareGreedy(
            Path path, Model model, State state, TornadoVMMasterPlanBatchPrefillDecode plan) {
        int vocabulary = model.configuration().vocabularySize();
        for (String text :
                new String[] {PROMPT, "Write a short story about a lighthouse keeper."}) {
            List<Integer> prompt = model.tokenizer().encodeAsList(text);
            int n = prompt.size();
            int[] head = new int[n - 1];
            for (int i = 0; i < n - 1; i++) {
                head[i] = prompt.get(i);
            }
            // Plain greedy, with each step's logits kept for the margin.
            plan.resetSequenceState();
            TornadoBatchPrefillPass.batchPrefill(model, state, head, 0, head.length, plan);
            List<Integer> plain = new ArrayList<>();
            List<float[]> rows = new ArrayList<>();
            int token = prompt.get(n - 1);
            for (int step = 0; step < GENERATED; step++) {
                Logits logits =
                        TornadoBatchPrefillPass.decode(model, state, token, n - 1 + step, plan);
                float[] row = new float[vocabulary];
                for (int i = 0; i < vocabulary; i++) {
                    row[i] = logits.get(i);
                }
                rows.add(row);
                token = argmax(row);
                plain.add(token);
            }
            // Speculative, over the same plan.
            plan.resetSequenceState();
            TornadoBatchPrefillPass.batchPrefill(model, state, head, 0, head.length, plan);
            int[] history = new int[n + GENERATED + 8];
            for (int i = 0; i < n; i++) {
                history[i] = prompt.get(i);
            }
            List<Integer> speculative = new ArrayList<>();
            SpeculativeStats stats =
                    SpeculativeDecodeLoop.generate(
                            new SpeculativeDecodeLoop.Target() {
                                @Override
                                public int decode(int t, int position) {
                                    Logits logits =
                                            TornadoBatchPrefillPass.decode(
                                                    model, state, t, position, plan);
                                    float[] row = new float[vocabulary];
                                    for (int i = 0; i < vocabulary; i++) {
                                        row[i] = logits.get(i);
                                    }
                                    return argmax(row);
                                }

                                @Override
                                public int[] verify(int[] r, int position, int count) {
                                    return TornadoBatchPrefillPass.verify(
                                            model, state, r, position, count, plan);
                                }
                            },
                            new NgramDrafter(2, 4),
                            DRAFTED,
                            history,
                            n,
                            n - 1,
                            n - 1 + GENERATED,
                            t -> {
                                speculative.add(t);
                                return speculative.size() < GENERATED;
                            });
            int part = 0;
            while (part < GENERATED && plain.get(part).equals(speculative.get(part))) {
                part++;
            }
            String name = path.getFileName() + " / " + text.substring(0, 20);
            if (part == GENERATED) {
                System.out.printf(
                        "SPECULATIVE %s: identical over %d tokens, %.2f tokens per pass%n",
                        name, GENERATED, stats.tokensPerPass());
                continue;
            }
            float[] row = rows.get(part);
            float margin = row[plain.get(part)] - row[speculative.get(part)];
            System.out.printf(
                    "SPECULATIVE %s: parts at token %d of %d, decode margin %.4f between %d and %d,"
                            + " %.2f tokens per pass%n",
                    name,
                    part,
                    GENERATED,
                    margin,
                    plain.get(part),
                    speculative.get(part),
                    stats.tokensPerPass());
            assertTrue(
                    name + ": parted at token " + part + " with decode margin " + margin,
                    tie(margin, row[plain.get(part)]));
        }
    }

    private static int argmax(float[] row) {
        int best = 0;
        for (int i = 1; i < row.length; i++) {
            if (row[i] > row[best]) {
                best = i;
            }
        }
        return best;
    }

    private static void restore(String key, String previous) {
        if (previous == null) {
            System.clearProperty(key);
        } else {
            System.setProperty(key, previous);
        }
    }
}

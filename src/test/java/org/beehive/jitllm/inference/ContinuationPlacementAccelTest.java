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
package org.beehive.jitllm.inference;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;
import static org.junit.Assume.assumeTrue;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import org.beehive.jitllm.golden.GoldenFixture;
import org.beehive.jitllm.golden.GoldenFixture.Fixture;
import org.beehive.jitllm.inference.sampler.Sampler;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.model.loader.ModelLoader;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.junit.Test;

/**
 * Class B: where the host generation loops put a continued turn's tokens, measured on exact logits.
 *
 * <p>A reference run feeds a token sequence {@code E} from position 0 and captures the logits of
 * the first sample. Every other run must reach the same logits — bit for bit, on the CPU — through
 * a split: a first turn that ingests {@code E[0..k-1]} and "answers" {@code E[k]} (a forced
 * sample), ended either by a stop token or by the budget, and a second turn that continues from a
 * rewound position. If any slot of the cache holds the wrong token, or a slot is left unwritten,
 * the logits move by whole units.
 *
 * <p>This pins the placement {@code DelegatingSession} relies on when it continues a sequence: the
 * turn's first token goes into the next free slot — as the seed for a loop that feeds one ({@link
 * Model#continuationFeedsSeed}), as the prompt's first token for one that does not. It also pins
 * the two shapes that were wrong: continuing at the session's position with the seed the loop left
 * behind, which double-feeds a stop-ended turn's last token (or skips a budget-cut one) on the
 * seed-first loops; and the CPU batched prefill, which fed the last prompt token twice.
 */
public class ContinuationPlacementAccelTest {

    private static final String TEXT =
            "The quick brown fox jumps over the lazy dog while the farmer counts his sheep and"
                    + " the river keeps flowing towards the distant sea under a pale sky.";
    private static final int SPLIT = 15;

    /**
     * How far a correctly placed continuation may move the logits. It is bit-exact on the CPU
     * today, but a backend may accumulate in another order; a misplaced token moves them by about
     * 1.
     */
    private static final float TOLERANCE = 0.05f;

    @Test
    public void llamaFeedsTheSeedFirstAndTheRewoundShapeIsExact() throws Exception {
        Model model = load(Fixture.LLAMA_3_2_1B_Q8_0);
        assertRewindsExactly(model, true);
    }

    @Test
    public void qwen3FeedsThePromptOnlyAndTheRewoundShapeIsExact() throws Exception {
        Model model = load(Fixture.QWEN3_0_6B_Q8_0);
        assertRewindsExactly(model, false);
    }

    /**
     * Confirmed before it was fixed: with {@code firstIndex() == 1} the batched host prefill wrote
     * all N prompt tokens and decode then fed {@code tokens[N-1]} again at position N. On
     * Llama-3.2-1B Q8_0 at batch 4 the first logits moved by 9.2 and the greedy token changed.
     */
    @Test
    public void theHostBatchedPrefillFeedsTheLastPromptTokenOnce() throws Exception {
        Model model = load(Fixture.LLAMA_3_2_1B_Q8_0);
        List<Integer> e = sequence(model);
        float[] reference = new float[model.configuration().vocabularySize()];
        run(model, singleToken(model), 0, e, List.of(), reference, e.size() + 4);
        for (int batch : new int[] {1, 4, 7}) {
            ExecutionPolicy policy =
                    ExecutionPolicy.builder()
                            .phaseStrategy(ExecutionPolicy.PhaseStrategy.PREFILL_DECODE)
                            .prefillBatchSize(batch)
                            .build();
            State state = State.withPrefillBatchSize(batch, model::createNewState);
            state.resolveExecutionPolicy(policy);
            float[] got = new float[reference.length];
            run(model, state, 0, e, List.of(), got, e.size() + 4);
            float diff = maxDiff(reference, got);
            System.out.printf("[PLACEMENT] prefill/decode batch=%d maxdiff=%.6f%n", batch, diff);
            // Batched kernels accumulate in a different order than the single-token ones; a
            // misplaced token moves logits by whole units.
            assertTrue("batch " + batch + " moved the first logits by " + diff, diff < TOLERANCE);
        }
    }

    private static void assertRewindsExactly(Model model, boolean expectedFeedsSeed) {
        List<Integer> e = sequence(model);
        int n = e.size();
        float[] reference = new float[model.configuration().vocabularySize()];
        State referenceState = singleToken(model);
        run(model, referenceState, 0, e, List.of(), reference, n + 4);
        assertEquals(
                "the family reports its loop's convention",
                expectedFeedsSeed,
                feedsSeed(model, referenceState));

        for (boolean stopEnded : new boolean[] {true, false}) {
            String ending = stopEnded ? "stop" : "budget";
            // The documented shape: rewind to R = SPLIT and write E[R] there again.
            {
                State state = splitFirstTurn(model, e, stopEnded);
                float[] got = new float[reference.length];
                if (expectedFeedsSeed) {
                    state.latestToken = e.get(SPLIT);
                    run(model, state, SPLIT, e.subList(SPLIT + 1, n), List.of(), got, n + 8);
                } else {
                    run(model, state, SPLIT, e.subList(SPLIT, n), List.of(), got, n + 8);
                }
                float diff = maxDiff(reference, got);
                System.out.printf(
                        "[PLACEMENT] feedsSeed=%s %s-ended, rewound: maxdiff=%.6f%n",
                        expectedFeedsSeed, ending, diff);
                assertTrue(
                        "a rewound continuation must match the sequence fed whole ("
                                + ending
                                + "), maxdiff "
                                + diff,
                        diff < TOLERANCE);
            }
            // What the session used to do: continue at position SPLIT + 1 with the seed the loop
            // left. Exact only for a prompt-only loop after a stop, which is why it went unseen.
            {
                State state = splitFirstTurn(model, e, stopEnded);
                float[] got = new float[reference.length];
                run(model, state, SPLIT + 1, e.subList(SPLIT + 1, n), List.of(), got, n + 8);
                float diff = maxDiff(reference, got);
                System.out.printf(
                        "[PLACEMENT] feedsSeed=%s %s-ended, continued at position: maxdiff=%.6f%n",
                        expectedFeedsSeed, ending, diff);
                boolean exact = !expectedFeedsSeed && stopEnded;
                assertEquals(
                        "the old continuation shape (" + ending + "), maxdiff " + diff,
                        exact,
                        diff < TOLERANCE);
            }
        }
    }

    /** E[0..SPLIT-1] as the prompt, E[SPLIT] as the one answer token, ended as asked. */
    private static State splitFirstTurn(Model model, List<Integer> e, boolean stopEnded) {
        State state = singleToken(model);
        int budget;
        if (stopEnded) {
            budget = SPLIT + 5;
        } else {
            // The seed-first loop samples after the last prompt token at SPLIT - 1 and stops when
            // the next position reaches the bound; the prompt-only loop counts samples against
            // bound - start - prompt size.
            budget = isSeedFirst(model) ? SPLIT : SPLIT + 1;
        }
        run(model, state, 0, e.subList(0, SPLIT), List.of(e.get(SPLIT)), null, budget);
        return state;
    }

    private static boolean isSeedFirst(Model model) {
        return feedsSeed(model, singleToken(model));
    }

    private static boolean feedsSeed(Model model, State state) {
        return model.continuationFeedsSeed(false, state.executionPolicy());
    }

    private static List<Integer> sequence(Model model) {
        List<Integer> e = new ArrayList<>();
        e.add(model.createNewState().latestToken);
        e.addAll(model.tokenizer().encodeAsList(TEXT));
        assertTrue(e.size() > SPLIT + 4);
        return e;
    }

    private static State singleToken(Model model) {
        State state = model.createNewState();
        state.resolveExecutionPolicy(ExecutionPolicy.builder().build());
        return state;
    }

    /**
     * Feeds {@code forced} as the loop's samples, captures the logits of the first sample after
     * them, and then answers with a stop token.
     */
    private static void run(
            Model model,
            State state,
            int start,
            List<Integer> prompt,
            List<Integer> forced,
            float[] capture,
            int budget) {
        int stop = model.configuration().vocabularySize() - 1;
        int[] calls = {0};
        Sampler sampler =
                logits -> {
                    int i = calls[0]++;
                    if (i < forced.size()) {
                        return forced.get(i);
                    }
                    if (capture != null && i == forced.size()) {
                        for (int v = 0; v < capture.length; v++) {
                            capture[v] = logits.get(v);
                        }
                    }
                    return stop;
                };
        model.generateTokens(
                state,
                start,
                new ArrayList<>(prompt),
                Set.of(stop),
                budget,
                sampler,
                false,
                t -> {});
        if (capture != null) {
            assertTrue("the loop never sampled after the forced tokens", calls[0] > forced.size());
        }
    }

    private static Model load(Fixture fixture) throws Exception {
        Path path = GoldenFixture.locate(fixture);
        if (path == null) {
            System.out.println(
                    "[SKIP] environment absent — " + GoldenFixture.absentMessage(fixture));
        }
        assumeTrue("environment absent: fixture " + fixture.fileName, path != null);
        String previous = System.getProperty("use.tornadovm");
        System.setProperty("use.tornadovm", "false");
        try {
            return ModelLoader.loadModel(path, 512, true, false);
        } finally {
            if (previous == null) {
                System.clearProperty("use.tornadovm");
            } else {
                System.setProperty("use.tornadovm", previous);
            }
        }
    }

    private static float maxDiff(float[] a, float[] b) {
        float m = 0;
        for (int i = 0; i < a.length; i++) {
            m = Math.max(m, Math.abs(a[i] - b[i]));
        }
        return m;
    }
}

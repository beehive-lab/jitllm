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

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;
import org.junit.Test;

// @formatter:off
/**
 * The speculative loop emits exactly what plain greedy decoding emits.
 *
 * <p>The fake target keeps its sequence the way a key/value cache does, by position, and computes
 * the next token from positions {@code 0..p} only. A verification writes every row, accepted or
 * not; if the loop ever continued from the wrong position, or a rejected row were read before being
 * written again, the next token would come from a wrong prefix and the sequences would part.
 */
// @formatter:on
public class SpeculativeDecodeLoopTest {

    /** A deterministic "model": mostly copies from a few tokens back, sometimes hashes. */
    private static final class FakeTarget implements SpeculativeDecodeLoop.Target {
        private final int[] cache = new int[4096];
        private final int vocabulary;
        private final int period;
        int decodes;
        int verifications;

        FakeTarget(int vocabulary, int period) {
            this.vocabulary = vocabulary;
            this.period = period;
        }

        private int next(int position) {
            int h = 17;
            for (int i = Math.max(0, position - 3); i <= position; i++) {
                h = h * 31 + cache[i];
            }
            if (position >= period && Math.floorMod(h, 5) != 0) {
                return cache[position - period + 1];
            }
            return Math.floorMod(h * 0x9E3779B1, vocabulary);
        }

        @Override
        public int decode(int token, int position) {
            decodes++;
            cache[position] = token;
            return next(position);
        }

        @Override
        public int[] verify(int[] rows, int position, int count) {
            verifications++;
            int[] out = new int[count];
            for (int r = 0; r < count; r++) {
                cache[position + r] = rows[r];
                out[r] = next(position + r);
            }
            return out;
        }

        void reset() {
            Arrays.fill(cache, 0);
            decodes = 0;
            verifications = 0;
        }
    }

    private record Run(List<Integer> tokens, SpeculativeStats stats) {}

    /** Plain greedy decoding of the same target, with the same stop rules. */
    private static List<Integer> plain(
            FakeTarget target, int[] prompt, int end, int budget, int stop) {
        // Prompt ingestion: every prompt token but the last is in the cache.
        for (int i = 0; i < prompt.length - 1; i++) {
            target.decode(prompt[i], i);
        }
        List<Integer> out = new ArrayList<>();
        int token = prompt[prompt.length - 1];
        for (int pos = prompt.length - 1; pos < end && out.size() < budget; pos++) {
            int next = target.decode(token, pos);
            out.add(next);
            if (next == stop) {
                break;
            }
            token = next;
        }
        return out;
    }

    private static Run speculative(
            FakeTarget target,
            int[] prompt,
            int end,
            int budget,
            int stop,
            int maxDrafts,
            int minN,
            int maxN) {
        for (int i = 0; i < prompt.length - 1; i++) {
            target.decode(prompt[i], i);
        }
        int[] history = Arrays.copyOf(prompt, prompt.length + end + 8);
        List<Integer> out = new ArrayList<>();
        SpeculativeStats stats =
                SpeculativeDecodeLoop.generate(
                        target,
                        new NgramDrafter(minN, maxN),
                        maxDrafts,
                        history,
                        prompt.length,
                        prompt.length - 1,
                        end,
                        token -> {
                            out.add(token);
                            return token != stop && out.size() < budget;
                        });
        return new Run(out, stats);
    }

    private static int[] prompt(Random random, int length, int vocabulary) {
        int[] p = new int[length];
        for (int i = 0; i < length; i++) {
            p[i] = random.nextInt(vocabulary);
        }
        return p;
    }

    @Test
    public void emitsWhatPlainGreedyDecodingEmits() {
        Random random = new Random(2026);
        long accepted = 0;
        for (int trial = 0; trial < 400; trial++) {
            int vocabulary = 3 + random.nextInt(40);
            int period = 2 + random.nextInt(9);
            int[] prompt = prompt(random, 1 + random.nextInt(30), vocabulary);
            int end = prompt.length + random.nextInt(120);
            int budget = 1 + random.nextInt(150);
            int stop = random.nextInt(4) == 0 ? random.nextInt(vocabulary) : -1;
            int maxDrafts = 1 + random.nextInt(SpeculativeConfig.MAX_TOKENS);
            int minN = 1 + random.nextInt(3);
            int maxN = minN + random.nextInt(3);

            FakeTarget target = new FakeTarget(vocabulary, period);
            List<Integer> expected = plain(target, prompt, end, budget, stop);
            target.reset();
            Run run = speculative(target, prompt, end, budget, stop, maxDrafts, minN, maxN);
            assertEquals("trial " + trial, expected, run.tokens());
            accepted += run.stats().accepted();
        }
        assertTrue("the trials never accepted a draft, so they tested nothing", accepted > 0);
    }

    @Test
    public void aRepetitiveSequenceTakesFewerPasses() {
        // Period 4 and a prompt that already holds the pattern: nearly every draft is right.
        FakeTarget target = new FakeTarget(1000, 4);
        int[] prompt = {11, 22, 33, 44, 11, 22, 33, 44, 11};
        List<Integer> expected = plain(target, prompt, 200, 120, -1);
        int plainPasses = target.decodes - (prompt.length - 1);
        target.reset();
        Run run = speculative(target, prompt, 200, 120, -1, 3, 1, 3);
        assertEquals(expected, run.tokens());
        assertTrue(
                "passes " + run.stats().passes() + " vs plain " + plainPasses,
                run.stats().passes() < plainPasses / 2);
        assertTrue(run.stats().acceptanceRate() > 0.5);
        assertEquals(run.tokens().size(), run.stats().accepted() + run.stats().passes());
    }

    @Test
    public void aStopTokenInsideAnAcceptedRunEndsGenerationThere() {
        FakeTarget target = new FakeTarget(1000, 4);
        int[] prompt = {11, 22, 33, 44, 11, 22, 33, 44, 11};
        List<Integer> expected = plain(target, prompt, 200, 120, 33);
        target.reset();
        Run run = speculative(target, prompt, 200, 120, 33, 3, 1, 3);
        assertEquals(expected, run.tokens());
        assertEquals(33, (int) run.tokens().get(run.tokens().size() - 1));
    }

    @Test
    public void theContextLimitBoundsTheRows() {
        // Positions at or past `end` are never fed: the fake's cache would accept them, so
        // check the count instead: a plain loop emits end - (prompt - 1) tokens.
        FakeTarget target = new FakeTarget(1000, 4);
        int[] prompt = {11, 22, 33, 44, 11, 22, 33, 44, 11};
        int end = 20;
        Run run = speculative(target, prompt, end, 1000, -1, 7, 1, 3);
        assertEquals(end - (prompt.length - 1), run.tokens().size());
        target.reset();
        assertEquals(plain(target, prompt, end, 1000, -1), run.tokens());
    }
}

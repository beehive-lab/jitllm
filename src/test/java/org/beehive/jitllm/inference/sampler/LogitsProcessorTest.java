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
package org.beehive.jitllm.inference.sampler;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import java.nio.ReadOnlyBufferException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import org.beehive.jitllm.inference.Logits;
import org.junit.Test;

/** The {@link LogitsProcessor} seam of {@link ProcessingSampler}, on hand-made scores. */
public class LogitsProcessorTest {

    private static Logits logits(float... values) {
        return new Logits() {
            @Override
            public int size() {
                return values.length;
            }

            @Override
            public float get(int index) {
                return values[index];
            }

            @Override
            public void divideInPlace(int from, int to, float value) {
                for (int i = from; i < to; i++) {
                    values[i] /= value;
                }
            }

            @Override
            public void softmaxInPlace(int from, int to) {
                float max = Float.NEGATIVE_INFINITY;
                for (int i = from; i < to; i++) {
                    max = Math.max(max, values[i]);
                }
                float sum = 0;
                for (int i = from; i < to; i++) {
                    values[i] = (float) Math.exp(values[i] - max);
                    sum += values[i];
                }
                for (int i = from; i < to; i++) {
                    values[i] /= sum;
                }
            }
        };
    }

    /** Excludes one token. */
    private static LogitsProcessor ban(int token) {
        return (generated, scores) -> scores[token] = Float.NEGATIVE_INFINITY;
    }

    private static SamplingParams greedy(LogitsProcessor... processors) {
        return SamplingParams.GREEDY.withLogitsProcessors(List.of(processors));
    }

    // ── SamplingParams ─────────────────────────────────────────────────────────────────────────

    @Test
    public void noProcessorsLeavesTheParamsPlainAndTheLegacySamplerInPlace() {
        SamplingParams plain = SamplingParams.of(0f, 0.9f, 1L);
        assertTrue(plain.logitsProcessors().isEmpty());
        assertTrue(plain.isPlain());
        assertEquals(
                "an explicit empty list is the same value",
                plain,
                plain.withLogitsProcessors(List.of()));
        assertEquals("null means none", plain, plain.withLogitsProcessors(null));
        assertFalse(
                "the plain sampler, not the processing one",
                Sampler.select(4, plain) instanceof ProcessingSampler);
    }

    @Test
    public void anyProcessorSwitchesToTheProcessingSampler() {
        SamplingParams params = greedy(ban(0));
        assertFalse(params.isPlain());
        assertFalse(params.isGreedyArgmax());
        assertTrue(Sampler.select(4, params) instanceof ProcessingSampler);
    }

    @Test
    public void theListIsCopied() {
        List<LogitsProcessor> mutable = new ArrayList<>(List.of(ban(0)));
        SamplingParams params = greedy().withLogitsProcessors(mutable);
        mutable.add(ban(1));
        assertEquals(1, params.logitsProcessors().size());
        assertThrows(
                UnsupportedOperationException.class, () -> params.logitsProcessors().add(ban(2)));
    }

    // ── empty list is a no-op ──────────────────────────────────────────────────────────────────

    @Test
    public void anEmptyListChangesNothing() {
        // Same parameters through the processing sampler (forced by top-k = vocabulary, which
        // keeps everything) with and without an empty processor list: identical draws.
        SamplingParams base = new SamplingParams(0.8f, 0.9f, 6, 0f, 1f, 0f, 0f, 7L);
        Sampler a = new ProcessingSampler(6, base);
        Sampler b = new ProcessingSampler(6, base.withLogitsProcessors(List.of()));
        float[] row = {0.1f, 1.2f, 0.7f, -0.3f, 0.9f, 1.1f};
        for (int i = 0; i < 50; i++) {
            assertEquals(a.sampleToken(logits(row.clone())), b.sampleToken(logits(row.clone())));
        }
    }

    // ── masking ────────────────────────────────────────────────────────────────────────────────

    @Test
    public void greedyNeverPicksAMaskedToken() {
        Sampler sampler = new ProcessingSampler(4, greedy(ban(2)));
        assertEquals(
                "the runner-up, not the masked best",
                1,
                sampler.sampleToken(logits(0f, 3f, 9f, 1f)));
    }

    @Test
    public void stochasticSamplingNeverPicksAMaskedToken() {
        // Token 0 dominates; with it masked, only 1 and 3 remain possible.
        SamplingParams params =
                SamplingParams.of(1.5f, 0.99f, 3L).withLogitsProcessors(List.of(ban(0), ban(2)));
        Sampler sampler = new ProcessingSampler(4, params);
        for (int i = 0; i < 200; i++) {
            int token = sampler.sampleToken(logits(10f, 1f, 1f, 1f));
            assertTrue("drew " + token, token == 1 || token == 3);
        }
    }

    @Test
    public void maskingEveryTokenIsRefusedNotTurnedIntoTokenZero() {
        LogitsProcessor all = (generated, scores) -> Arrays.fill(scores, Float.NEGATIVE_INFINITY);
        assertThrows(
                IllegalStateException.class,
                () -> new ProcessingSampler(3, greedy(all)).sampleToken(logits(1f, 2f, 3f)));
        assertThrows(
                IllegalStateException.class,
                () ->
                        new ProcessingSampler(
                                        3,
                                        SamplingParams.of(1f, 1f, 1L)
                                                .withLogitsProcessors(List.of(all)))
                                .sampleToken(logits(1f, 2f, 3f)));
    }

    @Test
    public void theCallersRowIsNotEdited() {
        float[] row = {0f, 3f, 9f, 1f};
        new ProcessingSampler(4, greedy(ban(2))).sampleToken(logits(row));
        assertArrayEquals(new float[] {0f, 3f, 9f, 1f}, row, 0f);
    }

    // ── ordering ───────────────────────────────────────────────────────────────────────────────

    @Test
    public void processorsRunInListOrderEachSeeingThePreviousEdit() {
        List<String> calls = new ArrayList<>();
        LogitsProcessor first =
                (generated, scores) -> {
                    calls.add("first");
                    scores[3] = 100f;
                };
        LogitsProcessor second =
                (generated, scores) -> {
                    calls.add("second saw " + scores[3]);
                    scores[3] = Float.NEGATIVE_INFINITY;
                };
        Sampler sampler = new ProcessingSampler(4, greedy(first, second));
        assertEquals(
                "the second processor's mask wins", 2, sampler.sampleToken(logits(0f, 1f, 2f, 0f)));
        assertEquals(List.of("first", "second saw 100.0"), calls);

        calls.clear();
        Sampler reversed = new ProcessingSampler(4, greedy(second, first));
        assertEquals("now the boost wins", 3, reversed.sampleToken(logits(0f, 1f, 2f, 0f)));
        assertEquals("first", calls.get(1));
    }

    @Test
    public void processorsRunAfterThePenalties() {
        // Token 0 was returned once; a frequency penalty of 5 takes 10 down to 5. The processor
        // must see 5, not the raw 10.
        float[] seen = new float[1];
        LogitsProcessor probe = (generated, scores) -> seen[0] = scores[0];
        SamplingParams params =
                new SamplingParams(0f, 1f, 0, 0f, 1f, 0f, 5f, 1L)
                        .withLogitsProcessors(List.of(probe));
        Sampler sampler = new ProcessingSampler(2, params);
        assertEquals(0, sampler.sampleToken(logits(10f, 1f)));
        assertEquals("first step: no history, no penalty", 10f, seen[0], 0f);
        sampler.sampleToken(logits(10f, 1f));
        assertEquals("second step: penalized before the processor", 5f, seen[0], 0f);
    }

    @Test
    public void processorsRunBeforeTopK() {
        // Top-1 would keep token 0; masking it first leaves top-1 to pick token 2.
        SamplingParams params =
                new SamplingParams(1f, 1f, 1, 0f, 1f, 0f, 0f, 1L)
                        .withLogitsProcessors(List.of(ban(0)));
        Sampler sampler = new ProcessingSampler(3, params);
        for (int i = 0; i < 20; i++) {
            assertEquals(2, sampler.sampleToken(logits(9f, 1f, 5f)));
        }
    }

    @Test
    public void processorsSeeRawScoresNotTemperatureScaledOnes() {
        float[] seen = new float[1];
        LogitsProcessor probe = (generated, scores) -> seen[0] = scores[1];
        Sampler sampler =
                new ProcessingSampler(
                        2, SamplingParams.of(0.25f, 1f, 1L).withLogitsProcessors(List.of(probe)));
        sampler.sampleToken(logits(1f, 2f));
        assertEquals(2f, seen[0], 0f);
    }

    // ── what a processor is told ───────────────────────────────────────────────────────────────

    @Test
    public void processorsSeeTheGeneratedTokensSoFarReadOnly() {
        List<int[]> histories = new ArrayList<>();
        LogitsProcessor probe =
                (generated, scores) -> {
                    int[] copy = new int[generated.remaining()];
                    generated.duplicate().get(copy);
                    histories.add(copy);
                    assertThrows(ReadOnlyBufferException.class, () -> generated.put(0, 9));
                };
        Sampler sampler = new ProcessingSampler(3, greedy(probe));
        sampler.sampleToken(logits(0f, 0f, 5f));
        sampler.sampleToken(logits(5f, 0f, 0f));
        sampler.sampleToken(logits(0f, 5f, 0f));
        assertArrayEquals(new int[0], histories.get(0));
        assertArrayEquals(new int[] {2}, histories.get(1));
        assertArrayEquals(new int[] {2, 0}, histories.get(2));
    }

    @Test
    public void theHistoryGrowsPastItsInitialCapacity() {
        int[] lastSize = new int[1];
        LogitsProcessor probe = (generated, scores) -> lastSize[0] = generated.remaining();
        Sampler sampler = new ProcessingSampler(2, greedy(probe));
        for (int i = 0; i < 200; i++) {
            sampler.sampleToken(logits(1f, 0f));
        }
        assertEquals(199, lastSize[0]);
    }
}

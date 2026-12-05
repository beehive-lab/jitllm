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
import static org.junit.Assert.assertNotEquals;
import static org.junit.Assert.assertSame;
import static org.junit.Assert.assertTrue;

import org.beehive.jitllm.inference.Logits;
import org.junit.Test;

/** The processors behind top-k, min-p and the penalties, on hand-made scores. */
public class ProcessingSamplerTest {

    /** A host view over a plain array; the in-place operations act on the array itself. */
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

    private static SamplingParams params(
            float temperature,
            float topP,
            int topK,
            float minP,
            float repeat,
            float presence,
            float frequency) {
        return new SamplingParams(temperature, topP, topK, minP, repeat, presence, frequency, 42L);
    }

    @Test
    public void plainParamsKeepTheSamplerTheyAlwaysHad() {
        assertSame(Sampler.TENSOR_ARGMAX, Sampler.select(4, SamplingParams.of(0f, 0.95f, 1L)));
        assertFalse(
                Sampler.select(4, SamplingParams.of(0.7f, 0.95f, 1L)) instanceof ProcessingSampler);
        assertTrue(
                Sampler.select(4, params(0.7f, 0.95f, 40, 0f, 1f, 0f, 0f))
                        instanceof ProcessingSampler);
    }

    @Test
    public void plainParamsDrawTheSameTokensAsBefore() {
        Sampler legacy = Sampler.selectSampler(5, 0.8f, 0.9f, 7L);
        Sampler viaSelect = Sampler.select(5, SamplingParams.of(0.8f, 0.9f, 7L));
        for (int i = 0; i < 200; i++) {
            assertEquals(
                    legacy.sampleToken(logits(1f, 0.5f, 0.2f, 0.9f, -1f)),
                    viaSelect.sampleToken(logits(1f, 0.5f, 0.2f, 0.9f, -1f)));
        }
    }

    @Test
    public void repeatPenaltyChangesTheGreedyPick() {
        ProcessingSampler sampler = new ProcessingSampler(params(0f, 1f, 0, 0f, 1.5f, 0f, 0f));
        assertEquals(0, sampler.sampleToken(logits(2.0f, 1.9f)));
        // 2.0 / 1.5 = 1.33 < 1.9
        assertEquals(1, sampler.sampleToken(logits(2.0f, 1.9f)));
    }

    @Test
    public void repeatPenaltyMultipliesNegativeScores() {
        ProcessingSampler sampler = new ProcessingSampler(params(0f, 1f, 0, 0f, 2f, 0f, 0f));
        assertEquals(0, sampler.sampleToken(logits(-1.0f, -1.5f)));
        // -1.0 * 2 = -2.0 < -1.5: pushed down, not up
        assertEquals(1, sampler.sampleToken(logits(-1.0f, -1.5f)));
    }

    @Test
    public void frequencyPenaltyCountsEveryOccurrence() {
        ProcessingSampler sampler = new ProcessingSampler(params(0f, 1f, 0, 0f, 1f, 0f, 0.6f));
        int[] picks = new int[4];
        for (int i = 0; i < picks.length; i++) {
            picks[i] = sampler.sampleToken(logits(1.0f, 0.5f));
        }
        // 1.0 | 0.4 vs 0.5 | 0.4 vs -0.1 | -0.2 vs -0.1
        assertArrayEquals(new int[] {0, 1, 0, 1}, picks);
    }

    @Test
    public void presencePenaltyIsOncePerToken() {
        ProcessingSampler sampler = new ProcessingSampler(params(0f, 1f, 0, 0f, 1f, 0.3f, 0f));
        assertEquals(0, sampler.sampleToken(logits(1.0f, 0.8f)));
        assertEquals(1, sampler.sampleToken(logits(1.0f, 0.8f))); // 0.7 < 0.8
        // both seen once: 0.7 vs 0.5
        assertEquals(0, sampler.sampleToken(logits(1.0f, 0.8f)));
        assertEquals(0, sampler.sampleToken(logits(1.0f, 0.8f)));
    }

    @Test
    public void penaltiesNeverWriteIntoTheCallersScores() {
        float[] scores = {2.0f, 1.9f};
        ProcessingSampler sampler = new ProcessingSampler(params(0f, 1f, 0, 0f, 1.5f, 1f, 1f));
        sampler.sampleToken(logits(scores));
        sampler.sampleToken(logits(scores));
        assertArrayEquals(new float[] {2.0f, 1.9f}, scores, 0f);
    }

    @Test
    public void topKOfOneIsGreedyAndTiesKeepTheLowerId() {
        ProcessingSampler sampler = new ProcessingSampler(params(1.5f, 1f, 1, 0f, 1f, 0f, 0f));
        for (int i = 0; i < 200; i++) {
            assertEquals(1, sampler.sampleToken(logits(0f, 3f, 3f, 1f)));
        }
    }

    @Test
    public void topKExcludesEverythingBelowTheCut() {
        ProcessingSampler sampler = new ProcessingSampler(params(5f, 1f, 2, 0f, 1f, 0f, 0f));
        for (int i = 0; i < 2000; i++) {
            int t = sampler.sampleToken(logits(1f, 0.9f, 0.8f, 2f));
            assertTrue("token " + t, t == 3 || t == 0);
        }
    }

    @Test
    public void minPDropsUnlikelyTokens() {
        ProcessingSampler sampler = new ProcessingSampler(params(1f, 1f, 0, 0.5f, 1f, 0f, 0f));
        for (int i = 0; i < 2000; i++) {
            assertNotEquals(1, sampler.sampleToken(logits(0f, -10f, 0.1f)));
        }
    }

    @Test
    public void excludedScoresAreNeverDrawn() {
        ProcessingSampler sampler = new ProcessingSampler(params(1f, 1f, 3, 0f, 1f, 0f, 0f));
        for (int i = 0; i < 2000; i++) {
            assertNotEquals(0, sampler.sampleToken(logits(Float.NEGATIVE_INFINITY, 0f, 0f, -1f)));
        }
    }

    @Test
    public void theDistributionMatchesTheSoftmax() {
        float[] probabilities = {0.5f, 0.3f, 0.2f};
        ProcessingSampler sampler = new ProcessingSampler(params(1f, 1f, 3, 0f, 1f, 0f, 0f));
        int[] hits = new int[3];
        int draws = 40_000;
        for (int i = 0; i < draws; i++) {
            hits[
                    sampler.sampleToken(
                            logits(
                                    (float) Math.log(probabilities[0]),
                                    (float) Math.log(probabilities[1]),
                                    (float) Math.log(probabilities[2])))]++;
        }
        for (int t = 0; t < 3; t++) {
            assertEquals(probabilities[t], hits[t] / (float) draws, 0.015f);
        }
    }

    @Test
    public void topPKeepsTheSmallestSetOverTheThreshold() {
        // 0.5, 0.3, 0.2: top-p 0.6 keeps the first two only.
        ProcessingSampler sampler = new ProcessingSampler(params(1f, 0.6f, 3, 0f, 1f, 0f, 0f));
        for (int i = 0; i < 2000; i++) {
            assertNotEquals(
                    2,
                    sampler.sampleToken(
                            logits(
                                    (float) Math.log(0.5),
                                    (float) Math.log(0.3),
                                    (float) Math.log(0.2))));
        }
    }

    @Test
    public void theSameSeedDrawsTheSameSequence() {
        SamplingParams p = params(0.9f, 0.95f, 40, 0.05f, 1.1f, 0.2f, 0.1f);
        ProcessingSampler a = new ProcessingSampler(p);
        ProcessingSampler b = new ProcessingSampler(p);
        for (int i = 0; i < 100; i++) {
            float[] s = new float[64];
            for (int j = 0; j < s.length; j++) {
                s[j] = (float) Math.sin(j * 0.37 + i);
            }
            assertEquals(a.sampleToken(logits(s.clone())), b.sampleToken(logits(s.clone())));
        }
    }

    @Test
    public void theRepeatWindowKeepsTheMostRecentTokens() {
        ProcessingSampler sampler = new ProcessingSampler(params(0f, 1f, 0, 0f, 1.01f, 0f, 0f));
        float[] s = new float[SamplingParams.REPEAT_WINDOW + 10];
        for (int i = 0; i < s.length; i++) {
            // strictly decreasing and spread out enough that the penalty never reorders them
            s[i] = 1000f - i * 10f;
        }
        for (int i = 0; i < s.length; i++) {
            float[] step = s.clone();
            for (int j = 0; j < i; j++) {
                step[j] = -1e9f; // exclude what was already drawn
            }
            assertEquals(i, sampler.sampleToken(logits(step)));
        }
        int[] recent = sampler.recentTokens();
        assertEquals(SamplingParams.REPEAT_WINDOW, recent.length);
        assertEquals(10, recent[0]);
        assertEquals(s.length - 1, recent[recent.length - 1]);
    }
}

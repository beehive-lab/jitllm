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

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotEquals;
import static org.junit.Assert.assertTrue;

import java.util.Random;
import org.beehive.jitllm.runtime.batch.SlotSampling;
import org.junit.Test;

/**
 * Class A: the sort-free threshold sampler — the host twin of the device kernel — against a
 * sort-based copy of {@code ProcessingSampler}'s kept set, and its draws against the exact
 * distribution.
 */
public class ThresholdSamplerTest {

    private static final SlotSampling[] SETTINGS = {
        s(1.0f, 0, 1.0f, 0f),
        s(0.7f, 40, 1.0f, 0f),
        s(0.7f, 0, 0.9f, 0f),
        s(1.3f, 0, 1.0f, 0.05f),
        s(0.8f, 50, 0.95f, 0.02f),
        s(0.6f, 1, 1.0f, 0f),
        s(1.0f, 5, 0.5f, 0f),
        s(2.0f, 0, 0.3f, 0.1f),
        s(0.9f, 300, 0.99f, 0f),
    };

    private static SlotSampling s(float t, int k, float p, float minP) {
        return new SlotSampling(t, k, p, minP, 1234L, 0);
    }

    @Test
    public void keptSetMatchesTheSortBasedSamplerOnRandomRows() {
        Random random = new Random(7);
        int cases = 0;
        for (int vocab : new int[] {7, 64, 1000, 5003}) {
            for (int shape = 0; shape < 4; shape++) {
                for (int trial = 0; trial < 6; trial++) {
                    float[] row = row(random, vocab, shape);
                    for (SlotSampling setting : SETTINGS) {
                        assertKeptSetsAgree(row, vocab, setting);
                        cases++;
                    }
                }
            }
        }
        assertEquals(4 * 4 * 6 * SETTINGS.length, cases);
    }

    /** Ties at the top-k boundary keep the lower ids, as ProcessingSampler's sort does. */
    @Test
    public void topKTiesKeepTheLowerIds() {
        float[] row = {1f, 3f, 2f, 2f, 2f, 2f, 0f, 2f};
        ThresholdSampler.Threshold t =
                ThresholdSampler.threshold(row, row.length, s(1f, 3, 1f, 0f));
        boolean[] kept = new boolean[row.length];
        for (int i = 0; i < row.length; i++) {
            kept[i] = ThresholdSampler.kept(row[i], i, t, ThresholdSampler.idDigits(row.length));
        }
        assertArrayEquals(
                new boolean[] {false, true, true, true, false, false, false, false}, kept);
        assertKeptSetsAgree(row, row.length, s(1f, 3, 1f, 0f));
    }

    @Test
    public void negativeInfinityIsNeverKept() {
        float[] row = {Float.NEGATIVE_INFINITY, 0f, Float.NEGATIVE_INFINITY, -1f};
        for (int step = 0; step < 200; step++) {
            int token = ThresholdSampler.sample(row, 4, new SlotSampling(5f, 0, 1f, 0f, 3L, step));
            assertTrue(token == 1 || token == 3);
        }
    }

    @Test
    public void greedyIsTheArgmax() {
        float[] row = {0.5f, 2.5f, -1f, 2.5f};
        assertEquals(1, ThresholdSampler.sample(row, 4, SlotSampling.GREEDY));
    }

    /** A draw is a function of (seed, step) only, and different steps do move it. */
    @Test
    public void drawsAreKeyedBySeedAndStep() {
        float[] row = row(new Random(3), 1000, 0);
        SlotSampling a = new SlotSampling(1f, 0, 1f, 0f, 99L, 5);
        assertEquals(ThresholdSampler.sample(row, 1000, a), ThresholdSampler.sample(row, 1000, a));
        int distinct = 0;
        int first = ThresholdSampler.sample(row, 1000, a);
        for (int step = 0; step < 20; step++) {
            if (ThresholdSampler.sample(row, 1000, new SlotSampling(1f, 0, 1f, 0f, 99L, step))
                    != first) {
                distinct++;
            }
        }
        assertTrue("steps draw different numbers", distinct > 10);
        assertNotEquals(
                ThresholdSampler.sample(row, 1000, new SlotSampling(1f, 0, 1f, 0f, 1L << 40, 7)),
                -1);
    }

    /** The exponential race draws from p_i / sum over the kept set: a chi-square test. */
    @Test
    public void drawsFollowTheKeptDistribution() {
        Random random = new Random(11);
        int vocab = 48;
        float[] row = row(random, vocab, 0);
        for (SlotSampling base : SETTINGS) {
            double[] expected = SamplingStatistics.keptDistribution(row, vocab, base);
            int[] counts = new int[vocab];
            int draws = 20_000;
            for (int step = 0; step < draws; step++) {
                SlotSampling at =
                        new SlotSampling(
                                base.temperature(),
                                base.topK(),
                                base.topP(),
                                base.minP(),
                                base.seed(),
                                step);
                counts[ThresholdSampler.sample(row, vocab, at)]++;
            }
            double[] chi = SamplingStatistics.chiSquare(counts, expected);
            assertTrue(
                    base + ": chi2=" + chi[0] + " df=" + chi[1],
                    chi[0] < SamplingStatistics.critical(chi[1]));
        }
    }

    private static void assertKeptSetsAgree(float[] row, int vocab, SlotSampling setting) {
        boolean[] reference = SamplingStatistics.keptSet(row, vocab, setting);
        ThresholdSampler.Threshold t = ThresholdSampler.threshold(row, vocab, setting);
        int digits = ThresholdSampler.idDigits(vocab);
        for (int i = 0; i < vocab; i++) {
            boolean kept = ThresholdSampler.kept(row[i], i, t, digits);
            if (kept != reference[i]) {
                throw new AssertionError(
                        setting
                                + " vocab "
                                + vocab
                                + ": token "
                                + i
                                + " (score "
                                + row[i]
                                + ") kept="
                                + kept
                                + " but the sort-based sampler says "
                                + reference[i]);
            }
        }
    }

    /**
     * Shapes: 0 Gaussian, 1 wide Gaussian (peaked softmax), 2 scores rounded to halves (many exact
     * ties), 3 a few dominant tokens over a flat tail.
     */
    static float[] row(Random random, int vocab, int shape) {
        float[] row = new float[vocab];
        for (int i = 0; i < vocab; i++) {
            double g = random.nextGaussian();
            row[i] =
                    switch (shape) {
                        case 0 -> (float) (g * 2);
                        case 1 -> (float) (g * 6 + 3);
                        case 2 -> Math.round(g * 4) / 2f;
                        default -> random.nextInt(50) == 0 ? (float) (8 + g) : (float) (g * 0.1);
                    };
        }
        return row;
    }
}

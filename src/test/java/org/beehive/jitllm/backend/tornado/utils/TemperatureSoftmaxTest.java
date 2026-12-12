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
package org.beehive.jitllm.backend.tornado.utils;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import java.util.Random;
import java.util.random.RandomGenerator;
import java.util.random.RandomGeneratorFactory;
import org.beehive.jitllm.backend.tornado.workspace.TornadoLogits;
import org.beehive.jitllm.inference.Logits;
import org.beehive.jitllm.inference.sampler.Sampler;
import org.beehive.jitllm.inference.sampler.ToppSampler;
import org.junit.Test;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;

/**
 * Temperature, softmax and top-p over the listed non-zero probabilities give the probabilities and
 * the tokens the separate passes and the full top-p scan give, bit for bit.
 */
public class TemperatureSoftmaxTest {

    private static final int VOCABULARY = 248_320;

    /** The passes the sampler ran before: divide by the temperature, then softmax. */
    private static float[] reference(float[] scores, float temperature) {
        float[] array = scores.clone();
        FloatArrayUtils.divideInPlace(array, 0, array.length, temperature);
        return FloatArrayUtils.softmaxInPlace(array, 0, array.length);
    }

    /** Raw logits shaped like a model's: a broad bulk and a few strong candidates. */
    private static float[] logits(int n, long seed, float spread) {
        Random random = new Random(seed);
        float[] scores = new float[n];
        for (int i = 0; i < n; i++) {
            scores[i] = (float) (random.nextGaussian() * spread);
        }
        for (int i = 0; i < 20; i++) {
            scores[random.nextInt(n)] = (float) (18.0 + random.nextGaussian() * 2.0);
        }
        return scores;
    }

    private static Logits view(float[] probabilities) {
        return new Logits() {
            @Override
            public int size() {
                return probabilities.length;
            }

            @Override
            public float get(int index) {
                return probabilities[index];
            }

            @Override
            public void divideInPlace(int from, int to, float value) {
                throw new UnsupportedOperationException();
            }

            @Override
            public void softmaxInPlace(int from, int to) {
                throw new UnsupportedOperationException();
            }
        };
    }

    private static int check(float[] scores, float temperature) {
        float[] expected = reference(scores, temperature);
        float[] actual = scores.clone();
        int[] nonZero = new int[actual.length];
        int count = FloatArrayUtils.temperatureSoftmax(actual, temperature, nonZero);
        for (int i = 0; i < actual.length; i++) {
            assertEquals(
                    "index " + i,
                    Float.floatToRawIntBits(expected[i]),
                    Float.floatToRawIntBits(actual[i]));
        }
        if (count >= 0) {
            int j = 0;
            for (int i = 0; i < actual.length; i++) {
                if (actual[i] != 0.0f) {
                    assertTrue("missing index " + i, j < count && nonZero[j] == i);
                    j++;
                }
            }
            assertEquals(j, count);
        }
        return count;
    }

    @Test
    public void probabilitiesAndTheNonZeroListMatchTheSeparatePasses() {
        float[] temperatures = {0.05f, 0.2f, 0.6f, 1.0f, 2.0f};
        float[] spreads = {1.0f, 3.0f, 6.0f};
        long seed = 1;
        for (float t : temperatures) {
            for (float spread : spreads) {
                assertTrue(check(logits(VOCABULARY, seed++, spread), t) > 0);
            }
        }
    }

    @Test
    public void smallAndOddSizesMatch() {
        for (int n : new int[] {1, 2, 17, 16_384, 16_385, 40_000, 100_003}) {
            check(logits(n, n, 3.0f), 0.3f);
        }
    }

    @Test
    public void nonFiniteScoresAndTemperaturesFallBackToTheSeparatePasses() {
        float[] scores = logits(50_000, 7, 3.0f);
        scores[3] = Float.NaN;
        assertEquals(-1, check(scores, 0.5f));

        float[] infinite = logits(50_000, 8, 3.0f);
        infinite[9] = Float.POSITIVE_INFINITY;
        check(infinite, 0.5f);

        float[] negative = logits(50_000, 9, 3.0f);
        negative[11] = Float.NEGATIVE_INFINITY;
        assertTrue(check(negative, 0.5f) > 0);

        float[] allNegativeInfinity = new float[40_000];
        java.util.Arrays.fill(allNegativeInfinity, Float.NEGATIVE_INFINITY);
        assertEquals(-1, check(allNegativeInfinity, 0.5f));

        assertEquals(-1, check(logits(1000, 10, 3.0f), -0.5f));
        assertEquals(-1, check(logits(1000, 11, 3.0f), 0.0f));
    }

    @Test
    public void topPOverTheListDrawsTheSameTokens() {
        float[] temperatures = {0.1f, 0.2f, 0.7f, 1.0f, 1.5f};
        float[] topPs = {0.5f, 0.9f, 0.95f, 0.99f};
        long seed = 100;
        for (float t : temperatures) {
            for (float topP : topPs) {
                float[] scores = logits(VOCABULARY, seed, 3.0f);
                float[] expected = reference(scores, t);
                float[] actual = scores.clone();
                int[] nonZero = new int[actual.length];
                int count = FloatArrayUtils.temperatureSoftmax(actual, t, nonZero);
                assertTrue(count > 0);
                RandomGenerator a = RandomGeneratorFactory.getDefault().create(seed);
                RandomGenerator b = RandomGeneratorFactory.getDefault().create(seed);
                ToppSampler full = new ToppSampler(VOCABULARY, topP, a);
                ToppSampler listed = new ToppSampler(VOCABULARY, topP, b);
                for (int draw = 0; draw < 50; draw++) {
                    assertEquals(
                            "t=" + t + " p=" + topP + " draw " + draw,
                            full.sampleToken(view(expected)),
                            listed.sampleToken(view(actual), nonZero, count));
                }
                seed++;
            }
        }
    }

    @Test
    public void aCutoffOfZeroScansTheWholeVocabulary() {
        // top-p of 1 puts the cutoff at 0: zero probabilities are candidates too.
        float[] probabilities = reference(logits(40_000, 31, 3.0f), 0.2f);
        float[] listedCopy = probabilities.clone();
        int[] nonZero = new int[probabilities.length];
        int count = 0;
        for (int i = 0; i < probabilities.length; i++) {
            if (probabilities[i] != 0.0f) {
                nonZero[count++] = i;
            }
        }
        ToppSampler full =
                new ToppSampler(
                        probabilities.length, 1.0f, RandomGeneratorFactory.getDefault().create(5));
        ToppSampler listed =
                new ToppSampler(
                        probabilities.length, 1.0f, RandomGeneratorFactory.getDefault().create(5));
        for (int draw = 0; draw < 20; draw++) {
            assertEquals(
                    full.sampleToken(view(probabilities)),
                    listed.sampleToken(view(listedCopy), nonZero, count));
        }
    }

    @Test
    public void theSamplerOverDeviceLogitsDrawsWhatTheSeparatePassesDrew() {
        // The sampler as the GPU decode loop builds it, over a device logits view, against the
        // divide, softmax and full top-p scan it ran before.
        int n = VOCABULARY;
        for (float t : new float[] {0.2f, 0.8f}) {
            long seed = 77;
            Sampler sampler = Sampler.selectSampler(n, t, 0.95f, seed);
            ToppSampler reference =
                    new ToppSampler(n, 0.95f, RandomGeneratorFactory.getDefault().create(seed));
            FloatArray device = new FloatArray(n);
            for (int step = 0; step < 30; step++) {
                float[] scores = logits(n, 1000 + step, 3.0f);
                for (int i = 0; i < n; i++) {
                    device.set(i, scores[i]);
                }
                int expected = reference.sampleToken(view(reference(scores, t)));
                assertEquals(
                        "t=" + t + " step " + step,
                        expected,
                        sampler.sampleToken(TornadoLogits.of(device)));
            }
        }
    }
}

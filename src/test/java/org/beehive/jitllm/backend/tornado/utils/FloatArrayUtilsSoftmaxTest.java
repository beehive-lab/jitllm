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

import java.util.Random;
import org.junit.Test;

/** The host softmax gives the probabilities the sequential loop gave, bit for bit. */
public class FloatArrayUtilsSoftmaxTest {

    /** The loop {@code softmaxInPlace(float[], int, int)} ran before it was parallelised. */
    private static float[] reference(float[] array, int start, int end) {
        float maxVal = Float.NEGATIVE_INFINITY;
        for (int i = start; i < end; i++) {
            if (array[i] > maxVal) {
                maxVal = array[i];
            }
        }
        float sum = 0.0f;
        for (int i = start; i < end; i++) {
            float exp = (float) Math.exp(array[i] - maxVal);
            array[i] = exp;
            sum += exp;
        }
        if (sum == 0.0f) {
            float value = 1.0f / (end - start);
            for (int i = start; i < end; i++) {
                array[i] = value;
            }
        } else {
            for (int i = start; i < end; i++) {
                array[i] = array[i] / sum;
            }
        }
        return array;
    }

    private static void assertSameBits(float[] scores, int start, int end) {
        float[] expected = reference(scores.clone(), start, end);
        float[] actual = FloatArrayUtils.softmaxInPlace(scores.clone(), start, end);
        for (int i = 0; i < scores.length; i++) {
            assertEquals(
                    "index " + i,
                    Float.floatToRawIntBits(expected[i]),
                    Float.floatToRawIntBits(actual[i]));
        }
    }

    /** Logits shaped like a model's, scaled as temperature sampling divides them. */
    private static float[] logits(int n, long seed, float temperature) {
        Random random = new Random(seed);
        float[] scores = new float[n];
        for (int i = 0; i < n; i++) {
            scores[i] = (float) (random.nextGaussian() * 3.0) / temperature;
        }
        for (int i = 0; i < 20; i++) {
            scores[random.nextInt(n)] = (float) (25.0 + random.nextGaussian() * 2.0) / temperature;
        }
        return scores;
    }

    @Test
    public void aVocabularyGivesTheSameProbabilitiesAtEveryTemperature() {
        for (float temperature : new float[] {0.05f, 0.2f, 0.7f, 1.0f, 2.0f}) {
            assertSameBits(logits(248_320, 7, temperature), 0, 248_320);
        }
    }

    @Test
    public void scoresNearTheUnderflowBoundGiveTheSameProbabilities() {
        float[] scores = new float[70_000];
        for (int i = 0; i < scores.length; i++) {
            // From 90 to 120 below the maximum of 0, in steps finer than one ulp of 104.
            scores[i] = -90.0f - 30.0f * i / scores.length;
        }
        scores[123] = 0.0f;
        assertSameBits(scores, 0, scores.length);
    }

    @Test
    public void aSubrangeLeavesTheRestAlone() {
        float[] scores = logits(100_000, 11, 0.2f);
        assertSameBits(scores, 1_000, 90_001);
    }

    @Test
    public void smallInputsInfinitiesAndNaNMatch() {
        assertSameBits(logits(1_000, 3, 0.2f), 0, 1_000);
        float[] scores = logits(65_536, 5, 0.2f);
        scores[10] = Float.NEGATIVE_INFINITY;
        scores[20] = Float.NaN;
        assertSameBits(scores, 0, scores.length);
        float[] allLow = new float[40_000];
        java.util.Arrays.fill(allLow, Float.NEGATIVE_INFINITY);
        assertSameBits(allLow, 0, allLow.length);
    }
}

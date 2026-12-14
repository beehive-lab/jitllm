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

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import org.beehive.jitllm.runtime.batch.SlotSampling;

/** A sort-based kept set, as ProcessingSampler computes it, and a chi-square goodness of fit. */
public final class SamplingStatistics {

    private SamplingStatistics() {}

    /**
     * The tokens {@code ProcessingSampler} would draw from, with their probabilities: its four
     * steps — top-k, softmax, min-p, top-p against the surviving mass — with its float arithmetic
     * and its tie-breaking (score descending, id ascending), by sorting.
     */
    public static double[] keptDistribution(float[] row, int vocab, SlotSampling s) {
        List<Integer> candidates = new ArrayList<>();
        for (int i = 0; i < vocab; i++) {
            if (row[i] != Float.NEGATIVE_INFINITY) {
                candidates.add(i);
            }
        }
        Comparator<Integer> byScore =
                Comparator.<Integer>comparingDouble(i -> -row[i]).thenComparingInt(i -> i);
        if (s.topK() > 0 && s.topK() < candidates.size()) {
            candidates.sort(byScore);
            candidates = new ArrayList<>(candidates.subList(0, s.topK()));
        }
        float max = Float.NEGATIVE_INFINITY;
        for (int i : candidates) {
            max = Math.max(max, row[i]);
        }
        float[] p = new float[vocab];
        double sum = 0;
        for (int i : candidates) {
            p[i] = (float) Math.exp((row[i] - max) / s.temperature());
            sum += p[i];
        }
        float maxProb = 0f;
        for (int i : candidates) {
            p[i] = (float) (p[i] / sum);
            maxProb = Math.max(maxProb, p[i]);
        }
        if (s.minP() > 0f) {
            float floor = s.minP() * maxProb;
            candidates.removeIf(i -> p[i] < floor);
        }
        float total = 0f;
        for (int i : candidates) {
            total += p[i];
        }
        if (s.topP() > 0f && s.topP() < 1f && candidates.size() > 1) {
            candidates.sort(
                    Comparator.<Integer>comparingDouble(i -> -p[i]).thenComparingInt(i -> i));
            float target = s.topP() * total;
            float cumulative = 0f;
            int cut = candidates.size();
            for (int j = 0; j < candidates.size(); j++) {
                cumulative += p[candidates.get(j)];
                if (cumulative > target) {
                    cut = j + 1;
                    break;
                }
            }
            candidates = new ArrayList<>(candidates.subList(0, cut));
        }
        double[] out = new double[vocab];
        double kept = 0;
        for (int i : candidates) {
            kept += p[i];
        }
        for (int i : candidates) {
            out[i] = p[i] / kept;
        }
        return out;
    }

    /** The kept set alone. */
    public static boolean[] keptSet(float[] row, int vocab, SlotSampling s) {
        double[] p = keptDistribution(row, vocab, s);
        boolean[] kept = new boolean[vocab];
        for (int i = 0; i < vocab; i++) {
            kept[i] = p[i] > 0;
        }
        return kept;
    }

    /**
     * Pearson's statistic of {@code counts} against {@code expected} probabilities, pooling every
     * cell expected fewer than five draws into one, with its degrees of freedom: {@code [stat,
     * df]}. A count where nothing was expected makes the statistic infinite.
     */
    public static double[] chiSquare(int[] counts, double[] expected) {
        long n = Arrays.stream(counts).asLongStream().sum();
        double stat = 0;
        int cells = 0;
        double pooledExpected = 0;
        long pooledObserved = 0;
        for (int i = 0; i < counts.length; i++) {
            double e = expected[i] * n;
            if (expected[i] == 0) {
                if (counts[i] > 0) {
                    return new double[] {Double.POSITIVE_INFINITY, 1};
                }
                continue;
            }
            if (e < 5) {
                pooledExpected += e;
                pooledObserved += counts[i];
                continue;
            }
            stat += (counts[i] - e) * (counts[i] - e) / e;
            cells++;
        }
        if (pooledExpected > 0) {
            stat +=
                    (pooledObserved - pooledExpected)
                            * (pooledObserved - pooledExpected)
                            / pooledExpected;
            cells++;
        }
        return new double[] {stat, Math.max(1, cells - 1)};
    }

    /** The chi-square critical value at p = 0.001 (Wilson–Hilferty). */
    public static double critical(double df) {
        double z = 3.090;
        double a = 2.0 / (9.0 * df);
        return df * Math.pow(1 - a + z * Math.sqrt(a), 3);
    }
}

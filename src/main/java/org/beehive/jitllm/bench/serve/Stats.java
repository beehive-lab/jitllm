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
package org.beehive.jitllm.bench.serve;

import java.util.Arrays;
import java.util.List;

/**
 * Mean, median, standard deviation and percentiles of one latency, computed as NumPy computes them
 * in vLLM's report ({@code np.percentile}'s default linear interpolation, population standard
 * deviation), so the two tools' numbers compare. An empty sample gives zeros, as {@code np.mean(xs
 * or 0)} does there.
 *
 * @param mean the mean
 * @param median the median
 * @param std the population standard deviation
 * @param percentiles the requested percentiles, in the order requested
 */
record Stats(double mean, double median, double std, double[] percentiles) {

    static Stats of(List<Double> samples, double[] ps) {
        double[] xs = samples.stream().mapToDouble(Double::doubleValue).sorted().toArray();
        double[] values = new double[ps.length];
        if (xs.length == 0) {
            return new Stats(0, 0, 0, values);
        }
        double mean = Arrays.stream(xs).average().orElse(0);
        double var = 0;
        for (double x : xs) {
            var += (x - mean) * (x - mean);
        }
        for (int k = 0; k < ps.length; k++) {
            values[k] = percentile(xs, ps[k]);
        }
        return new Stats(mean, percentile(xs, 50), Math.sqrt(var / xs.length), values);
    }

    /** NumPy's default ("linear") percentile of an ascending array, {@code p} in [0, 100]. */
    static double percentile(double[] sorted, double p) {
        if (sorted.length == 0) {
            return 0;
        }
        double rank = p / 100.0 * (sorted.length - 1);
        int lo = (int) Math.floor(rank);
        int hi = Math.min(lo + 1, sorted.length - 1);
        return sorted[lo] + (rank - lo) * (sorted[hi] - sorted[lo]);
    }

    /** The same statistics in milliseconds. */
    Stats millis() {
        double[] ms = Arrays.stream(percentiles).map(v -> v * 1000).toArray();
        return new Stats(mean * 1000, median * 1000, std * 1000, ms);
    }
}

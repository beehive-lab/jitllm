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

import java.util.Random;

/** When each request is sent, relative to the start of the run. */
final class Arrivals {

    private Arrivals() {}

    /**
     * Send offsets in seconds. An infinite rate sends everything at once; a finite one draws
     * exponential gaps (a Poisson process) from {@code seed}, then rescales them so the last
     * request goes out at {@code n / rate}, as vLLM does, so different seeds give the same offered
     * load.
     */
    static double[] offsetsSeconds(int n, double requestRate, long seed) {
        double[] offsets = new double[n];
        if (n == 0 || Double.isInfinite(requestRate)) {
            return offsets;
        }
        if (!(requestRate > 0)) {
            throw new IllegalArgumentException("--request-rate must be positive or inf");
        }
        Random rng = new Random(seed);
        double t = 0;
        for (int k = 0; k < n; k++) {
            t += -Math.log(1.0 - rng.nextDouble()) / requestRate;
            offsets[k] = t;
        }
        double scale = (n / requestRate) / offsets[n - 1];
        for (int k = 0; k < n; k++) {
            offsets[k] *= scale;
        }
        return offsets;
    }
}

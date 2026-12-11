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

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import java.util.Arrays;
import org.junit.Test;

public class ArrivalsTest {

    @Test
    public void infiniteRateSendsEverythingAtOnce() {
        assertArrayEquals(
                new double[5], Arrivals.offsetsSeconds(5, Double.POSITIVE_INFINITY, 1), 0);
    }

    @Test
    public void poissonArrivalsAreDeterministicForASeed() {
        double[] a = Arrivals.offsetsSeconds(64, 4.0, 42);
        double[] b = Arrivals.offsetsSeconds(64, 4.0, 42);
        assertArrayEquals(a, b, 0);
        assertFalse(Arrays.equals(a, Arrivals.offsetsSeconds(64, 4.0, 43)));
    }

    @Test
    public void offsetsIncreaseAndEndAtTheOfferedLoad() {
        double[] t = Arrivals.offsetsSeconds(200, 8.0, 7);
        for (int k = 1; k < t.length; k++) {
            assertTrue("offsets must not decrease", t[k] >= t[k - 1]);
        }
        assertTrue(t[0] > 0);
        // Rescaled so the last request goes out at n / rate, as in vLLM.
        assertEquals(200 / 8.0, t[t.length - 1], 1e-9);
    }

    @Test
    public void gapsLookExponential() {
        // Coefficient of variation of exponential gaps is 1; a uniform schedule would give 0.
        double[] t = Arrivals.offsetsSeconds(5000, 10.0, 3);
        double[] gaps = new double[t.length];
        gaps[0] = t[0];
        for (int k = 1; k < t.length; k++) {
            gaps[k] = t[k] - t[k - 1];
        }
        double mean = Arrays.stream(gaps).average().orElseThrow();
        double var = Arrays.stream(gaps).map(g -> (g - mean) * (g - mean)).sum() / gaps.length;
        assertEquals(0.1, mean, 1e-9);
        assertEquals(1.0, Math.sqrt(var) / mean, 0.08);
    }

    @Test
    public void nonPositiveRateIsRefused() {
        assertThrows(IllegalArgumentException.class, () -> Arrivals.offsetsSeconds(3, 0, 1));
    }
}

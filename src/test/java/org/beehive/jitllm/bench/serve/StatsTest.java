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

import java.util.List;
import org.junit.Test;

public class StatsTest {

    private static final double EPS = 1e-9;

    @Test
    public void percentilesInterpolateLinearlyLikeNumpy() {
        // np.percentile([1, 2, 3, 4], [0, 25, 50, 90, 99, 100]) = [1, 1.75, 2.5, 3.7, 3.97, 4]
        Stats s = Stats.of(List.of(4.0, 1.0, 3.0, 2.0), new double[] {0, 25, 50, 90, 99, 100});
        assertArrayEquals(new double[] {1, 1.75, 2.5, 3.7, 3.97, 4}, s.percentiles(), EPS);
        assertEquals(2.5, s.mean(), EPS);
        assertEquals(2.5, s.median(), EPS);
        // np.std (population): sqrt(1.25)
        assertEquals(Math.sqrt(1.25), s.std(), EPS);
    }

    @Test
    public void oddCountMedianAndSingleSample() {
        assertEquals(5, Stats.of(List.of(9.0, 5.0, 1.0), new double[] {}).median(), EPS);
        Stats one = Stats.of(List.of(7.0), new double[] {99});
        assertEquals(7, one.percentiles()[0], EPS);
        assertEquals(0, one.std(), EPS);
    }

    @Test
    public void emptySampleIsZeros() {
        Stats s = Stats.of(List.of(), new double[] {50, 99});
        assertEquals(0, s.mean(), EPS);
        assertEquals(0, s.median(), EPS);
        assertArrayEquals(new double[] {0, 0}, s.percentiles(), EPS);
    }

    @Test
    public void millisScalesEveryField() {
        Stats ms = Stats.of(List.of(0.1, 0.3), new double[] {99}).millis();
        assertEquals(200, ms.mean(), 1e-6);
        assertEquals(298, ms.percentiles()[0], 1e-6);
        assertEquals(100, ms.std(), 1e-6);
    }

    @Test
    public void percentileNamesFollowVllm() {
        assertEquals("99", ServeResult.percentileWord(99));
        assertEquals("99.9", ServeResult.percentileWord(99.9));
    }
}

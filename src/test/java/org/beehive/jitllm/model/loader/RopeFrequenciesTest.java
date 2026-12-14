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
package org.beehive.jitllm.model.loader;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;

import org.beehive.jitllm.auxiliary.Pair;
import org.junit.Test;

/**
 * The RoPE table with per-pair frequency factors, as llama.cpp applies a GGUF's {@code
 * rope_freqs.weight} ({@code theta_i / freq_factor_i}).
 */
public class RopeFrequenciesTest {
    private static final int CONTEXT = 20_000;
    private static final int HEAD = 8;
    private static final double THETA = 500_000.0;

    @Test
    public void eachPairsFrequencyIsDividedByItsFactor() {
        float[] factors = {1f, 1f, 3.5f, 32f};
        Pair<float[], float[]> table =
                RopeFrequencies.precomputeFreqsCis(CONTEXT, HEAD, THETA, factors);
        for (int pos : new int[] {0, 1, 8191, 8192, 13_000, CONTEXT - 1}) {
            for (int pair = 0; pair < HEAD / 2; pair++) {
                float freq = (float) (1.0 / Math.pow(THETA, 2 * pair / (double) HEAD));
                float angle = pos * (freq / factors[pair]);
                int at = pos * (HEAD / 2) + pair;
                assertEquals((float) Math.cos(angle), table.first()[at], 0f);
                assertEquals((float) Math.sin(angle), table.second()[at], 0f);
            }
        }
    }

    @Test
    public void noFactorsIsThePlainTable() {
        Pair<float[], float[]> plain = RopeFrequencies.precomputeFreqsCis(64, HEAD, THETA);
        Pair<float[], float[]> ones =
                RopeFrequencies.precomputeFreqsCis(64, HEAD, THETA, new float[] {1, 1, 1, 1});
        assertArrayEquals(plain.first(), ones.first(), 0f);
        assertArrayEquals(plain.second(), ones.second(), 0f);
    }

    @Test(expected = IllegalArgumentException.class)
    public void factorsMustCoverEveryPairOfAHead() {
        RopeFrequencies.precomputeFreqsCis(16, HEAD, THETA, new float[] {1, 1, 1});
    }
}

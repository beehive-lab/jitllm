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

/**
 * Philox4x32-10 (Salmon et al., "Parallel random numbers: as easy as 1, 2, 3", SC'11): a
 * counter-based generator. The output is a pure function of a 128-bit counter and a 64-bit key, so
 * any thread can draw any number without state and without coordinating with any other.
 *
 * <p>The batched sampler keys it by the request's seed and counts by (token group, the request's
 * own step), so a request's draws do not depend on which slot it occupies or who shares the batch.
 *
 * <p>The device kernel ({@code BatchedSamplingKernels}) inlines exactly these rounds; this class is
 * the host reference the Class A tests check against the published known-answer vectors.
 */
public final class Philox4x32 {

    static final int M0 = 0xD2511F53;
    static final int M1 = 0xCD9E8D57;
    static final int W0 = 0x9E3779B9;
    static final int W1 = 0xBB67AE85;

    /** 2^-23: a 23-bit integer plus a half, times this, is a float strictly inside (0, 1). */
    public static final float TWO_POW_MINUS_23 = 1.1920929E-7f;

    /**
     * The floor on {@code -log(u)}: a device {@code log} close to 1 may round to 0, which would
     * make the race score infinite. Far below any value a 23-bit {@code u} produces exactly.
     */
    public static final float MIN_EXPONENTIAL = 1.0e-20f;

    private Philox4x32() {}

    /** Ten rounds over counter {@code (c0, c1, c2, c3)} under key {@code (k0, k1)}. */
    public static int[] block(int c0, int c1, int c2, int c3, int k0, int k1) {
        for (int round = 0; round < 10; round++) {
            long p0 = (c0 & 0xFFFFFFFFL) * (M0 & 0xFFFFFFFFL);
            long p1 = (c2 & 0xFFFFFFFFL) * (M1 & 0xFFFFFFFFL);
            int hi0 = (int) (p0 >>> 32);
            int lo0 = (int) p0;
            int hi1 = (int) (p1 >>> 32);
            int lo1 = (int) p1;
            c0 = hi1 ^ c1 ^ k0;
            c1 = lo1;
            c2 = hi0 ^ c3 ^ k1;
            c3 = lo0;
            k0 += W0;
            k1 += W1;
        }
        return new int[] {c0, c1, c2, c3};
    }

    /**
     * A word as a uniform float strictly inside (0, 1): its top 23 bits, offset by half a step, so
     * neither 0 nor 1 can come out. 24 bits would not do: {@code (2^24 - 0.5) / 2^24} rounds to 1.
     */
    public static float openUniform(int word) {
        return ((word >>> 9) + 0.5f) * TWO_POW_MINUS_23;
    }

    /** The race's noise for a word: {@code log} of an Exp(1) draw, never minus infinity. */
    public static float logExponential(int word) {
        float e = -(float) Math.log(openUniform(word));
        return (float) Math.log(Math.max(e, MIN_EXPONENTIAL));
    }
}

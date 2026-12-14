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

import org.beehive.jitllm.runtime.batch.SlotSampling;

/**
 * The batched device sampler's algorithm, sequentially on the host: the reference the kernel
 * ({@code BatchedSamplingKernels.batchedSampleLogits}) is a parallel copy of, and what the Class A
 * tests hold against a sort-based sampler.
 *
 * <p><b>No sort.</b> Top-k, min-p and top-p each keep a prefix of the same order — score
 * descending, then token id ascending, which is how {@code ProcessingSampler} breaks ties — so
 * whatever survives all three is "every token at or above one threshold in that order". The
 * threshold is found by a radix select over a composite key: 32 bits of order-preserving float
 * score, then the token id complemented. Each pass histograms the candidates still tied with the
 * threshold into 16 buckets by the next 4 bits, keeping a count and a probability mass per bucket,
 * and descends into the one bucket the boundary falls in. It stops as soon as that bucket is taken
 * whole, which on a peaked distribution is after a few passes; at worst it takes 8 passes over the
 * score bits and a few over the id bits, only when scores tie exactly at the boundary.
 *
 * <ol>
 *   <li>{@code m} = the highest finite score; every finite token has mass {@code exp((l - m)/T)}.
 *   <li>min-p is a score threshold directly ({@code exp((l - m)/T) >= minP}, the best token's mass
 *       being 1): one counting pass gives its size, mass and lowest key.
 *   <li>top-k, if it removes anything min-p kept: a radix select by <b>rank</b> for the k-th.
 *   <li>top-p, against the mass that survived both: a radix select by <b>mass</b> for the smallest
 *       prefix holding more than {@code topP} of it; the stricter threshold wins.
 *   <li>One draw among the survivors by the exponential race (Gumbel-max): {@code argmax (l - m)/T
 *       - log(-log u)}, {@code u} from {@link Philox4x32} keyed by the seed and counted by (token /
 *       4, step). That picks token {@code i} with probability {@code p_i / sum p}.
 * </ol>
 *
 * <p><b>Against the CPU sampler.</b> The kept set is the one {@code ProcessingSampler} keeps,
 * including its tie-breaking, except where a float rounding decides a boundary: the min-p and top-p
 * comparisons are made on unnormalized masses summed in a different order, so a token whose
 * probability sits within an ulp or so of the floor or the nucleus edge may land on the other side.
 * The draw itself follows the same distribution but not the same random numbers — the CPU sampler
 * walks a CDF with {@code java.util.random}, this races Philox noise — so equal seeds do not give
 * equal tokens across the two; they give equal distributions.
 */
public final class ThresholdSampler {

    /** Bits a radix pass consumes, and the buckets it fills. */
    public static final int DIGIT_BITS = 4;

    public static final int BUCKETS = 1 << DIGIT_BITS;

    private ThresholdSampler() {}

    /** The kept set as a threshold: a token stays when its (key, rid) is at or above (uk, rid). */
    public record Threshold(int key, int rid, float mass) {

        /** Every finite token. */
        static Threshold all(float mass) {
            return new Threshold(0, 0, mass);
        }

        boolean stricterThan(Threshold other) {
            return Integer.compareUnsigned(key, other.key) != 0
                    ? Integer.compareUnsigned(key, other.key) > 0
                    : Integer.compareUnsigned(rid, other.rid) > 0;
        }
    }

    /** The score's bits, made to order like the score when compared unsigned. */
    public static int orderedKey(float score) {
        int bits = Float.floatToRawIntBits(score);
        return bits ^ ((bits >> 31) | 0x80000000);
    }

    /** Hex digits needed for any token id below {@code vocab}. */
    public static int idDigits(int vocab) {
        int bits = 32 - Integer.numberOfLeadingZeros(Math.max(1, vocab - 1));
        return Math.max(1, (bits + DIGIT_BITS - 1) / DIGIT_BITS);
    }

    /** The token id complemented within {@code idDigits} digits: a lower id ranks higher. */
    static int rid(int token, int idDigits) {
        return ((1 << (DIGIT_BITS * idDigits)) - 1) - token;
    }

    static boolean finite(float score) {
        return score > Float.NEGATIVE_INFINITY && score < Float.POSITIVE_INFINITY;
    }

    /** Whether {@code token} survives {@code threshold}. Non-finite scores never do. */
    public static boolean kept(float score, int token, Threshold threshold, int idDigits) {
        if (!finite(score)) {
            return false;
        }
        int key = orderedKey(score);
        if (key != threshold.key) {
            return Integer.compareUnsigned(key, threshold.key) > 0;
        }
        return Integer.compareUnsigned(rid(token, idDigits), threshold.rid) >= 0;
    }

    /** The threshold top-k, min-p and top-p leave for this row; null for a greedy slot. */
    public static Threshold threshold(float[] row, int vocab, SlotSampling sampling) {
        if (sampling.isGreedy()) {
            return null;
        }
        float t = sampling.temperature();
        float max = Float.NEGATIVE_INFINITY;
        int finite = 0;
        for (int i = 0; i < vocab; i++) {
            if (finite(row[i])) {
                finite++;
                max = Math.max(max, row[i]);
            }
        }
        if (finite == 0) {
            throw new IllegalStateException("every token was excluded; nothing left to sample");
        }
        float minP = sampling.minP();
        int count = 0;
        float mass = 0f;
        int lowestKey = -1;
        for (int i = 0; i < vocab; i++) {
            if (!finite(row[i])) {
                continue;
            }
            float e = (float) Math.exp((row[i] - max) / t);
            if (minP <= 0f || e >= minP) {
                count++;
                mass += e;
                int key = orderedKey(row[i]);
                if (Integer.compareUnsigned(key, lowestKey) < 0) {
                    lowestKey = key;
                }
            }
        }
        Threshold kept = minP > 0f ? new Threshold(lowestKey, 0, mass) : Threshold.all(mass);
        int k = sampling.topK();
        if (k > 0 && k < count) {
            kept = select(row, vocab, max, t, true, k);
            count = k;
        }
        float topP = sampling.topP();
        if (topP > 0f && topP < 1f && count > 1) {
            Threshold nucleus = select(row, vocab, max, t, false, topP * kept.mass);
            if (nucleus != null && nucleus.stricterThan(kept)) {
                kept = nucleus;
            }
        }
        return kept;
    }

    /**
     * One draw for this row: the argmax for a greedy slot, otherwise the race over the kept set.
     */
    public static int sample(float[] row, int vocab, SlotSampling sampling) {
        if (sampling.isGreedy()) {
            int best = 0;
            for (int i = 1; i < vocab; i++) {
                if (row[i] > row[best]) {
                    best = i;
                }
            }
            return best;
        }
        Threshold threshold = threshold(row, vocab, sampling);
        int digits = idDigits(vocab);
        float max = Float.NEGATIVE_INFINITY;
        for (int i = 0; i < vocab; i++) {
            if (finite(row[i])) {
                max = Math.max(max, row[i]);
            }
        }
        int seedLo = (int) sampling.seed();
        int seedHi = (int) (sampling.seed() >>> 32);
        float best = Float.NEGATIVE_INFINITY;
        int bestToken = -1;
        for (int group = 0; group * 4 < vocab; group++) {
            int[] words = Philox4x32.block(group, sampling.step(), 0, 0, seedLo, seedHi);
            for (int w = 0; w < 4 && group * 4 + w < vocab; w++) {
                int i = group * 4 + w;
                if (!kept(row[i], i, threshold, digits)) {
                    continue;
                }
                float score =
                        (row[i] - max) / sampling.temperature()
                                - Philox4x32.logExponential(words[w]);
                if (score > best) {
                    best = score;
                    bestToken = i;
                }
            }
        }
        return bestToken;
    }

    /**
     * Radix select over (score key, complemented id), highest first. By rank: the threshold that
     * keeps exactly {@code target} tokens. By mass: the one that keeps the shortest prefix whose
     * mass exceeds {@code target}, or null if rounding leaves the whole row short of it.
     */
    static Threshold select(
            float[] row, int vocab, float max, float t, boolean byRank, float target) {
        int digits = idDigits(vocab);
        int depths = 32 / DIGIT_BITS + digits;
        int prefixKey = 0;
        int prefixRid = 0;
        int countAbove = 0;
        float massAbove = 0f;
        for (int depth = 0; depth < depths; depth++) {
            int[] counts = new int[BUCKETS];
            float[] masses = new float[BUCKETS];
            for (int i = 0; i < vocab; i++) {
                if (!finite(row[i])) {
                    continue;
                }
                int key = orderedKey(row[i]);
                int rid = rid(i, digits);
                if (!inBucket(key, rid, depth, prefixKey, prefixRid, digits)) {
                    continue;
                }
                int d = digit(key, rid, depth, digits);
                counts[d]++;
                masses[d] += (float) Math.exp((row[i] - max) / t);
            }
            int boundary = -1;
            for (int j = BUCKETS - 1; j >= 0; j--) {
                boolean crosses =
                        byRank
                                ? countAbove + counts[j] >= (int) target
                                : massAbove + masses[j] > target;
                if (crosses) {
                    boundary = j;
                    break;
                }
                countAbove += counts[j];
                massAbove += masses[j];
            }
            if (boundary < 0) {
                return null;
            }
            boolean whole =
                    byRank ? countAbove + counts[boundary] == (int) target : counts[boundary] == 1;
            if (depth < 32 / DIGIT_BITS) {
                prefixKey |= boundary << (32 - DIGIT_BITS - DIGIT_BITS * depth);
            } else {
                prefixRid |=
                        boundary
                                << (DIGIT_BITS * digits
                                        - DIGIT_BITS
                                        - DIGIT_BITS * (depth - 32 / DIGIT_BITS));
            }
            if (whole || depth == depths - 1) {
                return new Threshold(prefixKey, prefixRid, massAbove + masses[boundary]);
            }
        }
        throw new AssertionError("unreachable");
    }

    static boolean inBucket(int key, int rid, int depth, int prefixKey, int prefixRid, int digits) {
        int scoreDigits = 32 / DIGIT_BITS;
        if (depth == 0) {
            return true;
        }
        if (depth <= scoreDigits) {
            int shift = 32 - DIGIT_BITS * depth;
            return depth == scoreDigits
                    ? key == prefixKey
                    : (key >>> shift) == (prefixKey >>> shift);
        }
        int shift = DIGIT_BITS * digits - DIGIT_BITS * (depth - scoreDigits);
        return key == prefixKey && (rid >>> shift) == (prefixRid >>> shift);
    }

    static int digit(int key, int rid, int depth, int digits) {
        int scoreDigits = 32 / DIGIT_BITS;
        if (depth < scoreDigits) {
            return (key >>> (32 - DIGIT_BITS - DIGIT_BITS * depth)) & (BUCKETS - 1);
        }
        return (rid >>> (DIGIT_BITS * digits - DIGIT_BITS - DIGIT_BITS * (depth - scoreDigits)))
                & (BUCKETS - 1);
    }
}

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
package org.beehive.jitllm.backend.tornado.kernels;

import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.math.TornadoMath;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

/**
 * Temperature, top-k, top-p and min-p sampling over the batched logits, on the device: the parallel
 * copy of {@code backend.tornado.sampling.ThresholdSampler}, which documents the algorithm and its
 * exactness against the CPU sampler. No sort, no per-request compile: every parameter is read from
 * two small per-slot buffers.
 *
 * <p>Runs after {@code batchedArgmaxLogits} in the same graph. A greedy slot (temperature 0)
 * returns at once and keeps the argmax that kernel wrote, so greedy output is the argmax path's,
 * bit-for-bit, whatever its neighbours sample.
 */
public final class BatchedSamplingKernels {

    /** Threads per row. The bucket histogram is sized for exactly this many. */
    public static final int LOCAL_SIZE = 256;

    /** Per-slot float parameters: temperature, top-p, min-p, unused. */
    public static final int FLOATS_PER_SLOT = 4;

    /** Per-slot int parameters: top-k, seed low word, seed high word, step. */
    public static final int INTS_PER_SLOT = 4;

    private static final int BUCKETS = 16;
    private static final int DIGIT_BITS = 4;
    private static final int SCORE_DIGITS = 8;

    private BatchedSamplingKernels() {}

    /**
     * One workgroup of {@link #LOCAL_SIZE} threads per row; overwrites {@code outTokens[b]} for
     * every row whose temperature is positive.
     *
     * @param params per slot, {@link #FLOATS_PER_SLOT} floats: temperature, top-p, min-p
     * @param intParams per slot, {@link #INTS_PER_SLOT} ints: top-k, seed (low, high), step
     * @param idDigits hex digits of the largest token id, {@code ThresholdSampler.idDigits(vocab)}
     */
    public static void batchedSampleLogits(
            KernelContext context,
            FloatArray logits,
            IntArray outTokens,
            FloatArray params,
            IntArray intParams,
            int vocab,
            int idDigits) {
        int b = context.groupIdx;
        int tid = context.localIdx;
        float temperature = params.get(b * FLOATS_PER_SLOT);
        if (temperature == 0.0f) {
            return;
        }
        float topP = params.get(b * FLOATS_PER_SLOT + 1);
        float minP = params.get(b * FLOATS_PER_SLOT + 2);
        int topK = intParams.get(b * INTS_PER_SLOT);
        int seedLo = intParams.get(b * INTS_PER_SLOT + 1);
        int seedHi = intParams.get(b * INTS_PER_SLOT + 2);
        int step = intParams.get(b * INTS_PER_SLOT + 3);

        int[] counts = context.allocateIntLocalArray(4096);
        float[] masses = context.allocateFloatLocalArray(4096);
        float[] redF = context.allocateFloatLocalArray(256);
        int[] redI = context.allocateIntLocalArray(256);
        int[] redK = context.allocateIntLocalArray(256);

        int base = b * vocab;
        int idBits = DIGIT_BITS * idDigits;
        int idMask = (1 << idBits) - 1;

        // 1. The highest finite score, and how many scores are finite.
        float localMax = Float.NEGATIVE_INFINITY;
        int localFinite = 0;
        // Every pass reads four neighbouring scores per thread per iteration: four loads in flight
        // instead of one, which is what a 256-thread row is short of.
        int groups = (vocab + 3) >> 2;
        for (int g = tid; g < groups; g += LOCAL_SIZE) {
            int first = g << 2;
            float l0 = logits.get(base + first);
            float l1 = first + 1 < vocab ? logits.get(base + first + 1) : Float.NEGATIVE_INFINITY;
            float l2 = first + 2 < vocab ? logits.get(base + first + 2) : Float.NEGATIVE_INFINITY;
            float l3 = first + 3 < vocab ? logits.get(base + first + 3) : Float.NEGATIVE_INFINITY;
            for (int w = 0; w < 4; w++) {
                float l = w == 0 ? l0 : (w == 1 ? l1 : (w == 2 ? l2 : l3));
                if (l > Float.NEGATIVE_INFINITY && l < Float.POSITIVE_INFINITY) {
                    localFinite++;
                    if (l > localMax) {
                        localMax = l;
                    }
                }
            }
        }
        redF[tid] = localMax;
        redI[tid] = localFinite;
        context.localBarrier();
        for (int s = LOCAL_SIZE / 2; s > 0; s >>= 1) {
            if (tid < s) {
                if (redF[tid + s] > redF[tid]) {
                    redF[tid] = redF[tid + s];
                }
                redI[tid] += redI[tid + s];
            }
            context.localBarrier();
        }
        float max = redF[0];
        int finite = redI[0];
        context.localBarrier();

        // 2. min-p as a score threshold: its size, mass and lowest key. Without min-p, every
        // finite token and the whole mass.
        int localCount = 0;
        float localMass = 0.0f;
        int localLowest = Integer.MAX_VALUE; // signed form of the key: key ^ 0x80000000
        for (int g = tid; g < groups; g += LOCAL_SIZE) {
            int first = g << 2;
            float l0 = logits.get(base + first);
            float l1 = first + 1 < vocab ? logits.get(base + first + 1) : Float.NEGATIVE_INFINITY;
            float l2 = first + 2 < vocab ? logits.get(base + first + 2) : Float.NEGATIVE_INFINITY;
            float l3 = first + 3 < vocab ? logits.get(base + first + 3) : Float.NEGATIVE_INFINITY;
            for (int w = 0; w < 4; w++) {
                float l = w == 0 ? l0 : (w == 1 ? l1 : (w == 2 ? l2 : l3));
                if (l > Float.NEGATIVE_INFINITY && l < Float.POSITIVE_INFINITY) {
                    float e = TornadoMath.exp((l - max) / temperature);
                    if (minP <= 0.0f || e >= minP) {
                        localCount++;
                        localMass += e;
                        int bits = Float.floatToRawIntBits(l);
                        int signedKey = bits ^ ((bits >> 31) & 0x7FFFFFFF);
                        if (signedKey < localLowest) {
                            localLowest = signedKey;
                        }
                    }
                }
            }
        }
        redF[tid] = localMass;
        redI[tid] = localCount;
        redK[tid] = localLowest;
        context.localBarrier();
        for (int s = LOCAL_SIZE / 2; s > 0; s >>= 1) {
            if (tid < s) {
                redF[tid] += redF[tid + s];
                redI[tid] += redI[tid + s];
                if (redK[tid + s] < redK[tid]) {
                    redK[tid] = redK[tid + s];
                }
            }
            context.localBarrier();
        }
        float keptMass = redF[0];
        int keptCount = redI[0];
        int thresholdKey = minP > 0.0f ? redK[0] ^ 0x80000000 : 0;
        int thresholdRid = 0;
        context.localBarrier();

        // 3-4. top-k by rank, then top-p by mass: radix selects over (score key, complemented id).
        for (int phase = 0; phase < 2; phase++) {
            boolean byRank = phase == 0;
            boolean run =
                    byRank
                            ? topK > 0 && topK < keptCount
                            : topP > 0.0f && topP < 1.0f && keptCount > 1 && finite > 1;
            float targetMass = topP * keptMass;
            int prefixKey = 0;
            int prefixRid = 0;
            int countAbove = 0;
            float massAbove = 0.0f;
            int depths = SCORE_DIGITS + idDigits;
            int depth = 0;
            while (run && depth < depths) {
                for (int j = 0; j < BUCKETS; j++) {
                    counts[j * LOCAL_SIZE + tid] = 0;
                    masses[j * LOCAL_SIZE + tid] = 0.0f;
                }
                for (int g = tid; g < groups; g += LOCAL_SIZE) {
                    int first = g << 2;
                    float l0 = logits.get(base + first);
                    float l1 =
                            first + 1 < vocab
                                    ? logits.get(base + first + 1)
                                    : Float.NEGATIVE_INFINITY;
                    float l2 =
                            first + 2 < vocab
                                    ? logits.get(base + first + 2)
                                    : Float.NEGATIVE_INFINITY;
                    float l3 =
                            first + 3 < vocab
                                    ? logits.get(base + first + 3)
                                    : Float.NEGATIVE_INFINITY;
                    for (int w = 0; w < 4; w++) {
                        int i = first + w;
                        float l = w == 0 ? l0 : (w == 1 ? l1 : (w == 2 ? l2 : l3));
                        if (l > Float.NEGATIVE_INFINITY && l < Float.POSITIVE_INFINITY) {
                            int bits = Float.floatToRawIntBits(l);
                            int key = bits ^ ((bits >> 31) | 0x80000000);
                            int rid = idMask - i;
                            boolean in;
                            int d;
                            if (depth < SCORE_DIGITS) {
                                int shift = 32 - DIGIT_BITS * depth;
                                in = depth == 0 || (key >>> shift) == (prefixKey >>> shift);
                                d = (key >>> (shift - DIGIT_BITS)) & (BUCKETS - 1);
                            } else {
                                int shift = idBits - DIGIT_BITS * (depth - SCORE_DIGITS);
                                in =
                                        key == prefixKey
                                                && (shift == idBits
                                                        || (rid >>> shift)
                                                                == (prefixRid >>> shift));
                                d = (rid >>> (shift - DIGIT_BITS)) & (BUCKETS - 1);
                            }
                            if (in) {
                                counts[d * LOCAL_SIZE + tid] += 1;
                                masses[d * LOCAL_SIZE + tid] +=
                                        TornadoMath.exp((l - max) / temperature);
                            }
                        }
                    }
                }
                context.localBarrier();
                for (int s = LOCAL_SIZE / 2; s > 0; s >>= 1) {
                    if (tid < s) {
                        for (int j = 0; j < BUCKETS; j++) {
                            counts[j * LOCAL_SIZE + tid] += counts[j * LOCAL_SIZE + tid + s];
                            masses[j * LOCAL_SIZE + tid] += masses[j * LOCAL_SIZE + tid + s];
                        }
                    }
                    context.localBarrier();
                }
                // Every thread reads the same 16 totals, so every thread decides alike.
                int boundary = -1;
                int boundaryCount = 0;
                float boundaryMass = 0.0f;
                for (int j = BUCKETS - 1; j >= 0 && boundary < 0; j--) {
                    int c = counts[j * LOCAL_SIZE];
                    float m = masses[j * LOCAL_SIZE];
                    boolean crosses = byRank ? countAbove + c >= topK : massAbove + m > targetMass;
                    if (crosses) {
                        boundary = j;
                        boundaryCount = c;
                        boundaryMass = m;
                    } else {
                        countAbove += c;
                        massAbove += m;
                    }
                }
                context.localBarrier();
                if (boundary < 0) {
                    // Rounding left the whole row short of the nucleus: top-p removes nothing.
                    run = false;
                } else {
                    if (depth < SCORE_DIGITS) {
                        prefixKey |= boundary << (32 - DIGIT_BITS - DIGIT_BITS * depth);
                    } else {
                        prefixRid |=
                                boundary
                                        << (idBits
                                                - DIGIT_BITS
                                                - DIGIT_BITS * (depth - SCORE_DIGITS));
                    }
                    boolean whole =
                            byRank ? countAbove + boundaryCount == topK : boundaryCount == 1;
                    if (whole || depth == depths - 1) {
                        run = false;
                        // Keep the stricter of this threshold and the one already in force.
                        boolean stricter =
                                (prefixKey ^ 0x80000000) != (thresholdKey ^ 0x80000000)
                                        ? (prefixKey ^ 0x80000000) > (thresholdKey ^ 0x80000000)
                                        : (prefixRid ^ 0x80000000) > (thresholdRid ^ 0x80000000);
                        if (byRank || stricter) {
                            thresholdKey = prefixKey;
                            thresholdRid = prefixRid;
                            keptMass = massAbove + boundaryMass;
                        }
                        if (byRank) {
                            keptCount = topK;
                        }
                    }
                }
                depth++;
            }
        }

        // 5. The exponential race over the kept tokens, one Philox block per four of them.
        float best = Float.NEGATIVE_INFINITY;
        int bestToken = vocab;
        for (int g = tid; g < groups; g += LOCAL_SIZE) {
            int c0 = g;
            int c1 = step;
            int c2 = 0;
            int c3 = 0;
            int k0 = seedLo;
            int k1 = seedHi;
            for (int round = 0; round < 10; round++) {
                long p0 = (c0 & 0xFFFFFFFFL) * 0xD2511F53L;
                long p1 = (c2 & 0xFFFFFFFFL) * 0xCD9E8D57L;
                int hi0 = (int) (p0 >>> 32);
                int lo0 = (int) p0;
                int hi1 = (int) (p1 >>> 32);
                int lo1 = (int) p1;
                c0 = hi1 ^ c1 ^ k0;
                c1 = lo1;
                c2 = hi0 ^ c3 ^ k1;
                c3 = lo0;
                k0 += 0x9E3779B9;
                k1 += 0xBB67AE85;
            }
            for (int w = 0; w < 4; w++) {
                int i = (g << 2) + w;
                if (i < vocab) {
                    float l = logits.get(base + i);
                    if (l > Float.NEGATIVE_INFINITY && l < Float.POSITIVE_INFINITY) {
                        int bits = Float.floatToRawIntBits(l);
                        int key = bits ^ ((bits >> 31) | 0x80000000);
                        int rid = idMask - i;
                        boolean kept =
                                key != thresholdKey
                                        ? (key ^ 0x80000000) > (thresholdKey ^ 0x80000000)
                                        : (rid ^ 0x80000000) >= (thresholdRid ^ 0x80000000);
                        if (kept) {
                            int word = w == 0 ? c0 : (w == 1 ? c1 : (w == 2 ? c2 : c3));
                            float u = ((word >>> 9) + 0.5f) * 1.1920929E-7f;
                            float exponential = -TornadoMath.log(u);
                            if (exponential < 1.0e-20f) {
                                exponential = 1.0e-20f;
                            }
                            float score = (l - max) / temperature - TornadoMath.log(exponential);
                            if (score > best) {
                                best = score;
                                bestToken = i;
                            }
                        }
                    }
                }
            }
        }
        redF[tid] = best;
        redI[tid] = bestToken;
        context.localBarrier();
        for (int s = LOCAL_SIZE / 2; s > 0; s >>= 1) {
            if (tid < s) {
                float other = redF[tid + s];
                int otherToken = redI[tid + s];
                if (other > redF[tid] || (other == redF[tid] && otherToken < redI[tid])) {
                    redF[tid] = other;
                    redI[tid] = otherToken;
                }
            }
            context.localBarrier();
        }
        if (tid == 0 && redI[0] < vocab) {
            outTokens.set(b, redI[0]);
        }
    }
}

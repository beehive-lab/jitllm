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
package org.beehive.jitllm.inference.sampler;

import java.util.Arrays;
import java.util.random.RandomGenerator;
import java.util.random.RandomGeneratorFactory;
import org.beehive.jitllm.inference.Logits;

/**
 * The sampler for requests that use more than temperature and top-p.
 *
 * <p>The processors run in a fixed order over a private copy of the scores:
 *
 * <ol>
 *   <li>penalties (repeat, presence, frequency), which read the tokens this sampler has returned;
 *   <li>the {@link LogitMask}, if any, which excludes tokens outright;
 *   <li>greedy argmax when the temperature is 0, and nothing below runs;
 *   <li>top-k;
 *   <li>temperature and softmax over the survivors;
 *   <li>min-p, relative to the most probable survivor;
 *   <li>top-p over what is left, then one categorical draw.
 * </ol>
 *
 * <p>The scores are copied rather than edited in place: a host view's tensor is the model's own
 * logits buffer, and a penalty written into it would be visible to anything that reads it after
 * sampling. One copy per token is small next to a forward pass.
 *
 * <p><b>History.</b> The penalties count the tokens this instance has returned, so one sampler must
 * see exactly one generation, which is how {@code DelegatingSession} builds it: a new sampler per
 * request. A token that bypasses the sampler (device-side argmax) would be missing from the counts,
 * which is why such requests are refused before generation starts.
 *
 * <p>Not thread-safe: one generation drives it.
 */
public final class ProcessingSampler implements Sampler {

    private final SamplingParams params;
    private final LogitMask mask;
    private final RandomGenerator rng;

    private float[] scores;
    private long[] order;
    private int[] candidates;

    /** How often each token was returned; sized lazily to the vocabulary. */
    private int[] counts;

    /** The last {@link SamplingParams#REPEAT_WINDOW} returned tokens, as a ring. */
    private final int[] recent = new int[SamplingParams.REPEAT_WINDOW];

    private int recentSize;
    private int recentNext;

    /** Per-token stamp so the repeat penalty hits a token once however often it recurs. */
    private int[] penalizedAt;

    private int step;

    public ProcessingSampler(SamplingParams params) {
        this(params, null);
    }

    /**
     * @param mask excludes tokens before every pick and is told every pick; {@code null} for none
     */
    public ProcessingSampler(SamplingParams params, LogitMask mask) {
        this.params = params;
        this.mask = mask;
        this.rng = RandomGeneratorFactory.getDefault().create(params.seed());
    }

    @Override
    public int sampleToken(Logits logits) {
        Logits host = logits.toHost();
        int n = host.size();
        ensureCapacity(n);
        for (int i = 0; i < n; i++) {
            scores[i] = host.get(i);
        }
        applyPenalties(scores);
        if (mask != null) {
            mask.apply(scores);
        }
        int token = params.temperature() == 0f ? argmax(scores, n) : sample(scores, n);
        record(token);
        if (mask != null) {
            mask.accept(token);
        }
        return token;
    }

    /** The tokens returned so far, oldest first; for tests. */
    int[] recentTokens() {
        int[] out = new int[recentSize];
        int start = recentSize < recent.length ? 0 : recentNext;
        for (int i = 0; i < recentSize; i++) {
            out[i] = recent[(start + i) % recent.length];
        }
        return out;
    }

    private void ensureCapacity(int n) {
        if (scores == null || scores.length != n) {
            scores = new float[n];
            order = new long[n];
            candidates = new int[n];
            counts = new int[n];
            penalizedAt = new int[n];
            Arrays.fill(penalizedAt, -1);
        }
    }

    private void applyPenalties(float[] s) {
        if (!params.hasPenalties()) {
            return;
        }
        float repeat = params.repeatPenalty();
        if (repeat != 1f) {
            for (int i = 0; i < recentSize; i++) {
                int token = recent[i];
                if (penalizedAt[token] == step) {
                    continue;
                }
                penalizedAt[token] = step;
                s[token] = s[token] > 0 ? s[token] / repeat : s[token] * repeat;
            }
        }
        float presence = params.presencePenalty();
        float frequency = params.frequencyPenalty();
        if (presence != 0f || frequency != 0f) {
            // Visit only tokens that occurred: the ring holds the recent ones, but the counts
            // cover the whole generation, so walk the counts when the generation is longer.
            for (int token = 0; token < counts.length; token++) {
                int c = counts[token];
                if (c > 0) {
                    s[token] -= c * frequency + presence;
                }
            }
        }
    }

    private void record(int token) {
        recent[recentNext] = token;
        recentNext = (recentNext + 1) % recent.length;
        recentSize = Math.min(recentSize + 1, recent.length);
        counts[token]++;
        step++;
    }

    /** The highest score, the first one on ties, as {@link Logits#argmax()} picks it. */
    static int argmax(float[] s, int n) {
        int best = 0;
        float max = Float.NEGATIVE_INFINITY;
        for (int i = 0; i < n; i++) {
            if (s[i] > max) {
                max = s[i];
                best = i;
            }
        }
        return best;
    }

    private int sample(float[] s, int n) {
        // 1. Candidates: every finite score, or the k highest.
        int m = 0;
        for (int i = 0; i < n; i++) {
            if (s[i] != Float.NEGATIVE_INFINITY) {
                candidates[m++] = i;
            }
        }
        if (m == 0) {
            throw new IllegalStateException("every token was excluded; nothing left to sample");
        }
        int k = params.topK();
        if (k > 0 && k < m) {
            m = keepTopK(s, m, k);
        }

        // 2. Temperature and a numerically stable softmax over the candidates.
        float temperature = params.temperature();
        float max = Float.NEGATIVE_INFINITY;
        for (int j = 0; j < m; j++) {
            max = Math.max(max, s[candidates[j]]);
        }
        double sum = 0;
        float maxProb = 0f;
        for (int j = 0; j < m; j++) {
            int i = candidates[j];
            float p = (float) Math.exp((s[i] - max) / temperature);
            s[i] = p;
            sum += p;
        }
        for (int j = 0; j < m; j++) {
            int i = candidates[j];
            s[i] = (float) (s[i] / sum);
            maxProb = Math.max(maxProb, s[i]);
        }

        // 3. min-p: keep tokens at least minP times as likely as the best one.
        float minP = params.minP();
        if (minP > 0f) {
            float floor = minP * maxProb;
            int kept = 0;
            for (int j = 0; j < m; j++) {
                if (s[candidates[j]] >= floor) {
                    candidates[kept++] = candidates[j];
                }
            }
            m = kept;
        }

        // 4. top-p over the survivors, most probable first, then one draw.
        float topP = params.topP();
        if (topP > 0f && topP < 1f) {
            m = sortDescending(s, m);
            float cumulative = 0f;
            int cut = m;
            for (int j = 0; j < m; j++) {
                cumulative += s[candidates[j]];
                if (cumulative > topP) {
                    cut = j + 1;
                    break;
                }
            }
            m = cut;
        }
        float total = 0f;
        for (int j = 0; j < m; j++) {
            total += s[candidates[j]];
        }
        float r = rng.nextFloat(1f) * total;
        float cdf = 0f;
        for (int j = 0; j < m; j++) {
            cdf += s[candidates[j]];
            if (r < cdf) {
                return candidates[j];
            }
        }
        return candidates[m - 1]; // rounding
    }

    /**
     * Keeps the {@code k} highest scores among the first {@code m} candidates, ordered highest
     * first, and returns {@code k}. Ties keep the lower token id, as argmax does.
     */
    private int keepTopK(float[] s, int m, int k) {
        for (int j = 0; j < m; j++) {
            order[j] = sortKey(s[candidates[j]], candidates[j]);
        }
        Arrays.sort(order, 0, m);
        for (int j = 0; j < k; j++) {
            candidates[j] = (int) (order[m - 1 - j] & 0xFFFFFFFFL) ^ 0xFFFFFFFF;
        }
        return k;
    }

    /** Orders the first {@code m} candidates by probability, highest first; returns {@code m}. */
    private int sortDescending(float[] s, int m) {
        for (int j = 0; j < m; j++) {
            order[j] = sortKey(s[candidates[j]], candidates[j]);
        }
        Arrays.sort(order, 0, m);
        for (int j = 0; j < m; j++) {
            candidates[j] = (int) (order[m - 1 - j] & 0xFFFFFFFFL) ^ 0xFFFFFFFF;
        }
        return m;
    }

    /**
     * A key whose ascending {@code long} order is ascending score, then descending token id: the
     * score's bits made order-preserving in the high word, the complemented id in the low word.
     */
    private static long sortKey(float score, int token) {
        int bits = Float.floatToRawIntBits(score);
        bits ^= (bits >> 31) & 0x7FFFFFFF; // negative floats: flip magnitude so order holds
        long high = ((long) bits) << 32;
        return high | ((~token) & 0xFFFFFFFFL);
    }
}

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

import java.nio.IntBuffer;
import java.util.Arrays;
import java.util.List;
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
 *   <li>the {@link LogitsProcessor}s of {@link SamplingParams#logitsProcessors()}, in list order,
 *       each given the tokens returned so far; what they mask is out for every mode below;
 *   <li>greedy argmax when the temperature is 0, and nothing below runs;
 *   <li>top-k;
 *   <li>temperature and softmax over the survivors;
 *   <li>min-p, relative to the most probable survivor;
 *   <li>top-p over what is left, measured against the mass that survived min-p, then one
 *       categorical draw.
 * </ol>
 *
 * <p><b>Cost.</b> Nothing walks or sorts the whole vocabulary per token beyond the copy and the
 * softmax: the presence and frequency penalties visit the distinct tokens generated so far, and
 * top-p sorts only the candidates that can still reach the nucleus (see {@link #nucleus}).
 *
 * <p><b>Vocabulary.</b> The sampler is sized once, to the model's vocabulary. A logits row longer
 * than that (a padded device row) is read up to the vocabulary, as {@link ToppSampler} does, and a
 * shorter one is refused, because the penalty history is indexed by token id.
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
    private final RandomGenerator rng;
    private final int vocabularySize;

    private final float[] scores;
    private final long[] order;
    private final int[] candidates;

    /** How often each token was returned. */
    private final int[] counts;

    /** The distinct tokens returned so far, in first-seen order: the nonzero entries of counts. */
    private int[] seen = new int[64];

    private int seenSize;

    /** The last {@link SamplingParams#REPEAT_WINDOW} returned tokens, as a ring. */
    private final int[] recent = new int[SamplingParams.REPEAT_WINDOW];

    private int recentSize;
    private int recentNext;

    /** Per-token stamp so the repeat penalty hits a token once however often it recurs. */
    private final int[] penalizedAt;

    private int step;

    private final List<LogitsProcessor> processors;

    /**
     * Every returned token, oldest first; kept only when there are logits processors to read it.
     */
    private int[] history = new int[0];

    private int historySize;

    /**
     * @param vocabularySize the model's vocabulary; rows are read up to it
     */
    public ProcessingSampler(int vocabularySize, SamplingParams params) {
        if (vocabularySize < 1) {
            throw new IllegalArgumentException(
                    "vocabularySize must be positive: " + vocabularySize);
        }
        this.params = params;
        this.processors = params.logitsProcessors();
        if (!processors.isEmpty()) {
            this.history = new int[64];
        }
        this.rng = RandomGeneratorFactory.getDefault().create(params.seed());
        this.vocabularySize = vocabularySize;
        this.scores = new float[vocabularySize];
        this.order = new long[vocabularySize];
        this.candidates = new int[vocabularySize];
        this.counts = new int[vocabularySize];
        this.penalizedAt = new int[vocabularySize];
        Arrays.fill(penalizedAt, -1);
    }

    @Override
    public int sampleToken(Logits logits) {
        Logits host = logits.toHost();
        if (host.size() < vocabularySize) {
            throw new IllegalStateException(
                    "a logits row of "
                            + host.size()
                            + " scores is shorter than the vocabulary of "
                            + vocabularySize);
        }
        int n = vocabularySize;
        for (int i = 0; i < n; i++) {
            scores[i] = host.get(i);
        }
        applyPenalties(scores);
        applyProcessors(scores);
        int token = params.temperature() == 0f ? greedy(scores, n) : sample(scores, n);
        record(token);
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
            // Visit only tokens that occurred: the counts cover the whole generation, and the
            // distinct ids are kept as they first appear.
            for (int j = 0; j < seenSize; j++) {
                int token = seen[j];
                s[token] -= counts[token] * frequency + presence;
            }
        }
    }

    private void applyProcessors(float[] s) {
        if (processors.isEmpty()) {
            return;
        }
        for (LogitsProcessor processor : processors) {
            processor.apply(IntBuffer.wrap(history, 0, historySize).asReadOnlyBuffer(), s);
        }
    }

    /**
     * Argmax, refusing a row that logits processors have excluded entirely: argmax would return
     * token 0, a token they excluded, without a word.
     */
    private int greedy(float[] s, int n) {
        int token = argmax(s, n);
        if (!processors.isEmpty() && s[token] == Float.NEGATIVE_INFINITY) {
            throw new IllegalStateException("every token was excluded; nothing left to sample");
        }
        return token;
    }

    private void record(int token) {
        if (!processors.isEmpty()) {
            if (historySize == history.length) {
                history = Arrays.copyOf(history, history.length * 2);
            }
            history[historySize++] = token;
        }
        recent[recentNext] = token;
        recentNext = (recentNext + 1) % recent.length;
        recentSize = Math.min(recentSize + 1, recent.length);
        if (counts[token]++ == 0) {
            if (seenSize == seen.length) {
                seen = Arrays.copyOf(seen, seen.length * 2);
            }
            seen[seenSize++] = token;
        }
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

        // 4. top-p over the survivors, then one draw. The nucleus is measured against the mass
        // that survived min-p, as if the survivors were renormalized: against the full mass, a
        // min-p that removed more than 1 - topP would leave top-p nothing to do.
        float total = 0f;
        for (int j = 0; j < m; j++) {
            total += s[candidates[j]];
        }
        float topP = params.topP();
        if (topP > 0f && topP < 1f && m > 1) {
            m = nucleus(s, m, topP * total, (1f - topP) * total / (m - 1));
            total = 0f;
            for (int j = 0; j < m; j++) {
                total += s[candidates[j]];
            }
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

    /**
     * Keeps the smallest set of the first {@code m} candidates, most probable first, whose mass
     * exceeds {@code target}, and returns its size.
     *
     * <p>Only candidates at or above {@code cutoff} are sorted. With {@code cutoff = (total -
     * target) / (m - 1)}, every candidate below it together holds less than {@code total - target}
     * (there are at most {@code m - 1} of them), so those at or above it hold more than {@code
     * target} and the nucleus is complete before any excluded one would be reached. A peaked
     * distribution leaves a handful to sort instead of the whole vocabulary.
     */
    private int nucleus(float[] s, int m, float target, float cutoff) {
        int kept = 0;
        for (int j = 0; j < m; j++) {
            float p = s[candidates[j]];
            if (p >= cutoff) {
                order[kept++] = sortKey(p, candidates[j]);
            }
        }
        Arrays.sort(order, 0, kept);
        float cumulative = 0f;
        int cut = kept;
        for (int j = 0; j < kept; j++) {
            int token = (int) (order[kept - 1 - j] & 0xFFFFFFFFL) ^ 0xFFFFFFFF;
            candidates[j] = token;
            cumulative += s[token];
            if (cumulative > target) {
                cut = j + 1;
                break;
            }
        }
        return cut;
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

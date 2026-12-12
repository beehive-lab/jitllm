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
package org.beehive.jitllm.inference.speculative;

// @formatter:off
/**
 * Prompt lookup: proposes what followed the most recent earlier occurrence of the sequence's last
 * {@code n} tokens, trying {@code n} from {@code maxN} down to {@code minN} (vLLM's {@code ngram}
 * method).
 *
 * <p>It needs no model and no device memory, and it is right exactly where generation repeats its
 * input: an edit that copies most of the code it was given, an answer that quotes its context, a
 * list that follows a pattern. Elsewhere it usually finds nothing, and a step without a proposal
 * costs what it always did.
 *
 * <p>Example: history {@code a b c d a b}, {@code maxN = 2}: the suffix {@code a b} last occurred
 * at 0, followed by {@code c d a b}, so up to four tokens propose {@code c d a b}.
 *
 * <p>A backwards scan per step, {@code O(length * maxN)}: a few thousand comparisons against a
 * forward pass of milliseconds.
 */
// @formatter:on
public final class NgramDrafter implements Drafter {

    private final int minN;
    private final int maxN;

    public NgramDrafter(int minN, int maxN) {
        if (minN < 1 || maxN < minN) {
            throw new IllegalArgumentException(
                    "n-gram lookup needs 1 <= min <= max, got " + minN + " and " + maxN);
        }
        this.minN = minN;
        this.maxN = maxN;
    }

    @Override
    public int propose(int[] history, int length, int maxTokens, int[] out) {
        if (maxTokens <= 0) {
            return 0;
        }
        for (int n = Math.min(maxN, length - 1); n >= minN; n--) {
            int suffix = length - n;
            // The latest earlier start whose n tokens equal the suffix's, with at least one token
            // after it: start + n < length, and start < suffix so it is not the suffix itself.
            for (int start = suffix - 1; start >= 0; start--) {
                if (matches(history, start, suffix, n)) {
                    int follows = Math.min(maxTokens, length - (start + n));
                    System.arraycopy(history, start + n, out, 0, follows);
                    return follows;
                }
            }
        }
        return 0;
    }

    private static boolean matches(int[] history, int a, int b, int n) {
        for (int i = 0; i < n; i++) {
            if (history[a + i] != history[b + i]) {
                return false;
            }
        }
        return true;
    }
}

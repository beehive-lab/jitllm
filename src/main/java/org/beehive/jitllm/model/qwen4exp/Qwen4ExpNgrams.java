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
package org.beehive.jitllm.model.qwen4exp;

// @formatter:off
/**
 * The PLE n-gram hash: which table row each head of a token's embedding reads.
 *
 * <p>For each n-gram length {@code n} in {@code [2, ngram]}, the token and its {@code n - 1}
 * predecessors are mixed as {@code (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1])} in unsigned 64-bit
 * arithmetic, and each of that length's heads reads row {@code mixed % vocab[h] + offset[h]}. An
 * EOS among the predecessors, or a position before the sequence start, reads as EOS from there
 * back; the token's own EOS does not cut its context.
 *
 * <p>Shared by the CPU forward pass and the accelerator's host staging, which gathers the rows the
 * device then reads.
 */
// @formatter:on
public final class Qwen4ExpNgrams {

    private Qwen4ExpNgrams() {}

    /**
     * Writes the table row of every head into {@code rows}.
     *
     * @param history the sequence's tokens by position; positions before {@code position} are read
     */
    public static void rows(
            Qwen4ExpHyperparameters hp, int[] history, int token, int position, int[] rows) {
        final int ngram = hp.pleNgramSize();
        final int perGram = hp.pleHeadsPerNgram();
        final int eos = hp.pleEosTokenId();
        final long[] mult = hp.pleLayerMultipliers();

        long[] context = new long[ngram];
        context[0] = token;
        boolean cut = false;
        for (int s = 1; s < ngram; s++) {
            int p = position - s;
            int t = (cut || p < 0) ? -1 : history[p];
            cut = cut || t < 0 || t == eos;
            context[s] = cut ? eos : t;
        }

        for (int n = 2; n <= ngram; n++) {
            long mixed = context[0] * mult[0];
            for (int j = 1; j < n; j++) {
                mixed ^= context[j] * mult[j];
            }
            int base = (n - 2) * perGram;
            for (int g = 0; g < perGram; g++) {
                int h = base + g;
                rows[h] =
                        (int)
                                (Long.remainderUnsigned(mixed, hp.pleHeadVocabSizes()[h])
                                        + hp.pleHeadOffsets()[h]);
            }
        }
    }
}

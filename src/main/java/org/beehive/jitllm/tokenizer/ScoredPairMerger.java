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
package org.beehive.jitllm.tokenizer;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.PriorityQueue;

/**
 * The greedy merge of the SentencePiece-style BPE tokenizers ({@link MistralTokenizer}, {@link
 * Gemma4Tokenizer}): while any two neighbouring tokens spell a vocabulary entry, the pair whose
 * entry has the highest score is replaced by that entry, the leftmost such pair first.
 *
 * <p>The result is the one a scan of the whole sequence for the best pair before every merge gives.
 * That scan costs the square of the sequence's length, which is half a minute for a 50,000
 * character prompt; this keeps the candidate pairs in a priority queue and the tokens in a linked
 * list instead, so a merge costs the logarithm of the length.
 */
final class ScoredPairMerger {

    /** A pair's entry has to score above this to be merged at all. */
    private static final float NO_SCORE = -1e10f;

    private static final int NONE = -1;

    /**
     * Two neighbours that spelled the entry {@code merged} when this was queued. It is stale, and
     * skipped, once either token has changed or they are no longer neighbours.
     */
    private record Candidate(
            float score, int left, int right, int leftId, int rightId, int merged) {}

    /**
     * Highest score first, then leftmost. {@code left} is a position in the original sequence, and
     * merging never reorders tokens, so it orders the pairs as the sequence does. Scores are
     * compared as primitives, as the scan compares them: a signed zero is no tie-break.
     */
    private static final Comparator<Candidate> BEST_FIRST =
            (a, b) ->
                    a.score > b.score
                            ? -1
                            : a.score < b.score ? 1 : Integer.compare(a.left, b.left);

    private ScoredPairMerger() {}

    /** {@code tokens} with every merge {@code vocabulary} allows applied, as a new list. */
    static List<Integer> merge(List<Integer> tokens, Vocabulary vocabulary) {
        int n = tokens.size();
        // the sequence as a linked list over its original positions; a merge keeps the left
        // position and unlinks the right one
        int[] id = new int[n];
        int[] previous = new int[n];
        int[] next = new int[n];
        for (int i = 0; i < n; i++) {
            id[i] = tokens.get(i);
            previous[i] = i - 1;
            next[i] = i + 1 < n ? i + 1 : NONE;
        }

        PriorityQueue<Candidate> candidates = new PriorityQueue<>(Math.max(1, n), BEST_FIRST);
        for (int i = 0; i + 1 < n; i++) {
            offer(candidates, vocabulary, id, i, i + 1);
        }

        while (!candidates.isEmpty()) {
            Candidate best = candidates.poll();
            int left = best.left;
            int right = best.right;
            if (id[left] != best.leftId || next[left] != right || id[right] != best.rightId) {
                continue; // stale: a merge since has changed one of the two
            }
            int after = next[right];
            id[left] = best.merged;
            id[right] = NONE;
            next[left] = after;
            if (after != NONE) {
                previous[after] = left;
            }
            // the merged token has new neighbours on both sides
            if (previous[left] != NONE) {
                offer(candidates, vocabulary, id, previous[left], left);
            }
            if (after != NONE) {
                offer(candidates, vocabulary, id, left, after);
            }
        }

        List<Integer> merged = new ArrayList<>();
        // position 0 is never unlinked: only the right token of a pair is
        for (int i = n == 0 ? NONE : 0; i != NONE; i = next[i]) {
            merged.add(id[i]);
        }
        return merged;
    }

    /** Queues the neighbours {@code left} and {@code right} if together they spell an entry. */
    private static void offer(
            PriorityQueue<Candidate> candidates,
            Vocabulary vocabulary,
            int[] id,
            int left,
            int right) {
        int merged =
                vocabulary
                        .getIndex(vocabulary.get(id[left]) + vocabulary.get(id[right]))
                        .orElse(-1);
        if (merged != -1 && vocabulary.getScore(merged) > NO_SCORE) {
            candidates.add(
                    new Candidate(
                            vocabulary.getScore(merged), left, right, id[left], id[right], merged));
        }
    }
}

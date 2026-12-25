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

import static org.junit.Assert.assertEquals;

import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Random;
import java.util.Set;
import org.junit.Test;

/**
 * {@link ScoredPairMerger} against the scan it replaces: the best pair of the whole sequence found
 * again before every merge.
 */
public class ScoredPairMergerTest {

    /** The merge as the tokenizers used to do it, kept as the reference. */
    private static List<Integer> scan(List<Integer> initial, Vocabulary vocabulary) {
        List<Integer> tokens = new ArrayList<>(initial);
        while (true) {
            float bestScore = -1e10f;
            int bestId = -1;
            int bestIdx = -1;
            for (int i = 0; i < tokens.size() - 1; ++i) {
                String merged = vocabulary.get(tokens.get(i)) + vocabulary.get(tokens.get(i + 1));
                int id = vocabulary.getIndex(merged).orElse(-1);
                if (id != -1 && vocabulary.getScore(id) > bestScore) {
                    bestScore = vocabulary.getScore(id);
                    bestId = id;
                    bestIdx = i;
                }
            }
            if (bestIdx == -1) {
                return tokens;
            }
            tokens.set(bestIdx, bestId);
            tokens.remove(bestIdx + 1);
        }
    }

    private static Vocabulary vocabulary(String[] tokens, float[] scores) {
        return new Vocabulary(tokens, scores);
    }

    @Test
    public void theHighestScoringPairMergesFirst() {
        // "ab" outscores "bc", so "abc" becomes ab + c and never a + bc
        Vocabulary vocabulary =
                vocabulary(
                        new String[] {"a", "b", "c", "ab", "bc"},
                        new float[] {0f, 0f, 0f, -1f, -2f});
        assertEquals(List.of(3, 2), ScoredPairMerger.merge(List.of(0, 1, 2), vocabulary));
    }

    @Test
    public void equalScoresMergeLeftmostFirst() {
        // "aa" twice in "aaa": the left pair goes first, leaving aa + a
        Vocabulary vocabulary = vocabulary(new String[] {"a", "aa"}, new float[] {0f, -1f});
        assertEquals(List.of(1, 0), ScoredPairMerger.merge(List.of(0, 0, 0), vocabulary));
        assertEquals(List.of(1, 1), ScoredPairMerger.merge(List.of(0, 0, 0, 0), vocabulary));
    }

    @Test
    public void mergesChain() {
        // a + b, then ab + c, then abc + d
        Vocabulary vocabulary =
                vocabulary(
                        new String[] {"a", "b", "c", "d", "ab", "abc", "abcd"},
                        new float[] {0f, 0f, 0f, 0f, -1f, -2f, -3f});
        assertEquals(List.of(6), ScoredPairMerger.merge(List.of(0, 1, 2, 3), vocabulary));
    }

    @Test
    public void anEntryScoredTooLowIsNeverMerged() {
        Vocabulary vocabulary =
                vocabulary(new String[] {"a", "b", "ab"}, new float[] {0f, 0f, -1e10f});
        assertEquals(List.of(0, 1), ScoredPairMerger.merge(List.of(0, 1), vocabulary));
    }

    @Test
    public void shortSequencesAreReturnedAsTheyAre() {
        Vocabulary vocabulary = vocabulary(new String[] {"a", "aa"}, new float[] {0f, -1f});
        assertEquals(List.of(), ScoredPairMerger.merge(List.of(), vocabulary));
        assertEquals(List.of(0), ScoredPairMerger.merge(List.of(0), vocabulary));
    }

    /**
     * Random vocabularies over a small alphabet, with scores drawn from a handful of values so that
     * ties are common, and both zeros among them.
     */
    @Test
    public void agreesWithTheScanOnRandomVocabulariesAndSequences() {
        float[] scoreValues = {-0.0f, 0.0f, -1f, -1f, -2.5f, -7f, 3f, -1e10f, -2e10f};
        for (int seed = 0; seed < 2000; seed++) {
            Random random = new Random(seed);
            int letters = 2 + random.nextInt(4);
            Set<String> entries = new LinkedHashSet<>();
            for (int letter = 0; letter < letters; letter++) {
                entries.add(String.valueOf((char) ('a' + letter)));
            }
            int longer = random.nextInt(40);
            for (int entry = 0; entry < longer; entry++) {
                StringBuilder spelled = new StringBuilder();
                int length = 2 + random.nextInt(5);
                for (int at = 0; at < length; at++) {
                    spelled.append((char) ('a' + random.nextInt(letters)));
                }
                entries.add(spelled.toString());
            }
            String[] tokens = entries.toArray(String[]::new);
            float[] scores = new float[tokens.length];
            for (int token = 0; token < tokens.length; token++) {
                scores[token] = scoreValues[random.nextInt(scoreValues.length)];
            }
            Vocabulary vocabulary = vocabulary(tokens, scores);

            List<Integer> sequence = new ArrayList<>();
            int length = random.nextInt(120);
            for (int at = 0; at < length; at++) {
                // mostly single letters, as a tokenizer starts from, and some longer entries
                sequence.add(
                        random.nextInt(10) == 0
                                ? random.nextInt(tokens.length)
                                : random.nextInt(letters));
            }
            assertEquals(
                    "seed " + seed,
                    scan(sequence, vocabulary),
                    ScoredPairMerger.merge(sequence, vocabulary));
        }
    }
}

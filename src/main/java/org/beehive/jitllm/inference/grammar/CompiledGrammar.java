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
package org.beehive.jitllm.inference.grammar;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * A grammar bound to a vocabulary: computes, for a matcher state, the set of tokens that may come
 * next, and advances the state by a token.
 *
 * <p><b>Mask computation.</b> The allowed tokens of a state are found by one preorder scan of the
 * {@link TokenVocabulary} trie, stepping the {@link Automaton} one byte per trie edge and skipping
 * a subtree as soon as its prefix is rejected. Rollback is free: automaton states are immutable
 * ids, so the scan keeps one per depth. Each mask is cached by state, and the automaton caches
 * every byte transition, so a state seen before (the inside of a string, the slot after a comma at
 * a given depth) costs a cache lookup, and even a new state mostly replays known transitions.
 *
 * <p><b>Sharing.</b> One instance serves every request that uses the same grammar on the same
 * vocabulary, so masks computed for one request are reused by the next. Access is serialized per
 * <i>epoch</i>; an epoch is an automaton with its mask cache. When an epoch grows past {@link
 * #STATE_BUDGET} states (a long free-form JSON generation keeps making new deeper states), new
 * processors start a fresh epoch and the old one is dropped when its last processor finishes, which
 * bounds the memory a shared grammar can hold.
 *
 * <p>End of sequence is allowed exactly when the grammar accepts what has been generated; control
 * tokens never are.
 */
public final class CompiledGrammar {

    /** States after which new processors start a fresh automaton. */
    static final int STATE_BUDGET = 1 << 16;

    /** Bytes of cached masks per epoch. */
    static final long MASK_CACHE_BYTES = 64L << 20;

    private final ByteProgram program;
    private final TokenVocabulary vocabulary;
    private Epoch current;

    CompiledGrammar(ByteProgram program, TokenVocabulary vocabulary) {
        this.program = program;
        this.vocabulary = vocabulary;
        this.current = new Epoch();
    }

    public TokenVocabulary vocabulary() {
        return vocabulary;
    }

    /** A processor for one generation, starting at the beginning of the grammar. */
    public GrammarLogitsProcessor newProcessor() {
        return new GrammarLogitsProcessor(this, epoch());
    }

    synchronized Epoch epoch() {
        synchronized (current) {
            if (current.automaton.stateCount() > STATE_BUDGET) {
                current = new Epoch();
            }
        }
        return current;
    }

    /** An automaton with its mask cache; every method locks it. */
    final class Epoch {
        final Automaton automaton = new Automaton(program);
        private final int[] depthStates = new int[vocabulary.maxDepth + 1];
        private final int words = (vocabulary.size() + 63) >>> 6;
        private final Map<Integer, long[]> masks;

        Epoch() {
            int capacity = (int) Math.max(16, MASK_CACHE_BYTES / (8L * Math.max(1, words)));
            this.masks =
                    new LinkedHashMap<>(64, 0.75f, true) {
                        @Override
                        protected boolean removeEldestEntry(Map.Entry<Integer, long[]> eldest) {
                            return size() > capacity;
                        }
                    };
        }

        int start() {
            return automaton.start;
        }

        synchronized boolean accepting(int state) {
            return automaton.accepting(state);
        }

        /** The allowed tokens of {@code state}, one bit per token id; do not modify. */
        synchronized long[] mask(int state) {
            long[] mask = masks.get(state);
            if (mask == null) {
                mask = computeMask(state);
                masks.put(state, mask);
            }
            return mask;
        }

        /** The state after {@code token}'s bytes, or {@link Automaton#DEAD}. */
        synchronized int advance(int state, byte[] bytes) {
            return automaton.walk(state, bytes);
        }

        private long[] computeMask(int state) {
            long[] mask = new long[words];
            Automaton a = automaton;
            if (a.canAdvance(state)) {
                TokenVocabulary v = vocabulary;
                byte[] nodeByte = v.nodeByte;
                int[] nodeDepth = v.nodeDepth;
                int[] nodeEnd = v.nodeEnd;
                int[] nodeTokens = v.nodeTokens;
                int[] tokenIds = v.tokenIds;
                int[] st = depthStates;
                st[0] = state;
                int n = nodeByte.length;
                int i = 0;
                while (i < n) {
                    int depth = nodeDepth[i];
                    int from = st[depth - 1];
                    int b = nodeByte[i] & 0xFF;
                    int[] row = a.trans[from];
                    int s = row == null ? -1 : row[b];
                    if (s < 0) {
                        s = a.computeStep(from, b);
                    }
                    if (s == Automaton.DEAD) {
                        i = nodeEnd[i];
                        continue;
                    }
                    st[depth] = s;
                    for (int k = nodeTokens[i], end = nodeTokens[i + 1]; k < end; k++) {
                        int t = tokenIds[k];
                        mask[t >>> 6] |= 1L << t;
                    }
                    i = a.canAdvance(s) ? i + 1 : nodeEnd[i];
                }
            }
            if (a.accepting(state)) {
                for (int t : vocabulary.endOfSequenceTokens()) {
                    mask[t >>> 6] |= 1L << t;
                }
            }
            return mask;
        }
    }
}

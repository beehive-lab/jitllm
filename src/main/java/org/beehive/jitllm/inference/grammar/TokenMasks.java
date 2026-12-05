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

import java.util.ArrayList;
import java.util.Arrays;
import java.util.BitSet;
import java.util.List;
import java.util.Map;
import java.util.WeakHashMap;
import java.util.function.IntFunction;

/**
 * Which tokens may come next from a grammar state.
 *
 * <p>The vocabulary is stored once as a byte trie: tokens sharing a prefix share the path. A mask
 * is a depth-first walk of the trie that steps the automaton one byte per edge and abandons a
 * subtree as soon as the state dies, so the cost follows the tokens that are still possible, not
 * the vocabulary. The result is cached on the state, and states are interned, so a state seen
 * before costs a field read.
 */
final class TokenMasks {

    /** The trie for a vocabulary, built once per tokenizer and shared by every generation. */
    static final class Trie {
        final int vocabularySize;

        // node n: children are edgeByte/edgeTarget[childStart[n] .. childStart[n + 1])
        final int[] childStart;
        final byte[] edgeByte;
        final int[] edgeTarget;

        // tokens ending at node n: endTokens[tokenStart[n] .. tokenStart[n + 1])
        final int[] tokenStart;
        final int[] endTokens;

        /** Tokens with bytes; the rest (control tokens, empty pieces) are never allowed. */
        final int usableTokens;

        private Trie(
                int vocabularySize,
                int[] childStart,
                byte[] edgeByte,
                int[] edgeTarget,
                int[] tokenStart,
                int[] endTokens,
                int usableTokens) {
            this.vocabularySize = vocabularySize;
            this.childStart = childStart;
            this.edgeByte = edgeByte;
            this.edgeTarget = edgeTarget;
            this.tokenStart = tokenStart;
            this.endTokens = endTokens;
            this.usableTokens = usableTokens;
        }

        static Trie build(int vocabularySize, IntFunction<byte[]> tokenBytes) {
            // A mutable trie first, then flattened in breadth-first order.
            List<Map<Byte, Integer>> children = new ArrayList<>();
            List<List<Integer>> ends = new ArrayList<>();
            children.add(new java.util.TreeMap<>());
            ends.add(new ArrayList<>());
            int usable = 0;
            for (int token = 0; token < vocabularySize; token++) {
                byte[] bytes;
                try {
                    bytes = tokenBytes.apply(token);
                } catch (RuntimeException e) {
                    bytes = null;
                }
                if (bytes == null || bytes.length == 0) {
                    continue;
                }
                usable++;
                int node = 0;
                for (byte b : bytes) {
                    Integer child = children.get(node).get(b);
                    if (child == null) {
                        child = children.size();
                        children.get(node).put(b, child);
                        children.add(new java.util.TreeMap<>());
                        ends.add(new ArrayList<>());
                    }
                    node = child;
                }
                ends.get(node).add(token);
            }
            int n = children.size();
            int[] childStart = new int[n + 1];
            int edges = 0;
            for (int i = 0; i < n; i++) {
                childStart[i] = edges;
                edges += children.get(i).size();
            }
            childStart[n] = edges;
            byte[] edgeByte = new byte[edges];
            int[] edgeTarget = new int[edges];
            int[] tokenStart = new int[n + 1];
            int tokens = 0;
            for (int i = 0; i < n; i++) {
                int e = childStart[i];
                for (Map.Entry<Byte, Integer> entry : children.get(i).entrySet()) {
                    edgeByte[e] = entry.getKey();
                    edgeTarget[e] = entry.getValue();
                    e++;
                }
                tokenStart[i] = tokens;
                tokens += ends.get(i).size();
            }
            tokenStart[n] = tokens;
            int[] endTokens = new int[tokens];
            int t = 0;
            for (int i = 0; i < n; i++) {
                for (int token : ends.get(i)) {
                    endTokens[t++] = token;
                }
            }
            return new Trie(
                    vocabularySize,
                    childStart,
                    edgeByte,
                    edgeTarget,
                    tokenStart,
                    endTokens,
                    usable);
        }
    }

    private static final Map<Object, Trie> TRIES = new WeakHashMap<>();

    /**
     * The trie for {@code owner}'s vocabulary, built on first use and kept while {@code owner} is
     * reachable.
     */
    static Trie trieFor(Object owner, int vocabularySize, IntFunction<byte[]> tokenBytes) {
        synchronized (TRIES) {
            Trie trie = TRIES.get(owner);
            if (trie == null || trie.vocabularySize != vocabularySize) {
                trie = Trie.build(vocabularySize, tokenBytes);
                TRIES.put(owner, trie);
            }
            return trie;
        }
    }

    private final GrammarAutomaton automaton;
    private final Trie trie;
    private final int[] stopTokens;

    TokenMasks(GrammarAutomaton automaton, Trie trie, int[] stopTokens) {
        this.automaton = automaton;
        this.trie = trie;
        this.stopTokens = stopTokens.clone();
    }

    /** The tokens allowed after {@code state}; stop tokens only when the grammar is complete. */
    BitSet allowed(GrammarAutomaton.State state) {
        if (state.mask instanceof BitSet cached) {
            return cached;
        }
        BitSet allowed = new BitSet(trie.vocabularySize);
        if (state.tops.length > 0) {
            walk(0, state, allowed);
        }
        if (state.accepting && state.pendingRemaining == 0) {
            for (int stop : stopTokens) {
                allowed.set(stop);
            }
        }
        state.mask = allowed;
        return allowed;
    }

    private void walk(int node, GrammarAutomaton.State state, BitSet allowed) {
        for (int e = trie.childStart[node]; e < trie.childStart[node + 1]; e++) {
            GrammarAutomaton.State next = automaton.step(state, trie.edgeByte[e] & 0xFF);
            if (next == automaton.dead) {
                continue;
            }
            int child = trie.edgeTarget[e];
            for (int t = trie.tokenStart[child]; t < trie.tokenStart[child + 1]; t++) {
                allowed.set(trie.endTokens[t]);
            }
            if (next.tops.length > 0) {
                walk(child, next, allowed);
            }
        }
    }

    boolean isStop(int token) {
        return Arrays.stream(stopTokens).anyMatch(s -> s == token);
    }
}

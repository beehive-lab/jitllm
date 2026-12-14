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

import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;
import java.util.Set;
import java.util.WeakHashMap;
import org.beehive.jitllm.tokenizer.Tokenizer;

/**
 * A tokenizer's vocabulary as the grammar sees it: the bytes each token adds to the output, and a
 * byte trie over them.
 *
 * <p><b>Bytes, not strings.</b> Byte-level BPE tokens (Llama 3, Qwen, Granite, ...) often hold part
 * of a UTF-8 character, which no {@code String} can carry, so each token is decoded once to the raw
 * bytes it stands for ({@link Tokenizer#tokenBytes(int)}). The matcher runs on bytes, so a
 * multi-byte character split across two tokens is matched exactly like one token.
 *
 * <p><b>What is never allowed.</b> Control tokens (those {@code tokenBytes} returns {@code null}
 * for), tokens with no bytes at all (which would let generation loop without progress), and the
 * end-of-sequence tokens, which are not text: {@link CompiledGrammar} allows them exactly when the
 * grammar accepts the output so far.
 *
 * <p><b>The trie.</b> The remaining tokens, sorted by their bytes, are laid out as a trie in
 * preorder: per node its byte, its depth, the end of its subtree and the tokens that end there.
 * Computing a mask is then one forward scan over the arrays that skips a whole subtree the moment
 * the matcher rejects its prefix, so a token sharing a rejected prefix with others costs nothing,
 * and no token is matched from scratch.
 *
 * <p>Immutable, so one instance is shared by every grammar and request on the same tokenizer;
 * {@link #of(Tokenizer, Set)} caches it per tokenizer.
 */
public final class TokenVocabulary {

    private final int size;
    private final byte[][] bytes;
    private final boolean[] endOfSequence;
    private final int[] eosTokens;

    // The trie, in preorder. The root is implicit (depth 0).
    final byte[] nodeByte;
    final int[] nodeDepth;
    final int[] nodeEnd;
    final int[] nodeTokens; // tokens of node i: tokenIds[nodeTokens[i] .. nodeTokens[i + 1])
    final int[] tokenIds;
    final int maxDepth;

    private static final Map<Tokenizer, Map<Set<Integer>, TokenVocabulary>> CACHE =
            new WeakHashMap<>();

    private TokenVocabulary(byte[][] bytes, Set<Integer> eos) {
        this.size = bytes.length;
        this.bytes = bytes;
        this.endOfSequence = new boolean[size];
        this.eosTokens = eos.stream().mapToInt(Integer::intValue).sorted().toArray();
        for (int t : eosTokens) {
            if (t < 0 || t >= size) {
                throw new IllegalArgumentException(
                        "end-of-sequence token " + t + " is outside the vocabulary of " + size);
            }
            endOfSequence[t] = true;
        }

        Integer[] order =
                java.util.stream.IntStream.range(0, size)
                        .filter(t -> !endOfSequence[t] && bytes[t] != null && bytes[t].length > 0)
                        .boxed()
                        .toArray(Integer[]::new);
        Arrays.sort(order, (a, b) -> Arrays.compareUnsigned(bytes[a], bytes[b]));

        int nodes = 0;
        int deepest = 0;
        byte[] previous = new byte[0];
        for (Integer t : order) {
            byte[] current = bytes[t];
            nodes += current.length - commonPrefix(previous, current);
            deepest = Math.max(deepest, current.length);
            previous = current;
        }
        nodeByte = new byte[nodes];
        nodeDepth = new int[nodes];
        nodeEnd = new int[nodes];
        nodeTokens = new int[nodes + 1];
        tokenIds = new int[order.length];
        maxDepth = deepest;

        int[] open = new int[deepest + 1]; // open[d]: the node at depth d on the current path
        int n = 0;
        previous = new byte[0];
        for (int k = 0; k < order.length; k++) {
            int t = order[k];
            byte[] current = bytes[t];
            int common = commonPrefix(previous, current);
            // Close the nodes of the previous path deeper than the shared prefix.
            for (int d = previous.length; d > common; d--) {
                nodeEnd[open[d]] = n;
            }
            for (int d = common + 1; d <= current.length; d++) {
                nodeByte[n] = current[d - 1];
                nodeDepth[n] = d;
                open[d] = n;
                n++;
            }
            int at = open[current.length];
            tokenIds[k] = t;
            nodeTokens[at + 1]++; // counted now, turned into offsets below
            previous = current;
        }
        for (int d = previous.length; d >= 1; d--) {
            nodeEnd[open[d]] = n;
        }
        for (int i = 0; i < nodes; i++) {
            nodeTokens[i + 1] += nodeTokens[i];
        }
    }

    private static int commonPrefix(byte[] a, byte[] b) {
        int m = Arrays.mismatch(a, b);
        return m < 0 ? a.length : m;
    }

    /**
     * A vocabulary from explicit token bytes.
     *
     * @param tokenBytes per token id, the bytes it adds to the output, or {@code null} for a
     *     control token that is never allowed
     * @param endOfSequence the tokens that end generation; allowed only where the grammar accepts
     */
    public static TokenVocabulary of(byte[][] tokenBytes, Set<Integer> endOfSequence) {
        byte[][] copy = new byte[tokenBytes.length][];
        for (int i = 0; i < copy.length; i++) {
            copy[i] = tokenBytes[i] == null ? null : tokenBytes[i].clone();
        }
        return new TokenVocabulary(copy, Set.copyOf(endOfSequence));
    }

    /**
     * The vocabulary of {@code tokenizer}, decoded once and cached for as long as the tokenizer is
     * reachable.
     *
     * @param endOfSequence the tokens that end generation (the chat format's stop tokens)
     */
    public static TokenVocabulary of(Tokenizer tokenizer, Set<Integer> endOfSequence) {
        Set<Integer> eos = Set.copyOf(endOfSequence);
        synchronized (CACHE) {
            Map<Set<Integer>, TokenVocabulary> perTokenizer =
                    CACHE.computeIfAbsent(tokenizer, k -> new HashMap<>());
            TokenVocabulary cached = perTokenizer.get(eos);
            if (cached != null) {
                return cached;
            }
            int n = tokenizer.vocabularySize();
            byte[][] tokenBytes = new byte[n][];
            for (int t = 0; t < n; t++) {
                tokenBytes[t] = tokenizer.tokenBytes(t);
            }
            TokenVocabulary vocabulary = new TokenVocabulary(tokenBytes, eos);
            perTokenizer.put(eos, vocabulary);
            return vocabulary;
        }
    }

    /** The number of token ids. */
    public int size() {
        return size;
    }

    /** The bytes {@code token} adds to the output, or {@code null} for a control token. */
    public byte[] bytes(int token) {
        byte[] b = bytes[token];
        return b == null ? null : b.clone();
    }

    byte[] bytesUnsafe(int token) {
        return bytes[token];
    }

    public boolean isEndOfSequence(int token) {
        return token >= 0 && token < size && endOfSequence[token];
    }

    int[] endOfSequenceTokens() {
        return eosTokens;
    }

    /** Trie nodes, for reports. */
    public int trieNodes() {
        return nodeByte.length;
    }
}

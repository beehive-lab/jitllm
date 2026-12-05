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

import java.util.ArrayDeque;
import java.util.BitSet;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Set;
import java.util.function.IntFunction;
import org.beehive.jitllm.inference.sampler.LogitMask;

/**
 * Keeps a generation inside a {@link Grammar}: before each pick, every token whose bytes cannot
 * continue the text so far is excluded; once the grammar is complete, only a stop token is allowed,
 * so the generation ends exactly at the end of a sentence of the grammar.
 *
 * <p>Tokens are judged by their bytes, so a token may end inside a multi-byte character as long as
 * the character can still complete. Tokens without bytes (control tokens) are allowed only if they
 * are stop tokens, and only at the end.
 *
 * <h2>Reuse across generations</h2>
 *
 * <p>The automaton's states, transitions and token masks are worth keeping: a service usually asks
 * for the same schema again and again, and after a few generations nearly every state it reaches
 * has been seen. So a {@linkplain #close() closed} constraint hands its automaton back to a small
 * pool, keyed by grammar, vocabulary and stop tokens, and the next constraint for the same key
 * starts warm. An automaton is only ever used by one constraint at a time.
 *
 * <p>Not thread-safe: one constraint drives one generation.
 */
public final class GrammarConstraint implements LogitMask, AutoCloseable {

    /** Distinct grammars kept warm; the least recently used is dropped beyond this. */
    private static final int POOLED_GRAMMARS = 32;

    /** Idle automata kept per grammar, for concurrent sessions using the same one. */
    private static final int POOLED_PER_GRAMMAR = 4;

    private record PoolKey(
            String grammar, Object vocabularyOwner, int vocabularySize, Set<Integer> stops) {}

    private record Warm(GrammarAutomaton automaton, TokenMasks masks) {}

    private static final Map<PoolKey, ArrayDeque<Warm>> POOL =
            new LinkedHashMap<>(16, 0.75f, true) {
                @Override
                protected boolean removeEldestEntry(Map.Entry<PoolKey, ArrayDeque<Warm>> eldest) {
                    return size() > POOLED_GRAMMARS;
                }
            };

    private final PoolKey key;
    private final GrammarAutomaton automaton;
    private final TokenMasks masks;
    private final IntFunction<byte[]> tokenBytes;
    private GrammarAutomaton.State state;
    private boolean closed;

    /**
     * @param grammar what the generated text must match
     * @param vocabularyOwner the object the token trie is cached on, typically the tokenizer
     * @param vocabularySize the number of scores the model produces
     * @param tokenBytes a token's UTF-8 bytes, or {@code null} for a control token
     * @param stopTokens tokens that end generation; allowed once the grammar is complete
     */
    public GrammarConstraint(
            Grammar grammar,
            Object vocabularyOwner,
            int vocabularySize,
            IntFunction<byte[]> tokenBytes,
            Set<Integer> stopTokens) {
        if (stopTokens.isEmpty()) {
            throw new IllegalArgumentException(
                    "a grammar needs a stop token to end the generation with");
        }
        this.key =
                new PoolKey(
                        grammar.source, vocabularyOwner, vocabularySize, Set.copyOf(stopTokens));
        Warm warm;
        synchronized (POOL) {
            ArrayDeque<Warm> idle = POOL.get(key);
            warm = idle == null ? null : idle.poll();
        }
        if (warm == null) {
            GrammarAutomaton fresh = new GrammarAutomaton(grammar);
            TokenMasks.Trie trie = TokenMasks.trieFor(vocabularyOwner, vocabularySize, tokenBytes);
            if (trie.usableTokens == 0) {
                throw new IllegalArgumentException(
                        "this model's tokenizer does not state token bytes, which constrained"
                                + " decoding needs");
            }
            warm =
                    new Warm(
                            fresh,
                            new TokenMasks(
                                    fresh,
                                    trie,
                                    stopTokens.stream().mapToInt(Integer::intValue).toArray()));
        }
        this.automaton = warm.automaton();
        this.masks = warm.masks();
        this.tokenBytes = tokenBytes;
        this.state = automaton.initial;
    }

    /**
     * The generation is over: the automaton goes back to the pool for the next constraint with the
     * same grammar. Using this constraint afterwards is an error.
     */
    @Override
    public void close() {
        if (closed) {
            return;
        }
        closed = true;
        synchronized (POOL) {
            ArrayDeque<Warm> idle = POOL.computeIfAbsent(key, k -> new ArrayDeque<>());
            if (idle.size() < POOLED_PER_GRAMMAR) {
                idle.push(new Warm(automaton, masks));
            }
        }
    }

    @Override
    public void apply(float[] scores) {
        if (closed) {
            throw new IllegalStateException("grammar constraint used after close()");
        }
        BitSet allowed = masks.allowed(state);
        if (allowed.isEmpty()) {
            throw new IllegalStateException(
                    "grammar: no token can continue the output; the grammar may require text no"
                            + " token spells");
        }
        int n = scores.length;
        for (int i = allowed.nextClearBit(0); i < n; i = allowed.nextClearBit(i + 1)) {
            scores[i] = Float.NEGATIVE_INFINITY;
        }
    }

    @Override
    public void accept(int token) {
        if (masks.isStop(token)) {
            return;
        }
        byte[] bytes = tokenBytes.apply(token);
        GrammarAutomaton.State next = bytes == null ? automaton.dead : automaton.step(state, bytes);
        if (next == automaton.dead) {
            throw new IllegalStateException(
                    "grammar: token " + token + " was picked but the grammar does not allow it");
        }
        state = next;
    }

    /** Whether the text so far is a complete sentence of the grammar. */
    public boolean isComplete() {
        return state.accepting && state.pendingRemaining == 0;
    }
}

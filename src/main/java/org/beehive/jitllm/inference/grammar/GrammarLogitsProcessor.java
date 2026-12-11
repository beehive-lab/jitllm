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

import java.nio.IntBuffer;
import java.nio.charset.StandardCharsets;
import org.beehive.jitllm.inference.sampler.LogitsProcessor;

/**
 * Constrains one generation to a grammar: every token the grammar does not allow next is set to
 * {@code -inf} before sampling, and each generated token advances the matcher.
 *
 * <p>Built by {@link StructuredOutput#processor} for one request; it keeps the matcher state, so it
 * must not be shared between generations. Pass it in {@link
 * org.beehive.jitllm.inference.sampler.SamplingParams#withLogitsProcessors}.
 *
 * <p><b>Each call</b> first consumes the tokens generated since the previous call (normally one),
 * then masks the row. A consumed token the grammar does not allow, or an end-of-sequence token
 * where the grammar is incomplete, throws {@link GrammarException}: that means something downstream
 * of the mask picked a token anyway, and continuing would return output that breaks the requested
 * structure. Once an end-of-sequence token has been consumed, only end of sequence is allowed.
 *
 * <p>Ids at or beyond the tokenizer's vocabulary (padding rows of the output layer) are always
 * masked.
 */
public final class GrammarLogitsProcessor implements LogitsProcessor {

    private final CompiledGrammar.Epoch epoch;
    private final TokenVocabulary vocabulary;
    private int state;
    private int consumed;
    private boolean terminated;

    /** The state before each consumed token, for {@link #rollback}. */
    private final ByteProgram.IntList history = new ByteProgram.IntList();

    GrammarLogitsProcessor(CompiledGrammar grammar, CompiledGrammar.Epoch epoch) {
        this.epoch = epoch;
        this.vocabulary = grammar.vocabulary();
        this.state = epoch.start();
    }

    @Override
    public void apply(IntBuffer generated, float[] logits) {
        int limit = generated.limit();
        if (limit < consumed) {
            throw new IllegalStateException(
                    "the generated history shrank from "
                            + consumed
                            + " to "
                            + limit
                            + " tokens; a GrammarLogitsProcessor serves one generation");
        }
        for (int i = consumed; i < limit; i++) {
            acceptToken(generated.get(i));
        }
        applyMask(logits);
    }

    /**
     * Advances by {@code token}.
     *
     * @throws GrammarException if the grammar does not allow it here
     */
    public void acceptToken(int token) {
        if (terminated) {
            throw new GrammarException(
                    "token " + token + " was generated after the grammar ended the output");
        }
        int before = state;
        if (vocabulary.isEndOfSequence(token)) {
            if (!epoch.accepting(state)) {
                throw new GrammarException(
                        "end-of-sequence token "
                                + token
                                + " generated before the output was complete");
            }
            terminated = true;
        } else {
            byte[] bytes =
                    token >= 0 && token < vocabulary.size() ? vocabulary.bytesUnsafe(token) : null;
            int next =
                    bytes == null || bytes.length == 0
                            ? Automaton.DEAD
                            : epoch.advance(state, bytes);
            if (next == Automaton.DEAD) {
                throw new GrammarException(
                        "token "
                                + token
                                + (bytes == null
                                        ? " (a control token)"
                                        : " ("
                                                + new String(bytes, StandardCharsets.UTF_8)
                                                        .replace("\n", "\\n")
                                                + ")")
                                + " is not allowed by the grammar here");
            }
            state = next;
        }
        history.add(before);
        consumed++;
    }

    /** Masks every token not allowed next. */
    public void applyMask(float[] logits) {
        int v = vocabulary.size();
        int n = Math.min(v, logits.length);
        if (terminated) {
            for (int i = 0; i < n; i++) {
                if (!vocabulary.isEndOfSequence(i)) {
                    logits[i] = Float.NEGATIVE_INFINITY;
                }
            }
        } else {
            long[] mask = epoch.mask(state);
            for (int w = 0; w * 64 < n; w++) {
                long word = mask[w];
                if (word == -1L) {
                    continue;
                }
                int base = w * 64;
                int end = Math.min(n, base + 64);
                if (word == 0L) {
                    java.util.Arrays.fill(logits, base, end, Float.NEGATIVE_INFINITY);
                    continue;
                }
                for (int i = base; i < end; i++) {
                    if ((word >>> (i - base) & 1L) == 0) {
                        logits[i] = Float.NEGATIVE_INFINITY;
                    }
                }
            }
        }
        for (int i = v; i < logits.length; i++) {
            logits[i] = Float.NEGATIVE_INFINITY;
        }
    }

    /** Whether {@code token} may come next. */
    public boolean isAllowed(int token) {
        if (token < 0 || token >= vocabulary.size()) {
            return false;
        }
        if (terminated) {
            return vocabulary.isEndOfSequence(token);
        }
        return (epoch.mask(state)[token >>> 6] >>> token & 1L) != 0;
    }

    /** Whether the output so far is a complete match: end of sequence may come next. */
    public boolean isAccepting() {
        return terminated || epoch.accepting(state);
    }

    /** Whether an end-of-sequence token has been consumed. */
    public boolean isTerminated() {
        return terminated;
    }

    /**
     * Undoes the last {@code tokens} consumed tokens, as speculative decoding needs when drafted
     * tokens are rejected; the next {@link #apply} then expects a history that much shorter.
     */
    public void rollback(int tokens) {
        if (tokens < 0 || tokens > history.size()) {
            throw new IllegalArgumentException(
                    "cannot roll back " + tokens + " of " + history.size() + " tokens");
        }
        if (tokens == 0) {
            return;
        }
        int target = history.size() - tokens;
        state = history.get(target);
        while (history.size() > target) {
            history.pop();
        }
        consumed -= tokens;
        terminated = false;
    }
}

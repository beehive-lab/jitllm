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

import java.nio.charset.StandardCharsets;

/**
 * Matches text against a grammar byte by byte, with no vocabulary involved: the matcher under
 * {@link GrammarLogitsProcessor}, exposed for validation and tests.
 *
 * <p>{@link #advance} either consumes all of its input or none of it, so a failed advance leaves
 * the matcher where it was. {@link #mark()} and {@link #reset(int)} give cheap rollback: states are
 * immutable ids.
 *
 * <p>Not thread-safe; each matcher owns its automaton.
 */
public final class GrammarMatcher {

    private final Automaton automaton;
    private int state;

    private GrammarMatcher(Automaton automaton) {
        this.automaton = automaton;
        this.state = automaton.start;
    }

    public static GrammarMatcher of(Grammar grammar) {
        return new GrammarMatcher(new Automaton(ByteProgram.lower(grammar)));
    }

    /** Whether {@code text} as a whole matches {@code grammar}. */
    public static boolean matches(Grammar grammar, String text) {
        GrammarMatcher m = of(grammar);
        return m.advance(text) && m.isAccepting();
    }

    /**
     * Consumes {@code bytes} if the grammar allows them here.
     *
     * @return false, consuming nothing, if some prefix of {@code bytes} cannot be continued
     */
    public boolean advance(byte[] bytes) {
        int next = automaton.walk(state, bytes);
        if (next == Automaton.DEAD) {
            return false;
        }
        state = next;
        return true;
    }

    /** {@link #advance(byte[])} on the UTF-8 encoding of {@code text}. */
    public boolean advance(String text) {
        return advance(text.getBytes(StandardCharsets.UTF_8));
    }

    /** Whether the input so far is a complete match. */
    public boolean isAccepting() {
        return automaton.accepting(state);
    }

    /** Whether some more input can still be consumed. */
    public boolean canAdvance() {
        return automaton.canAdvance(state);
    }

    /** The current position, for {@link #reset(int)}. */
    public int mark() {
        return state;
    }

    /** Returns to a position {@link #mark()} gave. */
    public void reset(int mark) {
        state = mark;
    }

    /** Back to the start of the grammar. */
    public void reset() {
        state = automaton.start;
    }
}

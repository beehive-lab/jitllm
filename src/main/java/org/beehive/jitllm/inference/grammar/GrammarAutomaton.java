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
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * Runs a {@link Grammar} over UTF-8 bytes.
 *
 * <h2>States</h2>
 *
 * <p>A state is the set of parse stacks still alive after the input so far. A stack is a chain of
 * {@link Frame}s, each "in alternative {@code a}, at element {@code pos}", whose top always sits on
 * a character set: rule references are expanded eagerly (the closure). An empty stack means the
 * root rule is complete, and the state is <i>accepting</i>.
 *
 * <p>Input is bytes, because tokens are bytes and a token may end inside a multi-byte character.
 * Between the bytes of one character, a state carries the partial character, and keeps only the
 * stacks whose next set can still contain some code point with that UTF-8 prefix (those code points
 * form one contiguous range, so this is an interval test).
 *
 * <h2>Interning</h2>
 *
 * <p>Frames and states are interned, so equal states are the same object. That lets each state
 * cache its successor per byte and, in {@link TokenMasks}, its token mask. A JSON string body or a
 * repeated list item returns to the same state after every character, so after the first token most
 * work is lookups.
 *
 * <p>Not thread-safe: one automaton serves one generation.
 */
final class GrammarAutomaton {

    /** The smallest code point a UTF-8 sequence of each length may encode. */
    private static final int[] MIN_CODE_POINT = {0, 0, 0x80, 0x800, 0x10000};

    private static boolean isSurrogate(int codePoint) {
        return codePoint >= 0xD800 && codePoint <= 0xDFFF;
    }

    /** Deeper than any sane grammar nests without consuming input: a left recursion. */
    private static final int MAX_CLOSURE_DEPTH = 4096;

    /** Past this many interned states the tables are dropped and rebuilt on demand. */
    private static final int MAX_STATES = 200_000;

    private final Grammar grammar;
    private final Map<FrameKey, Frame> frames = new HashMap<>();
    private final Map<StateKey, State> states = new HashMap<>();
    private int nextFrameId;

    /** A state no input reaches: its own successor for every byte. */
    final State dead;

    final State initial;

    GrammarAutomaton(Grammar grammar) {
        this.grammar = grammar;
        this.dead = new State(new Frame[0], false, 0, 0, 0);
        Set<Frame> tops = new LinkedHashSet<>();
        boolean accepting = false;
        int root = grammar.root;
        for (int a = grammar.ruleStart[root]; a < grammar.ruleStart[root + 1]; a++) {
            accepting |= closure(frame(a, 0, null), tops, new HashSet<>(), 0);
        }
        this.initial = intern(tops, accepting, 0, 0, 0);
    }

    /** One position inside one alternative, with the frame to return to. Interned. */
    static final class Frame {
        final int alternative;
        final int position;
        final Frame parent;
        final int id;

        private Frame(int alternative, int position, Frame parent, int id) {
            this.alternative = alternative;
            this.position = position;
            this.parent = parent;
            this.id = id;
        }
    }

    private record FrameKey(int alternative, int position, Frame parent) {
        @Override
        public boolean equals(Object o) {
            return o instanceof FrameKey k
                    && k.alternative == alternative
                    && k.position == position
                    && k.parent == parent;
        }

        @Override
        public int hashCode() {
            return 31 * (31 * alternative + position) + System.identityHashCode(parent);
        }
    }

    private Frame frame(int alternative, int position, Frame parent) {
        return frames.computeIfAbsent(
                new FrameKey(alternative, position, parent),
                k -> new Frame(alternative, position, parent, nextFrameId++));
    }

    /**
     * Adds to {@code tops} every frame reachable from {@code frame} without consuming input that
     * sits on a character set; returns whether the root can complete without consuming input.
     */
    private boolean closure(Frame frame, Set<Frame> tops, Set<Frame> visited, int depth) {
        if (depth > MAX_CLOSURE_DEPTH) {
            throw new IllegalArgumentException(
                    "grammar: rule '"
                            + grammar.ruleNames[ruleOf(frame.alternative)]
                            + "' recurses without consuming input (left recursion)");
        }
        if (!visited.add(frame)) {
            // Already expanded in this step: its tops are in, and its acceptance was counted.
            return false;
        }
        int[] elements = grammar.alternatives[frame.alternative];
        if (frame.position == elements.length) {
            Frame parent = frame.parent;
            if (parent == null) {
                return true;
            }
            return closure(
                    frame(parent.alternative, parent.position + 1, parent.parent),
                    tops,
                    visited,
                    depth + 1);
        }
        int element = elements[frame.position];
        if (element >= 0) {
            tops.add(frame);
            return false;
        }
        int rule = -element - 1;
        // A reference in tail position returns straight to this frame's parent: nothing in this
        // alternative is left to do. Without this, x* (rewritten as star ::= x star | ε) would
        // push a frame per repetition and no two states inside a repetition would be equal.
        Frame returnTo = frame.position == elements.length - 1 ? frame.parent : frame;
        boolean accepting = false;
        for (int a = grammar.ruleStart[rule]; a < grammar.ruleStart[rule + 1]; a++) {
            accepting |= closure(frame(a, 0, returnTo), tops, visited, depth + 1);
        }
        return accepting;
    }

    private int ruleOf(int alternative) {
        int r = Arrays.binarySearch(grammar.ruleStart, alternative);
        if (r >= 0) {
            while (r + 1 < grammar.ruleStart.length && grammar.ruleStart[r + 1] == alternative) {
                r++;
            }
            return Math.min(r, grammar.ruleCount() - 1);
        }
        return -r - 2;
    }

    /** A set of live stacks, plus the bytes of a character not yet complete. Interned. */
    static final class State {
        final Frame[] tops;
        final boolean accepting;

        /** Continuation bytes still expected; 0 between characters. */
        final int pendingRemaining;

        /** The code point bits collected so far. */
        final int pendingBits;

        final int pendingLength;

        /** Successor per byte, filled lazily. */
        private State[] next;

        /** Owned by {@link TokenMasks}: the allowed tokens from this state, once computed. */
        Object mask;

        State(
                Frame[] tops,
                boolean accepting,
                int pendingRemaining,
                int pendingBits,
                int pendingLength) {
            this.tops = tops;
            this.accepting = accepting;
            this.pendingRemaining = pendingRemaining;
            this.pendingBits = pendingBits;
            this.pendingLength = pendingLength;
        }

        /** No stack is left and the grammar is not complete: nothing more can be accepted. */
        boolean isDead() {
            return tops.length == 0 && !accepting;
        }

        /** The grammar is complete and nothing can follow. */
        boolean isComplete() {
            return tops.length == 0 && accepting;
        }
    }

    private record StateKey(
            int[] frameIds, boolean accepting, int remaining, int bits, int length) {
        @Override
        public boolean equals(Object o) {
            return o instanceof StateKey k
                    && Arrays.equals(frameIds, k.frameIds)
                    && accepting == k.accepting
                    && remaining == k.remaining
                    && bits == k.bits
                    && length == k.length;
        }

        @Override
        public int hashCode() {
            return Objects.hash(Arrays.hashCode(frameIds), accepting, remaining, bits, length);
        }
    }

    private State intern(Set<Frame> tops, boolean accepting, int remaining, int bits, int length) {
        if (tops.isEmpty() && !accepting) {
            return dead;
        }
        Frame[] sorted = tops.toArray(Frame[]::new);
        Arrays.sort(sorted, (x, y) -> Integer.compare(x.id, y.id));
        int[] ids = new int[sorted.length];
        for (int i = 0; i < sorted.length; i++) {
            ids[i] = sorted[i].id;
        }
        if (states.size() > MAX_STATES) {
            // Unbounded nesting can mint states forever; keep memory bounded. Live states stay
            // valid objects, they are just no longer shared.
            states.clear();
        }
        return states.computeIfAbsent(
                new StateKey(ids, accepting, remaining, bits, length),
                k -> new State(sorted, accepting, remaining, bits, length));
    }

    /** The state after one more byte; {@link #dead} when the byte cannot follow. */
    State step(State state, int unsignedByte) {
        if (state.next == null) {
            state.next = new State[256];
        }
        State cached = state.next[unsignedByte];
        if (cached == null) {
            cached = computeStep(state, unsignedByte);
            state.next[unsignedByte] = cached;
        }
        return cached;
    }

    /** The state after {@code bytes}, or {@link #dead}. */
    State step(State state, byte[] bytes) {
        State s = state;
        for (byte b : bytes) {
            s = step(s, b & 0xFF);
            if (s == dead) {
                return dead;
            }
        }
        return s;
    }

    private State computeStep(State state, int b) {
        if (state == dead || state.tops.length == 0) {
            return dead;
        }
        int remaining;
        int bits;
        int length;
        if (state.pendingRemaining == 0) {
            if (b < 0x80) {
                return advance(state, b);
            } else if ((b & 0xE0) == 0xC0) {
                remaining = 1;
                bits = b & 0x1F;
            } else if ((b & 0xF0) == 0xE0) {
                remaining = 2;
                bits = b & 0x0F;
            } else if ((b & 0xF8) == 0xF0) {
                remaining = 3;
                bits = b & 0x07;
            } else {
                return dead; // a continuation byte where a character should start
            }
            length = 1;
        } else {
            if ((b & 0xC0) != 0x80) {
                return dead;
            }
            remaining = state.pendingRemaining - 1;
            bits = (state.pendingBits << 6) | (b & 0x3F);
            length = state.pendingLength + 1;
            if (remaining == 0) {
                // Only the shortest encoding is UTF-8: C1 A4 is not "d", and a model that finds
                // such a spelling must not get it past a grammar that asks for "d".
                if (bits < MIN_CODE_POINT[length]
                        || bits > CharSet.MAX_CODE_POINT
                        || isSurrogate(bits)) {
                    return dead;
                }
                return advance(state, bits);
            }
        }
        // Mid-character: keep the stacks whose set meets the code points this prefix can become,
        // counting only code points that this many bytes may legally encode.
        int total = length + remaining;
        int lo = Math.max(bits << (6 * remaining), MIN_CODE_POINT[total]);
        int hi =
                Math.min(
                        (bits << (6 * remaining)) | ((1 << (6 * remaining)) - 1),
                        CharSet.MAX_CODE_POINT);
        if (lo > hi || (lo >= 0xD800 && hi <= 0xDFFF)) {
            return dead;
        }
        Set<Frame> kept = new LinkedHashSet<>();
        for (Frame f : state.tops) {
            CharSet cs = grammar.charSets[grammar.alternatives[f.alternative][f.position]];
            if (cs.intersects(lo, hi)) {
                kept.add(f);
            }
        }
        if (kept.isEmpty()) {
            return dead;
        }
        return intern(kept, false, remaining, bits, length);
    }

    private State advance(State state, int codePoint) {
        Set<Frame> tops = new LinkedHashSet<>();
        Set<Frame> visited = new HashSet<>();
        boolean accepting = false;
        for (Frame f : state.tops) {
            CharSet cs = grammar.charSets[grammar.alternatives[f.alternative][f.position]];
            if (cs.contains(codePoint)) {
                accepting |=
                        closure(frame(f.alternative, f.position + 1, f.parent), tops, visited, 0);
            }
        }
        return intern(tops, accepting, 0, 0, 0);
    }

    /** Whether the whole of {@code text} is a sentence of the grammar; for tests and checks. */
    boolean matches(String text) {
        State s = step(initial, text.getBytes(java.nio.charset.StandardCharsets.UTF_8));
        return s.accepting;
    }

    /** Whether {@code text} can be continued into a sentence; for tests. */
    boolean isPrefix(String text) {
        return step(initial, text.getBytes(java.nio.charset.StandardCharsets.UTF_8)) != dead;
    }

    /** The frames currently interned; for tests. */
    int internedFrames() {
        return frames.size();
    }

    /** Debug view of a state's stacks. */
    List<String> describe(State state) {
        List<String> out = new ArrayList<>();
        for (Frame f : state.tops) {
            StringBuilder sb = new StringBuilder();
            for (Frame x = f; x != null; x = x.parent) {
                sb.append(grammar.ruleNames[ruleOf(x.alternative)]).append('@').append(x.position);
                if (x.parent != null) {
                    sb.append(" < ");
                }
            }
            out.add(sb.toString());
        }
        return out;
    }
}

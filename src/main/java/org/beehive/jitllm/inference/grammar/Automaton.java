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

/**
 * The byte-level pushdown matcher of a {@link ByteProgram}, determinized lazily.
 *
 * <p><b>Configurations.</b> A matcher configuration is a stack of positions: the terminal to match
 * next on top, below it the positions to return to when the enclosing rules end. Stacks are
 * hash-consed <i>nodes</i> {@code (position, parent node)}, so equal stacks are the same int and a
 * stack is shared by every configuration that extends it.
 *
 * <p><b>States.</b> A grammar may be ambiguous for a while (whitespace before a comma or before a
 * closing bracket; an optional property that is or is not there), so the matcher tracks the
 * <i>set</i> of live configurations: the closure of the stacks whose top is a terminal, plus a flag
 * for "the root rule has ended". Each distinct set is interned once as a state id, and the
 * transition {@code (state, byte) -> state} is computed on first use and stored, so walking a byte
 * the matcher has walked from that state before is one array read. That is what makes the
 * vocabulary walk of {@link CompiledGrammar} cheap: inside a JSON string almost every byte loops
 * back to the same state.
 *
 * <p>State {@link #DEAD} (id 0) is the empty, non-accepting set: no continuation of the text can
 * match. An accepting state with no stacks left is not dead; only end of text may follow.
 *
 * <p>Not thread-safe. {@link CompiledGrammar} serializes access; a {@link GrammarMatcher} owns its
 * automaton.
 */
final class Automaton {

    static final int DEAD = 0;

    final ByteProgram program;

    // Nodes: hash-consed stacks.
    private int[] nodePos = new int[1024];
    private int[] nodeParent = new int[1024];
    private int[] nodeStamp = new int[1024];
    private int nodeCount;
    private final LongIntMap nodeIndex = new LongIntMap();

    // States: interned sets of nodes whose top is a terminal.
    private int[][] stateNodes = new int[256][];
    private boolean[] stateAccepting = new boolean[256];

    /** Per state, the 256 successors, -1 until computed; allocated on first use. */
    int[][] trans = new int[256][];

    private int stateCount;
    private final Map<StateKey, Integer> stateIndex = new HashMap<>();

    final int start;

    private int stamp;
    private final ByteProgram.IntList work = new ByteProgram.IntList();
    private final ByteProgram.IntList out = new ByteProgram.IntList();
    private boolean outAccepting;

    Automaton(ByteProgram program) {
        this.program = program;
        int dead = intern(new int[0], false);
        assert dead == DEAD;
        trans[DEAD] = new int[256]; // all DEAD
        beginClosure();
        for (int alt : program.ruleAlts[program.root]) {
            work.add(node(alt, -1));
        }
        start = finishClosure();
    }

    /** How many states exist; the measure of this automaton's memory. */
    int stateCount() {
        return stateCount;
    }

    boolean accepting(int state) {
        return stateAccepting[state];
    }

    /** Whether some byte can follow: the state still has a terminal to match. */
    boolean canAdvance(int state) {
        return stateNodes[state].length > 0;
    }

    /** The successor of {@code state} on byte {@code b} (0..255). */
    int step(int state, int b) {
        int[] row = trans[state];
        if (row != null) {
            int next = row[b];
            if (next >= 0) {
                return next;
            }
        }
        return computeStep(state, b);
    }

    /** The state after {@code bytes} from {@code state}, {@link #DEAD} as soon as one fails. */
    int walk(int state, byte[] bytes) {
        int s = state;
        for (int i = 0; i < bytes.length && s != DEAD; i++) {
            s = step(s, bytes[i] & 0xFF);
        }
        return s;
    }

    int computeStep(int state, int b) {
        int[] row = trans[state];
        if (row == null) {
            row = new int[256];
            Arrays.fill(row, -1);
            trans[state] = row;
        }
        beginClosure();
        for (int n : stateNodes[state]) {
            int pos = nodePos[n];
            if (program.accepts(pos, b)) {
                work.add(node(pos + 1, nodeParent[n]));
            }
        }
        int next = finishClosure();
        trans[state][b] = next;
        return next;
    }

    private void beginClosure() {
        work.clear();
        out.clear();
        outAccepting = false;
        if (++stamp == Integer.MAX_VALUE) {
            Arrays.fill(nodeStamp, 0);
            stamp = 1;
        }
    }

    /** Expands the queued nodes to terminal tops and interns the resulting set. */
    private int finishClosure() {
        ByteProgram p = program;
        while (work.size() > 0) {
            int n = work.pop();
            if (nodeStamp[n] == stamp) {
                continue;
            }
            nodeStamp[n] = stamp;
            int pos = nodePos[n];
            int parent = nodeParent[n];
            switch (p.kind[pos]) {
                case ByteProgram.TERM -> out.add(n);
                case ByteProgram.REF -> {
                    int ret = node(pos + 1, parent);
                    for (int alt : p.ruleAlts[p.arg[pos]]) {
                        work.add(node(alt, ret));
                    }
                }
                default -> {
                    if (parent < 0) {
                        outAccepting = true;
                    } else {
                        work.add(parent);
                    }
                }
            }
        }
        int[] nodes = out.toArray();
        Arrays.sort(nodes);
        return intern(nodes, outAccepting);
    }

    private int node(int pos, int parent) {
        long key = ((long) pos << 32) | (parent & 0xFFFFFFFFL);
        int existing = nodeIndex.get(key);
        if (existing >= 0) {
            return existing;
        }
        if (nodeCount == nodePos.length) {
            int size = nodeCount * 2;
            nodePos = Arrays.copyOf(nodePos, size);
            nodeParent = Arrays.copyOf(nodeParent, size);
            nodeStamp = Arrays.copyOf(nodeStamp, size);
        }
        nodePos[nodeCount] = pos;
        nodeParent[nodeCount] = parent;
        nodeIndex.put(key, nodeCount);
        return nodeCount++;
    }

    private int intern(int[] nodes, boolean accepting) {
        if (nodes.length == 0 && !accepting && stateCount > 0) {
            return DEAD;
        }
        StateKey key = new StateKey(nodes, accepting);
        Integer existing = stateIndex.get(key);
        if (existing != null) {
            return existing;
        }
        if (stateCount == stateNodes.length) {
            int size = stateCount * 2;
            stateNodes = Arrays.copyOf(stateNodes, size);
            stateAccepting = Arrays.copyOf(stateAccepting, size);
            trans = Arrays.copyOf(trans, size);
        }
        stateNodes[stateCount] = nodes;
        stateAccepting[stateCount] = accepting;
        stateIndex.put(key, stateCount);
        return stateCount++;
    }

    private record StateKey(int[] nodes, boolean accepting) {
        @Override
        public boolean equals(Object o) {
            return o instanceof StateKey other
                    && accepting == other.accepting
                    && Arrays.equals(nodes, other.nodes);
        }

        @Override
        public int hashCode() {
            return Arrays.hashCode(nodes) * 31 + (accepting ? 1 : 0);
        }
    }

    /** Open-addressing {@code long -> int} map; -1 for absent. */
    static final class LongIntMap {
        private long[] keys = new long[1024];
        private int[] values = new int[1024];
        private boolean[] used = new boolean[1024];
        private int size;

        int get(long key) {
            int mask = keys.length - 1;
            int i = mix(key) & mask;
            while (used[i]) {
                if (keys[i] == key) {
                    return values[i];
                }
                i = (i + 1) & mask;
            }
            return -1;
        }

        void put(long key, int value) {
            if ((size + 1) * 2 > keys.length) {
                grow();
            }
            int mask = keys.length - 1;
            int i = mix(key) & mask;
            while (used[i]) {
                if (keys[i] == key) {
                    values[i] = value;
                    return;
                }
                i = (i + 1) & mask;
            }
            used[i] = true;
            keys[i] = key;
            values[i] = value;
            size++;
        }

        private void grow() {
            long[] oldKeys = keys;
            int[] oldValues = values;
            boolean[] oldUsed = used;
            keys = new long[oldKeys.length * 2];
            values = new int[oldKeys.length * 2];
            used = new boolean[oldKeys.length * 2];
            size = 0;
            for (int i = 0; i < oldKeys.length; i++) {
                if (oldUsed[i]) {
                    put(oldKeys[i], oldValues[i]);
                }
            }
        }

        private static int mix(long key) {
            long h = key * 0x9E3779B97F4A7C15L;
            return (int) (h ^ (h >>> 29));
        }
    }
}

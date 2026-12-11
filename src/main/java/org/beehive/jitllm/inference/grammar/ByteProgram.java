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
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import org.beehive.jitllm.inference.grammar.Grammar.Alt;
import org.beehive.jitllm.inference.grammar.Grammar.Chars;
import org.beehive.jitllm.inference.grammar.Grammar.Expr;
import org.beehive.jitllm.inference.grammar.Grammar.Ref;
import org.beehive.jitllm.inference.grammar.Grammar.Repeat;
import org.beehive.jitllm.inference.grammar.Grammar.Seq;

/**
 * A {@link Grammar} lowered to bytes: plain BNF whose terminals are sets of bytes.
 *
 * <p>Every alternative of every rule is laid out as consecutive <i>positions</i>: a byte-set
 * terminal ({@link #TERM}), a call of another rule ({@link #REF}), and a closing {@link #END}. The
 * position after a symbol is always the next index, so a matcher stack is just a list of positions
 * to come back to.
 *
 * <p>Lowering turns each character set into its UTF-8 byte sequences ({@link
 * CharSet#utf8Sequences()}), each alternation and repetition into a rule of its own (a repetition
 * right-recursive, {@code S ::= body S | ε}, or as a chain of optional copies when bounded), and
 * refuses left recursion, which a top-down matcher cannot run.
 *
 * <p>Immutable once built; shared by every matcher of the grammar.
 */
final class ByteProgram {

    static final int TERM = 0;
    static final int REF = 1;
    static final int END = 2;

    /** Per position: {@link #TERM}, {@link #REF} or {@link #END}. */
    final byte[] kind;

    /** Per position: the terminal's index into {@link #termBits}, or the called rule. */
    final int[] arg;

    /** Four 64-bit words per terminal: the 256 bytes it accepts. */
    final long[] termBits;

    /** Per rule: the first position of each alternative. */
    final int[][] ruleAlts;

    final String[] ruleNames;

    final int root;

    private ByteProgram(
            byte[] kind,
            int[] arg,
            long[] termBits,
            int[][] ruleAlts,
            String[] ruleNames,
            int root) {
        this.kind = kind;
        this.arg = arg;
        this.termBits = termBits;
        this.ruleAlts = ruleAlts;
        this.ruleNames = ruleNames;
        this.root = root;
    }

    /** Whether the terminal at {@code pos} accepts byte {@code b} (0..255). */
    boolean accepts(int pos, int b) {
        return (termBits[(arg[pos] << 2) + (b >>> 6)] >>> (b & 63) & 1L) != 0;
    }

    int positions() {
        return kind.length;
    }

    static ByteProgram lower(Grammar grammar) {
        return new Lowering(grammar).build();
    }

    /** Builds the rules as symbol lists: a rule index (>= 0) or a terminal {@code ~t} (< 0). */
    private static final class Lowering {
        private final Grammar grammar;
        private final List<String> names = new ArrayList<>();
        private final List<List<int[]>> rules = new ArrayList<>();
        private final Map<String, Integer> named = new HashMap<>();
        private final Map<Expr, Integer> anonymous = new IdentityHashMap<>();
        private final Map<CharSet, int[]> charSymbols = new HashMap<>();
        private final Map<BitsKey, Integer> terms = new HashMap<>();
        private final List<long[]> termList = new ArrayList<>();

        Lowering(Grammar grammar) {
            this.grammar = grammar;
            for (String name : grammar.rules().keySet()) {
                named.put(name, newRule(name));
            }
        }

        private int newRule(String name) {
            names.add(name);
            rules.add(new ArrayList<>());
            return rules.size() - 1;
        }

        ByteProgram build() {
            for (Map.Entry<String, Expr> rule : grammar.rules().entrySet()) {
                int index = named.get(rule.getKey());
                Expr body = rule.getValue();
                if (body instanceof Alt alt) {
                    for (Expr option : alt.options()) {
                        rules.get(index).add(lower(option));
                    }
                } else {
                    rules.get(index).add(lower(body));
                }
            }
            checkNoLeftRecursion();
            return flatten();
        }

        private int[] lower(Expr e) {
            IntList out = new IntList();
            lowerInto(e, out);
            return out.toArray();
        }

        private void lowerInto(Expr e, IntList out) {
            switch (e) {
                case Chars c -> out.addAll(charSymbols(c.set()));
                case Seq s -> s.items().forEach(item -> lowerInto(item, out));
                case Alt a -> {
                    if (a.options().size() == 1) {
                        lowerInto(a.options().get(0), out);
                    } else {
                        out.add(anonymousRule(a));
                    }
                }
                case Repeat r -> lowerRepeat(r, out);
                case Ref ref -> {
                    Integer index = named.get(ref.name());
                    if (index == null) {
                        throw new GrammarException("undefined rule '" + ref.name() + "'");
                    }
                    out.add(index);
                }
            }
        }

        private int anonymousRule(Alt a) {
            Integer existing = anonymous.get(a);
            if (existing != null) {
                return existing;
            }
            int index = newRule("alt#" + rules.size());
            anonymous.put(a, index);
            for (Expr option : a.options()) {
                rules.get(index).add(lower(option));
            }
            return index;
        }

        private void lowerRepeat(Repeat r, IntList out) {
            int[] body = lower(r.body());
            for (int i = 0; i < r.min(); i++) {
                out.addAll(body);
            }
            if (r.max() == r.min()) {
                return;
            }
            Integer existing = anonymous.get(r);
            if (existing != null) {
                out.add(existing);
                return;
            }
            int rule;
            if (r.max() == Repeat.UNBOUNDED) {
                rule = newRule("star#" + rules.size());
                int[] loop = Arrays.copyOf(body, body.length + 1);
                loop[body.length] = rule;
                rules.get(rule).add(loop);
                rules.get(rule).add(new int[0]);
            } else {
                // O_1 ::= ε | body ; O_k ::= ε | body O_{k-1}
                rule = -1;
                for (int k = 1; k <= r.max() - r.min(); k++) {
                    int next = newRule("opt#" + rules.size());
                    int[] once = Arrays.copyOf(body, body.length + (rule < 0 ? 0 : 1));
                    if (rule >= 0) {
                        once[body.length] = rule;
                    }
                    rules.get(next).add(new int[0]);
                    rules.get(next).add(once);
                    rule = next;
                }
            }
            anonymous.put(r, rule);
            out.add(rule);
        }

        private int[] charSymbols(CharSet set) {
            int[] cached = charSymbols.get(set);
            if (cached != null) {
                return cached;
            }
            List<int[]> sequences = set.utf8Sequences();
            long[] single = new long[4];
            boolean anySingle = false;
            List<int[]> options = new ArrayList<>();
            for (int[] seq : sequences) {
                if (seq.length == 2) {
                    setRange(single, seq[0], seq[1]);
                    anySingle = true;
                } else {
                    int[] symbols = new int[seq.length / 2];
                    for (int k = 0; k < symbols.length; k++) {
                        long[] bits = new long[4];
                        setRange(bits, seq[2 * k], seq[2 * k + 1]);
                        symbols[k] = ~term(bits);
                    }
                    options.add(symbols);
                }
            }
            if (anySingle) {
                options.add(0, new int[] {~term(single)});
            }
            int[] result;
            if (options.size() == 1) {
                result = options.get(0);
            } else {
                int rule = newRule("chars#" + rules.size() + set);
                rules.get(rule).addAll(options);
                result = new int[] {rule};
            }
            charSymbols.put(set, result);
            return result;
        }

        private static void setRange(long[] bits, int lo, int hi) {
            for (int b = lo; b <= hi; b++) {
                bits[b >>> 6] |= 1L << (b & 63);
            }
        }

        private int term(long[] bits) {
            return terms.computeIfAbsent(
                    new BitsKey(bits),
                    k -> {
                        termList.add(bits);
                        return termList.size() - 1;
                    });
        }

        /** A rule that can reach itself without consuming a byte would recurse forever. */
        private void checkNoLeftRecursion() {
            int n = rules.size();
            boolean[] nullable = new boolean[n];
            boolean changed = true;
            while (changed) {
                changed = false;
                for (int r = 0; r < n; r++) {
                    if (nullable[r]) {
                        continue;
                    }
                    for (int[] alt : rules.get(r)) {
                        boolean all = true;
                        for (int s : alt) {
                            if (s < 0 || !nullable[s]) {
                                all = false;
                                break;
                            }
                        }
                        if (all) {
                            nullable[r] = true;
                            changed = true;
                            break;
                        }
                    }
                }
            }
            int[] color = new int[n]; // 0 new, 1 on the path, 2 done
            for (int r = 0; r < n; r++) {
                if (color[r] == 0) {
                    leftDfs(r, nullable, color);
                }
            }
        }

        private void leftDfs(int start, boolean[] nullable, int[] color) {
            // Iterative: the left-call graph of a deep schema can be deep.
            record Frame(int rule, int[] calls, int[] cursor) {}
            java.util.ArrayDeque<Frame> stack = new java.util.ArrayDeque<>();
            color[start] = 1;
            stack.push(new Frame(start, leftCalls(start, nullable), new int[1]));
            while (!stack.isEmpty()) {
                Frame f = stack.peek();
                if (f.cursor()[0] == f.calls().length) {
                    color[f.rule()] = 2;
                    stack.pop();
                    continue;
                }
                int callee = f.calls()[f.cursor()[0]++];
                if (color[callee] == 1) {
                    throw new GrammarException(
                            "left-recursive grammar: rule '"
                                    + names.get(callee)
                                    + "' can reach itself without consuming any input"
                                    + " (a recursive $ref with nothing before it, or a"
                                    + " repetition of something that can be empty)");
                }
                if (color[callee] == 0) {
                    color[callee] = 1;
                    stack.push(new Frame(callee, leftCalls(callee, nullable), new int[1]));
                }
            }
        }

        private int[] leftCalls(int r, boolean[] nullable) {
            IntList calls = new IntList();
            for (int[] alt : rules.get(r)) {
                for (int s : alt) {
                    if (s < 0) {
                        break;
                    }
                    calls.add(s);
                    if (!nullable[s]) {
                        break;
                    }
                }
            }
            return calls.toArray();
        }

        private ByteProgram flatten() {
            int total = 0;
            for (List<int[]> alts : rules) {
                for (int[] alt : alts) {
                    total += alt.length + 1;
                }
            }
            byte[] kind = new byte[total];
            int[] arg = new int[total];
            int[][] ruleAlts = new int[rules.size()][];
            int pos = 0;
            for (int r = 0; r < rules.size(); r++) {
                List<int[]> alts = rules.get(r);
                ruleAlts[r] = new int[alts.size()];
                for (int a = 0; a < alts.size(); a++) {
                    ruleAlts[r][a] = pos;
                    for (int s : alts.get(a)) {
                        if (s < 0) {
                            kind[pos] = TERM;
                            arg[pos] = ~s;
                        } else {
                            kind[pos] = REF;
                            arg[pos] = s;
                        }
                        pos++;
                    }
                    kind[pos] = END;
                    arg[pos] = r;
                    pos++;
                }
            }
            long[] bits = new long[termList.size() * 4];
            for (int t = 0; t < termList.size(); t++) {
                System.arraycopy(termList.get(t), 0, bits, t * 4, 4);
            }
            return new ByteProgram(
                    kind,
                    arg,
                    bits,
                    ruleAlts,
                    names.toArray(String[]::new),
                    named.get(grammar.root()));
        }
    }

    private record BitsKey(long[] bits) {
        @Override
        public boolean equals(Object o) {
            return o instanceof BitsKey other && Arrays.equals(bits, other.bits);
        }

        @Override
        public int hashCode() {
            return Arrays.hashCode(bits);
        }
    }

    /** A growable {@code int[]}. */
    static final class IntList {
        private int[] data = new int[8];
        private int size;

        void add(int v) {
            if (size == data.length) {
                data = Arrays.copyOf(data, size * 2);
            }
            data[size++] = v;
        }

        void addAll(int[] values) {
            for (int v : values) {
                add(v);
            }
        }

        int size() {
            return size;
        }

        int get(int i) {
            return data[i];
        }

        int pop() {
            return data[--size];
        }

        void clear() {
            size = 0;
        }

        int[] toArray() {
            return Arrays.copyOf(data, size);
        }
    }
}

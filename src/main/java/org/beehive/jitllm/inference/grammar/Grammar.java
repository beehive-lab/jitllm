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
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * A context-free grammar over Unicode characters: the intermediate form every structured-output
 * front end compiles to.
 *
 * <p>JSON schemas ({@link JsonSchemaCompiler}), regular expressions ({@link RegexCompiler}) and
 * choice lists all produce a {@code Grammar}; {@link ByteProgram} lowers it once to bytes, and the
 * matcher never sees anything else. Rules may refer to each other, and to themselves, by name, so
 * recursive structure (nested JSON, a recursive {@code $ref}) is plain recursion. The one shape
 * refused is left recursion — a rule that can reach itself without consuming a character — which a
 * top-down matcher cannot run; lowering reports it.
 *
 * @param rules the rules by name, in definition order
 * @param root the rule the whole text must match
 */
public record Grammar(Map<String, Expr> rules, String root) {

    public Grammar {
        rules = java.util.Collections.unmodifiableMap(new LinkedHashMap<>(rules));
        if (!rules.containsKey(root)) {
            throw new GrammarException("root rule '" + root + "' is not defined");
        }
    }

    /** A grammar of one rule, {@code root}. */
    public static Grammar of(Expr root) {
        return new Grammar(Map.of("root", root), "root");
    }

    /** A node of a rule's right-hand side. */
    public sealed interface Expr permits Chars, Seq, Alt, Repeat, Ref {}

    /** One character from {@code set}. */
    public record Chars(CharSet set) implements Expr {}

    /** Every item in order; no items is the empty string. */
    public record Seq(List<Expr> items) implements Expr {
        public Seq {
            items = List.copyOf(items);
        }
    }

    /** Any one of the options; no options matches nothing. */
    public record Alt(List<Expr> options) implements Expr {
        public Alt {
            options = List.copyOf(options);
        }
    }

    /**
     * {@code body} between {@code min} and {@code max} times.
     *
     * @param max the most repetitions, or {@link #UNBOUNDED}
     */
    public record Repeat(Expr body, int min, int max) implements Expr {
        public static final int UNBOUNDED = -1;

        public Repeat {
            if (min < 0 || (max != UNBOUNDED && max < min)) {
                throw new GrammarException("bad repetition {" + min + "," + max + "}");
            }
        }
    }

    /** The rule called {@code name}. */
    public record Ref(String name) implements Expr {}

    // ---- builders ----

    /** The empty string. */
    public static final Expr EMPTY = new Seq(List.of());

    public static Expr chars(CharSet set) {
        return new Chars(set);
    }

    /** Exactly {@code text}. */
    public static Expr literal(String text) {
        List<Expr> items = new ArrayList<>();
        text.codePoints().forEach(cp -> items.add(new Chars(CharSet.of(cp))));
        return items.size() == 1 ? items.get(0) : new Seq(items);
    }

    public static Expr seq(Expr... items) {
        return items.length == 1 ? items[0] : new Seq(Arrays.asList(items));
    }

    public static Expr seq(List<Expr> items) {
        return items.size() == 1 ? items.get(0) : new Seq(items);
    }

    public static Expr alt(Expr... options) {
        return options.length == 1 ? options[0] : new Alt(Arrays.asList(options));
    }

    public static Expr alt(List<Expr> options) {
        return options.size() == 1 ? options.get(0) : new Alt(options);
    }

    public static Expr optional(Expr body) {
        return new Repeat(body, 0, 1);
    }

    public static Expr star(Expr body) {
        return new Repeat(body, 0, Repeat.UNBOUNDED);
    }

    public static Expr plus(Expr body) {
        return new Repeat(body, 1, Repeat.UNBOUNDED);
    }

    public static Expr repeat(Expr body, int min, int max) {
        return new Repeat(body, min, max);
    }

    public static Expr ref(String name) {
        return new Ref(name);
    }
}

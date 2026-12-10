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
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Parses GBNF into a {@link Grammar}.
 *
 * <p>Supported notation:
 *
 * <ul>
 *   <li>{@code name ::= alternatives}; names are letters, digits, {@code -} and {@code _}
 *   <li>alternatives separated by {@code |}; sequences of elements
 *   <li>{@code "literal"} with escapes {@code \n \r \t \\ \" \' \[ \] \- \/ \xHH}, and <code>
 *       &#92;uHHHH</code>, <code>&#92;UHHHHHHHH</code>
 *   <li>{@code [a-z0-9_]}, negated {@code [^...]}, and {@code .} for any character
 *   <li>{@code ( ... )} groups; postfix {@code * + ?} and {@code {m}}, {@code {m,}}, {@code {m,n}}
 *   <li>{@code #} comments to the end of the line
 * </ul>
 *
 * <p>Newlines are plain whitespace: a rule ends where the next {@code name ::=} begins. That
 * accepts every grammar the line-oriented notation accepts, and a few layouts it does not.
 *
 * <p>Postfix operators and groups are rewritten into generated rules (named {@code name-N}), so a
 * compiled grammar contains character sets and rule references only.
 */
final class GbnfParser {

    /** An element during parsing: a character set, or a rule by name. */
    private record Elem(CharSet charSet, String rule) {}

    private final String src;
    private int pos;

    private final Map<String, List<List<Elem>>> rules = new LinkedHashMap<>();
    private final Map<String, Integer> generatedCount = new HashMap<>();

    /** The rule being defined; generated rules are named after it. */
    private String current = "g";

    GbnfParser(String src) {
        this.src = src;
    }

    Grammar parse() {
        skipSpace();
        if (atEnd()) {
            throw error("empty grammar");
        }
        while (!atEnd()) {
            String name = name();
            skipSpace();
            expect("::=");
            if (rules.containsKey(name)) {
                throw error("rule '" + name + "' is defined twice");
            }
            current = name;
            rules.put(name, null); // reserve the order
            rules.put(name, alternatives(false));
            skipSpace();
        }
        if (!rules.containsKey("root")) {
            throw new IllegalArgumentException("grammar has no 'root' rule");
        }
        return compile();
    }

    // ---- syntax ----

    private List<List<Elem>> alternatives(boolean nested) {
        List<List<Elem>> alts = new ArrayList<>();
        alts.add(sequence(nested));
        while (true) {
            skipSpace();
            if (peek() == '|') {
                pos++;
                alts.add(sequence(nested));
            } else {
                return alts;
            }
        }
    }

    private List<Elem> sequence(boolean nested) {
        List<Elem> seq = new ArrayList<>();
        while (true) {
            skipSpace();
            if (atEnd()) {
                return seq;
            }
            char c = peek();
            if (c == '|' || (c == ')' && nested)) {
                return seq;
            }
            if (c == ')') {
                throw error("unbalanced ')'");
            }
            if (!nested && startsRuleDefinition()) {
                return seq;
            }
            List<Elem> atom = atom();
            seq.addAll(postfix(atom));
        }
    }

    /** One element as a sequence: a literal is several characters until a postfix groups it. */
    private List<Elem> atom() {
        char c = peek();
        if (c == '"') {
            pos++;
            List<Elem> chars = new ArrayList<>();
            while (true) {
                if (atEnd()) {
                    throw error("unterminated string literal");
                }
                if (peek() == '"') {
                    pos++;
                    return chars;
                }
                chars.add(new Elem(CharSet.of(character()), null));
            }
        }
        if (c == '[') {
            pos++;
            return List.of(new Elem(charClass(), null));
        }
        if (c == '.') {
            pos++;
            return List.of(new Elem(CharSet.ANY, null));
        }
        if (c == '(') {
            pos++;
            List<List<Elem>> alts = alternatives(true);
            skipSpace();
            expect(")");
            String group = generatedName();
            rules.put(group, alts);
            return List.of(new Elem(null, group));
        }
        if (isNameChar(c)) {
            return List.of(new Elem(null, name()));
        }
        throw error("unexpected '" + c + "'");
    }

    private List<Elem> postfix(List<Elem> atom) {
        if (atEnd()) {
            return atom;
        }
        char c = peek();
        int min;
        int max; // -1: unbounded
        if (c == '*') {
            min = 0;
            max = -1;
            pos++;
        } else if (c == '+') {
            min = 1;
            max = -1;
            pos++;
        } else if (c == '?') {
            min = 0;
            max = 1;
            pos++;
        } else if (c == '{') {
            pos++;
            skipSpace();
            min = integer();
            skipSpace();
            if (peek() == '}') {
                max = min;
            } else {
                expect(",");
                skipSpace();
                max = peek() == '}' ? -1 : integer();
                skipSpace();
            }
            expect("}");
            if (max >= 0 && max < min) {
                throw error("repetition {" + min + "," + max + "} is backwards");
            }
        } else {
            return atom;
        }
        Elem unit = atom.size() == 1 ? atom.getFirst() : wrap(atom);
        return repeat(unit, min, max);
    }

    /** {@code unit{min,max}} as plain rules; {@code max < 0} is unbounded. */
    private List<Elem> repeat(Elem unit, int min, int max) {
        List<Elem> out = new ArrayList<>();
        for (int i = 0; i < min; i++) {
            out.add(unit);
        }
        if (max < 0) {
            // star ::= unit star | ε
            String star = generatedName();
            Elem self = new Elem(null, star);
            rules.put(star, List.of(List.of(unit, self), List.of()));
            out.add(self);
        } else if (max > min) {
            // opt_k ::= unit opt_{k-1} | ε, nested max - min deep
            Elem tail = null;
            for (int k = 0; k < max - min; k++) {
                String opt = generatedName();
                List<Elem> body = tail == null ? List.of(unit) : List.of(unit, tail);
                rules.put(opt, List.of(body, List.of()));
                tail = new Elem(null, opt);
            }
            out.add(tail);
        }
        return out;
    }

    private Elem wrap(List<Elem> seq) {
        String name = generatedName();
        rules.put(name, List.of(seq));
        return new Elem(null, name);
    }

    private CharSet charClass() {
        boolean negated = false;
        if (peek() == '^') {
            negated = true;
            pos++;
        }
        List<int[]> ranges = new ArrayList<>();
        while (true) {
            if (atEnd()) {
                throw error("unterminated character class");
            }
            if (peek() == ']') {
                pos++;
                break;
            }
            int lo = character();
            int hi = lo;
            if (!atEnd() && peek() == '-' && pos + 1 < src.length() && src.charAt(pos + 1) != ']') {
                pos++;
                hi = character();
            }
            ranges.add(new int[] {lo, hi});
        }
        CharSet set = CharSet.ofRanges(ranges, negated);
        if (set.isEmpty()) {
            throw error("character class matches nothing");
        }
        return set;
    }

    /** One possibly escaped character, as a code point. */
    private int character() {
        int c = src.codePointAt(pos);
        pos += Character.charCount(c);
        if (c != '\\') {
            return c;
        }
        if (atEnd()) {
            throw error("dangling escape");
        }
        char e = src.charAt(pos++);
        return switch (e) {
            case 'n' -> '\n';
            case 'r' -> '\r';
            case 't' -> '\t';
            case '\\', '"', '\'', '[', ']', '-', '/', '^' -> e;
            case 'x' -> hex(2);
            case 'u' -> hex(4);
            case 'U' -> hex(8);
            default -> throw error("unknown escape '\\" + e + "'");
        };
    }

    private int hex(int digits) {
        if (pos + digits > src.length()) {
            throw error("short hex escape");
        }
        try {
            int value = Integer.parseInt(src.substring(pos, pos + digits), 16);
            pos += digits;
            if (value > CharSet.MAX_CODE_POINT) {
                throw error("code point out of range");
            }
            return value;
        } catch (NumberFormatException e) {
            throw error("bad hex escape");
        }
    }

    private int integer() {
        int start = pos;
        while (!atEnd() && Character.isDigit(peek())) {
            pos++;
        }
        if (start == pos) {
            throw error("expected a number");
        }
        return Integer.parseInt(src.substring(start, pos));
    }

    private String name() {
        int start = pos;
        while (!atEnd() && isNameChar(peek())) {
            pos++;
        }
        if (start == pos) {
            throw error("expected a rule name");
        }
        return src.substring(start, pos);
    }

    private boolean startsRuleDefinition() {
        int p = pos;
        while (p < src.length() && isNameChar(src.charAt(p))) {
            p++;
        }
        if (p == pos) {
            return false;
        }
        while (p < src.length() && (src.charAt(p) == ' ' || src.charAt(p) == '\t')) {
            p++;
        }
        return src.startsWith("::=", p);
    }

    private static boolean isNameChar(char c) {
        return (c >= 'a' && c <= 'z')
                || (c >= 'A' && c <= 'Z')
                || (c >= '0' && c <= '9')
                || c == '-'
                || c == '_';
    }

    private void skipSpace() {
        while (!atEnd()) {
            char c = peek();
            if (c == '#') {
                while (!atEnd() && peek() != '\n') {
                    pos++;
                }
            } else if (Character.isWhitespace(c)) {
                pos++;
            } else {
                return;
            }
        }
    }

    private void expect(String token) {
        if (!src.startsWith(token, pos)) {
            throw error("expected '" + token + "'");
        }
        pos += token.length();
    }

    private boolean atEnd() {
        return pos >= src.length();
    }

    private char peek() {
        return atEnd() ? '\0' : src.charAt(pos);
    }

    private String generatedName() {
        int n = generatedCount.merge(current, 1, Integer::sum);
        String name = current + "-" + n;
        while (rules.containsKey(name)) {
            n = generatedCount.merge(current, 1, Integer::sum);
            name = current + "-" + n;
        }
        return name;
    }

    private IllegalArgumentException error(String message) {
        int line = 1;
        int column = 1;
        for (int i = 0; i < Math.min(pos, src.length()); i++) {
            if (src.charAt(i) == '\n') {
                line++;
                column = 1;
            } else {
                column++;
            }
        }
        return new IllegalArgumentException(
                "grammar: " + message + " at line " + line + ", column " + column);
    }

    // ---- compilation ----

    private Grammar compile() {
        String[] names = rules.keySet().toArray(String[]::new);
        Map<String, Integer> index = new HashMap<>();
        for (int i = 0; i < names.length; i++) {
            index.put(names[i], i);
        }
        List<CharSet> charSets = new ArrayList<>();
        Map<CharSet, Integer> charSetIndex = new HashMap<>();
        List<int[]> alternatives = new ArrayList<>();
        int[] ruleStart = new int[names.length + 1];
        for (int r = 0; r < names.length; r++) {
            ruleStart[r] = alternatives.size();
            for (List<Elem> alt : rules.get(names[r])) {
                int[] elements = new int[alt.size()];
                for (int i = 0; i < alt.size(); i++) {
                    Elem e = alt.get(i);
                    if (e.charSet() != null) {
                        elements[i] =
                                charSetIndex.computeIfAbsent(
                                        e.charSet(),
                                        cs -> {
                                            charSets.add(cs);
                                            return charSets.size() - 1;
                                        });
                    } else {
                        Integer ref = index.get(e.rule());
                        if (ref == null) {
                            throw new IllegalArgumentException(
                                    "grammar: rule '"
                                            + e.rule()
                                            + "' is used in '"
                                            + names[r]
                                            + "' but never defined");
                        }
                        elements[i] = -ref - 1;
                    }
                }
                alternatives.add(elements);
            }
        }
        ruleStart[names.length] = alternatives.size();
        return new Grammar(charSets, alternatives, ruleStart, names, index.get("root"), src);
    }
}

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
import java.util.List;
import org.beehive.jitllm.inference.grammar.Grammar.Expr;

/**
 * Compiles a regular expression to a {@link Grammar} that matches the whole output.
 *
 * <p>The supported subset is what structured output is used for in practice (vLLM's {@code
 * guided_regex}, JSON Schema {@code pattern}):
 *
 * <ul>
 *   <li>literals, {@code .} (any character but newline), concatenation, {@code |};
 *   <li>groups {@code (...)}, {@code (?:...)}, {@code (?<name>...)}, {@code (?P<name>...)} — all
 *       just grouping;
 *   <li>quantifiers {@code * + ? {n} {n,} {n,m}}; a lazy ({@code ?}) or possessive ({@code +})
 *       suffix is accepted and ignored, since only the set of matched strings matters;
 *   <li>classes {@code [...]}, {@code [^...]} with ranges and the escapes below;
 *   <li>escapes {@code \d \D \w \W \s \S \n \r \t \f \v \0 \xHH \}{@code uHHHH \}{@code u{H...}},
 *       and any escaped punctuation;
 *   <li>{@code ^} at the very start and {@code $} at the very end, which change nothing because the
 *       match is always of the whole output.
 * </ul>
 *
 * <p>Anything else — backreferences, lookaround, word boundaries, inline flags, Unicode property
 * classes, anchors in the middle — is refused with a {@link GrammarException} rather than
 * approximated.
 */
public final class RegexCompiler {

    private final String p;
    private int i;

    private RegexCompiler(String pattern) {
        this.p = pattern;
    }

    /** A grammar whose language is exactly the strings {@code pattern} fully matches. */
    public static Grammar compile(String pattern) {
        return Grammar.of(parse(pattern).expr());
    }

    /**
     * The parsed pattern, and whether it was anchored at either end (JSON Schema's {@code pattern}
     * searches, so an unanchored side matches anything there).
     */
    record Parsed(Expr expr, boolean anchoredStart, boolean anchoredEnd) {}

    static Parsed parse(String pattern) {
        String body = pattern;
        boolean start = body.startsWith("^");
        if (start) {
            body = body.substring(1);
        }
        boolean end = body.endsWith("$") && !escapedAt(body, body.length() - 1);
        if (end) {
            body = body.substring(0, body.length() - 1);
        }
        RegexCompiler c = new RegexCompiler(body);
        Expr e = c.alternation();
        if (c.i != body.length()) {
            throw c.error("unbalanced ')'");
        }
        return new Parsed(e, start, end);
    }

    private static boolean escapedAt(String s, int index) {
        int backslashes = 0;
        for (int k = index - 1; k >= 0 && s.charAt(k) == '\\'; k--) {
            backslashes++;
        }
        return backslashes % 2 == 1;
    }

    private Expr alternation() {
        List<Expr> options = new ArrayList<>();
        options.add(concatenation());
        while (i < p.length() && p.charAt(i) == '|') {
            i++;
            options.add(concatenation());
        }
        return Grammar.alt(options);
    }

    private Expr concatenation() {
        List<Expr> items = new ArrayList<>();
        while (i < p.length() && p.charAt(i) != '|' && p.charAt(i) != ')') {
            items.add(quantified());
        }
        return Grammar.seq(items);
    }

    private Expr quantified() {
        Expr atom = atom();
        while (i < p.length()) {
            char c = p.charAt(i);
            int min;
            int max;
            if (c == '*') {
                min = 0;
                max = Grammar.Repeat.UNBOUNDED;
                i++;
            } else if (c == '+') {
                min = 1;
                max = Grammar.Repeat.UNBOUNDED;
                i++;
            } else if (c == '?') {
                min = 0;
                max = 1;
                i++;
            } else if (c == '{' && isCounted()) {
                i++;
                min = integer();
                max = min;
                if (p.charAt(i) == ',') {
                    i++;
                    max = p.charAt(i) == '}' ? Grammar.Repeat.UNBOUNDED : integer();
                }
                i++; // '}'
                if (max != Grammar.Repeat.UNBOUNDED && max < min) {
                    throw error("bad repetition {" + min + "," + max + "}");
                }
            } else {
                break;
            }
            if (i < p.length() && (p.charAt(i) == '?' || p.charAt(i) == '+')) {
                i++; // lazy or possessive: same language
            }
            atom = Grammar.repeat(atom, min, max);
        }
        return atom;
    }

    /** Whether a {@code {} at i starts {n}, {n,} or {n,m}. */
    private boolean isCounted() {
        int k = i + 1;
        int digits = 0;
        while (k < p.length() && Character.isDigit(p.charAt(k))) {
            k++;
            digits++;
        }
        if (digits == 0 || k >= p.length()) {
            return false;
        }
        if (p.charAt(k) == '}') {
            return true;
        }
        if (p.charAt(k) != ',') {
            return false;
        }
        k++;
        while (k < p.length() && Character.isDigit(p.charAt(k))) {
            k++;
        }
        return k < p.length() && p.charAt(k) == '}';
    }

    private int integer() {
        int start = i;
        while (Character.isDigit(p.charAt(i))) {
            i++;
        }
        try {
            return Integer.parseInt(p.substring(start, i));
        } catch (NumberFormatException e) {
            throw error("repetition count too large");
        }
    }

    private Expr atom() {
        char c = p.charAt(i);
        switch (c) {
            case '(':
                return group();
            case '[':
                return Grammar.chars(charClass());
            case '.':
                i++;
                return Grammar.chars(CharSet.of('\n').complement());
            case '\\':
                i++;
                return Grammar.chars(escape(false));
            case '*', '+', '?':
                throw error("nothing to repeat");
            case '^', '$':
                throw error("anchors are supported only at the start and end of the pattern");
            default:
                int cp = p.codePointAt(i);
                i += Character.charCount(cp);
                return Grammar.chars(CharSet.of(cp));
        }
    }

    private Expr group() {
        i++; // '('
        if (p.startsWith("?", i)) {
            if (p.startsWith("?:", i)) {
                i += 2;
            } else if (p.startsWith("?P<", i)
                    || (p.startsWith("?<", i)
                            && !p.startsWith("?<=", i)
                            && !p.startsWith("?<!", i))) {
                int close = p.indexOf('>', i);
                if (close < 0) {
                    throw error("unterminated group name");
                }
                i = close + 1;
            } else {
                throw error("lookaround, inline flags and other (? groups are not supported");
            }
        }
        Expr inner = alternation();
        if (i >= p.length() || p.charAt(i) != ')') {
            throw error("missing ')'");
        }
        i++;
        return inner;
    }

    private CharSet charClass() {
        i++; // '['
        boolean negate = false;
        if (i < p.length() && p.charAt(i) == '^') {
            negate = true;
            i++;
        }
        CharSet set = CharSet.EMPTY;
        boolean first = true;
        while (true) {
            if (i >= p.length()) {
                throw error("unterminated character class");
            }
            char c = p.charAt(i);
            if (c == ']' && !first) {
                i++;
                break;
            }
            first = false;
            CharSet lo;
            if (c == '\\') {
                i++;
                lo = escape(true);
            } else {
                int cp = p.codePointAt(i);
                i += Character.charCount(cp);
                lo = CharSet.of(cp);
            }
            if (lo.single() >= 0
                    && i + 1 < p.length()
                    && p.charAt(i) == '-'
                    && p.charAt(i + 1) != ']') {
                i++;
                CharSet hi;
                if (p.charAt(i) == '\\') {
                    i++;
                    hi = escape(true);
                } else {
                    int cp = p.codePointAt(i);
                    i += Character.charCount(cp);
                    hi = CharSet.of(cp);
                }
                if (hi.single() < 0 || hi.single() < lo.single()) {
                    throw error("bad range in character class");
                }
                set = set.union(CharSet.range(lo.single(), hi.single()));
            } else {
                set = set.union(lo);
            }
        }
        return negate ? set.complement() : set;
    }

    private static final CharSet DIGIT = CharSet.range('0', '9');
    private static final CharSet WORD =
            CharSet.range('a', 'z')
                    .union(CharSet.range('A', 'Z'))
                    .union(DIGIT)
                    .union(CharSet.of('_'));
    private static final CharSet SPACE = CharSet.of(" \t\n\r\f\u000B");

    /** The set an escape stands for; {@code i} is just past the backslash. */
    private CharSet escape(boolean inClass) {
        if (i >= p.length()) {
            throw error("trailing backslash");
        }
        char c = p.charAt(i++);
        switch (c) {
            case 'd':
                return DIGIT;
            case 'D':
                return DIGIT.complement();
            case 'w':
                return WORD;
            case 'W':
                return WORD.complement();
            case 's':
                return SPACE;
            case 'S':
                return SPACE.complement();
            case 'n':
                return CharSet.of('\n');
            case 'r':
                return CharSet.of('\r');
            case 't':
                return CharSet.of('\t');
            case 'f':
                return CharSet.of('\f');
            case 'v':
                return CharSet.of(0x0B);
            case '0':
                return CharSet.of(0);
            case 'x':
                return CharSet.of(hex(2));
            case 'u':
                if (i < p.length() && p.charAt(i) == '{') {
                    int close = p.indexOf('}', i);
                    if (close < 0) {
                        throw error("unterminated \\u{");
                    }
                    int cp = parseHex(p.substring(i + 1, close));
                    i = close + 1;
                    return CharSet.of(cp);
                }
                return CharSet.of(hex(4));
            case 'b':
                if (inClass) {
                    return CharSet.of('\b');
                }
                throw error("word boundaries are not supported");
            default:
                if (Character.isLetterOrDigit(c)) {
                    throw error("unsupported escape \\" + c);
                }
                return CharSet.of(c);
        }
    }

    private int hex(int digits) {
        if (i + digits > p.length()) {
            throw error("short hex escape");
        }
        int v = parseHex(p.substring(i, i + digits));
        i += digits;
        return v;
    }

    private int parseHex(String h) {
        try {
            int v = Integer.parseInt(h, 16);
            if (v > CharSet.MAX) {
                throw error("code point out of range");
            }
            return v;
        } catch (NumberFormatException e) {
            throw error("bad hex escape");
        }
    }

    private GrammarException error(String message) {
        return new GrammarException("regex /" + p + "/ at " + i + ": " + message);
    }
}

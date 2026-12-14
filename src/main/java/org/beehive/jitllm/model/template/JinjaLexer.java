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
package org.beehive.jitllm.model.template;

import java.util.ArrayList;
import java.util.List;

/**
 * Splits a template into text and tags, applying Jinja's whitespace control, then tokenizes the
 * inside of each tag.
 *
 * <p>Whitespace follows the settings chat templates are rendered with ({@code trim_blocks} and
 * {@code lstrip_blocks} on): a block or comment tag alone on its line takes that line's leading
 * spaces and tabs with it, and the first newline after it; {@code -} on either side of any tag
 * strips all whitespace on that side; {@code +} turns the block settings off for that side.
 */
final class JinjaLexer {

    enum TagKind {
        OUTPUT,
        BLOCK,
        COMMENT
    }

    /** A piece of the template: literal text, or a tag with its inside unparsed. */
    record Segment(String text, TagKind kind, String inside, int line) {
        boolean isText() {
            return kind == null;
        }
    }

    enum Kind {
        NAME,
        STRING,
        INT,
        FLOAT,
        OP,
        END
    }

    record Token(Kind kind, String text, Object value) {
        boolean is(String op) {
            return (kind == Kind.OP || kind == Kind.NAME) && text.equals(op);
        }
    }

    private JinjaLexer() {}

    static List<Segment> segments(String src) {
        List<Segment> out = new ArrayList<>();
        StringBuilder text = new StringBuilder();
        boolean stripNextAll = false;
        boolean trimNextNewline = false;
        int i = 0;
        int n = src.length();
        while (i < n) {
            int open = nextOpen(src, i);
            String chunk = src.substring(i, open < 0 ? n : open);
            if (stripNextAll) {
                chunk = stripLeading(chunk);
            } else if (trimNextNewline) {
                if (chunk.startsWith("\r\n")) {
                    chunk = chunk.substring(2);
                } else if (chunk.startsWith("\n")) {
                    chunk = chunk.substring(1);
                }
            }
            stripNextAll = false;
            trimNextNewline = false;
            text.append(chunk);
            if (open < 0) {
                break;
            }
            char type = src.charAt(open + 1);
            TagKind kind =
                    type == '{' ? TagKind.OUTPUT : type == '%' ? TagKind.BLOCK : TagKind.COMMENT;
            int p = open + 2;
            boolean stripBefore = false;
            boolean noLstrip = false;
            if (p < n && src.charAt(p) == '-') {
                stripBefore = true;
                p++;
            } else if (p < n && src.charAt(p) == '+') {
                noLstrip = true;
                p++;
            }
            String closer = kind == TagKind.OUTPUT ? "}}" : kind == TagKind.BLOCK ? "%}" : "#}";
            int close = findClose(src, p, closer, kind != TagKind.COMMENT);
            if (close < 0) {
                throw new TemplateException(
                        "unterminated tag at line " + lineOf(src, open), lineOf(src, open));
            }
            int insideEnd = close;
            boolean stripAfter = false;
            boolean noTrim = false;
            if (insideEnd > p && src.charAt(insideEnd - 1) == '-') {
                stripAfter = true;
                insideEnd--;
            } else if (insideEnd > p && src.charAt(insideEnd - 1) == '+') {
                noTrim = true;
                insideEnd--;
            }
            if (stripBefore) {
                stripTrailing(text);
            } else if (kind != TagKind.OUTPUT && !noLstrip) {
                lstripLine(text, src, open);
            }
            if (!text.isEmpty()) {
                out.add(new Segment(text.toString(), null, null, 0));
                text.setLength(0);
            }
            if (kind != TagKind.COMMENT) {
                out.add(new Segment(null, kind, src.substring(p, insideEnd), lineOf(src, open)));
            }
            if (stripAfter) {
                stripNextAll = true;
            } else if (kind != TagKind.OUTPUT && !noTrim) {
                trimNextNewline = true;
            }
            i = close + 2;
        }
        if (!text.isEmpty()) {
            out.add(new Segment(text.toString(), null, null, 0));
        }
        return out;
    }

    private static int nextOpen(String src, int from) {
        int i = from;
        while (true) {
            int brace = src.indexOf('{', i);
            if (brace < 0 || brace + 1 >= src.length()) {
                return -1;
            }
            char c = src.charAt(brace + 1);
            if (c == '{' || c == '%' || c == '#') {
                return brace;
            }
            i = brace + 1;
        }
    }

    /** The closer's index, skipping quoted strings inside expressions. */
    private static int findClose(String src, int from, String closer, boolean skipStrings) {
        int i = from;
        while (i < src.length()) {
            char c = src.charAt(i);
            if (skipStrings && (c == '"' || c == '\'')) {
                int j = i + 1;
                while (j < src.length() && src.charAt(j) != c) {
                    if (src.charAt(j) == '\\') {
                        j++;
                    }
                    j++;
                }
                i = j + 1;
                continue;
            }
            if (src.startsWith(closer, i)) {
                return i;
            }
            i++;
        }
        return -1;
    }

    private static String stripLeading(String s) {
        int k = 0;
        while (k < s.length() && Character.isWhitespace(s.charAt(k))) {
            k++;
        }
        return s.substring(k);
    }

    private static void stripTrailing(StringBuilder text) {
        int k = text.length();
        while (k > 0 && Character.isWhitespace(text.charAt(k - 1))) {
            k--;
        }
        text.setLength(k);
    }

    /**
     * Removes the spaces and tabs before a block tag when, in the source, nothing else precedes it
     * on its line. Judged on the source, as Jinja does, so a tag indented under another tag is
     * stripped even though the text before it has already lost its newline.
     */
    private static void lstripLine(StringBuilder text, String src, int open) {
        int q = open;
        while (q > 0 && (src.charAt(q - 1) == ' ' || src.charAt(q - 1) == '\t')) {
            q--;
        }
        if (q > 0 && src.charAt(q - 1) != '\n') {
            return;
        }
        int remove = open - q;
        int k = text.length();
        while (remove > 0 && k > 0 && (text.charAt(k - 1) == ' ' || text.charAt(k - 1) == '\t')) {
            k--;
            remove--;
        }
        text.setLength(k);
    }

    private static int lineOf(String src, int index) {
        int line = 1;
        for (int i = 0; i < index && i < src.length(); i++) {
            if (src.charAt(i) == '\n') {
                line++;
            }
        }
        return line;
    }

    // ---- expressions ----

    private static final String[] OPS = {
        "//", "**", "==", "!=", "<=", ">=", "(", ")", "[", "]", "{", "}", ",", ".", ":", "|", "~",
        "+", "-", "*", "/", "%", "<", ">", "="
    };

    static List<Token> tokens(String s, int line) {
        List<Token> out = new ArrayList<>();
        int i = 0;
        int n = s.length();
        while (i < n) {
            char c = s.charAt(i);
            if (Character.isWhitespace(c)) {
                i++;
                continue;
            }
            if (Character.isLetter(c) || c == '_') {
                int j = i;
                while (j < n && (Character.isLetterOrDigit(s.charAt(j)) || s.charAt(j) == '_')) {
                    j++;
                }
                out.add(new Token(Kind.NAME, s.substring(i, j), null));
                i = j;
                continue;
            }
            if (Character.isDigit(c)) {
                int j = i;
                boolean isFloat = false;
                while (j < n && (Character.isDigit(s.charAt(j)) || s.charAt(j) == '_')) {
                    j++;
                }
                if (j + 1 < n && s.charAt(j) == '.' && Character.isDigit(s.charAt(j + 1))) {
                    isFloat = true;
                    j++;
                    while (j < n && Character.isDigit(s.charAt(j))) {
                        j++;
                    }
                }
                if (j < n && (s.charAt(j) == 'e' || s.charAt(j) == 'E')) {
                    isFloat = true;
                    j++;
                    if (j < n && (s.charAt(j) == '+' || s.charAt(j) == '-')) {
                        j++;
                    }
                    while (j < n && Character.isDigit(s.charAt(j))) {
                        j++;
                    }
                }
                String num = s.substring(i, j).replace("_", "");
                out.add(
                        isFloat
                                ? new Token(Kind.FLOAT, num, Double.parseDouble(num))
                                : new Token(Kind.INT, num, Long.parseLong(num)));
                i = j;
                continue;
            }
            if (c == '"' || c == '\'') {
                StringBuilder sb = new StringBuilder();
                int j = i + 1;
                while (j < n && s.charAt(j) != c) {
                    char d = s.charAt(j);
                    if (d == '\\' && j + 1 < n) {
                        char e = s.charAt(++j);
                        switch (e) {
                            case 'n' -> sb.append('\n');
                            case 't' -> sb.append('\t');
                            case 'r' -> sb.append('\r');
                            case '\\' -> sb.append('\\');
                            case '\'' -> sb.append('\'');
                            case '"' -> sb.append('"');
                            case '0' -> sb.append('\0');
                            case 'u' -> {
                                sb.append((char) Integer.parseInt(s.substring(j + 1, j + 5), 16));
                                j += 4;
                            }
                            case 'x' -> {
                                sb.append((char) Integer.parseInt(s.substring(j + 1, j + 3), 16));
                                j += 2;
                            }
                            default -> sb.append('\\').append(e);
                        }
                        j++;
                        continue;
                    }
                    sb.append(d);
                    j++;
                }
                if (j >= n) {
                    throw new TemplateException("unterminated string at line " + line, line);
                }
                out.add(new Token(Kind.STRING, s.substring(i, j + 1), sb.toString()));
                i = j + 1;
                continue;
            }
            boolean matched = false;
            for (String op : OPS) {
                if (s.startsWith(op, i)) {
                    out.add(new Token(Kind.OP, op, null));
                    i += op.length();
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                throw new TemplateException(
                        "unexpected character '" + c + "' at line " + line, line);
            }
        }
        out.add(new Token(Kind.END, "", null));
        return out;
    }
}

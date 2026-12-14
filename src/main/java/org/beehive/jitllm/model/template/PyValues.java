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

import java.math.BigDecimal;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Python value semantics for the renderer: truthiness, {@code str()}, {@code repr()}, equality,
 * ordering, and {@code json.dumps}, because chat templates are written against Jinja2 running on
 * Python and their output depends on those details.
 *
 * <p>Values: {@code String}, {@code Long} (int), {@code Double} (float), {@code Boolean}, {@code
 * null} (None), {@link #UNDEFINED}, {@code List<Object>}, {@code Map<String, Object>} (insertion
 * ordered), {@link Namespace}, and callables.
 */
final class PyValues {

    private PyValues() {}

    /** Jinja's undefined: falsy, prints as nothing, any attribute of it is undefined too. */
    static final Object UNDEFINED =
            new Object() {
                @Override
                public String toString() {
                    return "Undefined";
                }
            };

    /** {@code namespace(...)}: the one mutable object templates use to carry state out of loops. */
    static final class Namespace {
        final Map<String, Object> values = new LinkedHashMap<>();
    }

    static boolean truthy(Object v) {
        if (v == null || v == UNDEFINED) {
            return false;
        }
        if (v instanceof Boolean b) {
            return b;
        }
        if (v instanceof Long l) {
            return l != 0;
        }
        if (v instanceof Double d) {
            return d != 0.0;
        }
        if (v instanceof String s) {
            return !s.isEmpty();
        }
        if (v instanceof List<?> l) {
            return !l.isEmpty();
        }
        if (v instanceof Map<?, ?> m) {
            return !m.isEmpty();
        }
        return true;
    }

    /** {@code str(v)}, as {@code {{ v }}} prints it (undefined prints as nothing). */
    static String str(Object v) {
        if (v == UNDEFINED) {
            return "";
        }
        if (v instanceof String s) {
            return s;
        }
        return repr(v);
    }

    static String repr(Object v) {
        if (v == null) {
            return "None";
        }
        if (v == UNDEFINED) {
            return "";
        }
        if (v instanceof Boolean b) {
            return b ? "True" : "False";
        }
        if (v instanceof Long l) {
            return l.toString();
        }
        if (v instanceof Double d) {
            return floatRepr(d);
        }
        if (v instanceof String s) {
            return stringRepr(s);
        }
        if (v instanceof List<?> list) {
            StringBuilder sb = new StringBuilder("[");
            for (int i = 0; i < list.size(); i++) {
                if (i > 0) {
                    sb.append(", ");
                }
                sb.append(repr(list.get(i)));
            }
            return sb.append(']').toString();
        }
        if (v instanceof Map<?, ?> map) {
            StringBuilder sb = new StringBuilder("{");
            boolean first = true;
            for (Map.Entry<?, ?> e : map.entrySet()) {
                if (!first) {
                    sb.append(", ");
                }
                first = false;
                sb.append(repr(e.getKey())).append(": ").append(repr(e.getValue()));
            }
            return sb.append('}').toString();
        }
        if (v instanceof Namespace) {
            return "<Namespace>";
        }
        return String.valueOf(v);
    }

    /** Python's shortest round-trip float repr. */
    static String floatRepr(double d) {
        if (Double.isNaN(d)) {
            return "nan";
        }
        if (Double.isInfinite(d)) {
            return d > 0 ? "inf" : "-inf";
        }
        if (d == Math.rint(d) && Math.abs(d) < 1e16) {
            return new BigDecimal(d).toPlainString() + ".0";
        }
        String s = Double.toString(d);
        if (s.contains("E")) {
            // Java "1.0E-5" -> Python "1e-05"
            String[] parts = s.split("E");
            String mantissa =
                    parts[0].endsWith(".0")
                            ? parts[0].substring(0, parts[0].length() - 2)
                            : parts[0];
            int exp = Integer.parseInt(parts[1]);
            if (exp >= -4 && exp < 16) {
                return new BigDecimal(s).stripTrailingZeros().toPlainString();
            }
            return mantissa + "e" + (exp < 0 ? "-" : "+") + String.format("%02d", Math.abs(exp));
        }
        return s;
    }

    private static String stringRepr(String s) {
        char quote = s.contains("'") && !s.contains("\"") ? '"' : '\'';
        StringBuilder sb = new StringBuilder().append(quote);
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '\\' -> sb.append("\\\\");
                case '\n' -> sb.append("\\n");
                case '\r' -> sb.append("\\r");
                case '\t' -> sb.append("\\t");
                default -> {
                    if (c == quote) {
                        sb.append('\\').append(c);
                    } else if (c < 0x20 || c == 0x7f) {
                        sb.append(String.format("\\x%02x", (int) c));
                    } else {
                        sb.append(c);
                    }
                }
            }
        }
        return sb.append(quote).toString();
    }

    static boolean isNumber(Object v) {
        return v instanceof Long || v instanceof Double;
    }

    static double toDouble(Object v) {
        if (v instanceof Long l) {
            return l;
        }
        if (v instanceof Double d) {
            return d;
        }
        if (v instanceof Boolean b) {
            return b ? 1 : 0;
        }
        throw new TemplateException("not a number: " + repr(v), 0);
    }

    static boolean equal(Object a, Object b) {
        if (a == b) {
            return true;
        }
        if (a == UNDEFINED || b == UNDEFINED || a == null || b == null) {
            return false;
        }
        if ((isNumber(a) || a instanceof Boolean) && (isNumber(b) || b instanceof Boolean)) {
            return toDouble(a) == toDouble(b);
        }
        if (a instanceof List<?> x && b instanceof List<?> y) {
            if (x.size() != y.size()) {
                return false;
            }
            for (int i = 0; i < x.size(); i++) {
                if (!equal(x.get(i), y.get(i))) {
                    return false;
                }
            }
            return true;
        }
        return Objects.equals(a, b);
    }

    static int compare(Object a, Object b) {
        if (isNumber(a) && isNumber(b)) {
            return Double.compare(toDouble(a), toDouble(b));
        }
        if (a instanceof String x && b instanceof String y) {
            return x.compareTo(y);
        }
        throw new TemplateException("cannot compare " + repr(a) + " and " + repr(b), 0);
    }

    /** {@code json.dumps(v, ensure_ascii=False, indent=indent, separators=..., sort_keys=...)}. */
    static String toJson(
            Object v, Integer indent, String itemSeparator, String keySeparator, boolean sortKeys) {
        StringBuilder sb = new StringBuilder();
        String item = itemSeparator != null ? itemSeparator : indent != null ? "," : ", ";
        String key = keySeparator != null ? keySeparator : ": ";
        writeJson(sb, v, indent, item, key, sortKeys, 0);
        return sb.toString();
    }

    private static void writeJson(
            StringBuilder sb,
            Object v,
            Integer indent,
            String item,
            String key,
            boolean sort,
            int depth) {
        if (v == null) {
            sb.append("null");
        } else if (v == UNDEFINED) {
            throw new TemplateException("tojson of an undefined value", 0);
        } else if (v instanceof Boolean b) {
            sb.append(b ? "true" : "false");
        } else if (v instanceof Long l) {
            sb.append(l);
        } else if (v instanceof Double d) {
            sb.append(
                    Double.isNaN(d)
                            ? "NaN"
                            : Double.isInfinite(d)
                                    ? (d > 0 ? "Infinity" : "-Infinity")
                                    : floatRepr(d));
        } else if (v instanceof String s) {
            jsonString(sb, s);
        } else if (v instanceof List<?> list) {
            if (list.isEmpty()) {
                sb.append("[]");
                return;
            }
            sb.append('[');
            for (int i = 0; i < list.size(); i++) {
                if (i > 0) {
                    sb.append(item);
                }
                newline(sb, indent, depth + 1);
                writeJson(sb, list.get(i), indent, item, key, sort, depth + 1);
            }
            newline(sb, indent, depth);
            sb.append(']');
        } else if (v instanceof Map<?, ?> || v instanceof Namespace) {
            Map<?, ?> map = v instanceof Namespace ns ? ns.values : (Map<?, ?>) v;
            if (map.isEmpty()) {
                sb.append("{}");
                return;
            }
            List<Map.Entry<?, ?>> entries = new ArrayList<>(map.entrySet());
            if (sort) {
                entries.sort(
                        (x, y) -> String.valueOf(x.getKey()).compareTo(String.valueOf(y.getKey())));
            }
            sb.append('{');
            for (int i = 0; i < entries.size(); i++) {
                if (i > 0) {
                    sb.append(item);
                }
                newline(sb, indent, depth + 1);
                jsonString(sb, String.valueOf(entries.get(i).getKey()));
                sb.append(key);
                writeJson(sb, entries.get(i).getValue(), indent, item, key, sort, depth + 1);
            }
            newline(sb, indent, depth);
            sb.append('}');
        } else {
            throw new TemplateException("cannot serialise " + repr(v) + " to JSON", 0);
        }
    }

    private static void newline(StringBuilder sb, Integer indent, int depth) {
        if (indent != null) {
            sb.append('\n');
            sb.append(" ".repeat(indent * depth));
        }
    }

    private static void jsonString(StringBuilder sb, String s) {
        sb.append('"');
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '"' -> sb.append("\\\"");
                case '\\' -> sb.append("\\\\");
                case '\n' -> sb.append("\\n");
                case '\r' -> sb.append("\\r");
                case '\t' -> sb.append("\\t");
                case '\b' -> sb.append("\\b");
                case '\f' -> sb.append("\\f");
                default -> {
                    if (c < 0x20) {
                        sb.append(String.format("\\u%04x", (int) c));
                    } else {
                        sb.append(c);
                    }
                }
            }
        }
        sb.append('"');
    }

    /** Parses JSON into template values: objects keep their order, integers are ints. */
    static Object parseJson(String text) {
        int[] at = {0};
        Object v = readJson(text, at);
        skipWs(text, at);
        if (at[0] != text.length()) {
            throw new IllegalArgumentException("trailing characters in JSON at " + at[0]);
        }
        return v;
    }

    private static void skipWs(String s, int[] at) {
        while (at[0] < s.length() && Character.isWhitespace(s.charAt(at[0]))) {
            at[0]++;
        }
    }

    private static Object readJson(String s, int[] at) {
        skipWs(s, at);
        if (at[0] >= s.length()) {
            throw new IllegalArgumentException("unexpected end of JSON");
        }
        char c = s.charAt(at[0]);
        if (c == '{') {
            at[0]++;
            Map<String, Object> m = new LinkedHashMap<>();
            skipWs(s, at);
            if (s.charAt(at[0]) == '}') {
                at[0]++;
                return m;
            }
            while (true) {
                skipWs(s, at);
                String k = (String) readJson(s, at);
                skipWs(s, at);
                expect(s, at, ':');
                m.put(k, readJson(s, at));
                skipWs(s, at);
                if (s.charAt(at[0]) == ',') {
                    at[0]++;
                } else {
                    expect(s, at, '}');
                    return m;
                }
            }
        }
        if (c == '[') {
            at[0]++;
            List<Object> l = new ArrayList<>();
            skipWs(s, at);
            if (s.charAt(at[0]) == ']') {
                at[0]++;
                return l;
            }
            while (true) {
                l.add(readJson(s, at));
                skipWs(s, at);
                if (s.charAt(at[0]) == ',') {
                    at[0]++;
                } else {
                    expect(s, at, ']');
                    return l;
                }
            }
        }
        if (c == '"') {
            StringBuilder sb = new StringBuilder();
            at[0]++;
            while (true) {
                char d = s.charAt(at[0]++);
                if (d == '"') {
                    return sb.toString();
                }
                if (d == '\\') {
                    char e = s.charAt(at[0]++);
                    switch (e) {
                        case 'n' -> sb.append('\n');
                        case 't' -> sb.append('\t');
                        case 'r' -> sb.append('\r');
                        case 'b' -> sb.append('\b');
                        case 'f' -> sb.append('\f');
                        case 'u' -> {
                            sb.append((char) Integer.parseInt(s.substring(at[0], at[0] + 4), 16));
                            at[0] += 4;
                        }
                        default -> sb.append(e);
                    }
                } else {
                    sb.append(d);
                }
            }
        }
        if (s.startsWith("true", at[0])) {
            at[0] += 4;
            return Boolean.TRUE;
        }
        if (s.startsWith("false", at[0])) {
            at[0] += 5;
            return Boolean.FALSE;
        }
        if (s.startsWith("null", at[0])) {
            at[0] += 4;
            return null;
        }
        int start = at[0];
        while (at[0] < s.length() && "+-0123456789.eE".indexOf(s.charAt(at[0])) >= 0) {
            at[0]++;
        }
        String num = s.substring(start, at[0]);
        if (num.isEmpty()) {
            throw new IllegalArgumentException("unexpected '" + c + "' in JSON");
        }
        if (num.contains(".") || num.contains("e") || num.contains("E")) {
            return Double.parseDouble(num);
        }
        return Long.parseLong(num);
    }

    private static void expect(String s, int[] at, char c) {
        if (at[0] >= s.length() || s.charAt(at[0]) != c) {
            throw new IllegalArgumentException("expected '" + c + "' in JSON at " + at[0]);
        }
        at[0]++;
    }
}

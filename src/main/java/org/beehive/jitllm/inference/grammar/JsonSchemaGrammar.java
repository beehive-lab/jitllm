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
import java.util.Set;

/**
 * Converts a JSON Schema into GBNF whose sentences are exactly the JSON documents the schema
 * accepts, within the subset below.
 *
 * <h2>Enforced</h2>
 *
 * <ul>
 *   <li>{@code type} (one or a list): object, array, string, number, integer, boolean, null
 *   <li>{@code properties}, {@code required}; {@code additionalProperties: false} or absent with
 *       properties means no other keys; absent without properties means any keys
 *   <li>{@code items}, {@code minItems}, {@code maxItems}
 *   <li>{@code minLength}, {@code maxLength}; {@code format}: date, time, date-time, uuid
 *   <li>{@code enum}, {@code const}, {@code anyOf}, {@code oneOf} (as anyOf)
 *   <li>{@code $ref} to {@code #/$defs/...} or {@code #/definitions/...}, recursion included
 * </ul>
 *
 * <p>Annotations ({@code title}, {@code description}, {@code default}, {@code examples}, ...) are
 * ignored. <b>Anything else is refused</b> with an {@link IllegalArgumentException} naming the
 * keyword: {@code pattern}, numeric bounds, {@code allOf}, {@code uniqueItems}, {@code not},
 * conditional schemas, schema-valued {@code additionalProperties} next to {@code properties}, and
 * so on. A constraint that is accepted but not enforced would let invalid output through while the
 * caller believes it cannot happen.
 *
 * <p>Object keys are generated in the order the schema lists them. Between tokens the output may
 * have one space, or a newline and up to 20 spaces or tabs of indentation: enough for compact and
 * pretty-printed JSON, too little for a model to spend its budget on whitespace.
 */
final class JsonSchemaGrammar {

    private static final Set<String> ANNOTATIONS =
            Set.of(
                    "$schema",
                    "$id",
                    "$comment",
                    "$defs",
                    "definitions",
                    "title",
                    "description",
                    "default",
                    "examples",
                    "deprecated",
                    "readOnly",
                    "writeOnly",
                    "strict");

    private static final String PRIMITIVES =
            """
            ws ::= ( " " | "\\n" [ \\t]{0,20} )?
            value ::= object | array | string | number | boolean | null
            object ::= "{" ws ( string ws ":" ws value ( ws "," ws string ws ":" ws value )* )? ws "}"
            array ::= "[" ws ( value ( ws "," ws value )* )? ws "]"
            string ::= "\\"" char* "\\""
            char ::= [^"\\\\\\x00-\\x1F] | "\\\\" ( ["\\\\/bfnrt] | "u" [0-9a-fA-F]{4} )
            number ::= integer ( "." [0-9]{1,16} )? ( [eE] [-+]? [0-9]{1,3} )?
            integer ::= "-"? ( "0" | [1-9] [0-9]{0,18} )
            boolean ::= "true" | "false"
            null ::= "null"
            date ::= [0-9]{4} "-" ( "0" [1-9] | "1" [0-2] ) "-" ( "0" [1-9] | [12] [0-9] | "3" [01] )
            time ::= ( [01] [0-9] | "2" [0-3] ) ":" [0-5] [0-9] ":" [0-5] [0-9] ( "." [0-9]{1,9} )? ( "Z" | [+-] ( [01] [0-9] | "2" [0-3] ) ":" [0-5] [0-9] )
            hex ::= [0-9a-fA-F]
            uuid ::= hex{8} "-" hex{4} "-" hex{4} "-" hex{4} "-" hex{12}
            """;

    private final Object root;
    private final StringBuilder rules = new StringBuilder();
    private final Map<String, String> refRules = new HashMap<>();
    private int counter;

    private JsonSchemaGrammar(Object root) {
        this.root = root;
    }

    static String toGbnf(String jsonSchema) {
        Object schema = MiniJson.parse(jsonSchema);
        JsonSchemaGrammar converter = new JsonSchemaGrammar(schema);
        String top = converter.rule(schema, "root-value");
        return "root ::= " + top + "\n" + converter.rules + PRIMITIVES;
    }

    /** A GBNF expression for {@code schema}; complex ones become named rules. */
    @SuppressWarnings("unchecked")
    private String rule(Object schema, String hint) {
        if (schema instanceof Boolean b) {
            if (!b) {
                throw refuse("the schema 'false' accepts nothing");
            }
            return "value";
        }
        if (!(schema instanceof Map)) {
            throw refuse("a schema must be an object or a boolean, got " + MiniJson.write(schema));
        }
        Map<String, Object> s = (Map<String, Object>) schema;
        checkKeywords(s);

        if (s.containsKey("$ref")) {
            if (s.size() > 1
                    && s.keySet().stream()
                            .anyMatch(k -> !k.equals("$ref") && !ANNOTATIONS.contains(k))) {
                throw refuse("'$ref' next to other constraints");
            }
            return ref((String) s.get("$ref"));
        }
        if (s.containsKey("const")) {
            return literal(MiniJson.write(s.get("const")));
        }
        if (s.containsKey("enum")) {
            List<Object> values = (List<Object>) s.get("enum");
            if (values.isEmpty()) {
                throw refuse("an empty 'enum' accepts nothing");
            }
            List<String> alts = new ArrayList<>();
            for (Object v : values) {
                alts.add(literal(MiniJson.write(v)));
            }
            return define(hint, String.join(" | ", alts));
        }
        Object anyOf = s.containsKey("anyOf") ? s.get("anyOf") : s.get("oneOf");
        if (anyOf != null) {
            List<String> alts = new ArrayList<>();
            int i = 0;
            for (Object option : (List<Object>) anyOf) {
                alts.add(rule(option, hint + "-" + i++));
            }
            return define(hint, String.join(" | ", alts));
        }

        Object type = s.get("type");
        if (type == null) {
            if (s.containsKey("properties")) {
                type = "object";
            } else if (s.containsKey("items")) {
                type = "array";
            } else {
                return "value";
            }
        }
        if (type instanceof List<?> types) {
            List<String> alts = new ArrayList<>();
            for (Object t : types) {
                alts.add(typed((String) t, s, hint + "-" + t));
            }
            return define(hint, String.join(" | ", alts));
        }
        return typed((String) type, s, hint);
    }

    @SuppressWarnings("unchecked")
    private String typed(String type, Map<String, Object> s, String hint) {
        return switch (type) {
            case "object" -> object(s, hint);
            case "array" -> array(s, hint);
            case "string" -> string(s, hint);
            case "number" -> "number";
            case "integer" -> "integer";
            case "boolean" -> "boolean";
            case "null" -> "null";
            default -> throw refuse("unknown type '" + type + "'");
        };
    }

    @SuppressWarnings("unchecked")
    private String object(Map<String, Object> s, String hint) {
        Map<String, Object> properties =
                (Map<String, Object>) s.getOrDefault("properties", Map.of());
        Object additional = s.get("additionalProperties");
        if (properties.isEmpty()) {
            if (additional == null || Boolean.TRUE.equals(additional)) {
                return "object";
            }
            if (Boolean.FALSE.equals(additional)) {
                return literal("{") + " ws " + literal("}");
            }
            throw refuse("schema-valued 'additionalProperties'");
        }
        if (additional != null && !Boolean.FALSE.equals(additional)) {
            throw refuse("'additionalProperties' other than false next to 'properties'");
        }
        List<String> required = (List<String>) s.getOrDefault("required", List.of());
        for (String r : required) {
            if (!properties.containsKey(r)) {
                throw refuse("required property '" + r + "' is not in 'properties'");
            }
        }
        List<String> keys = new ArrayList<>(properties.keySet());
        List<String> pairs = new ArrayList<>();
        boolean[] isRequired = new boolean[keys.size()];
        for (int i = 0; i < keys.size(); i++) {
            String key = keys.get(i);
            isRequired[i] = required.contains(key);
            String valueRule = rule(properties.get(key), hint + "-" + sanitize(key));
            pairs.add(literal(MiniJson.write(key)) + " ws \":\" ws " + valueRule);
        }
        // rest(i): the properties from i on, each after a comma, required ones mandatory.
        String[] rest = new String[keys.size() + 1];
        rest[keys.size()] = "";
        for (int i = keys.size() - 1; i >= 0; i--) {
            String item = "ws \",\" ws " + pairs.get(i);
            String part = isRequired[i] ? item : "( " + item + " )?";
            rest[i] = (part + " " + rest[i + 1]).trim();
        }
        // The first property present is some k with no required property before it.
        List<String> alts = new ArrayList<>();
        boolean allOptional = true;
        for (int k = 0; k < keys.size(); k++) {
            alts.add((pairs.get(k) + " " + rest[k + 1]).trim());
            if (isRequired[k]) {
                allOptional = false;
                break;
            }
        }
        String body = "( " + String.join(" | ", alts) + " )" + (allOptional ? "?" : "");
        return define(hint, "\"{\" ws " + body + " ws \"}\"");
    }

    private String array(Map<String, Object> s, String hint) {
        if (s.containsKey("prefixItems")) {
            throw refuse("'prefixItems'");
        }
        String item = s.containsKey("items") ? rule(s.get("items"), hint + "-item") : "value";
        int min = intOf(s, "minItems", 0);
        int max = intOf(s, "maxItems", -1);
        if (max >= 0 && max < min) {
            throw refuse("maxItems < minItems");
        }
        if (max == 0) {
            return define(hint, "\"[\" ws \"]\"");
        }
        String more = "( ws \",\" ws " + item + " )";
        String tail;
        int moreMin = Math.max(0, min - 1);
        if (max < 0) {
            tail = more + (moreMin == 0 ? "*" : "{" + moreMin + ",}");
        } else {
            tail = more + "{" + moreMin + "," + (max - 1) + "}";
        }
        String list = item + " " + tail;
        String body = min == 0 ? "( " + list + " )?" : list;
        return define(hint, "\"[\" ws " + body + " ws \"]\"");
    }

    private String string(Map<String, Object> s, String hint) {
        String format = (String) s.get("format");
        if (format != null) {
            if (s.containsKey("minLength") || s.containsKey("maxLength")) {
                throw refuse("'minLength'/'maxLength' together with 'format'");
            }
            String inner =
                    switch (format) {
                        case "date" -> "date";
                        case "time" -> "time";
                        case "date-time" -> "date \"T\" time";
                        case "uuid" -> "uuid";
                        default -> throw refuse("string format '" + format + "'");
                    };
            return define(hint, "\"\\\"\" " + inner + " \"\\\"\"");
        }
        int min = intOf(s, "minLength", 0);
        int max = intOf(s, "maxLength", -1);
        if (min == 0 && max < 0) {
            return "string";
        }
        if (max >= 0 && max < min) {
            throw refuse("maxLength < minLength");
        }
        String reps = "{" + min + "," + (max < 0 ? "" : String.valueOf(max)) + "}";
        return define(hint, "\"\\\"\" char" + reps + " \"\\\"\"");
    }

    @SuppressWarnings("unchecked")
    private String ref(String ref) {
        String existing = refRules.get(ref);
        if (existing != null) {
            return existing;
        }
        String path;
        if (ref.startsWith("#/$defs/")) {
            path = "$defs";
        } else if (ref.startsWith("#/definitions/")) {
            path = "definitions";
        } else {
            throw refuse("'$ref' outside this schema's #/$defs or #/definitions: " + ref);
        }
        String name = ref.substring(ref.indexOf('/', 2) + 1);
        Object defs = root instanceof Map<?, ?> m ? m.get(path) : null;
        Object target = defs instanceof Map<?, ?> d ? d.get(name) : null;
        if (target == null) {
            throw refuse("'$ref' to a missing definition: " + ref);
        }
        String ruleName = "ref-" + sanitize(name) + "-" + counter++;
        refRules.put(ref, ruleName); // before recursing, so a recursive schema refers to itself
        String body = rule(target, ruleName + "-body");
        rules.append(ruleName).append(" ::= ").append(body).append('\n');
        return ruleName;
    }

    private void checkKeywords(Map<String, Object> s) {
        for (String key : s.keySet()) {
            if (ANNOTATIONS.contains(key)) {
                continue;
            }
            switch (key) {
                case "type",
                        "properties",
                        "required",
                        "additionalProperties",
                        "items",
                        "minItems",
                        "maxItems",
                        "minLength",
                        "maxLength",
                        "format",
                        "enum",
                        "const",
                        "anyOf",
                        "oneOf",
                        "$ref",
                        "prefixItems" -> {}
                default -> throw refuse("'" + key + "'");
            }
        }
    }

    private String define(String hint, String body) {
        String name = sanitize(hint) + "-" + counter++;
        rules.append(name).append(" ::= ").append(body).append('\n');
        return name;
    }

    private static int intOf(Map<String, Object> s, String key, int fallback) {
        Object v = s.get(key);
        if (v == null) {
            return fallback;
        }
        if (v instanceof Double d && d >= 0 && d == Math.rint(d) && d < 1_000_000) {
            return d.intValue();
        }
        throw refuse("'" + key + "' must be a small non-negative integer");
    }

    /** A GBNF string literal matching exactly {@code text}. */
    static String literal(String text) {
        StringBuilder sb = new StringBuilder("\"");
        text.codePoints()
                .forEach(
                        cp -> {
                            switch (cp) {
                                case '"' -> sb.append("\\\"");
                                case '\\' -> sb.append("\\\\");
                                case '\n' -> sb.append("\\n");
                                case '\r' -> sb.append("\\r");
                                case '\t' -> sb.append("\\t");
                                default -> {
                                    if (cp < 0x20) {
                                        sb.append(String.format("\\x%02X", cp));
                                    } else {
                                        sb.appendCodePoint(cp);
                                    }
                                }
                            }
                        });
        return sb.append('"').toString();
    }

    private static String sanitize(String hint) {
        String clean = hint.replaceAll("[^A-Za-z0-9-]", "-");
        return clean.isEmpty() ? "x" : clean.length() > 40 ? clean.substring(0, 40) : clean;
    }

    private static IllegalArgumentException refuse(String what) {
        return new IllegalArgumentException(
                "JSON Schema: " + what + " cannot be enforced by constrained decoding; refused");
    }

    /** Just enough JSON to read a schema: objects keep key order; numbers are doubles. */
    static final class MiniJson {
        private final String s;
        private int i;

        /** JSON null, distinct from an absent key. */
        static final Object NULL =
                new Object() {
                    @Override
                    public String toString() {
                        return "null";
                    }
                };

        private MiniJson(String s) {
            this.s = s;
        }

        static Object parse(String text) {
            MiniJson p = new MiniJson(text);
            p.ws();
            Object v = p.value();
            p.ws();
            if (p.i != text.length()) {
                throw new IllegalArgumentException("JSON Schema: trailing text at " + p.i);
            }
            return v;
        }

        private Object value() {
            if (i >= s.length()) {
                throw new IllegalArgumentException("JSON Schema: unexpected end");
            }
            char c = s.charAt(i);
            switch (c) {
                case '{' -> {
                    i++;
                    Map<String, Object> m = new LinkedHashMap<>();
                    ws();
                    if (peek('}')) {
                        i++;
                        return m;
                    }
                    while (true) {
                        ws();
                        String key = str();
                        ws();
                        expect(':');
                        ws();
                        m.put(key, value());
                        ws();
                        if (peek(',')) {
                            i++;
                        } else {
                            expect('}');
                            return m;
                        }
                    }
                }
                case '[' -> {
                    i++;
                    List<Object> a = new ArrayList<>();
                    ws();
                    if (peek(']')) {
                        i++;
                        return a;
                    }
                    while (true) {
                        ws();
                        a.add(value());
                        ws();
                        if (peek(',')) {
                            i++;
                        } else {
                            expect(']');
                            return a;
                        }
                    }
                }
                case '"' -> {
                    return str();
                }
                case 't' -> {
                    word("true");
                    return Boolean.TRUE;
                }
                case 'f' -> {
                    word("false");
                    return Boolean.FALSE;
                }
                case 'n' -> {
                    word("null");
                    return NULL;
                }
                default -> {
                    int start = i;
                    while (i < s.length() && "+-0123456789.eE".indexOf(s.charAt(i)) >= 0) {
                        i++;
                    }
                    if (start == i) {
                        throw new IllegalArgumentException(
                                "JSON Schema: unexpected '" + c + "' at " + i);
                    }
                    return Double.parseDouble(s.substring(start, i));
                }
            }
        }

        private String str() {
            expect('"');
            StringBuilder sb = new StringBuilder();
            while (true) {
                if (i >= s.length()) {
                    throw new IllegalArgumentException("JSON Schema: unterminated string");
                }
                char c = s.charAt(i++);
                if (c == '"') {
                    return sb.toString();
                }
                if (c == '\\') {
                    char e = s.charAt(i++);
                    switch (e) {
                        case 'n' -> sb.append('\n');
                        case 't' -> sb.append('\t');
                        case 'r' -> sb.append('\r');
                        case 'b' -> sb.append('\b');
                        case 'f' -> sb.append('\f');
                        case 'u' -> {
                            sb.append((char) Integer.parseInt(s.substring(i, i + 4), 16));
                            i += 4;
                        }
                        default -> sb.append(e);
                    }
                } else {
                    sb.append(c);
                }
            }
        }

        private void word(String w) {
            if (!s.startsWith(w, i)) {
                throw new IllegalArgumentException("JSON Schema: bad literal at " + i);
            }
            i += w.length();
        }

        private boolean peek(char c) {
            return i < s.length() && s.charAt(i) == c;
        }

        private void expect(char c) {
            if (!peek(c)) {
                throw new IllegalArgumentException("JSON Schema: expected '" + c + "' at " + i);
            }
            i++;
        }

        private void ws() {
            while (i < s.length() && Character.isWhitespace(s.charAt(i))) {
                i++;
            }
        }

        /** Compact JSON for a value, numbers in their shortest exact form. */
        @SuppressWarnings("unchecked")
        static String write(Object v) {
            if (v == NULL || v == null) {
                return "null";
            }
            if (v instanceof Boolean b) {
                return b.toString();
            }
            if (v instanceof Double d) {
                if (d == Math.rint(d) && Math.abs(d) < 1e15) {
                    return Long.toString(d.longValue());
                }
                return d.toString();
            }
            if (v instanceof String str) {
                StringBuilder sb = new StringBuilder("\"");
                for (char c : str.toCharArray()) {
                    switch (c) {
                        case '"' -> sb.append("\\\"");
                        case '\\' -> sb.append("\\\\");
                        case '\n' -> sb.append("\\n");
                        case '\r' -> sb.append("\\r");
                        case '\t' -> sb.append("\\t");
                        default -> {
                            if (c < 0x20) {
                                sb.append(String.format("\\u%04x", (int) c));
                            } else {
                                sb.append(c);
                            }
                        }
                    }
                }
                return sb.append('"').toString();
            }
            if (v instanceof List<?> list) {
                StringBuilder sb = new StringBuilder("[");
                for (int k = 0; k < list.size(); k++) {
                    if (k > 0) {
                        sb.append(',');
                    }
                    sb.append(write(list.get(k)));
                }
                return sb.append(']').toString();
            }
            Map<String, Object> m = (Map<String, Object>) v;
            StringBuilder sb = new StringBuilder("{");
            boolean first = true;
            for (Map.Entry<String, Object> e : m.entrySet()) {
                if (!first) {
                    sb.append(',');
                }
                first = false;
                sb.append(write(e.getKey())).append(':').append(write(e.getValue()));
            }
            return sb.append('}').toString();
        }
    }
}

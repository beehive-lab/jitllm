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

import static org.beehive.jitllm.inference.grammar.Grammar.alt;
import static org.beehive.jitllm.inference.grammar.Grammar.chars;
import static org.beehive.jitllm.inference.grammar.Grammar.literal;
import static org.beehive.jitllm.inference.grammar.Grammar.optional;
import static org.beehive.jitllm.inference.grammar.Grammar.ref;
import static org.beehive.jitllm.inference.grammar.Grammar.repeat;
import static org.beehive.jitllm.inference.grammar.Grammar.seq;
import static org.beehive.jitllm.inference.grammar.Grammar.star;

import java.math.BigDecimal;
import java.math.BigInteger;
import java.math.RoundingMode;
import java.net.URLDecoder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.beehive.jitllm.inference.grammar.Grammar.Expr;

/**
 * Compiles a JSON Schema to a {@link Grammar} whose language is the JSON texts that the schema
 * accepts (within the supported subset), written with the whitespace policy of {@link Options}.
 *
 * <p><b>Supported.</b> {@code type} (one or a list) of {@code object}, {@code array}, {@code
 * string}, {@code number}, {@code integer}, {@code boolean}, {@code null}; {@code properties},
 * {@code required}, {@code additionalProperties} ({@code false}, {@code true} or a schema); {@code
 * items}, {@code prefixItems} (and the legacy tuple {@code items} / {@code additionalItems}),
 * {@code minItems}, {@code maxItems}; {@code enum}, {@code const}; {@code anyOf}, {@code oneOf}
 * (both as "any of": exclusivity is not enforced), a one-element {@code allOf}; {@code $ref} to any
 * JSON pointer in the document ({@code #/$defs/...}, {@code #/definitions/...}, {@code #}),
 * recursive references included; strings with {@code minLength}, {@code maxLength}, {@code pattern}
 * (searching, as JSON Schema defines it, unless anchored) or {@code format} {@code date}, {@code
 * time}, {@code date-time}, {@code uuid}, {@code ipv4}, {@code email}; integers with {@code
 * minimum}, {@code maximum}, {@code exclusiveMinimum}, {@code exclusiveMaximum}; numbers with
 * {@code minimum: 0}; OpenAPI's {@code nullable}. {@code true} and {@code {}} accept any value.
 *
 * <p><b>Choices made.</b>
 *
 * <ul>
 *   <li>Properties are generated in the order the schema declares them, required or not: a grammar
 *       that allowed every order would be exponential. This is the order every structured-output
 *       engine (xgrammar, Outlines) imposes.
 *   <li>With {@code properties} present and {@code additionalProperties} absent, no other property
 *       is allowed, as in OpenAI's strict mode and xgrammar; with it {@code true} or a schema,
 *       extra properties may follow the declared ones. Their names are not checked against the
 *       declared ones or against each other, so a key may repeat there (as with {@code
 *       json_object}): uniqueness of keys is not context-free.
 *   <li>Unknown keywords and unknown {@code format}s are annotations and are ignored, as JSON
 *       Schema says; keywords that constrain values and that this compiler cannot enforce ({@code
 *       allOf} with more than one schema, {@code not}, {@code if}, {@code patternProperties},
 *       {@code uniqueItems: true}, {@code multipleOf}, numeric bounds on {@code number}, ...) are
 *       refused with a {@link GrammarException} instead of being dropped.
 * </ul>
 */
public final class JsonSchemaCompiler {

    /**
     * @param anyWhitespace allow any run of JSON whitespace between tokens (vLLM's default); off,
     *     the output is compact, with no whitespace at all, which also keeps a model from padding
     *     with newlines
     */
    public record Options(boolean anyWhitespace) {
        public static final Options DEFAULT = new Options(true);
        public static final Options COMPACT = new Options(false);
    }

    private static final Set<String> UNSUPPORTED =
            Set.of(
                    "not",
                    "if",
                    "then",
                    "else",
                    "dependentRequired",
                    "dependentSchemas",
                    "dependencies",
                    "patternProperties",
                    "propertyNames",
                    "minProperties",
                    "maxProperties",
                    "contains",
                    "minContains",
                    "maxContains",
                    "multipleOf",
                    "unevaluatedItems",
                    "$dynamicRef",
                    "$recursiveRef");

    private final Object root;
    private final Options options;
    private final Map<String, Expr> rules = new LinkedHashMap<>();
    private final Map<String, String> refRules = new HashMap<>();
    private int counter;

    private JsonSchemaCompiler(Object root, Options options) {
        this.root = root;
        this.options = options;
        defineBase();
    }

    /** The grammar of {@code schema}, a JSON Schema document, with {@link Options#DEFAULT}. */
    public static Grammar compile(String schema) {
        return compile(schema, Options.DEFAULT);
    }

    public static Grammar compile(String schema, Options options) {
        Object doc = Json.parse(schema);
        JsonSchemaCompiler c = new JsonSchemaCompiler(doc, options);
        c.rules.put("root", c.schema(doc, "#"));
        return new Grammar(c.rules, "root");
    }

    /** Any JSON value. */
    public static Grammar anyValue(Options options) {
        JsonSchemaCompiler c = new JsonSchemaCompiler(Boolean.TRUE, options);
        c.rules.put("root", ref("value"));
        return new Grammar(c.rules, "root");
    }

    /** Any JSON object, holding any values: OpenAI's {@code json_object} response format. */
    public static Grammar anyObject(Options options) {
        JsonSchemaCompiler c = new JsonSchemaCompiler(Boolean.TRUE, options);
        c.rules.put("root", ref("object"));
        return new Grammar(c.rules, "root");
    }

    // ---- the generic JSON grammar ----

    private static final CharSet HEX =
            CharSet.range('0', '9').union(CharSet.range('a', 'f')).union(CharSet.range('A', 'F'));

    private static final CharSet DIGIT = CharSet.range('0', '9');

    /** What a JSON string may hold unescaped. */
    static final CharSet UNESCAPED =
            CharSet.ANY.minus(CharSet.range(0, 0x1F)).minus(CharSet.of("\"\\"));

    private void defineBase() {
        Expr ws = ref("ws");
        rules.put(
                "ws", options.anyWhitespace() ? star(chars(CharSet.of(" \t\n\r"))) : Grammar.EMPTY);
        rules.put(
                "value",
                alt(
                        ref("object"),
                        ref("array"),
                        ref("string"),
                        ref("number"),
                        literal("true"),
                        literal("false"),
                        literal("null")));
        rules.put("member", seq(ref("string"), ws, literal(":"), ws, ref("value")));
        rules.put(
                "object",
                seq(
                        literal("{"),
                        ws,
                        optional(
                                seq(
                                        ref("member"),
                                        star(seq(ws, literal(","), ws, ref("member"))),
                                        ws)),
                        literal("}")));
        rules.put(
                "array",
                seq(
                        literal("["),
                        ws,
                        optional(
                                seq(
                                        ref("value"),
                                        star(seq(ws, literal(","), ws, ref("value"))),
                                        ws)),
                        literal("]")));
        rules.put(
                "char",
                alt(
                        chars(UNESCAPED),
                        seq(
                                literal("\\"),
                                alt(
                                        chars(CharSet.of("\"\\/bfnrt")),
                                        seq(
                                                literal("u"),
                                                chars(HEX),
                                                chars(HEX),
                                                chars(HEX),
                                                chars(HEX))))));
        rules.put("string", seq(literal("\""), star(ref("char")), literal("\"")));
        Expr digits = Grammar.plus(chars(DIGIT));
        Expr natural = alt(literal("0"), seq(chars(CharSet.range('1', '9')), star(chars(DIGIT))));
        rules.put("natural", natural);
        Expr fraction = optional(seq(literal("."), digits));
        Expr exponent =
                optional(seq(chars(CharSet.of("eE")), optional(chars(CharSet.of("+-"))), digits));
        rules.put("integer", seq(optional(literal("-")), ref("natural")));
        rules.put("unsigned", seq(ref("natural"), fraction, exponent));
        rules.put("number", seq(optional(literal("-")), ref("unsigned")));
    }

    // ---- schemas ----

    private Expr schema(Object node, String path) {
        if (node instanceof Boolean b) {
            if (!b) {
                throw new GrammarException(path + ": the schema 'false' accepts nothing");
            }
            return ref("value");
        }
        if (!(node instanceof Map<?, ?> raw)) {
            throw new GrammarException(path + ": a schema must be an object or a boolean");
        }
        @SuppressWarnings("unchecked")
        Map<String, Object> s = (Map<String, Object>) raw;
        for (String key : s.keySet()) {
            if (UNSUPPORTED.contains(key)) {
                throw new GrammarException(path + ": '" + key + "' is not supported");
            }
        }
        if (Boolean.TRUE.equals(s.get("uniqueItems"))) {
            throw new GrammarException(path + ": 'uniqueItems: true' is not supported");
        }
        Expr e = schemaBody(s, path);
        if (Boolean.TRUE.equals(s.get("nullable"))) {
            e = alt(e, literal("null"));
        }
        return e;
    }

    private Expr schemaBody(Map<String, Object> s, String path) {
        if (s.containsKey("$ref")) {
            return reference(s.get("$ref"), path);
        }
        if (s.containsKey("const")) {
            return value(s.get("const"));
        }
        if (s.containsKey("enum")) {
            List<Expr> options = new ArrayList<>();
            for (Object v : list(s.get("enum"), path + "/enum")) {
                options.add(value(v));
            }
            if (options.isEmpty()) {
                throw new GrammarException(path + ": an empty enum accepts nothing");
            }
            return alt(options);
        }
        for (String key : List.of("anyOf", "oneOf")) {
            if (s.containsKey(key)) {
                List<Object> branches = list(s.get(key), path + "/" + key);
                if (branches.isEmpty()) {
                    throw new GrammarException(path + ": an empty " + key + " accepts nothing");
                }
                List<Expr> options = new ArrayList<>();
                for (int k = 0; k < branches.size(); k++) {
                    options.add(schema(branches.get(k), path + "/" + key + "/" + k));
                }
                return alt(options);
            }
        }
        if (s.containsKey("allOf")) {
            List<Object> all = list(s.get("allOf"), path + "/allOf");
            if (all.size() != 1) {
                throw new GrammarException(
                        path + ": 'allOf' is supported with exactly one schema only");
            }
            return schema(all.get(0), path + "/allOf/0");
        }
        Object type = s.get("type");
        if (type instanceof List<?> types) {
            List<Expr> options = new ArrayList<>();
            for (Object t : types) {
                options.add(typed(String.valueOf(t), s, path));
            }
            return alt(options);
        }
        if (type instanceof String t) {
            return typed(t, s, path);
        }
        if (type != null) {
            throw new GrammarException(path + ": 'type' must be a string or a list");
        }
        if (s.containsKey("properties")
                || s.containsKey("required")
                || s.containsKey("additionalProperties")) {
            return typed("object", s, path);
        }
        if (s.containsKey("items") || s.containsKey("prefixItems")) {
            return typed("array", s, path);
        }
        return ref("value");
    }

    private Expr typed(String type, Map<String, Object> s, String path) {
        return switch (type) {
            case "string" -> string(s, path);
            case "integer" -> integer(s, path);
            case "number" -> number(s, path);
            case "boolean" -> alt(literal("true"), literal("false"));
            case "null" -> literal("null");
            case "object" -> object(s, path);
            case "array" -> array(s, path);
            default -> throw new GrammarException(path + ": unknown type '" + type + "'");
        };
    }

    // ---- $ref ----

    private Expr reference(Object refValue, String path) {
        if (!(refValue instanceof String pointer) || !pointer.startsWith("#")) {
            throw new GrammarException(
                    path + ": only local references ('#...') are supported: " + refValue);
        }
        String name = refRules.get(pointer);
        if (name != null) {
            return ref(name);
        }
        name = "ref" + (counter++) + ":" + pointer;
        refRules.put(pointer, name);
        rules.put(name, Grammar.EMPTY); // placeholder, so a recursive reference resolves
        rules.put(name, schema(resolve(pointer, path), pointer));
        return ref(name);
    }

    private Object resolve(String pointer, String path) {
        String fragment = URLDecoder.decode(pointer.substring(1), StandardCharsets.UTF_8);
        Object node = root;
        if (fragment.isEmpty()) {
            return node;
        }
        if (!fragment.startsWith("/")) {
            throw new GrammarException(path + ": unsupported reference " + pointer);
        }
        for (String token : fragment.substring(1).split("/", -1)) {
            String key = token.replace("~1", "/").replace("~0", "~");
            if (node instanceof Map<?, ?> map && map.containsKey(key)) {
                node = map.get(key);
            } else if (node instanceof List<?> list
                    && key.matches("\\d+")
                    && Integer.parseInt(key) < list.size()) {
                node = list.get(Integer.parseInt(key));
            } else {
                throw new GrammarException(path + ": unresolvable reference " + pointer);
            }
        }
        return node;
    }

    // ---- literals ----

    /** Exactly {@code v} as JSON, with the whitespace policy inside arrays and objects. */
    private Expr value(Object v) {
        Expr ws = ref("ws");
        if (v instanceof Map<?, ?> map) {
            List<Expr> items = new ArrayList<>();
            items.add(literal("{"));
            items.add(ws);
            boolean first = true;
            for (Map.Entry<?, ?> e : map.entrySet()) {
                if (!first) {
                    items.add(ws);
                    items.add(literal(","));
                    items.add(ws);
                }
                first = false;
                items.add(literal(Json.quote((String) e.getKey())));
                items.add(ws);
                items.add(literal(":"));
                items.add(ws);
                items.add(value(e.getValue()));
            }
            if (!map.isEmpty()) {
                items.add(ws);
            }
            items.add(literal("}"));
            return seq(items);
        }
        if (v instanceof List<?> list) {
            List<Expr> items = new ArrayList<>();
            items.add(literal("["));
            items.add(ws);
            for (int k = 0; k < list.size(); k++) {
                if (k > 0) {
                    items.add(ws);
                    items.add(literal(","));
                    items.add(ws);
                }
                items.add(value(list.get(k)));
            }
            if (!list.isEmpty()) {
                items.add(ws);
            }
            items.add(literal("]"));
            return seq(items);
        }
        return literal(Json.write(v));
    }

    // ---- strings ----

    private Expr string(Map<String, Object> s, String path) {
        Integer min = count(s, "minLength", path);
        Integer max = count(s, "maxLength", path);
        Object pattern = s.get("pattern");
        Object format = s.get("format");
        Expr content = null;
        if (pattern != null) {
            if (min != null || max != null) {
                throw new GrammarException(
                        path + ": 'pattern' with 'minLength'/'maxLength' is not supported");
            }
            RegexCompiler.Parsed parsed = RegexCompiler.parse(String.valueOf(pattern));
            content = jsonEscaped(parsed.expr());
            Expr any = star(ref("char"));
            content =
                    seq(
                            parsed.anchoredStart() ? Grammar.EMPTY : any,
                            content,
                            parsed.anchoredEnd() ? Grammar.EMPTY : any);
        } else if (format instanceof String f && FORMATS.containsKey(f)) {
            if (min != null || max != null) {
                throw new GrammarException(
                        path + ": 'format' with 'minLength'/'maxLength' is not supported");
            }
            content = jsonEscaped(RegexCompiler.parse(FORMATS.get(f)).expr());
        } else if (min != null || max != null) {
            int lo = min == null ? 0 : min;
            int hi = max == null ? Grammar.Repeat.UNBOUNDED : max;
            if (hi != Grammar.Repeat.UNBOUNDED && hi < lo) {
                throw new GrammarException(path + ": maxLength < minLength");
            }
            content = repeat(ref("char"), lo, hi);
        }
        if (content == null) {
            return ref("string");
        }
        return seq(literal("\""), content, literal("\""));
    }

    private static final Map<String, String> FORMATS =
            Map.of(
                    "date", "\\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\\d|3[01])",
                    "time",
                            "([01]\\d|2[0-3]):[0-5]\\d:[0-5]\\d(\\.\\d+)?"
                                    + "(Z|[+-]([01]\\d|2[0-3]):[0-5]\\d)",
                    "date-time",
                            "\\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\\d|3[01])T"
                                    + "([01]\\d|2[0-3]):[0-5]\\d:[0-5]\\d(\\.\\d+)?"
                                    + "(Z|[+-]([01]\\d|2[0-3]):[0-5]\\d)",
                    "uuid",
                            "[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}"
                                    + "-[0-9a-fA-F]{12}",
                    "ipv4",
                            "((25[0-5]|2[0-4]\\d|1\\d\\d|[1-9]?\\d)\\.){3}"
                                    + "(25[0-5]|2[0-4]\\d|1\\d\\d|[1-9]?\\d)",
                    "email", "[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\\.[A-Za-z0-9-]+)*\\.[A-Za-z]{2,}");

    /**
     * {@code e}, a pattern over characters, as the text of a JSON string: each character class
     * becomes its unescaped members plus the escape sequences of the members that must be escaped.
     */
    private static Expr jsonEscaped(Expr e) {
        return switch (e) {
            case Grammar.Chars c -> jsonChars(c.set());
            case Grammar.Seq q ->
                    seq(q.items().stream().map(JsonSchemaCompiler::jsonEscaped).toList());
            case Grammar.Alt a ->
                    new Grammar.Alt(
                            a.options().stream().map(JsonSchemaCompiler::jsonEscaped).toList());
            case Grammar.Repeat r -> repeat(jsonEscaped(r.body()), r.min(), r.max());
            case Grammar.Ref r -> r;
        };
    }

    private static Expr jsonChars(CharSet set) {
        List<Expr> options = new ArrayList<>();
        CharSet plain = set.intersect(UNESCAPED);
        if (!plain.isEmpty()) {
            options.add(chars(plain));
        }
        if (set.contains('"')) {
            options.add(literal("\\\""));
        }
        if (set.contains('\\')) {
            options.add(literal("\\\\"));
        }
        for (int cp = 0; cp < 0x20; cp++) {
            if (set.contains(cp)) {
                options.add(literal(Json.quote(String.valueOf((char) cp)).replace("\"", "")));
            }
        }
        return options.isEmpty() ? new Grammar.Alt(List.of()) : alt(options);
    }

    // ---- numbers ----

    private Expr integer(Map<String, Object> s, String path) {
        BigInteger lo = null;
        BigInteger hi = null;
        BigDecimal minimum = decimal(s, "minimum", path);
        BigDecimal maximum = decimal(s, "maximum", path);
        Object exMin = s.get("exclusiveMinimum");
        Object exMax = s.get("exclusiveMaximum");
        if (minimum != null) {
            lo = minimum.setScale(0, RoundingMode.CEILING).toBigIntegerExact();
            if (Boolean.TRUE.equals(exMin) && minimum.compareTo(new BigDecimal(lo)) == 0) {
                lo = lo.add(BigInteger.ONE); // draft-4 boolean form
            }
        }
        if (exMin instanceof Json.Num n) {
            BigInteger bound =
                    n.value()
                            .setScale(0, RoundingMode.FLOOR)
                            .toBigIntegerExact()
                            .add(BigInteger.ONE);
            lo = lo == null ? bound : lo.max(bound);
        }
        if (maximum != null) {
            hi = maximum.setScale(0, RoundingMode.FLOOR).toBigIntegerExact();
            if (Boolean.TRUE.equals(exMax) && maximum.compareTo(new BigDecimal(hi)) == 0) {
                hi = hi.subtract(BigInteger.ONE);
            }
        }
        if (exMax instanceof Json.Num n) {
            BigInteger bound =
                    n.value()
                            .setScale(0, RoundingMode.CEILING)
                            .toBigIntegerExact()
                            .subtract(BigInteger.ONE);
            hi = hi == null ? bound : hi.min(bound);
        }
        if (lo == null && hi == null) {
            return ref("integer");
        }
        if (lo != null && hi != null && lo.compareTo(hi) > 0) {
            throw new GrammarException(path + ": no integer satisfies the bounds");
        }
        return IntegerRange.of(lo, hi);
    }

    private Expr number(Map<String, Object> s, String path) {
        BigDecimal minimum = decimal(s, "minimum", path);
        boolean bounded =
                s.containsKey("maximum")
                        || s.containsKey("exclusiveMinimum")
                        || s.containsKey("exclusiveMaximum");
        if (minimum == null && !bounded) {
            return ref("number");
        }
        if (!bounded && minimum.signum() == 0) {
            return ref("unsigned");
        }
        throw new GrammarException(
                path
                        + ": bounds on 'number' are supported only as 'minimum: 0'; use 'integer'"
                        + " for other ranges");
    }

    private static BigDecimal decimal(Map<String, Object> s, String key, String path) {
        Object v = s.get(key);
        if (v == null) {
            return null;
        }
        if (v instanceof Json.Num n) {
            return n.value();
        }
        throw new GrammarException(path + ": '" + key + "' must be a number");
    }

    private static Integer count(Map<String, Object> s, String key, String path) {
        BigDecimal v = decimal(s, key, path);
        if (v == null) {
            return null;
        }
        try {
            int n = v.intValueExact();
            if (n < 0) {
                throw new GrammarException(path + ": '" + key + "' must not be negative");
            }
            return n;
        } catch (ArithmeticException e) {
            throw new GrammarException(path + ": '" + key + "' must be a small whole number");
        }
    }

    // ---- objects ----

    private Expr object(Map<String, Object> s, String path) {
        Map<String, Object> properties = map(s.get("properties"), path + "/properties");
        List<Object> required = list(s.getOrDefault("required", List.of()), path + "/required");
        for (Object r : required) {
            if (!properties.containsKey(String.valueOf(r))) {
                throw new GrammarException(
                        path
                                + ": required property '"
                                + r
                                + "' is not in 'properties'; that is not supported");
            }
        }
        Object additional = s.get("additionalProperties");
        if (additional == null) {
            additional = s.get("unevaluatedProperties");
        }
        Expr ws = ref("ws");
        Expr extraMember = null;
        if (properties.isEmpty()) {
            if (Boolean.FALSE.equals(additional)) {
                return seq(literal("{"), ws, literal("}"));
            }
            if (additional == null || Boolean.TRUE.equals(additional)) {
                return ref("object");
            }
        }
        if (additional != null && !Boolean.FALSE.equals(additional)) {
            Expr valueSchema =
                    Boolean.TRUE.equals(additional)
                            ? ref("value")
                            : schema(additional, path + "/additionalProperties");
            extraMember = seq(ref("string"), ws, literal(":"), ws, valueSchema);
        }

        List<String> names = new ArrayList<>(properties.keySet());
        List<Expr> members = new ArrayList<>();
        for (String name : names) {
            members.add(
                    seq(
                            literal(Json.quote(name)),
                            ws,
                            literal(":"),
                            ws,
                            schema(properties.get(name), path + "/properties/" + name)));
        }
        String prefix = "object" + (counter++) + ":";
        // rest(i, comma): the members from i on, given whether one has been written already.
        for (int i = names.size(); i >= 0; i--) {
            for (int c = 0; c <= 1; c++) {
                boolean comma = c == 1;
                Expr rest;
                if (i == names.size()) {
                    if (extraMember == null) {
                        rest = Grammar.EMPTY;
                    } else {
                        Expr more = star(seq(ws, literal(","), ws, extraMember));
                        rest = comma ? seq(more) : optional(seq(extraMember, more));
                    }
                } else {
                    Expr member =
                            comma ? seq(ws, literal(","), ws, members.get(i)) : members.get(i);
                    Expr present = seq(member, ref(prefix + (i + 1) + ":1"));
                    rest =
                            required.contains(names.get(i))
                                    ? present
                                    : alt(present, ref(prefix + (i + 1) + ":" + c));
                }
                rules.put(prefix + i + ":" + c, rest);
            }
        }
        return seq(literal("{"), ws, ref(prefix + "0:0"), ws, literal("}"));
    }

    // ---- arrays ----

    private Expr array(Map<String, Object> s, String path) {
        List<Object> prefixSchemas;
        Object rest;
        Object items = s.get("items");
        if (s.containsKey("prefixItems")) {
            prefixSchemas = list(s.get("prefixItems"), path + "/prefixItems");
            rest = items == null ? Boolean.TRUE : items;
        } else if (items instanceof List<?> tuple) {
            prefixSchemas = new ArrayList<>(tuple);
            Object additional = s.get("additionalItems");
            rest = additional == null ? Boolean.TRUE : additional;
        } else {
            prefixSchemas = List.of();
            rest = items == null ? Boolean.TRUE : items;
        }
        Integer minItems = count(s, "minItems", path);
        Integer maxItems = count(s, "maxItems", path);
        int min = minItems == null ? 0 : minItems;
        int max = maxItems == null ? Grammar.Repeat.UNBOUNDED : maxItems;
        int k = prefixSchemas.size();
        boolean restAllowed = !Boolean.FALSE.equals(rest);
        if (!restAllowed && (max == Grammar.Repeat.UNBOUNDED || max > k)) {
            max = k;
        }
        if (max != Grammar.Repeat.UNBOUNDED && max < min) {
            throw new GrammarException(path + ": no array length satisfies minItems/maxItems");
        }
        List<Expr> prefix = new ArrayList<>();
        for (int i = 0; i < k; i++) {
            prefix.add(schema(prefixSchemas.get(i), path + "/prefixItems/" + i));
        }
        Expr restItem = restAllowed ? schema(rest, path + "/items") : null;
        Expr ws = ref("ws");
        Expr body;
        if (max == 0) {
            body = Grammar.EMPTY;
        } else {
            Expr first = seq(k > 0 ? prefix.get(0) : restItem, tail(1, min, max, prefix, restItem));
            body = min == 0 ? optional(seq(first, ws)) : seq(first, ws);
        }
        return seq(literal("["), ws, body, literal("]"));
    }

    /** The elements after the first {@code i}, separators included. */
    private Expr tail(int i, int min, int max, List<Expr> prefix, Expr restItem) {
        if (max != Grammar.Repeat.UNBOUNDED && i >= max) {
            return Grammar.EMPTY;
        }
        Expr ws = ref("ws");
        Expr comma = seq(ws, literal(","), ws);
        if (i >= prefix.size()) {
            if (restItem == null) {
                return Grammar.EMPTY;
            }
            int remainingMin = Math.max(0, min - i);
            int remainingMax = max == Grammar.Repeat.UNBOUNDED ? max : max - i;
            return repeat(seq(comma, restItem), remainingMin, remainingMax);
        }
        Expr next = seq(comma, prefix.get(i), tail(i + 1, min, max, prefix, restItem));
        return i >= min ? optional(next) : next;
    }

    // ---- helpers ----

    @SuppressWarnings("unchecked")
    private static List<Object> list(Object v, String path) {
        if (v instanceof List<?> l) {
            return (List<Object>) l;
        }
        throw new GrammarException(path + ": expected an array");
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> map(Object v, String path) {
        if (v == null) {
            return Map.of();
        }
        if (v instanceof Map<?, ?> m) {
            return (Map<String, Object>) m;
        }
        throw new GrammarException(path + ": expected an object");
    }
}

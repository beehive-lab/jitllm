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

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import java.util.List;
import org.junit.Test;

/** The JSON grammars accept and reject what JSON and the schema say, byte for byte. */
public class JsonSchemaCompilerTest {

    private static final List<String> VALID_JSON =
            List.of(
                    "{}",
                    "[]",
                    "0",
                    "-0",
                    "12.5e-3",
                    "1E+9",
                    "\"\"",
                    "\"a\\\"b\\\\c\\/\\n\\u00e9\"",
                    "\"café 東京 😀\"",
                    "true",
                    "false",
                    "null",
                    "[1, [2, [3, [4, []]]], {\"a\": {\"b\": {}}}]",
                    "{ \"k\" : [ true , null ] ,\n\t\"l\":\"v\" }",
                    "[\n  1,\n  2\n]");

    private static final List<String> INVALID_JSON =
            List.of(
                    "",
                    "{",
                    "[1,]",
                    "{\"a\":1,}",
                    "01",
                    "1.",
                    ".5",
                    "+1",
                    "-",
                    "1e",
                    "\"unterminated",
                    "\"bad \\x escape\"",
                    "\"raw\nnewline\"",
                    "'single'",
                    "{a: 1}",
                    "tru",
                    "nul",
                    "[1 2]",
                    "{\"a\" 1}",
                    " 1",
                    "1 ",
                    "{} {}");

    @Test
    public void anyValueAcceptsJsonAndRejectsTheRest() {
        Grammar g = JsonSchemaCompiler.anyValue(JsonSchemaCompiler.Options.DEFAULT);
        for (String ok : VALID_JSON) {
            assertTrue(ok, GrammarMatcher.matches(g, ok));
            Json.parse(ok); // the corpus itself is valid
        }
        for (String bad : INVALID_JSON) {
            assertFalse(bad, GrammarMatcher.matches(g, bad));
        }
    }

    @Test
    public void anyObjectAcceptsOnlyObjects() {
        Grammar g = JsonSchemaCompiler.anyObject(JsonSchemaCompiler.Options.DEFAULT);
        assertTrue(GrammarMatcher.matches(g, "{\"a\": [1, {\"b\": null}]}"));
        assertFalse(GrammarMatcher.matches(g, "[1]"));
        assertFalse(GrammarMatcher.matches(g, "\"s\""));
    }

    @Test
    public void compactWhitespaceAllowsNone() {
        Grammar g = JsonSchemaCompiler.anyValue(JsonSchemaCompiler.Options.COMPACT);
        assertTrue(GrammarMatcher.matches(g, "{\"a\":[1,2],\"b\":{}}"));
        assertFalse(GrammarMatcher.matches(g, "{\"a\": 1}"));
        assertTrue(GrammarMatcher.matches(g, "\"with space\""));
    }

    private static void check(String schema, List<String> accept, List<String> reject) {
        Grammar g = JsonSchemaCompiler.compile(schema);
        for (String ok : accept) {
            assertTrue(schema + " should accept " + ok, GrammarMatcher.matches(g, ok));
            assertEquals(ok, null, SchemaValidator.check(schema, Json.parse(ok)));
        }
        for (String bad : reject) {
            assertFalse(schema + " should reject " + bad, GrammarMatcher.matches(g, bad));
        }
    }

    @Test
    public void objectsWithRequiredAndOptionalPropertiesInOrder() {
        check(
                "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"},"
                        + "\"b\":{\"type\":\"string\"},\"c\":{\"type\":\"boolean\"}},"
                        + "\"required\":[\"b\"]}",
                List.of(
                        "{\"b\":\"x\"}",
                        "{\"a\":1,\"b\":\"x\"}",
                        "{\"b\":\"x\",\"c\":true}",
                        "{ \"a\" : -3 , \"b\" : \"\" , \"c\" : false }"),
                List.of(
                        "{}",
                        "{\"a\":1}",
                        "{\"b\":\"x\",\"a\":1}", // declared order
                        "{\"b\":\"x\",}",
                        "{\"b\":\"x\",\"d\":1}", // additionalProperties defaults to false
                        "{\"a\":1.5,\"b\":\"x\"}",
                        "{,\"b\":\"x\"}"));
    }

    @Test
    public void additionalPropertiesSchema() {
        check(
                "{\"type\":\"object\",\"additionalProperties\":{\"type\":\"number\"}}",
                List.of("{}", "{\"x\":1}", "{\"x\":1,\"y\":2.5}"),
                List.of("{\"x\":\"s\"}"));
        check(
                "{\"type\":\"object\",\"properties\":{\"id\":{\"type\":\"integer\"}},"
                        + "\"required\":[\"id\"],\"additionalProperties\":true}",
                List.of("{\"id\":1}", "{\"id\":1,\"extra\":[null]}"),
                List.of("{\"extra\":1}"));
        check(
                "{\"type\":\"object\",\"additionalProperties\":false}",
                List.of("{}", "{ }"),
                List.of("{\"a\":1}"));
    }

    @Test
    public void enumConstAndTypeLists() {
        check(
                "{\"enum\":[\"red\",\"green\",1,null,{\"k\":[true]}]}",
                List.of("\"red\"", "1", "null", "{\"k\":[true]}", "{ \"k\" : [ true ] }"),
                List.of("\"blue\"", "\"Red\"", "2", "{\"k\":[false]}"));
        check("{\"const\":\"x\\\"y\"}", List.of("\"x\\\"y\""), List.of("\"xy\""));
        check("{\"type\":[\"string\",\"null\"]}", List.of("\"s\"", "null"), List.of("1", "true"));
    }

    @Test
    public void anyOfAndOneOf() {
        check(
                "{\"anyOf\":[{\"type\":\"integer\"},{\"type\":\"array\",\"items\":{\"type\":\"string\"}}]}",
                List.of("5", "[]", "[\"a\",\"b\"]"),
                List.of("[1]", "\"a\""));
        check("{\"oneOf\":[{\"const\":1},{\"const\":2}]}", List.of("1", "2"), List.of("3"));
    }

    @Test
    public void arraysWithBoundsAndTuples() {
        check(
                "{\"type\":\"array\",\"items\":{\"type\":\"integer\"},\"minItems\":2,\"maxItems\":3}",
                List.of("[1,2]", "[1, 2, 3]"),
                List.of("[]", "[1]", "[1,2,3,4]", "[1,\"2\"]"));
        check(
                "{\"type\":\"array\",\"prefixItems\":[{\"type\":\"string\"},{\"type\":\"integer\"}],"
                        + "\"items\":false}",
                List.of("[]", "[\"a\"]", "[\"a\",1]"),
                List.of("[1]", "[\"a\",1,2]"));
        check(
                "{\"type\":\"array\",\"prefixItems\":[{\"type\":\"string\"}],"
                        + "\"items\":{\"type\":\"boolean\"},\"minItems\":2}",
                List.of("[\"a\",true]", "[\"a\",true,false]"),
                List.of("[\"a\"]", "[true,true]"));
        check("{\"type\":\"array\",\"maxItems\":0}", List.of("[]", "[ ]"), List.of("[1]"));
    }

    @Test
    public void nestedDefinitionsAndReferences() {
        String schema =
                "{\"$defs\":{\"point\":{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"number\"},"
                        + "\"y\":{\"type\":\"number\"}},\"required\":[\"x\",\"y\"]}},"
                        + "\"type\":\"object\",\"properties\":{\"from\":{\"$ref\":\"#/$defs/point\"},"
                        + "\"to\":{\"$ref\":\"#/$defs/point\"}},\"required\":[\"from\",\"to\"]}";
        check(
                schema,
                List.of("{\"from\":{\"x\":0,\"y\":1},\"to\":{\"x\":2.5,\"y\":-1}}"),
                List.of("{\"from\":{\"x\":0},\"to\":{\"x\":2,\"y\":1}}"));
    }

    @Test
    public void recursiveReferences() {
        String tree =
                "{\"type\":\"object\",\"properties\":{\"value\":{\"type\":\"integer\"},"
                        + "\"children\":{\"type\":\"array\",\"items\":{\"$ref\":\"#\"}}},"
                        + "\"required\":[\"value\"]}";
        check(
                tree,
                List.of(
                        "{\"value\":1}",
                        "{\"value\":1,\"children\":[{\"value\":2,\"children\":[{\"value\":3}]}]}"),
                List.of("{\"value\":1,\"children\":[{\"children\":[]}]}"));
    }

    @Test
    public void leftRecursionIsRefused() {
        // Found when the grammar is lowered, which every StructuredOutput does up front.
        assertThrows(GrammarException.class, () -> StructuredOutput.jsonSchema("{\"$ref\":\"#\"}"));
        assertThrows(
                GrammarException.class,
                () ->
                        StructuredOutput.jsonSchema(
                                "{\"anyOf\":[{\"$ref\":\"#\"},{\"type\":\"null\"}]}"));
    }

    @Test
    public void stringConstraints() {
        check(
                "{\"type\":\"string\",\"minLength\":2,\"maxLength\":3}",
                List.of("\"ab\"", "\"abc\"", "\"a\\n\"", "\"東京\""),
                List.of("\"a\"", "\"abcd\""));
        check(
                "{\"type\":\"string\",\"pattern\":\"^[A-Z]{2}\\\\d+$\"}",
                List.of("\"AB1\"", "\"ZZ0123\""), List.of("\"A1\"", "\"AB\"", "\"xAB1\""));
        check(
                "{\"type\":\"string\",\"pattern\":\"ab\"}",
                List.of("\"ab\"", "\"xxaby\""),
                List.of("\"a\"", "\"ba\""));
        check(
                "{\"type\":\"string\",\"pattern\":\"^a\\\"b$\"}",
                List.of("\"a\\\"b\""),
                List.of("\"a\"b\""));
        check(
                "{\"type\":\"string\",\"format\":\"date\"}",
                List.of("\"2024-02-29\""),
                List.of("\"2024-13-01\"", "\"24-01-01\""));
        check(
                "{\"type\":\"string\",\"format\":\"uuid\"}",
                List.of("\"550e8400-e29b-41d4-a716-446655440000\""),
                List.of("\"550e8400\""));
        check(
                "{\"type\":\"string\",\"format\":\"made-up\"}",
                List.of("\"anything\""),
                List.of("1"));
    }

    @Test
    public void integerRanges() {
        check(
                "{\"type\":\"integer\",\"minimum\":-15,\"maximum\":120}",
                List.of("-15", "-9", "-1", "0", "7", "10", "99", "120"),
                List.of("-16", "-0", "121", "200", "1000", "007", "1.0"));
        check(
                "{\"type\":\"integer\",\"exclusiveMinimum\":0}",
                List.of("1", "9", "10", "123456789012345678901234567890"),
                List.of("0", "-1", "-0"));
        check(
                "{\"type\":\"integer\",\"minimum\":37}",
                List.of("37", "38", "99", "100", "1000"),
                List.of("36", "4", "-37"));
        check(
                "{\"type\":\"integer\",\"maximum\":-5}",
                List.of("-5", "-6", "-100"),
                List.of("-4", "0", "5"));
        check(
                "{\"type\":\"integer\",\"minimum\":1999,\"exclusiveMaximum\":2031}",
                List.of("1999", "2000", "2025", "2030"),
                List.of("1998", "2031", "999", "20300"));
        // Exhaustive over a small window against arithmetic.
        Grammar g =
                JsonSchemaCompiler.compile(
                        "{\"type\":\"integer\",\"minimum\":-123,\"maximum\":4567}");
        for (int v = -2000; v <= 6000; v++) {
            assertEquals(
                    String.valueOf(v),
                    v >= -123 && v <= 4567,
                    GrammarMatcher.matches(g, String.valueOf(v)));
        }
        check(
                "{\"type\":\"number\",\"minimum\":0}",
                List.of("0", "0.5", "3e2"),
                List.of("-1", "-0.5"));
    }

    @Test
    public void unsupportedKeywordsAreRefused() {
        for (String schema :
                List.of(
                        "{\"not\":{\"type\":\"string\"}}",
                        "{\"type\":\"object\",\"patternProperties\":{\"^a\":{}}}",
                        "{\"type\":\"array\",\"uniqueItems\":true}",
                        "{\"type\":\"number\",\"maximum\":5}",
                        "{\"type\":\"number\",\"multipleOf\":2}",
                        "{\"allOf\":[{\"type\":\"string\"},{\"minLength\":1}]}",
                        "{\"$ref\":\"https://example.com/s.json\"}",
                        "{\"$ref\":\"#/$defs/missing\"}",
                        "{\"type\":\"object\",\"required\":[\"a\"]}",
                        "{\"enum\":[]}",
                        "false",
                        "{\"type\":\"frobnicate\"}")) {
            assertThrows(schema, GrammarException.class, () -> JsonSchemaCompiler.compile(schema));
        }
    }

    @Test
    public void annotationsAreIgnored() {
        check(
                "{\"title\":\"T\",\"description\":\"d\",\"$schema\":\"https://json-schema.org/draft/2020-12/schema\","
                        + "\"type\":\"boolean\",\"default\":true,\"examples\":[true],\"x-vendor\":1}",
                List.of("true"),
                List.of("1"));
        check("{}", List.of("1", "{\"a\":[]}"), List.of("x"));
        check("{\"type\":\"string\",\"nullable\":true}", List.of("\"a\"", "null"), List.of("1"));
    }
}

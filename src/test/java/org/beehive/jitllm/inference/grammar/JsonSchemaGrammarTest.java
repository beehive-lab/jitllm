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

import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import org.junit.Test;

/** Schemas against documents they must accept and reject. */
public class JsonSchemaGrammarTest {

    private static GrammarAutomaton schema(String json) {
        return new GrammarAutomaton(Grammar.fromJsonSchema(json));
    }

    private static void accepts(GrammarAutomaton a, String... documents) {
        for (String d : documents) {
            assertTrue("should accept: " + d, a.matches(d));
        }
    }

    private static void rejects(GrammarAutomaton a, String... documents) {
        for (String d : documents) {
            assertFalse("should reject: " + d, a.matches(d));
        }
    }

    @Test
    public void requiredAndOptionalProperties() {
        GrammarAutomaton a =
                schema(
                        """
                        {"type":"object",
                         "properties":{"name":{"type":"string"},"age":{"type":"integer"}},
                         "required":["name"]}
                        """);
        accepts(
                a,
                "{\"name\":\"a\"}",
                "{\"name\":\"a\",\"age\":3}",
                "{ \"name\" : \"x\" , \"age\" : -2 }");
        rejects(
                a,
                "{\"age\":3}",
                "{\"name\":1}",
                "{\"name\":\"a\",\"extra\":1}",
                "{\"name\":\"a\",\"age\":1.5}",
                "{\"age\":3,\"name\":\"a\"}");
    }

    @Test
    public void allOptionalPropertiesAllowTheEmptyObject() {
        GrammarAutomaton a =
                schema(
                        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"boolean\"},"
                                + "\"b\":{\"type\":\"null\"}}}");
        accepts(a, "{}", "{\"a\":true}", "{\"b\":null}", "{\"a\":false,\"b\":null}");
        rejects(a, "{,}", "{\"b\":null,\"a\":true}");
    }

    @Test
    public void enumConstAnyOfAndTypeLists() {
        accepts(schema("{\"enum\":[\"red\",1,null,true]}"), "\"red\"", "1", "null", "true");
        rejects(schema("{\"enum\":[\"red\",1]}"), "\"blue\"", "2");
        accepts(schema("{\"const\":{\"k\":[1,2]}}"), "{\"k\":[1,2]}");
        GrammarAutomaton any = schema("{\"anyOf\":[{\"type\":\"integer\"},{\"type\":\"string\"}]}");
        accepts(any, "42", "\"x\"");
        rejects(any, "true");
        GrammarAutomaton nullable = schema("{\"type\":[\"string\",\"null\"]}");
        accepts(nullable, "\"s\"", "null");
        rejects(nullable, "0");
    }

    @Test
    public void arrayBounds() {
        GrammarAutomaton a =
                schema(
                        "{\"type\":\"array\",\"items\":{\"type\":\"integer\"},\"minItems\":1,\"maxItems\":2}");
        accepts(a, "[1]", "[1, 2]");
        rejects(a, "[]", "[1,2,3]", "[\"a\"]");
        accepts(schema("{\"type\":\"array\"}"), "[]", "[1,\"a\",{\"b\":[]}]");
    }

    @Test
    public void stringLengthsAndFormats() {
        GrammarAutomaton bounded = schema("{\"type\":\"string\",\"minLength\":2,\"maxLength\":3}");
        accepts(bounded, "\"ab\"", "\"a\\nb\"");
        rejects(bounded, "\"a\"", "\"abcd\"");
        GrammarAutomaton date = schema("{\"type\":\"string\",\"format\":\"date\"}");
        accepts(date, "\"2026-12-05\"");
        rejects(date, "\"2026-13-01\"", "\"26-12-05\"");
        accepts(
                schema("{\"type\":\"string\",\"format\":\"uuid\"}"),
                "\"123e4567-e89b-12d3-a456-426614174000\"");
        accepts(
                schema("{\"type\":\"string\",\"format\":\"date-time\"}"),
                "\"2026-12-05T13:12:00Z\"",
                "\"2026-12-05T13:12:00.123+01:00\"");
    }

    @Test
    public void stringEscapesAndUnicode() {
        accepts(schema("{\"type\":\"string\"}"), "\"a\\\"b\\u00e9 é\"", "\"\"");
        rejects(schema("{\"type\":\"string\"}"), "\"a\nb\"", "\"\\q\"");
    }

    @Test
    public void recursiveReferences() {
        GrammarAutomaton tree =
                schema(
                        """
                        {"$defs":{"node":{"type":"object",
                           "properties":{"v":{"type":"integer"},
                                         "kids":{"type":"array","items":{"$ref":"#/$defs/node"}}},
                           "required":["v"]}},
                         "$ref":"#/$defs/node"}
                        """);
        accepts(tree, "{\"v\":1}", "{\"v\":1,\"kids\":[{\"v\":2},{\"v\":3,\"kids\":[]}]}");
        rejects(tree, "{\"v\":1,\"kids\":[{}]}");
    }

    @Test
    public void anyObjectMeansAnyObject() {
        GrammarAutomaton a = schema("{\"type\":\"object\"}");
        accepts(a, "{}", "{\"x\":{\"y\":[1,2.5e3,false,null]}}");
        rejects(a, "[]", "\"x\"");
    }

    @Test
    public void unenforceableKeywordsAreRefusedByName() {
        for (String bad :
                List.of(
                        "{\"type\":\"string\",\"pattern\":\"^a$\"}",
                        "{\"type\":\"number\",\"minimum\":0}",
                        "{\"allOf\":[{\"type\":\"string\"}]}",
                        "{\"type\":\"array\",\"uniqueItems\":true}",
                        "{\"type\":\"object\",\"properties\":{\"a\":{}},\"additionalProperties\":{\"type\":\"string\"}}",
                        "{\"type\":\"string\",\"format\":\"email\"}",
                        "{\"$ref\":\"https://example.com/s.json\"}")) {
            IllegalArgumentException e =
                    assertThrows(IllegalArgumentException.class, () -> Grammar.fromJsonSchema(bad));
            assertTrue(e.getMessage(), e.getMessage().contains("refused"));
        }
    }

    /** Every prefix of a valid document stays alive, and the document itself is accepted. */
    @Test
    public void randomDocumentsAndTheirPrefixes() {
        GrammarAutomaton any = schema("{}");
        Random random = new Random(1234);
        for (int i = 0; i < 300; i++) {
            String doc = randomJson(random, 0);
            assertTrue(doc, any.matches(doc));
            for (int cut = 0; cut < doc.length(); cut++) {
                assertTrue(doc.substring(0, cut), any.isPrefix(doc.substring(0, cut)));
            }
        }
    }

    private static String randomJson(Random r, int depth) {
        int kind = depth > 3 ? r.nextInt(5) : r.nextInt(7);
        return switch (kind) {
            case 0 -> "null";
            case 1 -> r.nextBoolean() ? "true" : "false";
            case 2 -> Integer.toString(r.nextInt(2000) - 1000);
            case 3 -> String.format(java.util.Locale.ROOT, "%.3f", r.nextDouble() * 100);
            case 4 ->
                    "\"" + List.of("a", "é", "\\n", "\\u0041", " x", "日本").get(r.nextInt(6)) + "\"";
            case 5 -> {
                List<String> items = new ArrayList<>();
                for (int k = r.nextInt(4); k > 0; k--) {
                    items.add(randomJson(r, depth + 1));
                }
                yield "[" + String.join(r.nextBoolean() ? "," : ", ", items) + "]";
            }
            default -> {
                List<String> items = new ArrayList<>();
                for (int k = r.nextInt(4); k > 0; k--) {
                    items.add("\"k" + k + "\":" + randomJson(r, depth + 1));
                }
                yield "{" + String.join(",", items) + "}";
            }
        };
    }
}

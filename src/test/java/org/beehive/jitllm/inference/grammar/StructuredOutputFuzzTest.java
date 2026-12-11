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
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

import java.io.ByteArrayOutputStream;
import java.nio.ByteBuffer;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.CodingErrorAction;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Random;
import java.util.Set;
import org.beehive.jitllm.inference.Logits;
import org.beehive.jitllm.inference.sampler.ProcessingSampler;
import org.beehive.jitllm.inference.sampler.SamplingParams;
import org.junit.Test;

/**
 * Random logits through the real sampler, constrained by the grammar: whatever gets sampled, the
 * output must be valid UTF-8, parse as JSON and satisfy the schema (checked by an independent
 * validator), and end of sequence must come exactly when it is complete.
 *
 * <p>The scores are noise for a while, so the walk wanders through the grammar; then closing tokens
 * are boosted so every run ends, as a model eventually does.
 */
public class StructuredOutputFuzzTest {

    private static final byte[][] TOKENS = SyntheticVocabulary.build(20_000, 11);
    private static final int EOS = SyntheticVocabulary.eos(TOKENS);
    private static final TokenVocabulary VOCAB = TokenVocabulary.of(TOKENS, Set.of(EOS));

    private static final List<String> SCHEMAS =
            List.of(
                    "{\"type\":\"object\",\"properties\":{"
                            + "\"name\":{\"type\":\"string\",\"maxLength\":40},"
                            + "\"age\":{\"type\":\"integer\",\"minimum\":0,\"maximum\":150},"
                            + "\"email\":{\"type\":\"string\",\"format\":\"email\"},"
                            + "\"score\":{\"type\":\"number\"},"
                            + "\"tags\":{\"type\":\"array\",\"items\":{\"enum\":[\"math\",\"poetry\",\"code\"]},"
                            + "\"minItems\":1,\"maxItems\":4},"
                            + "\"active\":{\"type\":\"boolean\"},"
                            + "\"address\":{\"type\":\"object\",\"properties\":{"
                            + "\"city\":{\"type\":\"string\"},\"zip\":{\"type\":[\"string\",\"null\"]}},"
                            + "\"required\":[\"city\"]}},"
                            + "\"required\":[\"name\",\"age\",\"tags\"]}",
                    "{\"$defs\":{\"node\":{\"type\":\"object\",\"properties\":{"
                            + "\"value\":{\"type\":\"integer\"},"
                            + "\"children\":{\"type\":\"array\",\"items\":{\"$ref\":\"#/$defs/node\"},"
                            + "\"maxItems\":2}},\"required\":[\"value\"]}},"
                            + "\"$ref\":\"#/$defs/node\"}",
                    "{\"anyOf\":[{\"type\":\"string\",\"pattern\":\"^[A-Z]{2}-\\\\d{3}$\"},"
                            + "{\"type\":\"array\",\"prefixItems\":[{\"type\":\"boolean\"},{\"const\":\"x\"}],"
                            + "\"items\":false},{\"type\":\"null\"}]}",
                    "{\"type\":\"object\",\"additionalProperties\":{\"type\":\"integer\"}}",
                    "{\"type\":\"object\",\"properties\":{\"when\":{\"type\":\"string\",\"format\":\"date-time\"},"
                            + "\"id\":{\"type\":\"string\",\"format\":\"uuid\"}},\"required\":[\"when\",\"id\"]}",
                    "{}");

    private static final int[] CLOSERS = {'"', '}', ']', '0'};

    @Test
    public void randomGenerationsAlwaysSatisfyTheSchema() throws Exception {
        for (String schema : SCHEMAS) {
            StructuredOutput out = StructuredOutput.jsonSchema(schema);
            for (int seed = 0; seed < 25; seed++) {
                String text = generate(out, seed);
                // Extra properties of an additionalProperties schema may repeat a key: a
                // context-free grammar cannot rule that out (documented).
                Object value = Json.parse(text, true);
                assertNull(schema + "\n" + text, SchemaValidator.check(schema, value));
                assertTrue(GrammarMatcher.matches(out.grammar(), text));
            }
        }
    }

    @Test
    public void randomJsonObjectsParse() throws Exception {
        StructuredOutput out = StructuredOutput.jsonObject();
        for (int seed = 0; seed < 40; seed++) {
            String text = generate(out, seed);
            assertTrue(text, Json.parse(text, true) instanceof java.util.Map);
        }
    }

    @Test
    public void randomRegexAndChoiceOutputsMatch() throws Exception {
        String pattern = "(\\d{1,3}\\.){3}\\d{1,3}|[a-z]+@[a-z]+\\.(com|org)";
        StructuredOutput regex = StructuredOutput.regex(pattern);
        StructuredOutput choice =
                StructuredOutput.choice(List.of("positive", "negative", "neutral", "café"));
        for (int seed = 0; seed < 25; seed++) {
            assertTrue(java.util.regex.Pattern.matches(pattern, generate(regex, seed)));
            assertTrue(
                    List.of("positive", "negative", "neutral", "café")
                            .contains(generate(choice, seed)));
        }
    }

    /** One generation with the grammar, noise for the first tokens and closers boosted after. */
    private static String generate(StructuredOutput out, long seed)
            throws CharacterCodingException {
        GrammarLogitsProcessor processor = out.processor(VOCAB);
        ProcessingSampler sampler =
                new ProcessingSampler(
                        TOKENS.length,
                        SamplingParams.of(1f, 1f, seed).withLogitsProcessors(List.of(processor)));
        Random noise = new Random(seed * 31 + 7);
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        for (int step = 0; step < 4000; step++) {
            float[] row = new float[TOKENS.length];
            for (int t = 0; t < row.length; t++) {
                row[t] = noise.nextFloat() * 6f;
            }
            if (step > 30) {
                for (int c : CLOSERS) {
                    row[c] += 12f;
                }
            }
            row[EOS] += 30f; // taken whenever the grammar allows it
            int token = sampler.sampleToken(logits(row));
            if (token == EOS) {
                assertTrue(processor.isAccepting());
                String text =
                        StandardCharsets.UTF_8
                                .newDecoder()
                                .onMalformedInput(CodingErrorAction.REPORT)
                                .decode(ByteBuffer.wrap(bytes.toByteArray()))
                                .toString();
                return text;
            }
            bytes.writeBytes(TOKENS[token]);
        }
        throw new AssertionError("no end of sequence in 4000 tokens: " + bytes);
    }

    private static Logits logits(float[] values) {
        return new Logits() {
            @Override
            public int size() {
                return values.length;
            }

            @Override
            public float get(int index) {
                return values[index];
            }

            @Override
            public void divideInPlace(int from, int to, float value) {
                for (int i = from; i < to; i++) {
                    values[i] /= value;
                }
            }

            @Override
            public void softmaxInPlace(int from, int to) {
                throw new UnsupportedOperationException();
            }
        };
    }

    @Test
    public void theSyntheticVocabularyIsWhatItSays() {
        assertEquals(20_000, TOKENS.length);
        assertEquals(null, TOKENS[EOS]);
    }
}

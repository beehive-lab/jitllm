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
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.Set;
import org.beehive.jitllm.inference.Logits;
import org.beehive.jitllm.inference.sampler.ProcessingSampler;
import org.beehive.jitllm.inference.sampler.SamplingParams;
import org.junit.Test;

/** The constraint driving a real sampler over a toy vocabulary. */
public class GrammarConstraintTest {

    private static final int STOP = 12;
    private static final int CONTROL = 11;

    /** Token bytes: a few pieces, one split character (é as two tokens), a control and a stop. */
    private static byte[] bytes(int token) {
        return switch (token) {
            case 0 -> b("{");
            case 1 -> b("\"");
            case 2 -> b("a");
            case 3 -> b("}");
            case 4 -> b(":");
            case 5 -> b(" ");
            case 6 -> b("1");
            case 7 -> b("\"a\"");
            case 8 -> b("xyz");
            case 9 -> new byte[] {(byte) 0xC3}; // first half of é
            case 10 -> new byte[] {(byte) 0xA9}; // second half of é
            default -> null; // control and stop tokens have no bytes
        };
    }

    private static byte[] b(String s) {
        return s.getBytes(StandardCharsets.UTF_8);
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
                throw new UnsupportedOperationException();
            }

            @Override
            public void softmaxInPlace(int from, int to) {
                throw new UnsupportedOperationException();
            }
        };
    }

    /** Runs until the stop token; the model "prefers" the tokens in {@code preference} order. */
    private static String generate(String gbnf, float temperature, int[] preference) {
        Object owner = new Object(); // a fresh trie per test vocabulary
        GrammarConstraint constraint =
                new GrammarConstraint(
                        Grammar.parse(gbnf), owner, 13, GrammarConstraintTest::bytes, Set.of(STOP));
        ProcessingSampler sampler =
                new ProcessingSampler(
                        13, new SamplingParams(temperature, 1f, 0, 0f, 1f, 0f, 0f, 3L), constraint);
        float[] scores = new float[13];
        for (int i = 0; i < preference.length; i++) {
            scores[preference[i]] = 100f - i;
        }
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        for (int step = 0; step < 50; step++) {
            int token = sampler.sampleToken(logits(scores.clone()));
            if (token == STOP) {
                assertTrue(constraint.isComplete());
                return out.toString(StandardCharsets.UTF_8);
            }
            out.writeBytes(bytes(token));
        }
        throw new AssertionError("no stop token after 50 steps: " + out);
    }

    @Test
    public void greedyFollowsTheGrammarAgainstThePreferences() {
        // The model would rather say "xyz" forever and end immediately.
        String text = generate("root ::= \"{\\\"a\\\":1}\"", 0f, new int[] {STOP, 8, CONTROL, 5});
        assertEquals("{\"a\":1}", text);
    }

    @Test
    public void multiTokenPiecesAreUsedWhenTheyFit() {
        // "\"a\"" as one token is preferred over the single characters and fits.
        String text = generate("root ::= \"{\\\"a\\\":1}\"", 0f, new int[] {7, 1, 2});
        assertEquals("{\"a\":1}", text);
    }

    @Test
    public void aCharacterCanBeSpelledByTwoTokens() {
        String text = generate("root ::= \"é\"+", 0f, new int[] {STOP, 9, 10});
        assertEquals("é", text);
    }

    @Test
    public void samplingStaysInsideTheGrammar() {
        for (int seed = 0; seed < 20; seed++) {
            String text =
                    generate(
                            "root ::= (\"a\" | \"1\" | \" \"){1,5}",
                            2f,
                            new int[] {8, 2, 6, 5, STOP});
            assertTrue(text, text.matches("[a1 ]{1,5}"));
        }
    }

    @Test
    public void aGrammarNoTokenCanSpellIsReported() {
        GrammarConstraint constraint =
                new GrammarConstraint(
                        Grammar.parse("root ::= \"Q\""),
                        new Object(),
                        13,
                        GrammarConstraintTest::bytes,
                        Set.of(STOP));
        float[] scores = new float[13];
        assertThrows(IllegalStateException.class, () -> constraint.apply(scores));
    }

    @Test
    public void aGrammarNeedsAStopToken() {
        assertThrows(
                IllegalArgumentException.class,
                () ->
                        new GrammarConstraint(
                                Grammar.parse("root ::= \"a\""),
                                new Object(),
                                13,
                                GrammarConstraintTest::bytes,
                                Set.of()));
    }
}

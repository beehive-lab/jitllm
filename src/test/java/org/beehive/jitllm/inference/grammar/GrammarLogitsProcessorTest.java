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

import java.nio.IntBuffer;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.List;
import java.util.Set;
import org.junit.Test;

/** The token mask against brute force, EOS and control tokens, and failing loudly. */
public class GrammarLogitsProcessorTest {

    private static final byte[][] TOKENS = SyntheticVocabulary.build(6000, 3);
    private static final int EOS = SyntheticVocabulary.eos(TOKENS);
    private static final TokenVocabulary VOCAB = TokenVocabulary.of(TOKENS, Set.of(EOS));

    /** The tokens allowed after {@code prefix}, by matching each token on its own. */
    private static boolean[] bruteForce(Grammar grammar, String prefix) {
        GrammarMatcher m = GrammarMatcher.of(grammar);
        assertTrue(m.advance(prefix));
        int start = m.mark();
        boolean[] allowed = new boolean[TOKENS.length];
        for (int t = 0; t < TOKENS.length; t++) {
            if (t == EOS) {
                allowed[t] = m.isAccepting();
            } else if (TOKENS[t] != null) {
                m.reset(start);
                allowed[t] = m.advance(TOKENS[t]);
            }
        }
        return allowed;
    }

    private static int tokenOf(String text) {
        byte[] b = text.getBytes(StandardCharsets.UTF_8);
        for (int t = 0; t < TOKENS.length; t++) {
            if (TOKENS[t] != null && Arrays.equals(TOKENS[t], b)) {
                return t;
            }
        }
        throw new AssertionError("no token " + text);
    }

    /** Feeds {@code prefix} one byte-token at a time, then compares the mask to brute force. */
    private static void assertMaskMatchesBruteForce(StructuredOutput out, String prefix) {
        GrammarLogitsProcessor p = out.processor(VOCAB);
        for (byte b : prefix.getBytes(StandardCharsets.UTF_8)) {
            p.acceptToken(b & 0xFF); // ids 0..255 are the single bytes
        }
        float[] logits = new float[TOKENS.length];
        p.applyMask(logits);
        boolean[] expected = bruteForce(out.grammar(), prefix);
        for (int t = 0; t < TOKENS.length; t++) {
            assertEquals(
                    "token " + t + " after \"" + prefix + "\"",
                    expected[t],
                    logits[t] != Float.NEGATIVE_INFINITY);
        }
    }

    @Test
    public void maskEqualsBruteForce() {
        StructuredOutput schema =
                StructuredOutput.jsonSchema(
                        "{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\"},"
                                + "\"age\":{\"type\":\"integer\",\"minimum\":0,\"maximum\":150},"
                                + "\"tags\":{\"type\":\"array\",\"items\":{\"enum\":[\"math\",\"poetry\"]}}},"
                                + "\"required\":[\"name\"]}");
        for (String prefix :
                List.of(
                        "",
                        "{",
                        "{\"na",
                        "{\"name\": \"Ad",
                        "{\"name\": \"Ada\"",
                        "{\"name\": \"Ada\", \"age\": 1",
                        "{\"name\": \"Ada\", \"tags\": [\"ma",
                        "{\"name\": \"Ada\"}")) {
            assertMaskMatchesBruteForce(schema, prefix);
        }
        StructuredOutput any = StructuredOutput.jsonValue();
        for (String prefix : List.of("", "[1, {\"a\": \"caf", "[[[", "12", "\"x\\")) {
            assertMaskMatchesBruteForce(any, prefix);
        }
        assertMaskMatchesBruteForce(StructuredOutput.regex("\\d{3}-[a-z]+"), "12");
        assertMaskMatchesBruteForce(StructuredOutput.choice(List.of("yes", "no", "maybe")), "m");
    }

    @Test
    public void endOfSequenceOnlyWhereTheOutputIsComplete() {
        GrammarLogitsProcessor p = StructuredOutput.regex("ab+").processor(VOCAB);
        assertFalse(p.isAllowed(EOS));
        p.acceptToken('a');
        assertFalse(p.isAllowed(EOS));
        p.acceptToken('b');
        assertTrue(p.isAllowed(EOS));
        assertTrue(p.isAllowed('b'));
        p.acceptToken(EOS);
        assertTrue(p.isTerminated());
        float[] logits = new float[TOKENS.length];
        p.applyMask(logits);
        for (int t = 0; t < TOKENS.length; t++) {
            assertEquals(t == EOS, logits[t] != Float.NEGATIVE_INFINITY);
        }
    }

    @Test
    public void controlTokensAreNeverAllowed() {
        GrammarLogitsProcessor p = StructuredOutput.jsonValue().processor(VOCAB);
        float[] logits = new float[TOKENS.length];
        p.applyMask(logits);
        for (int t = 0; t < TOKENS.length; t++) {
            if (TOKENS[t] == null && t != EOS) {
                assertEquals(Float.NEGATIVE_INFINITY, logits[t], 0f);
            }
        }
        assertThrows(GrammarException.class, () -> p.acceptToken(EOS - 1));
    }

    @Test
    public void aDisallowedTokenFailsLoudly() {
        GrammarLogitsProcessor p = StructuredOutput.choice(List.of("yes", "no")).processor(VOCAB);
        GrammarException e = assertThrows(GrammarException.class, () -> p.acceptToken('x'));
        assertTrue(e.getMessage(), e.getMessage().contains("not allowed"));
        GrammarLogitsProcessor q = StructuredOutput.choice(List.of("yes", "no")).processor(VOCAB);
        q.acceptToken('n');
        assertThrows(GrammarException.class, () -> q.acceptToken(EOS));
        // Through the LogitsProcessor seam: the history carries the bad token.
        GrammarLogitsProcessor r = StructuredOutput.choice(List.of("yes", "no")).processor(VOCAB);
        assertThrows(
                GrammarException.class,
                () -> r.apply(IntBuffer.wrap(new int[] {'q'}), new float[TOKENS.length]));
    }

    @Test
    public void applyConsumesTheNewTokensOfTheHistory() {
        GrammarLogitsProcessor p = StructuredOutput.choice(List.of("yes", "no")).processor(VOCAB);
        int[] history = {'y', 'e', 's'};
        float[] logits = new float[TOKENS.length + 7]; // a padded row
        p.apply(IntBuffer.wrap(history, 0, 0), logits.clone());
        p.apply(IntBuffer.wrap(history, 0, 2), logits.clone());
        p.apply(IntBuffer.wrap(history, 0, 3), logits);
        assertTrue(p.isAccepting());
        for (int t = 0; t < logits.length; t++) {
            assertEquals(t == EOS, logits[t] != Float.NEGATIVE_INFINITY);
        }
    }

    @Test
    public void multiByteTokensAndSplitCharacters() {
        GrammarLogitsProcessor p = StructuredOutput.regex("caf[ée]").processor(VOCAB);
        p.acceptToken(tokenOf("caf"));
        byte[] e = "é".getBytes(StandardCharsets.UTF_8);
        assertTrue(p.isAllowed(e[0] & 0xFF));
        assertFalse(p.isAllowed(0xC4)); // a lead byte of something else
        p.acceptToken(e[0] & 0xFF); // half of é
        assertFalse(p.isAccepting());
        p.acceptToken(e[1] & 0xFF);
        assertTrue(p.isAccepting());
    }

    @Test
    public void rollbackRestoresTheState() {
        GrammarLogitsProcessor p = StructuredOutput.choice(List.of("yes", "no")).processor(VOCAB);
        p.acceptToken('y');
        p.acceptToken('e');
        p.rollback(2);
        assertTrue(p.isAllowed('n'));
        p.acceptToken('n');
        p.acceptToken('o');
        p.acceptToken(EOS);
        p.rollback(1);
        assertFalse(p.isTerminated());
        assertTrue(p.isAllowed(EOS));
    }

    @Test
    public void masksAreSharedAcrossProcessorsOfOneGrammar() {
        StructuredOutput out = StructuredOutput.jsonObject();
        CompiledGrammar compiled = out.compile(VOCAB);
        assertTrue(compiled == out.compile(VOCAB));
        GrammarLogitsProcessor a = out.processor(VOCAB);
        GrammarLogitsProcessor b = out.processor(VOCAB);
        float[] la = new float[TOKENS.length];
        float[] lb = new float[TOKENS.length];
        a.applyMask(la);
        b.applyMask(lb);
        assertTrue(Arrays.equals(la, lb));
    }
}

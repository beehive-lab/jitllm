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
package org.beehive.jitllm.tokenizer;

import static org.junit.Assert.assertEquals;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import org.junit.Test;

/**
 * The Tekken v15 pre-tokenizer ({@code tekken-num3}) that Mistral 5's vocabulary declares, and that
 * the earlier Tekken vocabularies keep their own.
 */
public class TekkenNum3PreTokenizerTest {

    /** Every byte's character and nothing merged: enough to see the pieces and the byte path. */
    private static DevstralTokenizer tokenizer(String pre) {
        List<String> tokens = new ArrayList<>();
        for (int b = 0; b < 256; b++) {
            tokens.add(new String(Character.toChars(DevstralTokenizer.BYTE_ENCODER.get(b))));
        }
        Map<String, Object> metadata = new HashMap<>();
        metadata.put("tokenizer.ggml.merges", new String[0]);
        if (pre != null) {
            metadata.put("tokenizer.ggml.pre", pre);
        }
        Vocabulary vocabulary = new Vocabulary(tokens.toArray(String[]::new), null);
        return new DevstralTokenizer(metadata, vocabulary);
    }

    private static final DevstralTokenizer NUM3 = tokenizer("tekken-num3");

    @Test
    public void numbersAreGroupedInThreesFromTheRight() {
        assertEquals(List.of("1", "234", "567"), NUM3.preTokenize("1234567"));
        assertEquals(List.of("12", "345"), NUM3.preTokenize("12345"));
        assertEquals(List.of("999"), NUM3.preTokenize("999"));
        assertEquals(List.of("x", "10", "000", " y"), NUM3.preTokenize("x10000 y"));
    }

    @Test
    public void wordsSplitAtCaseBoundaries() {
        assertEquals(List.of("Hello", "World"), NUM3.preTokenize("HelloWorld"));
        assertEquals(List.of("ABC"), NUM3.preTokenize("ABC"));
        assertEquals(List.of("HTTPServer"), NUM3.preTokenize("HTTPServer"));
        assertEquals(List.of(" hello", ",", " world", "!"), NUM3.preTokenize(" hello, world!"));
    }

    /** The pattern sees spaces and newlines as they are, not as the letters they byte-encode to. */
    @Test
    public void whitespaceIsSplitAsWhitespace() {
        assertEquals(List.of(" ", " hello"), NUM3.preTokenize("  hello"));
        assertEquals(List.of("a", "\n\n", "b"), NUM3.preTokenize("a\n\nb"));
        assertEquals(List.of("x", " /\n", "y"), NUM3.preTokenize("x /\ny"));
    }

    @Test
    public void encodingIsByteLevelAndDecodesBack() {
        String text = "Grüße, 1234567 Welt!\n\tok";
        List<Integer> ids = NUM3.encodeAsList(text);
        assertEquals(text.getBytes(java.nio.charset.StandardCharsets.UTF_8).length, ids.size());
        assertEquals(text, NUM3.decode(ids));
    }

    /** A vocabulary that declares another pre-tokenizer keeps the pattern it had. */
    @Test
    public void otherTekkenVocabulariesAreUnchanged() {
        DevstralTokenizer tekken = tokenizer("tekken");
        assertEquals(List.of("123", "456", "7"), tekken.preTokenize("1234567"));
        assertEquals(List.of("123", "456", "7"), tokenizer(null).preTokenize("1234567"));
    }
}

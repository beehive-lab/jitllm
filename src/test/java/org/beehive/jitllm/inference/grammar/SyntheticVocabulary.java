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

import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Random;
import java.util.Set;

/**
 * Synthetic byte-level vocabularies: every single byte (so any text is reachable), then multi-byte
 * pieces cut from a corpus of JSON, prose, digits, whitespace runs and non-ASCII text, the way BPE
 * merges would find them, then a block of control tokens and the end-of-sequence token last.
 */
final class SyntheticVocabulary {

    private SyntheticVocabulary() {}

    static final String CORPUS =
            "{\"name\": \"Ada Lovelace\", \"age\": 36, \"email\": \"ada@example.com\","
                    + " \"tags\": [\"math\", \"poetry\"], \"active\": true, \"score\": -12.5e3,"
                    + " \"address\": {\"city\": \"London\", \"zip\": null}}\n"
                    + "[1, 2, 3, {\"a\": [], \"b\": {}}, \"x\\\"y\\\\z\\n\", false]\n"
                    + "The quick brown fox jumps over the lazy dog. 0123456789 status ok error"
                    + " id type value items properties required\n"
                    + "    \t\t\n\n  café naïve 東京 😀 Ελληνικά — “quotes”\n"
                    + "red green blue small medium large yes no maybe 2024-01-31T12:00:00Z"
                    + " 550e8400-e29b-41d4-a716-446655440000\n";

    /** Pieces every vocabulary has, as real ones do. */
    static final java.util.List<String> FIXED =
            java.util.List.of(
                    "caf", "café", "\"", "\":", "\": ", "\",", "\", \"", "{\"", "\"}", "}", "]",
                    "[", ", ", ",", ":", "true", "false", "null", "  ", "\n", "0", "1", "12", "-");

    /**
     * @param size total token count; the last token is EOS, the 8 before it control tokens
     */
    static byte[][] build(int size, long seed) {
        Random random = new Random(seed);
        byte[] corpus = CORPUS.getBytes(StandardCharsets.UTF_8);
        Set<String> seen = new LinkedHashSet<>();
        List<byte[]> tokens = new ArrayList<>();
        for (int b = 0; b < 256; b++) {
            tokens.add(new byte[] {(byte) b});
            seen.add(key(new byte[] {(byte) b}));
        }
        for (String fixed : FIXED) {
            byte[] piece = fixed.getBytes(StandardCharsets.UTF_8);
            if (seen.add(key(piece))) {
                tokens.add(piece);
            }
        }
        int ordinary = size - 9;
        int attempts = 0;
        while (tokens.size() < ordinary) {
            byte[] piece;
            if (attempts++ % 3 == 0 || seen.size() > 20000) {
                // random byte strings make the vocabulary as large as a real one
                int length = 2 + random.nextInt(10);
                piece = new byte[length];
                for (int k = 0; k < length; k++) {
                    piece[k] =
                            (byte)
                                    (random.nextInt(4) == 0
                                            ? random.nextInt(256)
                                            : 'a' + random.nextInt(26));
                }
            } else {
                int start = random.nextInt(corpus.length - 1);
                int length = 2 + random.nextInt(Math.min(12, corpus.length - start - 1));
                piece = java.util.Arrays.copyOfRange(corpus, start, start + length);
            }
            if (seen.add(key(piece))) {
                tokens.add(piece);
            }
        }
        for (int k = 0; k < 8; k++) {
            tokens.add(null); // control tokens
        }
        tokens.add(null); // EOS: no bytes
        return tokens.toArray(byte[][]::new);
    }

    static int eos(byte[][] vocabulary) {
        return vocabulary.length - 1;
    }

    static TokenVocabulary vocabulary(int size, long seed) {
        byte[][] tokens = build(size, seed);
        return TokenVocabulary.of(tokens, Set.of(eos(tokens)));
    }

    private static String key(byte[] b) {
        return new String(b, StandardCharsets.ISO_8859_1);
    }
}

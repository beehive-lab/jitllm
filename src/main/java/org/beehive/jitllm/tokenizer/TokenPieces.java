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

import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.Map;

/**
 * Decodes one vocabulary entry to the raw bytes it contributes to the output, for {@link
 * Tokenizer#tokenBytes(int)}. Unlike {@code decode}, nothing here turns bytes into a {@code
 * String}, so a token holding part of a UTF-8 character keeps its exact bytes.
 */
final class TokenPieces {

    private TokenPieces() {}

    /**
     * A byte-level BPE piece (GPT-2 alphabet): every code point maps back through {@code
     * byteDecoder}; one outside the alphabet stands for itself, UTF-8 encoded.
     */
    static byte[] byteLevel(String piece, Map<Integer, Integer> byteDecoder) {
        ByteArrayOutputStream out = new ByteArrayOutputStream(piece.length());
        piece.codePoints()
                .forEach(
                        cp -> {
                            Integer b = byteDecoder.get(cp);
                            if (b != null) {
                                out.write(b);
                            } else {
                                out.writeBytes(
                                        new String(Character.toChars(cp))
                                                .getBytes(StandardCharsets.UTF_8));
                            }
                        });
        return out.toByteArray();
    }

    /**
     * A SentencePiece piece: {@code <0xXX>} is the byte {@code XX}, anything else is UTF-8 text
     * with {@code ▁} standing for a space.
     */
    static byte[] sentencePiece(String piece) {
        if (piece.length() == 6 && piece.startsWith("<0x") && piece.endsWith(">")) {
            try {
                return new byte[] {(byte) Integer.parseInt(piece.substring(3, 5), 16)};
            } catch (NumberFormatException e) {
                // not a byte token after all
            }
        }
        return piece.replace('▁', ' ').getBytes(StandardCharsets.UTF_8);
    }
}

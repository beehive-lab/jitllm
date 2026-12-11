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

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNull;

import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;
import org.junit.Test;

/**
 * {@link Tokenizer#tokenBytes(int)}: the exact bytes, partial UTF-8 included; control tokens none.
 */
public class TokenBytesTest {

    @Test
    public void byteLevelTokensDecodeToTheirByte() {
        Qwen3Tokenizer qwen = TestVocabularies.qwen(TestVocabularies.QWEN_MARKERS);
        // One token per byte of the alphabet, then the control block.
        java.util.Set<Integer> seen = new java.util.HashSet<>();
        for (int t = 0; t < 256; t++) {
            byte[] got = qwen.tokenBytes(t);
            assertEquals(1, got.length);
            seen.add(got[0] & 0xFF);
        }
        assertEquals(256, seen.size());
        assertNull(qwen.tokenBytes(qwen.getSpecialTokens().get("<|im_end|>")));
        assertNull(qwen.tokenBytes(qwen.getSpecialTokens().get("<tool_call>")));
        // Qwen decodes <think> as text, so its bytes are its text, as decode() prints it.
        int think = qwen.getThinkStartToken();
        assertArrayEquals(
                qwen.decode(List.of(think)).getBytes(StandardCharsets.UTF_8),
                qwen.tokenBytes(think));
    }

    @Test
    public void aSpaceAndAPartialCharacterKeepTheirBytes() {
        Qwen3Tokenizer qwen = TestVocabularies.qwen(List.of());
        List<Integer> space = qwen.encodeAsList(" ");
        assertArrayEquals(new byte[] {' '}, qwen.tokenBytes(space.get(0)));
        // é is two byte tokens here; each keeps half of the character.
        List<Integer> e = qwen.encodeAsList("é");
        assertArrayEquals(new byte[] {(byte) 0xC3}, qwen.tokenBytes(e.get(0)));
        assertArrayEquals(new byte[] {(byte) 0xA9}, qwen.tokenBytes(e.get(1)));
        LlamaTokenizer llama = TestVocabularies.llama();
        assertArrayEquals(new byte[] {'\n'}, llama.tokenBytes(llama.encodeAsList("\n").get(0)));
        assertNull(llama.tokenBytes(llama.getSpecialTokens().get("<|eot_id|>")));
    }

    @Test
    public void sentencePieceTokens() {
        String[] tokens = {
            "<unk>", "<s>", "</s>", "<0x00>", "<0x0A>", "<0xC3>", "▁hello", "caf", "é"
        };
        int[] types = {2, 3, 3, 6, 6, 6, 1, 1, 1};
        MistralTokenizer mistral =
                new MistralTokenizer(
                        Map.of("tokenizer.ggml.token_type", types), new Vocabulary(tokens, null));
        assertNull(mistral.tokenBytes(1));
        assertArrayEquals(new byte[] {'\n'}, mistral.tokenBytes(4));
        assertArrayEquals(new byte[] {(byte) 0xC3}, mistral.tokenBytes(5));
        assertArrayEquals(" hello".getBytes(StandardCharsets.UTF_8), mistral.tokenBytes(6));
        assertArrayEquals("é".getBytes(StandardCharsets.UTF_8), mistral.tokenBytes(8));
    }
}

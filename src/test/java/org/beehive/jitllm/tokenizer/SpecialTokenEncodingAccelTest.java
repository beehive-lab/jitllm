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
import static org.junit.Assume.assumeTrue;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import org.beehive.jitllm.golden.GoldenFixture;
import org.beehive.jitllm.golden.GoldenFixture.Fixture;
import org.beehive.jitllm.model.loader.ModelLoader;
import org.junit.Test;

/**
 * Class B (fixtures, tokenizer only): {@code encode(text, allowedSpecial)} returns each allowed
 * special token as its id, between the ordinary encodings of the text around it. It used to drop
 * the special tokens altogether.
 */
public class SpecialTokenEncodingAccelTest {

    @Test
    public void llamaKeepsItsHeaderTokens() throws Exception {
        check(
                Fixture.LLAMA_3_2_1B_Q8_0,
                "<|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>",
                List.of("<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"));
    }

    @Test
    public void qwen3KeepsItsTurnTokens() throws Exception {
        check(
                Fixture.QWEN3_0_6B_F16,
                "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n",
                List.of("<|im_start|>", "<|im_end|>"));
    }

    private static void check(Fixture fixture, String text, List<String> specials)
            throws Exception {
        Path path = GoldenFixture.locate(fixture);
        assumeTrue("environment absent: " + GoldenFixture.absentMessage(fixture), path != null);
        Tokenizer tokenizer = ModelLoader.loadModel(path, 512, false, false).tokenizer();
        List<Integer> expected = new ArrayList<>();
        for (String chunk : Tokenizer.splitOnSpecials(text, Set.copyOf(specials))) {
            if (specials.contains(chunk)) {
                expected.add(tokenizer.getSpecialTokens().get(chunk));
            } else {
                expected.addAll(tokenizer.encode(chunk, Set.of()));
            }
        }
        List<Integer> got = tokenizer.encode(text, Set.copyOf(specials));
        assertEquals(expected, got);
        assertEquals(
                "every special token is present",
                specials.size(),
                specials.stream()
                        .filter(s -> got.contains(tokenizer.getSpecialTokens().get(s)))
                        .count());
        assertEquals("it decodes back to the text", text, tokenizer.decode(got));
    }
}

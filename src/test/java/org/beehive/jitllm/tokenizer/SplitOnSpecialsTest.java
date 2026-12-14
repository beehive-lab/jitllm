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

import java.util.List;
import java.util.Set;
import org.junit.Test;

/** The split behind {@code encode(text, allowedSpecial)}: special tokens stay in the result. */
public class SplitOnSpecialsTest {

    @Test
    public void specialTokensAreKeptAsTheirOwnChunks() {
        assertEquals(
                List.of("<|im_start|>", "user\nhi", "<|im_end|>", "\n"),
                Tokenizer.splitOnSpecials(
                        "<|im_start|>user\nhi<|im_end|>\n", Set.of("<|im_start|>", "<|im_end|>")));
    }

    @Test
    public void adjacentSpecialsAndEdgesLeaveNoEmptyChunks() {
        assertEquals(
                List.of("<a>", "<b>", "x"),
                Tokenizer.splitOnSpecials("<a><b>x", Set.of("<a>", "<b>")));
        assertEquals(List.of(), Tokenizer.splitOnSpecials("", Set.of("<a>")));
        assertEquals(List.of("plain"), Tokenizer.splitOnSpecials("plain", Set.of()));
    }

    @Test
    public void theLongerSpecialWinsWhereTwoMatch() {
        assertEquals(
                List.of("<tool_call>", "{}", "</tool_call>"),
                Tokenizer.splitOnSpecials(
                        "<tool_call>{}</tool_call>",
                        Set.of("<tool", "<tool_call>", "</tool_call>")));
    }

    @Test
    public void regexCharactersInSpecialsAreLiteral() {
        assertEquals(
                List.of("a", "[INST]", "b", "|.*|"),
                Tokenizer.splitOnSpecials("a[INST]b|.*|", Set.of("[INST]", "|.*|")));
    }
}

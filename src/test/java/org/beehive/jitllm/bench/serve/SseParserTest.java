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
package org.beehive.jitllm.bench.serve;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;

import java.util.ArrayList;
import java.util.List;
import org.junit.Test;

public class SseParserTest {

    private static List<String> events(String stream) {
        SseParser p = new SseParser();
        List<String> out = new ArrayList<>();
        for (String line : stream.split("\n", -1)) {
            String e = p.accept(line);
            if (e != null) {
                out.add(e);
            }
        }
        String tail = p.flush();
        if (tail != null) {
            out.add(tail);
        }
        return out;
    }

    @Test
    public void openAiStreamWithUsageAndDone() {
        String stream =
                """
                data: {"choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}

                : keep-alive

                data: {"choices":[{"index":0,"delta":{"content":"Hel"}}],"usage":null}

                data: {"choices":[{"index":0,"delta":{"content":"lo"}}],"usage":null}

                data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

                data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":2,"total_tokens":14}}

                data: [DONE]

                """;
        List<String> e = events(stream);
        assertEquals(6, e.size());
        assertEquals("[DONE]", e.get(5));

        // The opening role chunk carries no text: it must not count as the first token.
        OpenAiStreamClient.Chunk role = OpenAiStreamClient.parseChunk(e.get(0), true);
        assertNull(role.text());
        OpenAiStreamClient.Chunk hel = OpenAiStreamClient.parseChunk(e.get(1), true);
        assertEquals("Hel", hel.text());
        assertEquals(-1, hel.completionTokens());
        OpenAiStreamClient.Chunk finish = OpenAiStreamClient.parseChunk(e.get(3), true);
        assertNull(finish.text());
        OpenAiStreamClient.Chunk usage = OpenAiStreamClient.parseChunk(e.get(4), true);
        assertNull(usage.text());
        assertEquals(12, usage.promptTokens());
        assertEquals(2, usage.completionTokens());
    }

    @Test
    public void multiLineDataJoinsAndFieldsWithoutSpaceParse() {
        List<String> e = events("event: message\nid: 3\ndata:a\ndata: b\nretry: 10\n\n");
        assertEquals(List.of("a\nb"), e);
    }

    @Test
    public void lastEventWithoutBlankLineIsFlushed() {
        assertEquals(List.of("x", "[DONE]"), events("data: x\n\ndata: [DONE]"));
    }

    @Test
    public void completionsTextAndErrors() {
        OpenAiStreamClient.Chunk c =
                OpenAiStreamClient.parseChunk(
                        "{\"choices\":[{\"index\":0,\"text\":\" world\"}]}", false);
        assertEquals(" world", c.text());
        OpenAiStreamClient.Chunk err =
                OpenAiStreamClient.parseChunk("{\"error\":{\"message\":\"too long\"}}", true);
        assertEquals("too long", err.error());
        assertNotNull(OpenAiStreamClient.parseChunk("not json", true).error());
    }
}

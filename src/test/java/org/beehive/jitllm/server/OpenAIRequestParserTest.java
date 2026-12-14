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
package org.beehive.jitllm.server;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import java.util.List;
import java.util.Map;
import org.beehive.jitllm.api.ChatContent;
import org.beehive.jitllm.api.ChatMessage;
import org.beehive.jitllm.api.ChatRole;
import org.junit.Test;

/** Request bodies into typed requests, without a server: defaults, field rules, the 400s. */
public class OpenAIRequestParserTest {

    private static ChatCompletionRequest chat(String json) {
        return OpenAIRequestParser.chat(Json.parseObject(json));
    }

    private static CompletionRequest completion(String json) {
        return OpenAIRequestParser.completion(Json.parseObject(json));
    }

    private static String chatError(String json) {
        return assertThrows(InvalidRequestException.class, () -> chat(json)).getMessage();
    }

    private static String text(ChatMessage m) {
        return ((ChatContent.Text) m.content().get(0)).text();
    }

    private static final String HI = "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]";

    // ---- chat ----------------------------------------------------------------------------

    @Test
    public void chatDefaults() {
        ChatCompletionRequest r = chat(HI + "}");

        assertEquals(1, r.messages().size());
        assertEquals(ChatRole.USER, r.messages().get(0).role());
        assertEquals("Hi", text(r.messages().get(0)));
        assertNull(r.model());
        assertEquals(256, r.maxTokens());
        assertEquals(0.0f, r.temperature(), 0f);
        assertEquals(0.95f, r.topP(), 0f);
        assertEquals(1234L, r.seed());
        assertFalse(r.stream());
        assertFalse(r.includeUsage());
    }

    @Test
    public void chatReadsEveryModelledField() {
        ChatCompletionRequest r =
                chat(
                        HI
                                + ",\"model\":\"m\",\"max_tokens\":7,\"temperature\":0.5,"
                                + "\"top_p\":0.8,\"seed\":42,\"stream\":true,"
                                + "\"stream_options\":{\"include_usage\":true}}");

        assertEquals("m", r.model());
        assertEquals(7, r.maxTokens());
        assertEquals(0.5f, r.temperature(), 0f);
        assertEquals(0.8f, r.topP(), 0f);
        assertEquals(42L, r.seed());
        assertTrue(r.stream());
        assertTrue(r.includeUsage());
    }

    @Test
    public void maxCompletionTokensIsTheFallbackForMaxTokens() {
        assertEquals(9, chat(HI + ",\"max_completion_tokens\":9}").maxTokens());
        assertEquals(11, chat(HI + ",\"max_tokens\":11,\"max_completion_tokens\":9}").maxTokens());
    }

    /** Usage is a streaming option: asked for without streaming, it is ignored. */
    @Test
    public void includeUsageNeedsStream() {
        assertFalse(chat(HI + ",\"stream_options\":{\"include_usage\":true}}").includeUsage());
    }

    @Test
    public void rolesMapAndMissingFieldsDefault() {
        ChatCompletionRequest r =
                chat(
                        "{\"messages\":[{\"role\":\"system\",\"content\":\"s\"},"
                                + "{\"role\":\"assistant\",\"content\":\"a\"},{}]}");

        assertEquals(
                List.of(ChatRole.SYSTEM, ChatRole.ASSISTANT, ChatRole.USER),
                r.messages().stream().map(ChatMessage::role).toList());
        assertEquals("", text(r.messages().get(2)));
    }

    /**
     * A {@code tool} turn with plain text content is refused: the facade carries tool output only
     * as a tool result, which this parser does not build yet. Pinned so tool support changes it on
     * purpose.
     */
    @Test
    public void aTextToolTurnIsMalformed() {
        assertTrue(
                chatError("{\"messages\":[{\"role\":\"tool\",\"content\":\"t\"}]}")
                        .startsWith("Malformed request: "));
    }

    /** Mistyped scalars take their defaults rather than failing the request. */
    @Test
    public void mistypedScalarsAreLenient() {
        ChatCompletionRequest r =
                chat(HI + ",\"max_tokens\":\"9\",\"temperature\":\"hot\",\"stream\":\"yes\"}");

        assertEquals(256, r.maxTokens());
        assertEquals(0.0f, r.temperature(), 0f);
        assertFalse(r.stream());
    }

    @Test
    public void chatErrors() {
        assertEquals("'messages' must be a non-empty array", chatError("{}"));
        assertEquals("'messages' must be a non-empty array", chatError("{\"messages\":[]}"));
        assertEquals("'messages' must be a non-empty array", chatError("{\"messages\":\"hi\"}"));
        assertEquals(
                "Malformed request: unknown role: wizard",
                chatError("{\"messages\":[{\"role\":\"wizard\"}]}"));
        assertTrue(chatError("{\"messages\":[1]}").startsWith("Malformed request: "));
    }

    // ---- the raw body --------------------------------------------------------------------

    /**
     * Fields the records do not model yet stay readable, so later support needs no new plumbing.
     */
    @Test
    public void unknownFieldsStayInTheRawBody() {
        ChatCompletionRequest r = chat(HI + ",\"stop\":[\"\\n\"],\"n\":2}");

        assertEquals(List.of("\n"), r.raw().get("stop"));
        assertEquals(2, ((Number) r.raw().get("n")).intValue());
        assertEquals("baz", completion("{\"prompt\":\"p\",\"foo\":\"baz\"}").raw().get("foo"));
    }

    @Test
    public void theParsedRequestIsReadOnly() {
        ChatCompletionRequest r = chat(HI + "}");

        assertThrows(UnsupportedOperationException.class, () -> r.raw().put("x", 1));
        assertThrows(
                UnsupportedOperationException.class,
                () -> r.messages().add(ChatMessage.of(ChatRole.USER, "x")));
    }

    // ---- completions ---------------------------------------------------------------------

    @Test
    public void completionIsOneUserTurn() {
        CompletionRequest r = completion("{\"prompt\":\"The capital of France is\"}");

        assertEquals("The capital of France is", r.prompt());
        assertEquals(1, r.messages().size());
        assertEquals(ChatRole.USER, r.messages().get(0).role());
        assertEquals("The capital of France is", text(r.messages().get(0)));
        assertEquals(256, r.maxTokens());
    }

    /** {@code max_completion_tokens} is a chat field; text completions read only max_tokens. */
    @Test
    public void completionIgnoresMaxCompletionTokens() {
        assertEquals(256, completion("{\"prompt\":\"p\",\"max_completion_tokens\":9}").maxTokens());
        assertEquals(5, completion("{\"prompt\":\"p\",\"max_tokens\":5}").maxTokens());
    }

    /** A non-string prompt is served as its {@code toString()} form, as before. */
    @Test
    public void aNonStringPromptIsStringified() {
        Object parsed = Json.parseObject("{\"prompt\":42}").get("prompt");
        assertEquals(parsed.toString(), completion("{\"prompt\":42}").prompt());
    }

    @Test
    public void completionErrors() {
        for (String body : List.of("{}", "{\"prompt\":\"\"}", "{\"prompt\":null}")) {
            assertEquals(
                    body,
                    "'prompt' must be a non-empty string",
                    assertThrows(InvalidRequestException.class, () -> completion(body))
                            .getMessage());
        }
    }

    @Test
    public void theGeneratorSeesTheParsedFields() {
        InferenceService.Request req =
                chat(HI + ",\"max_tokens\":3,\"temperature\":0.2,\"top_p\":0.5,\"seed\":9}")
                        .toInferenceRequest();

        assertEquals(3, req.maxTokens());
        assertEquals(0.2f, req.temperature(), 0f);
        assertEquals(0.5f, req.topP(), 0f);
        assertEquals(9L, req.seed());
        assertEquals(1, req.messages().size());
    }

    @Test
    public void includeUsageReadsStreamOptions() {
        assertTrue(
                OpenAIRequestParser.includeUsage(
                        Map.of("stream_options", Map.of("include_usage", true))));
        assertFalse(OpenAIRequestParser.includeUsage(Map.of("stream_options", true)));
    }
}

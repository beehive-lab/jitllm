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
import org.beehive.jitllm.api.ToolSpec;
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
     * A {@code tool} turn with plain text content is a tool result, named after the assistant call
     * its {@code tool_call_id} answers. Until tool calling, this was a 400 "Malformed request"; it
     * changed on purpose.
     */
    @Test
    public void aToolTurnIsAToolResultForTheCallItAnswers() {
        ChatCompletionRequest r =
                chat(
                        "{\"messages\":[{\"role\":\"user\",\"content\":\"weather?\"},"
                                + "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":["
                                + "{\"id\":\"call_1\",\"type\":\"function\",\"function\":"
                                + "{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"Paris\\\"}\"}}]},"
                                + "{\"role\":\"tool\",\"tool_call_id\":\"call_1\",\"content\":\"sunny\"}]}");

        ChatMessage assistant = r.messages().get(1);
        assertEquals(ChatRole.ASSISTANT, assistant.role());
        assertEquals(
                List.of(new ChatContent.ToolCall("call_1", "get_weather", "{\"city\":\"Paris\"}")),
                assistant.content());
        ChatMessage tool = r.messages().get(2);
        assertEquals(ChatRole.TOOL, tool.role());
        assertEquals(
                List.of(new ChatContent.ToolResult("call_1", "get_weather", "sunny")),
                tool.content());
    }

    /** Text beside calls is kept, an object or empty argument string is accepted. */
    @Test
    public void assistantToolCallsKeepTheirTextAndNormaliseArguments() {
        ChatCompletionRequest r =
                chat(
                        "{\"messages\":[{\"role\":\"assistant\",\"content\":\"Let me check.\","
                                + "\"tool_calls\":[{\"id\":\"a\",\"type\":\"function\","
                                + "\"function\":{\"name\":\"f\",\"arguments\":{\"x\":1}}},"
                                + "{\"id\":\"b\",\"function\":{\"name\":\"g\",\"arguments\":\"\"}}]}]}");

        assertEquals(
                List.of(
                        new ChatContent.Text("Let me check."),
                        new ChatContent.ToolCall("a", "f", "{\"x\":1}"),
                        new ChatContent.ToolCall("b", "g", "{}")),
                r.messages().get(0).content());
    }

    /** A tool turn whose id matches no earlier call may name its tool itself (the legacy field). */
    @Test
    public void aToolTurnMayNameItsTool() {
        ChatCompletionRequest r =
                chat(
                        "{\"messages\":[{\"role\":\"tool\",\"tool_call_id\":\"x\","
                                + "\"name\":\"f\",\"content\":[{\"type\":\"text\",\"text\":\"o\"},"
                                + "{\"type\":\"text\",\"text\":\"k\"}]}]}");
        assertEquals(
                List.of(new ChatContent.ToolResult("x", "f", "ok")), r.messages().get(0).content());
    }

    @Test
    public void toolMessageErrors() {
        assertEquals(
                "messages[0].tool_call_id must be a non-empty string",
                chatError("{\"messages\":[{\"role\":\"tool\",\"content\":\"t\"}]}"));
        assertEquals(
                "messages[0].tool_call_id 'nope' answers no tool call of an earlier assistant"
                        + " message",
                chatError(
                        "{\"messages\":[{\"role\":\"tool\",\"tool_call_id\":\"nope\","
                                + "\"content\":\"t\"}]}"));
        assertEquals(
                "messages[0].tool_calls[0].function.arguments must be a JSON object, as a string",
                chatError(
                        "{\"messages\":[{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"a\","
                                + "\"function\":{\"name\":\"f\",\"arguments\":\"not json\"}}]}]}"));
        assertEquals(
                "messages[0].tool_calls[0].id must be a non-empty string",
                chatError(
                        "{\"messages\":[{\"role\":\"assistant\",\"tool_calls\":[{"
                                + "\"function\":{\"name\":\"f\"}}]}]}"));
        assertEquals(
                "messages[0].content: only text parts are supported",
                chatError(
                        "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":"
                                + "\"image_url\",\"image_url\":{\"url\":\"x\"}}]}]}"));
    }

    // ---- tools and tool_choice -----------------------------------------------------------

    private static final String WEATHER_TOOL =
            "{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
                    + "\"description\":\"Weather in a city\",\"parameters\":{\"type\":\"object\","
                    + "\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}";

    @Test
    public void toolsMapToToolSpecs() {
        ChatCompletionRequest r =
                chat(
                        HI
                                + ",\"tools\":["
                                + WEATHER_TOOL
                                + ",{\"type\":\"function\",\"function\":{\"name\":\"now\"}}]}");

        assertEquals(2, r.tools().size());
        ToolSpec weather = r.tools().get(0);
        assertEquals("get_weather", weather.name());
        assertEquals("Weather in a city", weather.description());
        assertEquals(
                Json.parseObject(
                        "{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},"
                                + "\"required\":[\"city\"]}"),
                Json.parseObject(weather.parametersJsonSchema()));
        assertEquals(
                new ToolSpec("now", "", OpenAIRequestParser.EMPTY_PARAMETERS), r.tools().get(1));
        assertEquals(ChatCompletionRequest.ToolChoice.AUTO, r.toolChoice());
        assertTrue(r.callsTools());
        assertEquals(r.tools(), r.toInferenceRequest().tools());
    }

    /** {@code none} keeps the tools away from the model and the reply unparsed. */
    @Test
    public void toolChoiceNoneOffersNoTools() {
        ChatCompletionRequest r =
                chat(HI + ",\"tools\":[" + WEATHER_TOOL + "],\"tool_choice\":\"none\"}");
        assertEquals(ChatCompletionRequest.ToolChoice.NONE, r.toolChoice());
        assertFalse(r.callsTools());
        assertEquals(List.of(), r.toInferenceRequest().tools());
        assertEquals(
                ChatCompletionRequest.ToolChoice.AUTO,
                chat(HI + ",\"tools\":[" + WEATHER_TOOL + "],\"tool_choice\":\"auto\"}")
                        .toolChoice());
        assertFalse("no tools, nothing to call", chat(HI + "}").callsTools());
    }

    /** Settings that promise a call are refused until constrained decoding can keep the promise. */
    @Test
    public void forcedToolChoicesAreNotSupportedYet() {
        String tools = ",\"tools\":[" + WEATHER_TOOL + "]";
        assertEquals(
                "tool_choice 'required' is not supported yet: forcing a tool call needs"
                        + " constrained decoding, which this server does not do yet. Use 'auto'.",
                chatError(HI + tools + ",\"tool_choice\":\"required\"}"));
        assertEquals(
                "tool_choice naming a function is not supported yet: forcing a call to"
                        + " 'get_weather' needs constrained decoding, which this server does not"
                        + " do yet. Use 'auto'.",
                chatError(
                        HI
                                + tools
                                + ",\"tool_choice\":{\"type\":\"function\","
                                + "\"function\":{\"name\":\"get_weather\"}}}"));
        assertEquals(
                "tool_choice names 'other', which is not in 'tools'",
                chatError(
                        HI
                                + tools
                                + ",\"tool_choice\":{\"type\":\"function\","
                                + "\"function\":{\"name\":\"other\"}}}"));
        assertTrue(
                chatError(HI + tools + ",\"tool_choice\":\"sometimes\"}")
                        .startsWith("tool_choice must be 'none', 'auto', 'required' or"));
    }

    @Test
    public void toolErrors() {
        assertEquals("'tools' must be an array", chatError(HI + ",\"tools\":{}}"));
        assertEquals(
                "tools[0].type must be 'function'",
                chatError(HI + ",\"tools\":[{\"type\":\"code_interpreter\"}]}"));
        assertEquals(
                "tools[0].function.name must be a non-empty string",
                chatError(HI + ",\"tools\":[{\"type\":\"function\",\"function\":{}}]}"));
        assertEquals(
                "tools[0].function.parameters must be a JSON Schema object",
                chatError(
                        HI
                                + ",\"tools\":[{\"type\":\"function\",\"function\":"
                                + "{\"name\":\"f\",\"parameters\":[]}}]}"));
        assertEquals(
                "tools: 'get_weather' is declared twice",
                chatError(HI + ",\"tools\":[" + WEATHER_TOOL + "," + WEATHER_TOOL + "]}"));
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

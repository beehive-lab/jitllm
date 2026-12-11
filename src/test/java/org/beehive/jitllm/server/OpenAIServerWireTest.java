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

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.function.Consumer;
import org.junit.After;
import org.junit.Test;

/**
 * The server's wire format end to end, over HTTP, with a stub generator: status codes, error
 * messages, response bodies and SSE framing for every endpoint. These pin what a client sees, so a
 * change to how requests are parsed or routed cannot change it unnoticed.
 */
public class OpenAIServerWireTest {

    private static final String MODEL = "stub";
    private static final int CTX = 4096;

    /**
     * Streams "Hel" then "lo" (or {@link #pieces}), records the request it was given. With a {@link
     * #toolCalls} parser it stands for a tool-capable model.
     */
    private static final class StubGenerator implements OpenAIServer.Generator {
        final boolean greedyOnly;
        final List<InferenceService.Request> requests = new ArrayList<>();
        RuntimeException failure;
        List<String> pieces = List.of("Hel", "lo");
        boolean stopped = true;
        Optional<ToolCallParser> toolCalls = Optional.empty();

        StubGenerator(boolean greedyOnly) {
            this.greedyOnly = greedyOnly;
        }

        @Override
        public InferenceService.Result generate(
                InferenceService.Request request, Consumer<String> onToken) {
            requests.add(request);
            if (failure != null) {
                throw failure;
            }
            if (onToken != null) {
                pieces.forEach(onToken);
            }
            return new InferenceService.Result(String.join("", pieces), 15, 2, stopped, 4);
        }

        @Override
        public Optional<ToolCallParser> toolCallParser() {
            return toolCalls;
        }

        @Override
        public boolean greedyOnly() {
            return greedyOnly;
        }

        @Override
        public void close() {}
    }

    private StubGenerator generator;
    private OpenAIServer server;

    private void start(boolean greedyOnly) throws Exception {
        generator = new StubGenerator(greedyOnly);
        server = new OpenAIServer(generator, MODEL, false, CTX);
        server.start("127.0.0.1", 0);
    }

    @After
    public void stop() {
        if (server != null) {
            server.close();
        }
    }

    private HttpResponse<String> send(String method, String path, String body) throws Exception {
        HttpRequest.Builder b =
                HttpRequest.newBuilder(URI.create("http://127.0.0.1:" + server.port() + path))
                        .timeout(Duration.ofSeconds(10));
        b.method(
                method,
                body == null
                        ? HttpRequest.BodyPublishers.noBody()
                        : HttpRequest.BodyPublishers.ofString(body));
        return HttpClient.newHttpClient().send(b.build(), HttpResponse.BodyHandlers.ofString());
    }

    /** {@code created} is the wall clock; everything else is fixed. */
    private static String stable(String body) {
        return body.replaceAll("\"created\":\\d{6,}", "\"created\":T");
    }

    private void assertError(HttpResponse<String> r, int status, String message) {
        assertEquals(r.body(), status, r.statusCode());
        assertEquals(
                "application/json; charset=utf-8",
                r.headers().firstValue("Content-Type").orElse(null));
        assertEquals(
                Map.of("error", Map.of("message", message, "type", "invalid_request_error")),
                Json.parseObject(r.body()));
    }

    private static final String CHAT = "/v1/chat/completions";
    private static final String COMPLETIONS = "/v1/completions";
    private static final String HI = "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]";

    // ---- simple endpoints -------------------------------------------------------------------

    @Test
    public void healthAndModels() throws Exception {
        start(false);
        HttpResponse<String> health = send("GET", "/health", null);
        assertEquals(200, health.statusCode());
        assertEquals("{\"status\":\"ok\"}", health.body());

        HttpResponse<String> models = send("GET", "/v1/models", null);
        assertEquals(200, models.statusCode());
        assertEquals(
                "{\"object\":\"list\",\"data\":[{\"id\":\"stub\",\"object\":\"model\","
                        + "\"created\":0,\"owned_by\":\"jitllm\",\"context_length\":4096}]}",
                models.body());
    }

    @Test
    public void indexPageAndUnknownPaths() throws Exception {
        start(false);
        HttpResponse<String> index = send("GET", "/", null);
        assertEquals(200, index.statusCode());
        assertEquals("text/html; charset=utf-8", index.headers().firstValue("Content-Type").get());
        assertEquals(true, index.body().contains("<code>stub</code>"));
        assertEquals(true, index.body().contains(":" + server.port() + "/v1/chat/completions"));
        assertError(send("GET", "/nope", null), 404, "Not found");
    }

    // ---- request errors ---------------------------------------------------------------------

    @Test
    public void completionErrors() throws Exception {
        start(false);
        assertError(send("GET", CHAT, null), 405, "Method not allowed — use POST");
        assertError(send("GET", COMPLETIONS, null), 405, "Method not allowed — use POST");
        assertError(send("POST", CHAT, "{bad"), 400, "Invalid JSON body: " + jsonError("{bad"));
        assertError(send("POST", CHAT, "{}"), 400, "'messages' must be a non-empty array");
        assertError(
                send("POST", CHAT, "{\"messages\":[]}"),
                400,
                "'messages' must be a non-empty array");
        assertError(
                send("POST", CHAT, "{\"messages\":[{\"role\":\"wizard\",\"content\":\"x\"}]}"),
                400,
                "Malformed request: unknown role: wizard");
        assertError(send("POST", COMPLETIONS, "{}"), 400, "'prompt' must be a non-empty string");
        assertError(
                send("POST", COMPLETIONS, "{\"prompt\":\"\"}"),
                400,
                "'prompt' must be a non-empty string");
        assertError(
                send("POST", CHAT, HI + ",\"model\":\"other\"}"),
                400,
                OpenAIServer.validationError("other", MODEL, 256, 2, CTX));
        assertError(
                send("POST", COMPLETIONS, "{\"prompt\":\"Hi\",\"max_tokens\":4096}"),
                400,
                OpenAIServer.validationError(null, MODEL, 4096, 2, CTX));
        assertEquals("no request reached the generator", 0, generator.requests.size());
    }

    private static String jsonError(String raw) {
        try {
            Json.parseObject(raw);
            throw new AssertionError("expected a parse failure");
        } catch (RuntimeException e) {
            return e.getMessage();
        }
    }

    @Test
    public void aNonObjectMessageIsMalformed() throws Exception {
        start(false);
        HttpResponse<String> r = send("POST", CHAT, "{\"messages\":[1]}");
        assertEquals(400, r.statusCode());
        @SuppressWarnings("unchecked")
        Map<String, Object> error = (Map<String, Object>) Json.parseObject(r.body()).get("error");
        assertEquals(true, ((String) error.get("message")).startsWith("Malformed request: "));
    }

    @Test
    public void greedyOnlyRejectsSampling() throws Exception {
        start(true);
        assertError(
                send("POST", CHAT, HI + ",\"temperature\":0.7}"),
                400,
                "Continuous batching currently requires temperature=0 (greedy sampling)");
        HttpResponse<String> ok = send("POST", CHAT, HI + "}");
        assertEquals(200, ok.statusCode());
    }

    @Test
    public void generationFailureIs500() throws Exception {
        start(false);
        generator.failure = new IllegalStateException("boom");
        assertError(
                send("POST", CHAT, HI + "}"),
                500,
                "Generation failed: java.lang.IllegalStateException: boom");
    }

    @Test
    public void decisionEndpointsAreUnavailableWithoutASession() throws Exception {
        start(false);
        assertError(send("GET", "/v1/systemone", null), 405, "Method not allowed — use POST");
        assertError(
                send("POST", "/v1/systemone", "{}"),
                501,
                "/v1/systemone is not available in this serving mode"
                        + " (it needs the per-request session path, not --batch)");
        for (String path : List.of("/v1/rerank", "/rerank")) {
            assertError(send("GET", path, null), 405, "Method not allowed — use POST");
            assertError(
                    send("POST", path, "{}"),
                    501,
                    "/v1/rerank is not available in this serving mode"
                            + " (it needs the per-request session path, not"
                            + " --continuous-batching)");
        }
    }

    // ---- full responses ---------------------------------------------------------------------

    @Test
    public void fullChatAndCompletionBodies() throws Exception {
        start(false);
        HttpResponse<String> chat = send("POST", CHAT, HI + "}");
        assertEquals(200, chat.statusCode());
        String body = stable(chat.body());
        // The message object's key order is not fixed, so it is compared parsed.
        assertEquals(
                true,
                body.startsWith(
                        "{\"id\":\"chatcmpl-1\",\"object\":\"chat.completion\",\"created\":T,"
                                + "\"model\":\"stub\",\"choices\":[{\"index\":0,\"message\":"));
        assertEquals(
                Json.parseObject(
                        "{\"id\":\"chatcmpl-1\",\"object\":\"chat.completion\",\"created\":0,"
                                + "\"model\":\"stub\",\"choices\":[{\"index\":0,"
                                + "\"message\":{\"role\":\"assistant\",\"content\":\"Hello\"},"
                                + "\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":15,"
                                + "\"completion_tokens\":2,\"total_tokens\":17,"
                                + "\"prompt_tokens_details\":{\"cached_tokens\":4}}}"),
                Json.parseObject(body.replace("\"created\":T", "\"created\":0")));

        HttpResponse<String> completion = send("POST", COMPLETIONS, "{\"prompt\":\"Hi\"}");
        assertEquals(200, completion.statusCode());
        assertEquals(
                "{\"id\":\"cmpl-2\",\"object\":\"text_completion\",\"created\":T,"
                        + "\"model\":\"stub\",\"choices\":[{\"index\":0,\"text\":\"Hello\","
                        + "\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":15,"
                        + "\"completion_tokens\":2,\"total_tokens\":17,"
                        + "\"prompt_tokens_details\":{\"cached_tokens\":4}}}",
                stable(completion.body()));
    }

    @Test
    public void samplingParametersReachTheGenerator() throws Exception {
        start(false);
        send(
                "POST",
                CHAT,
                HI
                        + ",\"max_completion_tokens\":9,\"temperature\":0.5,\"top_p\":0.8,"
                        + "\"seed\":7}");
        send("POST", CHAT, HI + ",\"max_tokens\":11,\"max_completion_tokens\":9}");
        send("POST", COMPLETIONS, "{\"prompt\":\"Hi\",\"max_completion_tokens\":9}");
        send("POST", CHAT, HI + "}");

        InferenceService.Request first = generator.requests.get(0);
        assertEquals(9, first.maxTokens());
        assertEquals(0.5f, first.temperature(), 0f);
        assertEquals(0.8f, first.topP(), 0f);
        assertEquals(7L, first.seed());
        assertEquals("max_tokens wins", 11, generator.requests.get(1).maxTokens());
        assertEquals(
                "completions ignore max_completion_tokens",
                256,
                generator.requests.get(2).maxTokens());
        InferenceService.Request defaults = generator.requests.get(3);
        assertEquals(256, defaults.maxTokens());
        assertEquals(0.0f, defaults.temperature(), 0f);
        assertEquals(0.95f, defaults.topP(), 0f);
        assertEquals(1234L, defaults.seed());
        assertEquals(1, defaults.messages().size());
    }

    // ---- streaming --------------------------------------------------------------------------

    @Test
    public void chatStreamFraming() throws Exception {
        start(false);
        HttpResponse<String> r =
                send(
                        "POST",
                        CHAT,
                        HI + ",\"stream\":true,\"stream_options\":{\"include_usage\":true}}");
        assertEquals(200, r.statusCode());
        assertEquals(
                "text/event-stream; charset=utf-8", r.headers().firstValue("Content-Type").get());
        assertEquals("no-cache", r.headers().firstValue("Cache-Control").get());
        String head =
                "{\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":T,"
                        + "\"model\":\"stub\",\"choices\":[{\"index\":0,";
        assertEquals(
                "data: "
                        + head
                        + "\"delta\":{\"role\":\"assistant\",\"content\":\"\"},"
                        + "\"finish_reason\":null}],\"usage\":null}\n\n"
                        + "data: "
                        + head
                        + "\"delta\":{\"content\":\"Hel\"},\"finish_reason\":null}],"
                        + "\"usage\":null}\n\n"
                        + "data: "
                        + head
                        + "\"delta\":{\"content\":\"lo\"},\"finish_reason\":null}],"
                        + "\"usage\":null}\n\n"
                        + "data: "
                        + head
                        + "\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":null}\n\n"
                        + "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\","
                        + "\"created\":T,\"model\":\"stub\",\"choices\":[],"
                        + "\"usage\":{\"prompt_tokens\":15,\"completion_tokens\":2,"
                        + "\"total_tokens\":17,\"prompt_tokens_details\":{\"cached_tokens\":4}}}"
                        + "\n\n"
                        + "data: [DONE]\n\n",
                stable(r.body()));
    }

    @Test
    public void completionStreamFraming() throws Exception {
        start(false);
        HttpResponse<String> r = send("POST", COMPLETIONS, "{\"prompt\":\"Hi\",\"stream\":true}");
        assertEquals(200, r.statusCode());
        String head =
                "{\"id\":\"cmpl-1\",\"object\":\"text_completion\",\"created\":T,"
                        + "\"model\":\"stub\",\"choices\":[{\"index\":0,";
        assertEquals(
                "data: "
                        + head
                        + "\"text\":\"Hel\",\"finish_reason\":null}]}\n\n"
                        + "data: "
                        + head
                        + "\"text\":\"lo\",\"finish_reason\":null}]}\n\n"
                        + "data: "
                        + head
                        + "\"text\":\"\",\"finish_reason\":\"stop\"}]}\n\n"
                        + "data: [DONE]\n\n",
                stable(r.body()));
    }

    // ---- tool calling -----------------------------------------------------------------------

    private static final String TOOLS =
            ",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
                    + "\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":"
                    + "{\"type\":\"string\"}}}}}]";

    /** What a Qwen 3 model writes for "weather in Paris and London?", cut mid-marker. */
    private static final List<String> TWO_CALLS =
            List.of(
                    "Checking.\n<tool",
                    "_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool",
                    "_call>\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": ",
                    "{\"city\": \"London\"}}\n</tool_call>");

    /** Generated call ids are random; everything else is fixed. */
    private static String stableIds(String body) {
        return stable(body).replaceAll("call_[0-9a-f]{24}", "call_X");
    }

    private void startWithTools() throws Exception {
        start(false);
        generator.toolCalls = Optional.of(ToolCallParsers.HERMES);
        generator.pieces = TWO_CALLS;
    }

    @Test
    public void fullChatWithToolCalls() throws Exception {
        startWithTools();
        HttpResponse<String> r = send("POST", CHAT, HI + TOOLS + "}");
        assertEquals(r.body(), 200, r.statusCode());
        assertEquals(
                "{\"id\":\"chatcmpl-1\",\"object\":\"chat.completion\",\"created\":T,"
                        + "\"model\":\"stub\",\"choices\":[{\"index\":0,\"message\":"
                        + "{\"role\":\"assistant\",\"content\":\"Checking.\",\"tool_calls\":["
                        + "{\"id\":\"call_X\",\"type\":\"function\",\"function\":"
                        + "{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\": \\\"Paris\\\"}\"}},"
                        + "{\"id\":\"call_X\",\"type\":\"function\",\"function\":"
                        + "{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\": \\\"London\\\"}\"}}"
                        + "]},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":15,"
                        + "\"completion_tokens\":2,\"total_tokens\":17,"
                        + "\"prompt_tokens_details\":{\"cached_tokens\":4}}}",
                stableIds(r.body()));
        InferenceService.Request request = generator.requests.get(0);
        assertEquals(1, request.tools().size());
        assertEquals("get_weather", request.tools().get(0).name());
    }

    /** Only calls and nothing else: content is null, as OpenAI sends it. */
    @Test
    public void aReplyThatIsOnlyACallHasNullContent() throws Exception {
        startWithTools();
        generator.pieces =
                List.of(
                        "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {}}\n</tool_call>");
        Map<String, Object> body = Json.parseObject(send("POST", CHAT, HI + TOOLS + "}").body());
        @SuppressWarnings("unchecked")
        Map<String, Object> message =
                (Map<String, Object>)
                        ((Map<String, Object>) ((List<?>) body.get("choices")).get(0))
                                .get("message");
        assertEquals(true, message.containsKey("content"));
        assertEquals(null, message.get("content"));
        assertEquals(1, ((List<?>) message.get("tool_calls")).size());
    }

    @Test
    public void streamedToolCallsFollowOpenAIFraming() throws Exception {
        startWithTools();
        HttpResponse<String> r = send("POST", CHAT, HI + TOOLS + ",\"stream\":true}");
        assertEquals(200, r.statusCode());
        String head =
                "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":T,"
                        + "\"model\":\"stub\",\"choices\":[{\"index\":0,";
        String tail = ",\"finish_reason\":null}]}\n\n";
        assertEquals(
                head
                        + "\"delta\":{\"role\":\"assistant\",\"content\":\"\"}"
                        + tail
                        + head
                        + "\"delta\":{\"content\":\"Checking.\\n\"}"
                        + tail
                        + head
                        + "\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_X\","
                        + "\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
                        + "\"arguments\":\"\"}}]}"
                        + tail
                        + head
                        + "\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":"
                        + "{\"arguments\":\"{\\\"city\\\": \\\"Paris\\\"}\"}}]}"
                        + tail
                        + head
                        + "\"delta\":{\"tool_calls\":[{\"index\":1,\"id\":\"call_X\","
                        + "\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
                        + "\"arguments\":\"\"}}]}"
                        + tail
                        + head
                        + "\"delta\":{\"tool_calls\":[{\"index\":1,\"function\":"
                        + "{\"arguments\":\"{\\\"city\\\": \\\"London\\\"}\"}}]}"
                        + tail
                        + head
                        + "\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n"
                        + "data: [DONE]\n\n",
                stableIds(r.body()));
    }

    /** A call cut off by max_tokens is released as text and the reply finishes on length. */
    @Test
    public void aTruncatedCallIsTextAndFinishesOnLength() throws Exception {
        startWithTools();
        generator.pieces = List.of("<tool_call>\n{\"name\": \"get_wea");
        generator.stopped = false;
        Map<String, Object> full = Json.parseObject(send("POST", CHAT, HI + TOOLS + "}").body());
        @SuppressWarnings("unchecked")
        Map<String, Object> choice = (Map<String, Object>) ((List<?>) full.get("choices")).get(0);
        assertEquals("length", choice.get("finish_reason"));
        assertEquals(
                Map.of("role", "assistant", "content", "<tool_call>\n{\"name\": \"get_wea"),
                choice.get("message"));

        String stream = send("POST", CHAT, HI + TOOLS + ",\"stream\":true}").body();
        assertEquals(false, stream.contains("tool_calls"));
        assertEquals(true, stream.contains("\"finish_reason\":\"length\""));
    }

    /** tool_choice none: no tools reach the model and the reply is read as text. */
    @Test
    public void toolChoiceNoneServesText() throws Exception {
        startWithTools();
        HttpResponse<String> r = send("POST", CHAT, HI + TOOLS + ",\"tool_choice\":\"none\"}");
        assertEquals(200, r.statusCode());
        assertEquals(List.of(), generator.requests.get(0).tools());
        assertEquals(false, r.body().contains("\"tool_calls\""));
        assertEquals(true, r.body().contains("\"finish_reason\":\"stop\""));
    }

    /** A follow-up turn with the call and its result reaches the generator as tool content. */
    @Test
    public void aToolResultTurnReachesTheGenerator() throws Exception {
        startWithTools();
        generator.pieces = List.of("It is sunny.");
        HttpResponse<String> r =
                send(
                        "POST",
                        CHAT,
                        "{\"messages\":[{\"role\":\"user\",\"content\":\"weather?\"},"
                                + "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":["
                                + "{\"id\":\"call_1\",\"type\":\"function\",\"function\":"
                                + "{\"name\":\"get_weather\",\"arguments\":\"{}\"}}]},"
                                + "{\"role\":\"tool\",\"tool_call_id\":\"call_1\","
                                + "\"content\":\"sunny\"}]"
                                + TOOLS
                                + "}");
        assertEquals(r.body(), 200, r.statusCode());
        assertEquals(true, r.body().contains("\"content\":\"It is sunny.\""));
        assertEquals(true, r.body().contains("\"finish_reason\":\"stop\""));
        assertEquals(
                List.of(
                        new org.beehive.jitllm.api.ChatContent.ToolResult(
                                "call_1", "get_weather", "sunny")),
                generator.requests.get(0).messages().get(2).content());
    }

    /** A model without tool calling refuses tools, and tool turns, with a 400 before generating. */
    @Test
    public void toolsOnAModelWithoutToolCallingAre400() throws Exception {
        start(false);
        assertError(
                send("POST", CHAT, HI + TOOLS + "}"),
                400,
                "'tools' cannot be used: the served model does not support tool calling");
        assertError(
                send(
                        "POST",
                        CHAT,
                        "{\"messages\":[{\"role\":\"tool\",\"tool_call_id\":\"c\",\"name\":\"f\","
                                + "\"content\":\"x\"}]}"),
                400,
                "'messages' carry tool calls or tool results, which cannot be used: the served"
                        + " model does not support tool calling");
        assertError(
                send("POST", CHAT, HI + TOOLS + ",\"tool_choice\":\"required\"}"),
                400,
                "tool_choice 'required' is not supported yet: forcing a tool call needs"
                        + " constrained decoding, which this server does not do yet. Use 'auto'.");
        assertEquals("no request reached the generator", 0, generator.requests.size());
    }
}

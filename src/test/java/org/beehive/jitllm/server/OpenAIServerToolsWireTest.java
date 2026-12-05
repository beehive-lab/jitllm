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
import static org.junit.Assert.assertTrue;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.util.List;
import java.util.Map;
import java.util.function.Consumer;
import java.util.function.Function;
import org.beehive.jitllm.api.ChatContent;
import org.beehive.jitllm.api.FinishReason;
import org.junit.Test;

/** Tool calls, finish reasons, context refusals and metrics on the wire, with a stub generator. */
public class OpenAIServerToolsWireTest {

    private static final class Stub implements OpenAIServer.Generator {
        final Function<InferenceService.Request, InferenceService.Result> answer;
        final List<String> pieces;
        InferenceService.Request seen;

        Stub(
                List<String> pieces,
                Function<InferenceService.Request, InferenceService.Result> answer) {
            this.pieces = pieces;
            this.answer = answer;
        }

        @Override
        public InferenceService.Result generate(
                InferenceService.Request request, Consumer<String> onToken) {
            seen = request;
            if (onToken != null) {
                pieces.forEach(onToken);
            }
            return answer.apply(request);
        }

        @Override
        public void close() {}
    }

    private record Reply(int status, String body) {}

    private static Reply post(OpenAIServer.Generator stub, String path, String body, int context)
            throws Exception {
        try (OpenAIServer server = new OpenAIServer(stub, "m", false, context)) {
            server.start("127.0.0.1", 0);
            HttpClient client = HttpClient.newHttpClient();
            HttpResponse<String> r =
                    client.send(
                            HttpRequest.newBuilder(
                                            URI.create("http://127.0.0.1:" + server.port() + path))
                                    .POST(HttpRequest.BodyPublishers.ofString(body))
                                    .build(),
                            HttpResponse.BodyHandlers.ofString());
            return new Reply(r.statusCode(), r.body());
        }
    }

    private static final String TOOLS =
            ",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"weather\","
                    + "\"parameters\":{\"type\":\"object\"}}}]";

    private static final String ASK = "\"messages\":[{\"role\":\"user\",\"content\":\"Paris?\"}]";

    private static InferenceService.Result toolCallResult(InferenceService.Request r) {
        return new InferenceService.Result(
                "<tool_call>{\"name\":\"weather\"}</tool_call>",
                12,
                9,
                FinishReason.TOOL_CALL,
                List.of(new ChatContent.ToolCall("call_1", "weather", "{\"city\":\"Paris\"}")));
    }

    @Test
    @SuppressWarnings("unchecked")
    public void aToolCallIsReturnedAsToolCalls() throws Exception {
        Stub stub = new Stub(List.of(), OpenAIServerToolsWireTest::toolCallResult);
        Reply reply = post(stub, "/v1/chat/completions", "{" + ASK + TOOLS + "}", 0);
        assertEquals(reply.body(), 200, reply.status());
        Map<String, Object> body = Json.parseObject(reply.body());
        Map<String, Object> choice = ((List<Map<String, Object>>) body.get("choices")).get(0);
        assertEquals("tool_calls", choice.get("finish_reason"));
        Map<String, Object> message = (Map<String, Object>) choice.get("message");
        assertNull("the markup is not content", message.get("content"));
        Map<String, Object> call = ((List<Map<String, Object>>) message.get("tool_calls")).get(0);
        assertEquals("call_1", call.get("id"));
        assertEquals("function", call.get("type"));
        Map<String, Object> fn = (Map<String, Object>) call.get("function");
        assertEquals("weather", fn.get("name"));
        assertEquals("{\"city\":\"Paris\"}", fn.get("arguments"));
        assertEquals("weather", stub.seen.options().tools().get(0).name());
    }

    @Test
    public void aStreamedToolCallNeverShowsTheMarkup() throws Exception {
        Stub stub =
                new Stub(
                        List.of("<tool_call>", "{\"name\""),
                        OpenAIServerToolsWireTest::toolCallResult);
        Reply reply =
                post(stub, "/v1/chat/completions", "{" + ASK + TOOLS + ",\"stream\":true}", 0);
        assertEquals(200, reply.status());
        assertFalse(reply.body(), reply.body().contains("tool_call>"));
        assertTrue(reply.body(), reply.body().contains("\"tool_calls\""));
        assertTrue(reply.body().contains("\"finish_reason\":\"tool_calls\""));
        assertTrue(reply.body().trim().endsWith("data: [DONE]"));
    }

    @Test
    public void stopSequencesReportStop() throws Exception {
        Stub stub =
                new Stub(
                        List.of(),
                        r ->
                                new InferenceService.Result(
                                        "Mon", 5, 2, FinishReason.STOP_SEQUENCE, List.of()));
        Reply reply = post(stub, "/v1/chat/completions", "{" + ASK + ",\"stop\":[\"Tue\"]}", 0);
        assertTrue(reply.body(), reply.body().contains("\"finish_reason\":\"stop\""));
        assertEquals(List.of("Tue"), stub.seen.options().stop());
    }

    @Test
    public void aPromptThatDoesNotFitIsA400EvenWhenStreaming() throws Exception {
        Stub stub =
                new Stub(
                        List.of(),
                        r ->
                                new InferenceService.Result(
                                        "", 5000, 0, FinishReason.CONTEXT_FULL, List.of()));
        for (String stream : List.of("", ",\"stream\":true")) {
            Reply reply = post(stub, "/v1/chat/completions", "{" + ASK + stream + "}", 4096);
            assertEquals(reply.body(), 400, reply.status());
            assertTrue(reply.body(), reply.body().contains("5000 tokens"));
        }
    }

    @Test
    public void invalidOptionsAreRefusedBeforeGenerating() throws Exception {
        Stub stub =
                new Stub(
                        List.of(),
                        r -> {
                            throw new AssertionError("must not generate");
                        });
        Reply reply = post(stub, "/v1/chat/completions", "{" + ASK + ",\"min_p\":3}", 0);
        assertEquals(400, reply.status());
        assertTrue(reply.body(), reply.body().contains("minP"));
        Reply n = post(stub, "/v1/chat/completions", "{" + ASK + ",\"n\":4}", 0);
        assertEquals(400, n.status());
    }

    @Test
    public void metricsCountRequests() throws Exception {
        Stub stub =
                new Stub(
                        List.of("a"),
                        r ->
                                new InferenceService.Result(
                                        "a", 7, 1, FinishReason.STOP_TOKEN, List.of()));
        try (OpenAIServer server = new OpenAIServer(stub, "m", false, 0)) {
            server.start("127.0.0.1", 0);
            HttpClient client = HttpClient.newHttpClient();
            String base = "http://127.0.0.1:" + server.port();
            for (String body :
                    new String[] {
                        "{" + ASK + "}", "{" + ASK + ",\"stream\":true}", "{" + ASK + ",\"n\":2}"
                    }) {
                client.send(
                        HttpRequest.newBuilder(URI.create(base + "/v1/chat/completions"))
                                .POST(HttpRequest.BodyPublishers.ofString(body))
                                .build(),
                        HttpResponse.BodyHandlers.ofString());
            }
            String metrics =
                    client.send(
                                    HttpRequest.newBuilder(URI.create(base + "/metrics")).build(),
                                    HttpResponse.BodyHandlers.ofString())
                            .body();
            assertTrue(metrics, metrics.contains("jitllm_requests_total{outcome=\"completed\"} 2"));
            assertTrue(metrics, metrics.contains("jitllm_requests_total{outcome=\"rejected\"} 1"));
            assertTrue(metrics, metrics.contains("jitllm_prompt_tokens_total 14"));
            assertTrue(metrics, metrics.contains("jitllm_time_to_first_token_seconds_count 1"));
            assertTrue(
                    metrics,
                    metrics.contains("jitllm_request_duration_seconds_bucket{le=\"+Inf\"} 2"));
        }
    }

    @Test
    public void embeddingsAreOffUnlessAskedFor() throws Exception {
        Stub stub = new Stub(List.of(), r -> null);
        Reply reply = post(stub, "/v1/embeddings", "{\"input\":\"x\"}", 0);
        assertEquals(501, reply.status());
        assertTrue(reply.body().contains("--embeddings"));
    }

    @Test
    public void embeddingInputsAndEncoding() {
        assertEquals(
                List.of("a"), OpenAIServer.embeddingInputs(Json.parseObject("{\"input\":\"a\"}")));
        assertEquals(
                List.of("a", "b"),
                OpenAIServer.embeddingInputs(Json.parseObject("{\"input\":[\"a\",\"b\"]}")));
        try {
            OpenAIServer.embeddingInputs(Json.parseObject("{\"input\":[1,2]}"));
            throw new AssertionError("token arrays must be refused");
        } catch (IllegalArgumentException expected) {
            assertTrue(expected.getMessage().contains("token arrays"));
        }
        // 1.0f little-endian is 00 00 80 3F
        assertEquals("AACAPw==", OpenAIServer.base64(new float[] {1.0f}));
    }
}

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

import static org.beehive.jitllm.auxiliary.metrics.PrometheusTextParser.value;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;
import java.util.Map;
import java.util.function.Consumer;
import org.beehive.jitllm.api.FinishReason;
import org.beehive.jitllm.auxiliary.metrics.PrometheusMetricsSink;
import org.beehive.jitllm.auxiliary.metrics.PrometheusMetricsSink.FinishedReason;
import org.beehive.jitllm.auxiliary.metrics.PrometheusTextParser;
import org.beehive.jitllm.auxiliary.metrics.PrometheusTextParser.Family;
import org.junit.After;
import org.junit.Test;

/** {@code GET /metrics}, and the per-request clock that feeds it — no model, no device. */
public class MetricsEndpointTest {

    private static final class StubGenerator implements OpenAIServer.Generator {
        @Override
        public InferenceService.Result generate(
                InferenceService.Request request, Consumer<String> onToken) {
            if (onToken != null) {
                onToken.accept("Hi");
            }
            return new InferenceService.Result("Hi", 3, 1, true);
        }

        @Override
        public void close() {}
    }

    @After
    public void clearProperty() {
        System.clearProperty(MetricsEndpoint.ENABLE_PROPERTY);
    }

    private static HttpResponse<String> send(int port, String method, String path)
            throws Exception {
        return HttpClient.newHttpClient()
                .send(
                        HttpRequest.newBuilder(URI.create("http://127.0.0.1:" + port + path))
                                .timeout(Duration.ofSeconds(10))
                                .method(method, HttpRequest.BodyPublishers.noBody())
                                .build(),
                        HttpResponse.BodyHandlers.ofString());
    }

    @Test
    public void getMetricsServesTheExpositionFormat() throws Exception {
        PrometheusMetricsSink sink = new PrometheusMetricsSink("stub");
        sink.requestFinished(FinishedReason.STOP, 1_000_000_000L, 12, 4, 7);
        try (OpenAIServer server =
                new OpenAIServer(
                        new StubGenerator(), "stub", false, OpenAIServer.UNKNOWN_CONTEXT_LENGTH)) {
            server.metrics = sink;
            server.start("127.0.0.1", 0);

            HttpResponse<String> response = send(server.port(), "GET", "/metrics");

            assertEquals(200, response.statusCode());
            assertEquals(
                    PrometheusMetricsSink.CONTENT_TYPE,
                    response.headers().firstValue("Content-Type").orElseThrow());
            Map<String, Family> families = PrometheusTextParser.parse(response.body());
            assertEquals(
                    12, value(families, "jitllm:prompt_tokens_total", "model_name", "stub"), 0);
            assertEquals(7, value(families, "jitllm:generation_tokens_total"), 0);
            assertEquals(4, value(families, "jitllm:prefix_cache_hits_total"), 0);
            assertEquals(
                    1,
                    value(families, "jitllm:request_success_total", "finished_reason", "stop"),
                    0);

            assertEquals(405, send(server.port(), "POST", "/metrics").statusCode());
            HttpResponse<String> head = send(server.port(), "HEAD", "/metrics");
            assertEquals(200, head.statusCode());
            assertEquals("", head.body());
        }
    }

    @Test
    public void noMetricsFlagTurnsCollectionOff() {
        assertTrue(MetricsEndpoint.fromSystemProperties("m") != null);
        ServerOptions.parse(new String[] {"-m", "model.gguf", "--no-metrics"});
        assertNull(MetricsEndpoint.fromSystemProperties("m"));
    }

    // ── RequestTimer ──────────────────────────────────────────────────────────

    @Test
    public void theSingleSessionTimerRecordsQueueTtftAndInterTokenGaps() {
        PrometheusMetricsSink sink = new PrometheusMetricsSink("m");
        RequestTimer timer = new RequestTimer(sink, true);
        assertFalse(timer.wasAdmitted());
        timer.admitted();
        assertTrue(timer.wasAdmitted());
        timer.token();
        timer.token();
        timer.token();
        timer.finished(true, 10, 2, 3);

        Map<String, Family> f = PrometheusTextParser.parse(sink.scrape());
        assertEquals(1, value(f, "jitllm:request_queue_time_seconds_count"), 0);
        assertEquals(1, value(f, "jitllm:time_to_first_token_seconds_count"), 0);
        assertEquals(2, value(f, "jitllm:inter_token_latency_seconds_count"), 0);
        assertEquals(1, value(f, "jitllm:e2e_request_latency_seconds_count"), 0);
        assertEquals(1, value(f, "jitllm:request_success_total", "finished_reason", "stop"), 0);
    }

    /** On the engine path the engine records TTFT; the timer must not count it a second time. */
    @Test
    public void theEngineTimerLeavesTimeToFirstTokenToTheEngine() {
        PrometheusMetricsSink sink = new PrometheusMetricsSink("m");
        RequestTimer timer = new RequestTimer(sink, false);
        timer.token();
        timer.token();
        timer.finished(false, 5, 0, 2);

        Map<String, Family> f = PrometheusTextParser.parse(sink.scrape());
        assertEquals(0, value(f, "jitllm:time_to_first_token_seconds_count"), 0);
        assertEquals(1, value(f, "jitllm:inter_token_latency_seconds_count"), 0);
        assertEquals(1, value(f, "jitllm:request_success_total", "finished_reason", "length"), 0);
    }

    @Test
    public void aDisconnectIsAnAbortAndAnythingElseAnError() {
        PrometheusMetricsSink sink = new PrometheusMetricsSink("m");
        new RequestTimer(sink, true)
                .failed(new RuntimeException(new UncheckedIOException(new IOException("reset"))));
        new RequestTimer(sink, true).failed(new IllegalStateException("kernel failed"));

        Map<String, Family> f = PrometheusTextParser.parse(sink.scrape());
        assertEquals(1, value(f, "jitllm:request_success_total", "finished_reason", "abort"), 0);
        assertEquals(1, value(f, "jitllm:request_success_total", "finished_reason", "error"), 0);
    }

    @Test
    public void facadeFinishReasonsMapOntoVllmsLabels() {
        assertEquals(FinishedReason.STOP, InferenceService.finishedReason(FinishReason.STOP_TOKEN));
        assertEquals(
                FinishedReason.STOP, InferenceService.finishedReason(FinishReason.STOP_SEQUENCE));
        assertEquals(FinishedReason.STOP, InferenceService.finishedReason(FinishReason.TOOL_CALL));
        assertEquals(
                FinishedReason.LENGTH, InferenceService.finishedReason(FinishReason.MAX_TOKENS));
        assertEquals(
                FinishedReason.LENGTH, InferenceService.finishedReason(FinishReason.CONTEXT_FULL));
        assertEquals(FinishedReason.ABORT, InferenceService.finishedReason(FinishReason.CANCELLED));
    }
}

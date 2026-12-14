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
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;
import java.io.IOException;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.After;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

/**
 * End to end against an in-process OpenAI-style server that streams tokens with known delays: the
 * measured TTFT and ITL must match the delays the server imposed, within scheduling tolerance.
 */
public class ServeBenchmarkEndToEndTest {

    private static final int PROMPT_TOKENS = 17;
    private static final long TTFT_MS = 120;
    private static final long ITL_MS = 30;

    @Rule public TemporaryFolder tmp = new TemporaryFolder();

    private HttpServer server;
    private final AtomicInteger inFlight = new AtomicInteger();
    private final AtomicInteger maxInFlight = new AtomicInteger();
    private final AtomicInteger requests = new AtomicInteger();
    private final AtomicInteger metricsHits = new AtomicInteger();
    private final List<Map<String, Object>> bodies = new CopyOnWriteArrayList<>();
    private volatile boolean sendUsage = true;
    private volatile boolean serveMetrics = false;

    /** Requests whose number (from 1) is a multiple of this fail; 0 never. */
    private volatile int failEvery = 0;

    /** Drop the connection before [DONE] on these requests. */
    private volatile boolean truncate = false;

    private String start() throws IOException {
        server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.setExecutor(Executors.newVirtualThreadPerTaskExecutor());
        server.createContext("/v1/chat/completions", ex -> stream(ex, true));
        server.createContext("/v1/completions", ex -> stream(ex, false));
        server.createContext(
                "/v1/models",
                ex -> send(ex, 200, "{\"object\":\"list\",\"data\":[{\"id\":\"fake-model\"}]}"));
        server.createContext(
                "/metrics",
                ex -> {
                    if (!serveMetrics) {
                        send(ex, 404, "not found");
                        return;
                    }
                    int n = metricsHits.incrementAndGet();
                    send(
                            ex,
                            200,
                            "# TYPE jitllm:prefix_cache_hits_total counter\n"
                                    + "jitllm:prefix_cache_hits_total{model_name=\"m\"} "
                                    + (n == 1 ? 0 : 300)
                                    + "\njitllm:prefix_cache_queries_total{model_name=\"m\"} "
                                    + (n == 1 ? 0 : 400)
                                    + "\njitllm:num_preemptions_total 0\n");
                });
        server.start();
        return "http://127.0.0.1:" + server.getAddress().getPort();
    }

    @After
    public void stop() {
        if (server != null) {
            server.stop(0);
        }
    }

    private void stream(HttpExchange ex, boolean chat) throws IOException {
        Map<String, Object> body =
                BenchJson.parseObject(
                        new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8));
        bodies.add(body);
        int n = requests.incrementAndGet();
        if (failEvery > 0 && n % failEvery == 0) {
            send(ex, 500, "{\"error\":{\"message\":\"injected\"}}");
            return;
        }
        int now = inFlight.incrementAndGet();
        maxInFlight.accumulateAndGet(now, Math::max);
        try {
            int maxTokens = ((Number) body.get("max_tokens")).intValue();
            ex.getResponseHeaders().set("Content-Type", "text/event-stream");
            ex.sendResponseHeaders(200, 0);
            OutputStream os = ex.getResponseBody();
            if (chat) {
                // The role chunk comes at once and must not count as the first token.
                sse(
                        os,
                        "{\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}");
            }
            sleep(TTFT_MS);
            for (int k = 0; k < maxTokens; k++) {
                if (k > 0) {
                    sleep(ITL_MS);
                }
                String piece = " t" + k;
                sse(
                        os,
                        chat
                                ? "{\"choices\":[{\"index\":0,\"delta\":{\"content\":\""
                                        + piece
                                        + "\"}}]}"
                                : "{\"choices\":[{\"index\":0,\"text\":\"" + piece + "\"}]}");
            }
            if (truncate) {
                os.close();
                return;
            }
            if (sendUsage) {
                sse(
                        os,
                        "{\"choices\":[],\"usage\":{\"prompt_tokens\":"
                                + PROMPT_TOKENS
                                + ",\"completion_tokens\":"
                                + maxTokens
                                + "}}");
            }
            sse(os, "[DONE]");
            os.close();
        } finally {
            inFlight.decrementAndGet();
        }
    }

    private static void sse(OutputStream os, String data) throws IOException {
        os.write(("data: " + data + "\n\n").getBytes(StandardCharsets.UTF_8));
        os.flush();
    }

    private static void send(HttpExchange ex, int status, String text) throws IOException {
        byte[] b = text.getBytes(StandardCharsets.UTF_8);
        ex.sendResponseHeaders(status, b.length);
        try (OutputStream os = ex.getResponseBody()) {
            os.write(b);
        }
    }

    private static void sleep(long ms) {
        try {
            Thread.sleep(ms);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
    }

    private static ServeConfig config(String base, String... extra) {
        List<String> args =
                new ArrayList<>(
                        List.of(
                                "--base-url", base,
                                "--num-prompts", "8",
                                "--random-input-len", "32",
                                "--random-output-len", "6",
                                "--max-concurrency", "2",
                                "--warmup-requests", "0"));
        args.addAll(List.of(extra));
        return ServeConfig.parse(args.toArray(String[]::new));
    }

    @Test
    public void measuredLatenciesMatchTheServersDelays() throws Exception {
        String base = start();
        List<String> log = new CopyOnWriteArrayList<>();
        ServeResult result = ServeBenchmark.run(config(base), log::add);
        ServeMetrics m = result.metrics();

        assertEquals(8, m.completed());
        assertEquals(0, m.failed());
        assertEquals(8 * PROMPT_TOKENS, m.totalInput());
        assertEquals(8 * 6, m.totalOutput());
        assertTrue(m.usageReported());
        assertTrue("concurrency cap: " + maxInFlight.get(), maxInFlight.get() <= 2);
        assertEquals(2, maxInFlight.get());

        for (RequestOutput o : result.outputs()) {
            assertTrue("ttft " + o.ttft(), o.ttft() >= TTFT_MS / 1e3 && o.ttft() < 0.35);
            assertEquals(5, o.itl().size());
            for (double gap : o.itl()) {
                assertTrue("itl " + gap, gap >= 0.015 && gap < 0.15);
            }
            assertEquals(" t0 t1 t2 t3 t4 t5", o.generatedText());
        }
        assertEquals(ITL_MS, m.itl().mean(), 15);
        assertEquals(ITL_MS, m.tpot().mean(), 15);
        assertEquals(TTFT_MS, m.ttft().median(), 60);
        // 8 requests, 2 at a time, ~270 ms each: about 1.1 s in all.
        assertTrue("duration " + m.durationSeconds(), m.durationSeconds() > 1.0);

        Map<String, Object> first = bodies.get(0);
        assertEquals("fake-model", first.get("model"));
        assertEquals(Boolean.TRUE, first.get("stream"));
        assertEquals(Map.of("include_usage", true), first.get("stream_options"));
        assertEquals(6.0, first.get("max_tokens"));
        assertFalse(first.containsKey("ignore_eos"));

        String table = result.table();
        assertTrue(table.contains("Successful requests:                     8"));
        assertTrue(table.contains("P99 ITL (ms):"));
        assertFalse("no /metrics section on a 404", table.contains("/metrics"));
        assertTrue(log.contains("8/8 requests done"));
    }

    @Test
    public void completionsWithoutUsageCountChunks() throws Exception {
        sendUsage = false;
        String base = start();
        ServeResult result =
                ServeBenchmark.run(
                        config(
                                base,
                                "--endpoint",
                                "/v1/completions",
                                "--shared-prefix-len",
                                "8",
                                "--ignore-eos"),
                        s -> {});
        ServeMetrics m = result.metrics();
        assertEquals(8, m.completed());
        assertEquals(48, m.totalOutput());
        assertFalse(m.usageReported());
        assertEquals(8 * (32 + 8), m.totalInput());
        assertTrue(result.table().contains("client estimates"));
        Map<String, Object> body = bodies.get(0);
        assertTrue(((String) body.get("prompt")).contains("\n\n"));
        assertEquals(Boolean.TRUE, body.get("ignore_eos"));
    }

    @Test
    public void failuresAreCountedNotMeasured() throws Exception {
        failEvery = 4;
        String base = start();
        ServeResult result = ServeBenchmark.run(config(base), s -> {});
        assertEquals(6, result.metrics().completed());
        assertEquals(2, result.metrics().failed());
        assertTrue(result.firstError().contains("HTTP 500"));
        assertFalse(result.allFailed());
    }

    @Test
    public void streamWithoutDoneFails() throws Exception {
        truncate = true;
        String base = start();
        ServeResult result = ServeBenchmark.run(config(base, "--num-prompts", "2"), s -> {});
        assertTrue(result.allFailed());
        assertTrue(result.firstError().contains("[DONE]"));
    }

    @Test
    public void failingWarmupStopsTheRun() throws Exception {
        failEvery = 1;
        String base = start();
        assertThrows(
                IOException.class,
                () -> ServeBenchmark.run(config(base, "--warmup-requests", "1"), s -> {}));
    }

    @Test
    public void resultJsonCarriesVllmKeysAndServerMetrics() throws Exception {
        serveMetrics = true;
        String base = start();
        Path out = tmp.getRoot().toPath().resolve("r/result.json");
        ServeConfig c =
                config(
                        base,
                        "--request-rate",
                        "50",
                        "--seed",
                        "3",
                        "--goodput",
                        "ttft:5000",
                        "tpot:5000",
                        "--percentiles",
                        "50,99",
                        "--save-result",
                        out.toString(),
                        "--save-detailed");
        ServeResult result = ServeBenchmark.run(c, s -> {});
        result.save(out);
        Map<String, Object> j = BenchJson.parseObject(Files.readString(out));
        assertEquals("serve", j.get("task"));
        assertEquals("fake-model", j.get("model"));
        assertEquals(8.0, j.get("completed"));
        assertEquals(50.0, j.get("request_rate"));
        assertNotNull(j.get("request_goodput"));
        assertEquals((Double) j.get("request_throughput"), (Double) j.get("request_goodput"), 1e-9);
        for (String k : List.of("ttft", "tpot", "itl", "e2el")) {
            assertNotNull(j.get("mean_" + k + "_ms"));
            assertNotNull(j.get("p50_" + k + "_ms"));
            assertNotNull(j.get("p99_" + k + "_ms"));
        }
        @SuppressWarnings("unchecked")
        Map<String, Object> server = (Map<String, Object>) j.get("server_metrics");
        assertEquals(300.0, server.get("jitllm:prefix_cache_hits_total"));
        assertEquals(0.75, (Double) server.get("prefix_cache_hit_rate"), 1e-9);
        @SuppressWarnings("unchecked")
        Map<String, Object> bench = (Map<String, Object>) j.get("benchmark");
        assertEquals("random", bench.get("dataset"));
        assertEquals(8, ((List<?>) j.get("ttfts")).size());
        assertEquals(8, ((List<?>) j.get("itls")).size());
        assertTrue(result.table().contains("prefix_cache_hit_rate:"));

        ServeConfig plain = config(base, "--no-metrics-scrape");
        Map<String, Object> compact = ServeBenchmark.run(plain, s -> {}).json();
        assertNull(compact.get("ttfts"));
        assertNull(compact.get("server_metrics"));
        assertEquals("inf", compact.get("request_rate"));
    }
}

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

import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;
import java.time.Instant;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.Semaphore;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Consumer;

/**
 * {@code jitllm bench serve}: sends a workload to an OpenAI-compatible server at a Poisson request
 * rate under a concurrency cap, one virtual thread per request, and aggregates what each streamed
 * request measured. The vLLM counterpart is {@code vllm bench serve} ({@code
 * vllm/benchmarks/serve.py}).
 */
public final class ServeBenchmark {

    private ServeBenchmark() {}

    /**
     * Run the benchmark {@code config} describes.
     *
     * @param log progress lines (warmup, start, completion)
     */
    public static ServeResult run(ServeConfig config, Consumer<String> log)
            throws IOException, InterruptedException {
        try (ExecutorService threads = Executors.newVirtualThreadPerTaskExecutor()) {
            HttpClient http =
                    HttpClient.newBuilder()
                            .version(HttpClient.Version.HTTP_1_1)
                            .connectTimeout(Duration.ofSeconds(10))
                            .executor(threads)
                            .build();
            return run(config, log, http, threads);
        }
    }

    static ServeResult run(
            ServeConfig config, Consumer<String> log, HttpClient http, ExecutorService threads)
            throws IOException, InterruptedException {
        String model = config.model() != null ? config.model() : firstModel(http, config);
        List<SampleRequest> requests = dataset(config);
        OpenAiStreamClient client =
                new OpenAiStreamClient(
                        http,
                        URI.create(config.baseUrl() + config.endpoint()),
                        config.chat(),
                        model,
                        config.ignoreEos(),
                        Duration.ofSeconds(config.timeoutSeconds()));

        for (int w = 0; w < config.warmupRequests(); w++) {
            RequestOutput out =
                    client.send(
                            warmupRequest(config, requests.get(w % requests.size()), w),
                            System.nanoTime());
            if (!out.success()) {
                throw new IOException(
                        "warmup request to "
                                + config.baseUrl()
                                + config.endpoint()
                                + " failed: "
                                + out.error());
            }
            log.accept(
                    String.format(
                            "warmup %d/%d: %d prompt + %d output tokens in %.2f s",
                            w + 1,
                            config.warmupRequests(),
                            out.promptTokens(),
                            out.outputTokens(),
                            out.e2e()));
        }

        Map<String, Double> before =
                config.scrapeMetrics() ? MetricsScraper.scrape(http, config.baseUrl()) : null;
        double[] offsets =
                Arrivals.offsetsSeconds(requests.size(), config.requestRate(), config.seed());
        Semaphore slots =
                new Semaphore(
                        config.maxConcurrency() > 0 ? config.maxConcurrency() : Integer.MAX_VALUE);
        AtomicInteger done = new AtomicInteger();
        int n = requests.size();
        int step = Math.max(1, n / 10);
        log.accept(
                String.format(
                        "sending %d requests to %s%s (model %s, rate %s, max concurrency %s)",
                        n,
                        config.baseUrl(),
                        config.endpoint(),
                        model == null ? "-" : model,
                        Double.isInfinite(config.requestRate())
                                ? "inf"
                                : String.valueOf(config.requestRate()),
                        config.maxConcurrency() > 0
                                ? String.valueOf(config.maxConcurrency())
                                : "unbounded"));

        String startedAt = Instant.now().toString();
        long start = System.nanoTime();
        List<Future<RequestOutput>> futures = new ArrayList<>(n);
        for (int k = 0; k < n; k++) {
            long due = start + (long) (offsets[k] * 1e9);
            long wait = due - System.nanoTime();
            if (wait > 0) {
                TimeUnit.NANOSECONDS.sleep(wait);
            }
            SampleRequest r = requests.get(k);
            futures.add(
                    threads.submit(
                            () -> {
                                slots.acquire();
                                try {
                                    return client.send(r, start);
                                } finally {
                                    slots.release();
                                    int d = done.incrementAndGet();
                                    if (d % step == 0 || d == n) {
                                        log.accept(String.format("%d/%d requests done", d, n));
                                    }
                                }
                            }));
        }
        List<RequestOutput> outputs = new ArrayList<>(n);
        for (Future<RequestOutput> f : futures) {
            try {
                outputs.add(f.get());
            } catch (java.util.concurrent.ExecutionException e) {
                outputs.add(RequestOutput.failed(String.valueOf(e.getCause()), 0, 0, 0));
            }
        }
        double duration = (System.nanoTime() - start) / 1e9;

        Map<String, Double> server = null;
        if (before != null) {
            Map<String, Double> after = MetricsScraper.scrape(http, config.baseUrl());
            if (after != null) {
                server = MetricsScraper.delta(before, after);
            }
        }
        ServeMetrics metrics =
                ServeMetrics.compute(outputs, duration, config.percentiles(), config.goodputMs());
        return new ServeResult(config, model, startedAt, metrics, outputs, server);
    }

    private static SampleRequest warmupRequest(
            ServeConfig config, SampleRequest example, int warmupIndex) {
        int promptTokens = Math.max(1, example.estimatedPromptTokens());
        Random rng = new Random(config.seed() ^ 0x2f14_6ad7_49c3_8b21L ^ warmupIndex);
        return new SampleRequest(
                null, Datasets.words(rng, promptTokens), promptTokens, example.outputLen());
    }

    static List<SampleRequest> dataset(ServeConfig c) throws IOException {
        return switch (c.dataset()) {
            case "fixed" ->
                    Datasets.fixed(
                            c.prompt(),
                            c.numPrompts(),
                            c.randomOutputLen(),
                            c.sharedPrefixLen(),
                            c.seed());
            case "sharegpt" ->
                    Datasets.shareGpt(
                            c.datasetPath(),
                            c.numPrompts(),
                            c.sharegptOutputLen(),
                            c.sharedPrefixLen(),
                            c.seed());
            default ->
                    Datasets.random(
                            c.numPrompts(),
                            c.randomInputLen(),
                            c.randomOutputLen(),
                            c.randomRangeRatio(),
                            c.sharedPrefixLen(),
                            c.seed());
        };
    }

    /** The first model {@code GET /v1/models} lists, or {@code null} if it lists none. */
    static String firstModel(HttpClient http, ServeConfig c) {
        try {
            HttpRequest req =
                    HttpRequest.newBuilder(URI.create(c.baseUrl() + "/v1/models"))
                            .timeout(Duration.ofSeconds(10))
                            .GET()
                            .build();
            HttpResponse<String> resp = http.send(req, HttpResponse.BodyHandlers.ofString());
            if (resp.statusCode() == 200
                    && BenchJson.parseObject(resp.body()).get("data") instanceof List<?> data
                    && !data.isEmpty()
                    && data.get(0) instanceof Map<?, ?> first
                    && first.get("id") instanceof String id) {
                return id;
            }
        } catch (Exception e) {
            // the request then carries no model field; the server picks its own
        }
        return null;
    }
}

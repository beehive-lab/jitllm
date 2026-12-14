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
package org.beehive.jitllm.auxiliary.metrics;

import java.util.Locale;
import java.util.concurrent.atomic.LongAdder;
import java.util.function.IntSupplier;
import org.beehive.jitllm.runtime.metrics.MetricKey;
import org.beehive.jitllm.runtime.metrics.MetricsSink;

/**
 * Serving metrics in the Prometheus text format — what {@code jitllm serve} returns on {@code GET
 * /metrics}.
 *
 * <p>Names mirror vLLM's ({@code vllm/v1/metrics/loggers.py}) under the {@code jitllm:} prefix,
 * with the same {@code model_name} label and the same histogram buckets, so a dashboard or alert
 * written against a vLLM deployment needs only the prefix changed. Only the metrics this server has
 * data for are exposed.
 *
 * <h2>Where the numbers come from</h2>
 *
 * <p>Two producers, and no metric is fed by both:
 *
 * <ul>
 *   <li><b>{@link MetricsSink} events</b>, the Rule 17 seam: {@link MetricKey#QUEUE_WAIT_TIME} and
 *       {@link MetricKey#TIME_TO_FIRST_TOKEN} become histogram observations, {@link
 *       MetricKey#KV_BLOCKS_IN_USE} over {@link MetricKey#KV_BLOCKS_TOTAL} is the KV usage gauge,
 *       and {@link MetricKey#PREFIX_BLOCKS_REUSED} counts prefix-cache hits. The engine records
 *       these itself; the single-session server records the two timings the same way.
 *   <li><b>The request lifecycle</b>, which {@link MetricKey} has no keys for because they carry a
 *       label or are per request: {@link #observeInterTokenLatency}, {@link #requestFinished} and
 *       the running/waiting gauges of {@link #requestGauges}.
 * </ul>
 *
 * <p>Every other key is ignored: device and phase timings belong to the CLI's report, not to a
 * server's scrape.
 *
 * <h2>Threading</h2>
 *
 * <p>Recording is lock-free — {@link LongAdder}s and volatile levels — and safe from any thread, as
 * {@link MetricsSink} requires. A scrape reads each value once without stopping recorders, so two
 * values in one scrape may be a few observations apart; each histogram's {@code _count} always
 * equals its {@code +Inf} bucket.
 */
public final class PrometheusMetricsSink implements MetricsSink {

    /** The {@code Content-Type} that {@link #scrape()} is served with. */
    public static final String CONTENT_TYPE = PrometheusExposition.CONTENT_TYPE;

    /** The prefix every name carries, in place of vLLM's {@code vllm:}. */
    public static final String PREFIX = "jitllm:";

    /** Why a request ended — the {@code finished_reason} label, spelled as vLLM spells it. */
    public enum FinishedReason {
        /** A stop token or stop sequence. */
        STOP,
        /** The token budget or the context ran out. */
        LENGTH,
        /** The client went away or the request was cancelled. */
        ABORT,
        /** Generation failed. */
        ERROR;

        String label() {
            return name().toLowerCase(Locale.ROOT);
        }
    }

    // Buckets are vLLM's, so that quantiles computed on either server are comparable.
    static final double[] TTFT_BUCKETS = {
        0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0,
        20.0, 40.0, 80.0, 160.0, 640.0, 2560.0
    };
    static final double[] INTER_TOKEN_BUCKETS = {
        0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0,
        20.0, 40.0, 80.0
    };
    static final double[] REQUEST_LATENCY_BUCKETS = {
        0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0, 120.0,
        240.0, 480.0, 960.0, 1920.0, 7680.0
    };

    private final String modelName;
    private final String labels;

    private final PrometheusHistogram timeToFirstToken = new PrometheusHistogram(TTFT_BUCKETS);
    private final PrometheusHistogram interTokenLatency =
            new PrometheusHistogram(INTER_TOKEN_BUCKETS);
    private final PrometheusHistogram e2eLatency = new PrometheusHistogram(REQUEST_LATENCY_BUCKETS);
    private final PrometheusHistogram queueTime = new PrometheusHistogram(REQUEST_LATENCY_BUCKETS);

    private final LongAdder promptTokens = new LongAdder();
    private final LongAdder generationTokens = new LongAdder();
    private final LongAdder prefixCacheQueries = new LongAdder();
    private final LongAdder prefixCacheHits = new LongAdder();
    private final LongAdder preemptions = new LongAdder();
    private final LongAdder[] requestSuccess = new LongAdder[FinishedReason.values().length];

    /** Levels, written by the engine's step thread. {@code -1} until the first step reports. */
    private volatile long kvBlocksInUse = -1;

    private volatile long kvBlocksTotal = -1;

    /** Tokens per KV block, to turn the engine's reused blocks into vLLM's token-based hits. */
    private volatile int kvBlockTokens;

    private volatile IntSupplier running = () -> 0;
    private volatile IntSupplier waiting = () -> 0;

    /**
     * @param modelName the served model's name, the {@code model_name} label on every sample
     */
    public PrometheusMetricsSink(String modelName) {
        this.modelName = modelName == null ? "" : modelName;
        this.labels = PrometheusExposition.labels("model_name", this.modelName);
        for (int i = 0; i < requestSuccess.length; i++) {
            requestSuccess[i] = new LongAdder();
        }
    }

    public String modelName() {
        return modelName;
    }

    // ── The MetricsSink seam ─────────────────────────────────────────────────

    @Override
    public void record(MetricKey key, long value) {
        switch (key) {
            case QUEUE_WAIT_TIME -> queueTime.observeNanos(value);
            case TIME_TO_FIRST_TOKEN -> timeToFirstToken.observeNanos(value);
            case KV_BLOCKS_IN_USE -> kvBlocksInUse = value;
            case KV_BLOCKS_TOTAL -> kvBlocksTotal = value;
            case PREFIX_BLOCKS_REUSED -> prefixCacheHits.add(value * kvBlockTokens);
            default -> {
                // Not a serving metric; see the class note.
            }
        }
    }

    // ── The request lifecycle ────────────────────────────────────────────────

    /**
     * Where the running and waiting gauges read from, sampled on each scrape. The engine's own
     * counts for the batching server; the single-session server's lock queue otherwise.
     */
    public void requestGauges(IntSupplier running, IntSupplier waiting) {
        this.running = running == null ? () -> 0 : running;
        this.waiting = waiting == null ? () -> 0 : waiting;
    }

    /** The KV block size, which {@link MetricKey#PREFIX_BLOCKS_REUSED} is counted in. */
    public void kvBlockTokens(int tokensPerBlock) {
        this.kvBlockTokens = Math.max(0, tokensPerBlock);
    }

    /** The gap between two consecutive tokens of one request. */
    public void observeInterTokenLatency(long nanos) {
        interTokenLatency.observeNanos(nanos);
    }

    /**
     * A request ended.
     *
     * @param e2eNanos from arrival at the server to the end of generation
     * @param promptTokens the whole prompt, cached part included — the prefix-cache queries
     * @param cachedPromptTokens the part a cache supplied, counted as hits. A producer whose hits
     *     arrive as {@link MetricKey#PREFIX_BLOCKS_REUSED} passes 0 here, so none is counted twice
     */
    public void requestFinished(
            FinishedReason reason,
            long e2eNanos,
            int promptTokens,
            int cachedPromptTokens,
            int generationTokens) {
        requestSuccess[reason.ordinal()].increment();
        e2eLatency.observeNanos(e2eNanos);
        this.promptTokens.add(Math.max(0, promptTokens));
        this.generationTokens.add(Math.max(0, generationTokens));
        prefixCacheQueries.add(Math.max(0, promptTokens));
        prefixCacheHits.add(Math.max(0, cachedPromptTokens));
    }

    /**
     * A running request was preempted. Exposed now so that the counter exists, at zero, for
     * dashboards; nothing preempts yet.
     */
    public void preempted() {
        preemptions.increment();
    }

    // ── The scrape ───────────────────────────────────────────────────────────

    /** The current values in the Prometheus text exposition format, version 0.0.4. */
    public String scrape() {
        PrometheusExposition out = new PrometheusExposition();

        gauge(
                out,
                "num_requests_running",
                "Number of requests in model execution batches.",
                running.getAsInt());
        gauge(
                out,
                "num_requests_waiting",
                "Number of requests waiting to be processed.",
                waiting.getAsInt());
        long total = kvBlocksTotal;
        if (total > 0) {
            // Only where a shared KV pool exists: a gauge pinned at zero would read as an empty
            // cache rather than as a path that has none.
            gauge(
                    out,
                    "kv_cache_usage_perc",
                    "KV-cache usage. 1 means 100 percent usage.",
                    Math.max(0L, kvBlocksInUse) / (double) total);
        }

        counter(
                out,
                "prefix_cache_queries",
                "Prefix cache queries, in terms of number of queried tokens.",
                prefixCacheQueries.sum());
        counter(
                out,
                "prefix_cache_hits",
                "Prefix cache hits, in terms of number of cached tokens.",
                prefixCacheHits.sum());
        counter(
                out,
                "num_preemptions",
                "Cumulative number of preemption from the engine.",
                preemptions.sum());
        counter(out, "prompt_tokens", "Number of prefill tokens processed.", promptTokens.sum());
        counter(
                out,
                "generation_tokens",
                "Number of generation tokens processed.",
                generationTokens.sum());

        String success = PREFIX + "request_success_total";
        out.family(success, "counter", "Count of successfully processed requests.");
        for (FinishedReason reason : FinishedReason.values()) {
            out.sample(
                    success,
                    PrometheusExposition.labels(
                            "model_name", modelName, "finished_reason", reason.label()),
                    requestSuccess[reason.ordinal()].sum());
        }

        histogram(
                out,
                "time_to_first_token_seconds",
                "Histogram of time to first token in seconds.",
                timeToFirstToken);
        histogram(
                out,
                "inter_token_latency_seconds",
                "Histogram of inter-token latency in seconds.",
                interTokenLatency);
        histogram(
                out,
                "e2e_request_latency_seconds",
                "Histogram of e2e request latency in seconds.",
                e2eLatency);
        histogram(
                out,
                "request_queue_time_seconds",
                "Histogram of time spent in WAITING phase for request.",
                queueTime);
        return out.toString();
    }

    private void gauge(PrometheusExposition out, String name, String help, double value) {
        String full = PREFIX + name;
        out.family(full, "gauge", help).sample(full, labels, value);
    }

    private void counter(PrometheusExposition out, String name, String help, long value) {
        String full = PREFIX + name + "_total";
        out.family(full, "counter", help).sample(full, labels, value);
    }

    private void histogram(
            PrometheusExposition out, String name, String help, PrometheusHistogram histogram) {
        String full = PREFIX + name;
        out.family(full, "histogram", help);
        double[] bounds = histogram.upperBoundsSeconds();
        long[] cumulative = histogram.cumulativeCounts();
        for (int i = 0; i < bounds.length; i++) {
            out.sample(
                    full + "_bucket",
                    PrometheusExposition.labels(
                            "model_name",
                            modelName,
                            "le",
                            PrometheusExposition.formatBound(bounds[i])),
                    cumulative[i]);
        }
        long count = cumulative[cumulative.length - 1];
        out.sample(
                full + "_bucket",
                PrometheusExposition.labels("model_name", modelName, "le", "+Inf"),
                count);
        out.sample(full + "_sum", labels, histogram.sumSeconds());
        out.sample(full + "_count", labels, count);
    }

    @Override
    public String toString() {
        return "PrometheusMetricsSink[" + modelName + "]";
    }
}

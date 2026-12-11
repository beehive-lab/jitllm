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

import static org.beehive.jitllm.auxiliary.metrics.PrometheusTextParser.value;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertSame;
import static org.junit.Assert.assertTrue;
import static org.junit.Assert.fail;

import java.util.List;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import org.beehive.jitllm.auxiliary.metrics.PrometheusMetricsSink.FinishedReason;
import org.beehive.jitllm.auxiliary.metrics.PrometheusTextParser.Family;
import org.beehive.jitllm.runtime.metrics.MetricKey;
import org.beehive.jitllm.runtime.metrics.MetricsSink;
import org.junit.Test;

public class PrometheusMetricsSinkTest {

    private static final long MS = 1_000_000L;
    private static final long SECOND = 1_000_000_000L;

    private static Map<String, Family> scrape(PrometheusMetricsSink sink) {
        return PrometheusTextParser.parse(sink.scrape());
    }

    // ── The format ────────────────────────────────────────────────────────────

    /** A fresh sink still exposes every family, at zero, and the output parses strictly. */
    @Test
    public void anEmptySinkExposesEveryFamilyAndParses() {
        Map<String, Family> families = scrape(new PrometheusMetricsSink("llama-1b"));

        assertEquals(
                List.of(
                        "jitllm:num_requests_running",
                        "jitllm:num_requests_waiting",
                        "jitllm:prefix_cache_queries_total",
                        "jitllm:prefix_cache_hits_total",
                        "jitllm:num_preemptions_total",
                        "jitllm:prompt_tokens_total",
                        "jitllm:generation_tokens_total",
                        "jitllm:request_success_total",
                        "jitllm:time_to_first_token_seconds",
                        "jitllm:inter_token_latency_seconds",
                        "jitllm:e2e_request_latency_seconds",
                        "jitllm:request_queue_time_seconds"),
                List.copyOf(families.keySet()));
        for (Family family : families.values()) {
            for (PrometheusTextParser.Sample sample : family.samples()) {
                assertEquals(family.name(), "llama-1b", sample.labels().get("model_name"));
                if (!sample.name().endsWith("_bucket")) {
                    assertEquals(sample.toString(), 0.0, sample.value(), 0.0);
                }
            }
        }
        assertEquals("counter", families.get("jitllm:prompt_tokens_total").type());
        assertEquals("gauge", families.get("jitllm:num_requests_running").type());
        assertEquals("histogram", families.get("jitllm:time_to_first_token_seconds").type());
    }

    @Test
    public void everyFinishedReasonIsPreRegistered() {
        Map<String, Family> families = scrape(new PrometheusMetricsSink("m"));
        for (String reason : List.of("stop", "length", "abort", "error")) {
            assertEquals(
                    0.0,
                    value(families, "jitllm:request_success_total", "finished_reason", reason),
                    0.0);
        }
    }

    @Test
    public void histogramBucketsAreVllmsWithInfLast() {
        Family ttft =
                scrape(new PrometheusMetricsSink("m")).get("jitllm:time_to_first_token_seconds");
        List<String> les =
                ttft.samples().stream()
                        .filter(s -> s.name().endsWith("_bucket"))
                        .map(s -> s.labels().get("le"))
                        .toList();
        assertEquals(PrometheusMetricsSink.TTFT_BUCKETS.length + 1, les.size());
        assertEquals("0.001", les.get(0));
        assertEquals("1.0", les.get(11));
        assertEquals("2560.0", les.get(les.size() - 2));
        assertEquals("+Inf", les.get(les.size() - 1));
    }

    @Test
    public void labelValuesAreEscaped() {
        String awkward = "a\\b\"c\nd";
        String text = new PrometheusMetricsSink(awkward).scrape();

        assertTrue(text, text.contains("model_name=\"a\\\\b\\\"c\\nd\""));
        Map<String, Family> families = PrometheusTextParser.parse(text);
        assertEquals(
                awkward,
                families.get("jitllm:prompt_tokens_total")
                        .samples()
                        .get(0)
                        .labels()
                        .get("model_name"));
    }

    @Test
    public void valuesAndHelpAreFormattedAsPrometheusExpects() {
        assertEquals("3", PrometheusExposition.formatValue(3.0));
        assertEquals("0.25", PrometheusExposition.formatValue(0.25));
        assertEquals("+Inf", PrometheusExposition.formatValue(Double.POSITIVE_INFINITY));
        assertEquals("NaN", PrometheusExposition.formatValue(Double.NaN));
        assertEquals("a\\\\b\\nc", PrometheusExposition.escapeHelp("a\\b\nc"));
        assertTrue(PrometheusExposition.isValidName("jitllm:prompt_tokens_total"));
        assertFalse(PrometheusExposition.isValidName("1abc"));
        assertFalse(PrometheusExposition.isValidName("a-b"));
    }

    // ── Aggregation ───────────────────────────────────────────────────────────

    @Test
    public void finishedRequestsFeedTheCountersAndTheE2eHistogram() {
        PrometheusMetricsSink sink = new PrometheusMetricsSink("m");
        sink.requestFinished(FinishedReason.STOP, 2 * SECOND, 100, 40, 20);
        sink.requestFinished(FinishedReason.LENGTH, SECOND / 10, 10, 0, 5);
        sink.requestFinished(FinishedReason.STOP, 20 * SECOND, 1, 0, 1);

        Map<String, Family> f = scrape(sink);
        assertEquals(111, value(f, "jitllm:prompt_tokens_total"), 0);
        assertEquals(26, value(f, "jitllm:generation_tokens_total"), 0);
        assertEquals(111, value(f, "jitllm:prefix_cache_queries_total"), 0);
        assertEquals(40, value(f, "jitllm:prefix_cache_hits_total"), 0);
        assertEquals(2, value(f, "jitllm:request_success_total", "finished_reason", "stop"), 0);
        assertEquals(1, value(f, "jitllm:request_success_total", "finished_reason", "length"), 0);
        assertEquals(3, value(f, "jitllm:e2e_request_latency_seconds_count"), 0);
        assertEquals(22.1, value(f, "jitllm:e2e_request_latency_seconds_sum"), 1e-9);
        assertEquals(1, value(f, "jitllm:e2e_request_latency_seconds_bucket", "le", "0.3"), 0);
        assertEquals(2, value(f, "jitllm:e2e_request_latency_seconds_bucket", "le", "2.0"), 0);
        // 20 s sits on a bound, and le is inclusive.
        assertEquals(3, value(f, "jitllm:e2e_request_latency_seconds_bucket", "le", "20.0"), 0);
    }

    /** The seam's events: queue wait and TTFT are observations, KV blocks a ratio. */
    @Test
    public void metricsSinkEventsBecomeHistogramsAndGauges() {
        PrometheusMetricsSink sink = new PrometheusMetricsSink("m");
        sink.kvBlockTokens(16);
        sink.record(MetricKey.QUEUE_WAIT_TIME, 400 * MS);
        sink.record(MetricKey.TIME_TO_FIRST_TOKEN, 30 * MS);
        sink.record(MetricKey.TIME_TO_FIRST_TOKEN, 3 * SECOND);
        sink.record(MetricKey.KV_BLOCKS_TOTAL, 8);
        sink.record(MetricKey.KV_BLOCKS_IN_USE, 2);
        sink.record(MetricKey.PREFIX_BLOCKS_REUSED, 3);
        // Not serving metrics: ignored, not an error.
        sink.record(MetricKey.DEVICE_KERNEL_TIME, 5);
        sink.record(MetricKey.ENGINE_STEPS, 1);

        Map<String, Family> f = scrape(sink);
        assertEquals(1, value(f, "jitllm:request_queue_time_seconds_count"), 0);
        assertEquals(1, value(f, "jitllm:request_queue_time_seconds_bucket", "le", "0.5"), 0);
        assertEquals(0, value(f, "jitllm:request_queue_time_seconds_bucket", "le", "0.3"), 0);
        assertEquals(2, value(f, "jitllm:time_to_first_token_seconds_count"), 0);
        assertEquals(1, value(f, "jitllm:time_to_first_token_seconds_bucket", "le", "0.04"), 0);
        assertEquals(2, value(f, "jitllm:time_to_first_token_seconds_bucket", "le", "5.0"), 0);
        assertEquals(3.03, value(f, "jitllm:time_to_first_token_seconds_sum"), 1e-9);
        assertEquals(0.25, value(f, "jitllm:kv_cache_usage_perc"), 0);
        assertEquals(48, value(f, "jitllm:prefix_cache_hits_total"), 0);
    }

    /** No shared pool, no KV gauge: a zero would read as an empty cache. */
    @Test
    public void kvUsageIsAbsentUntilAPoolReports() {
        assertFalse(
                scrape(new PrometheusMetricsSink("m")).containsKey("jitllm:kv_cache_usage_perc"));
    }

    @Test
    public void requestGaugesAreSampledAtScrapeTime() {
        PrometheusMetricsSink sink = new PrometheusMetricsSink("m");
        int[] running = {3};
        sink.requestGauges(() -> running[0], () -> 7);
        assertEquals(3, value(scrape(sink), "jitllm:num_requests_running"), 0);
        running[0] = 1;
        Map<String, Family> f = scrape(sink);
        assertEquals(1, value(f, "jitllm:num_requests_running"), 0);
        assertEquals(7, value(f, "jitllm:num_requests_waiting"), 0);
    }

    @Test
    public void interTokenLatencyAndPreemptionsAccumulate() {
        PrometheusMetricsSink sink = new PrometheusMetricsSink("m");
        sink.observeInterTokenLatency(20 * MS);
        sink.observeInterTokenLatency(20 * MS);
        sink.observeInterTokenLatency(200 * SECOND);
        sink.preempted();

        Map<String, Family> f = scrape(sink);
        assertEquals(2, value(f, "jitllm:inter_token_latency_seconds_bucket", "le", "0.025"), 0);
        assertEquals(2, value(f, "jitllm:inter_token_latency_seconds_bucket", "le", "80.0"), 0);
        assertEquals(3, value(f, "jitllm:inter_token_latency_seconds_bucket", "le", "+Inf"), 0);
        assertEquals(1, value(f, "jitllm:num_preemptions_total"), 0);
    }

    @Test
    public void aNegativeDurationCountsAsZero() {
        PrometheusHistogram h = new PrometheusHistogram(0.1, 1.0);
        h.observeNanos(-5);
        assertEquals(1, h.cumulativeCounts()[0]);
        assertEquals(0.0, h.sumSeconds(), 0);
    }

    @Test
    public void bucketBoundsMustIncrease() {
        try {
            new PrometheusHistogram(1.0, 0.5);
            fail("decreasing bounds were accepted");
        } catch (IllegalArgumentException expected) {
            // refused
        }
    }

    /** Recording is lock-free and loses nothing, and a scrape mid-load still parses. */
    @Test
    public void concurrentRecordingLosesNothing() throws Exception {
        PrometheusMetricsSink sink = new PrometheusMetricsSink("m");
        int threads = 8;
        int perThread = 5_000;
        ExecutorService pool = Executors.newFixedThreadPool(threads);
        CountDownLatch start = new CountDownLatch(1);
        try {
            for (int t = 0; t < threads; t++) {
                pool.submit(
                        () -> {
                            start.await();
                            for (int i = 0; i < perThread; i++) {
                                sink.record(MetricKey.TIME_TO_FIRST_TOKEN, (i % 100) * MS);
                                sink.observeInterTokenLatency(MS);
                                sink.requestFinished(FinishedReason.STOP, SECOND, 2, 1, 3);
                            }
                            return null;
                        });
            }
            start.countDown();
            for (int i = 0; i < 20; i++) {
                PrometheusTextParser.parse(sink.scrape()); // consistent enough to parse
            }
        } finally {
            pool.shutdown();
            assertTrue(pool.awaitTermination(60, TimeUnit.SECONDS));
        }
        long n = (long) threads * perThread;
        Map<String, Family> f = scrape(sink);
        assertEquals(n, value(f, "jitllm:time_to_first_token_seconds_count"), 0);
        assertEquals(n, value(f, "jitllm:inter_token_latency_seconds_count"), 0);
        assertEquals(n, value(f, "jitllm:request_success_total", "finished_reason", "stop"), 0);
        assertEquals(2 * n, value(f, "jitllm:prompt_tokens_total"), 0);
        assertEquals(3 * n, value(f, "jitllm:generation_tokens_total"), 0);
    }

    // ── Fan-out ───────────────────────────────────────────────────────────────

    @Test
    public void aCompositeSinkFeedsEveryEnabledSink() {
        InMemoryMetricsSink memory = new InMemoryMetricsSink();
        PrometheusMetricsSink prometheus = new PrometheusMetricsSink("m");
        MetricsSink both =
                CompositeMetricsSink.of(MetricsSink.disabled(), memory, prometheus, null);

        both.record(MetricKey.TIME_TO_FIRST_TOKEN, 30 * MS);

        assertTrue(both.isEnabled());
        assertEquals(30 * MS, (long) memory.report().valueOr(MetricKey.TIME_TO_FIRST_TOKEN, 0));
        assertEquals(1, value(scrape(prometheus), "jitllm:time_to_first_token_seconds_count"), 0);
    }

    @Test
    public void aCompositeOfNothingEnabledIsTheDisabledSink() {
        assertSame(MetricsSink.disabled(), CompositeMetricsSink.of(MetricsSink.disabled(), null));
        PrometheusMetricsSink only = new PrometheusMetricsSink("m");
        assertSame(only, CompositeMetricsSink.of(MetricsSink.disabled(), only));
    }
}

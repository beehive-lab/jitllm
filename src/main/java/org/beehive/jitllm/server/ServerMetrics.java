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

import java.util.Locale;
import java.util.concurrent.atomic.AtomicLongArray;
import java.util.concurrent.atomic.LongAdder;

/**
 * Counters and latency histograms for {@code GET /metrics}, in the Prometheus text format.
 *
 * <p>Lock-free; every handler thread updates them. Latencies are recorded as cumulative histogram
 * buckets in seconds, which is what a Prometheus {@code histogram_quantile} expects.
 */
final class ServerMetrics {

    /** Upper bounds in seconds; the implicit last bucket is +Inf. */
    static final double[] BUCKETS = {0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120};

    private final LongAdder completed = new LongAdder();
    private final LongAdder rejected = new LongAdder();
    private final LongAdder failed = new LongAdder();
    private final LongAdder embeddings = new LongAdder();
    private final LongAdder promptTokens = new LongAdder();
    private final LongAdder completionTokens = new LongAdder();
    private final Histogram requestSeconds = new Histogram();
    private final Histogram firstTokenSeconds = new Histogram();

    private static final class Histogram {
        final AtomicLongArray counts = new AtomicLongArray(BUCKETS.length + 1);
        final LongAdder sumMicros = new LongAdder();
        final LongAdder count = new LongAdder();

        void observe(long nanos) {
            double seconds = nanos / 1e9;
            int bucket = BUCKETS.length;
            for (int i = 0; i < BUCKETS.length; i++) {
                if (seconds <= BUCKETS[i]) {
                    bucket = i;
                    break;
                }
            }
            counts.incrementAndGet(bucket);
            sumMicros.add(nanos / 1000);
            count.increment();
        }

        void render(StringBuilder out, String name, String help) {
            out.append("# HELP ").append(name).append(' ').append(help).append('\n');
            out.append("# TYPE ").append(name).append(" histogram\n");
            long cumulative = 0;
            for (int i = 0; i < BUCKETS.length; i++) {
                cumulative += counts.get(i);
                out.append(name)
                        .append("_bucket{le=\"")
                        .append(format(BUCKETS[i]))
                        .append("\"} ")
                        .append(cumulative)
                        .append('\n');
            }
            cumulative += counts.get(BUCKETS.length);
            out.append(name).append("_bucket{le=\"+Inf\"} ").append(cumulative).append('\n');
            out.append(name).append("_sum ").append(format(sumMicros.sum() / 1e6)).append('\n');
            out.append(name).append("_count ").append(count.sum()).append('\n');
        }
    }

    void completed(InferenceService.Result result, long totalNanos, long firstTokenNanos) {
        completed.increment();
        promptTokens.add(result.promptTokens());
        completionTokens.add(result.completionTokens());
        requestSeconds.observe(totalNanos);
        if (firstTokenNanos >= 0) {
            firstTokenSeconds.observe(firstTokenNanos);
        }
    }

    void rejected() {
        rejected.increment();
    }

    void failed() {
        failed.increment();
    }

    void embedded(int inputs) {
        embeddings.add(inputs);
    }

    String render() {
        StringBuilder out = new StringBuilder();
        counter(out, "jitllm_requests_total", "Completion requests, by outcome.", null, 0);
        out.append("jitllm_requests_total{outcome=\"completed\"} ")
                .append(completed.sum())
                .append('\n');
        out.append("jitllm_requests_total{outcome=\"rejected\"} ")
                .append(rejected.sum())
                .append('\n');
        out.append("jitllm_requests_total{outcome=\"failed\"} ").append(failed.sum()).append('\n');
        counter(
                out,
                "jitllm_prompt_tokens_total",
                "Prompt tokens of completed requests.",
                "",
                promptTokens.sum());
        counter(
                out,
                "jitllm_completion_tokens_total",
                "Generated tokens of completed requests.",
                "",
                completionTokens.sum());
        counter(out, "jitllm_embedding_inputs_total", "Texts embedded.", "", embeddings.sum());
        requestSeconds.render(
                out,
                "jitllm_request_duration_seconds",
                "Completion request time including queueing behind earlier requests.");
        firstTokenSeconds.render(
                out,
                "jitllm_time_to_first_token_seconds",
                "Streamed requests: time until the first token's text was ready.");
        return out.toString();
    }

    /** HELP and TYPE lines, plus the sample itself when {@code labels} is not null. */
    private static void counter(
            StringBuilder out, String name, String help, String labels, long value) {
        out.append("# HELP ").append(name).append(' ').append(help).append('\n');
        out.append("# TYPE ").append(name).append(" counter\n");
        if (labels != null) {
            out.append(name).append(labels).append(' ').append(value).append('\n');
        }
    }

    private static String format(double v) {
        return v == Math.rint(v) ? Long.toString((long) v) : String.format(Locale.ROOT, "%s", v);
    }
}

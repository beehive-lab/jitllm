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
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/** A finished run: the vLLM-style table and the JSON document. */
public final class ServeResult {

    private static final int WIDTH = 50;

    private final ServeConfig config;
    private final String model;
    private final String startedAt;
    private final ServeMetrics metrics;
    private final List<RequestOutput> outputs;
    private final Map<String, Double> serverMetrics;

    ServeResult(
            ServeConfig config,
            String model,
            String startedAt,
            ServeMetrics metrics,
            List<RequestOutput> outputs,
            Map<String, Double> serverMetrics) {
        this.config = config;
        this.model = model;
        this.startedAt = startedAt;
        this.metrics = metrics;
        this.outputs = outputs;
        this.serverMetrics = serverMetrics;
    }

    ServeMetrics metrics() {
        return metrics;
    }

    List<RequestOutput> outputs() {
        return outputs;
    }

    /** No request succeeded: a misconfiguration rather than a measurement. */
    public boolean allFailed() {
        return metrics.completed() == 0;
    }

    /** The first error, to show when everything failed. */
    public String firstError() {
        return outputs.stream()
                .filter(o -> !o.success())
                .map(RequestOutput::error)
                .findFirst()
                .orElse(null);
    }

    /** The report, laid out like vLLM's so the two read side by side. */
    public String table() {
        StringBuilder sb = new StringBuilder();
        sb.append(center(" Serving Benchmark Result ", '=')).append('\n');
        row(sb, "Successful requests:", Integer.toString(metrics.completed()));
        row(sb, "Failed requests:", Integer.toString(metrics.failed()));
        if (config.maxConcurrency() > 0) {
            row(sb, "Maximum request concurrency:", Integer.toString(config.maxConcurrency()));
        }
        if (!Double.isInfinite(config.requestRate())) {
            row(sb, "Request rate configured (RPS):", f2(config.requestRate()));
        }
        row(sb, "Benchmark duration (s):", f2(metrics.durationSeconds()));
        row(sb, "Total input tokens:", Integer.toString(metrics.totalInput()));
        row(sb, "Total generated tokens:", Integer.toString(metrics.totalOutput()));
        row(sb, "Request throughput (req/s):", f2(metrics.requestThroughput()));
        if (!config.goodputMs().isEmpty()) {
            row(sb, "Request goodput (req/s):", f2(metrics.requestGoodput()));
        }
        row(sb, "Output token throughput (tok/s):", f2(metrics.outputThroughput()));
        row(sb, "Peak output token throughput (tok/s):", f2(metrics.peakOutputThroughput()));
        row(sb, "Total token throughput (tok/s):", f2(metrics.totalTokenThroughput()));
        if (!metrics.usageReported() && metrics.completed() > 0) {
            sb.append("(server sent no usage: token counts are client estimates)\n");
        }
        section(sb, "Time to First Token", "TTFT", metrics.ttft());
        section(sb, "Time per Output Token (excl. 1st token)", "TPOT", metrics.tpot());
        section(sb, "Inter-token Latency", "ITL", metrics.itl());
        section(sb, "End-to-end Latency", "E2EL", metrics.e2el());
        if (serverMetrics != null && !serverMetrics.isEmpty()) {
            sb.append(center("Server /metrics (delta over the run)", '-')).append('\n');
            for (Map.Entry<String, Double> e : serverMetrics.entrySet()) {
                double v = e.getValue();
                row(sb, e.getKey() + ":", v == Math.rint(v) ? Long.toString((long) v) : f2(v));
            }
        }
        sb.append("=".repeat(WIDTH)).append('\n');
        return sb.toString();
    }

    /**
     * The result document: vLLM's result keys ({@code completed}, {@code request_throughput},
     * {@code mean_ttft_ms}, {@code p99_itl_ms} ...) at the top level, so tooling written for {@code
     * vllm bench serve --save-result} reads it, plus a {@code benchmark} object naming the
     * workload, the shape of the rows of {@code docs/perf-history.jsonl}. Per-request arrays only
     * with {@code --save-detailed}, which keeps the default document one short line of JSON lines.
     */
    public Map<String, Object> json() {
        Map<String, Object> j = new LinkedHashMap<>();
        j.put("timestamp", startedAt);
        j.put("task", "serve");
        j.put("backend", config.chat() ? "openai-chat" : "openai");
        j.put("base_url", config.baseUrl());
        j.put("endpoint", config.endpoint());
        j.put("model", model);
        j.put("configuration", configuration());
        j.put("num_prompts", config.numPrompts());
        j.put("request_rate", rateValue());
        j.put("max_concurrency", config.maxConcurrency() > 0 ? config.maxConcurrency() : null);
        j.put("duration", metrics.durationSeconds());
        j.put("completed", metrics.completed());
        j.put("failed", metrics.failed());
        j.put("total_input_tokens", metrics.totalInput());
        j.put("total_output_tokens", metrics.totalOutput());
        j.put("request_throughput", metrics.requestThroughput());
        j.put("request_goodput", config.goodputMs().isEmpty() ? null : metrics.requestGoodput());
        j.put("output_throughput", metrics.outputThroughput());
        j.put("total_token_throughput", metrics.totalTokenThroughput());
        j.put("max_output_tokens_per_s", metrics.peakOutputThroughput());
        j.put("usage_reported", metrics.usageReported());
        metricKeys(j, "ttft", metrics.ttft());
        metricKeys(j, "tpot", metrics.tpot());
        metricKeys(j, "itl", metrics.itl());
        metricKeys(j, "e2el", metrics.e2el());
        if (!config.goodputMs().isEmpty()) {
            j.put("goodput_slos_ms", new LinkedHashMap<>(config.goodputMs()));
        }
        if (serverMetrics != null) {
            j.put("server_metrics", new LinkedHashMap<>(serverMetrics));
        }
        j.put("benchmark", benchmark());
        if (config.saveDetailed()) {
            j.put("input_lens", outputs.stream().map(RequestOutput::promptTokens).toList());
            j.put("output_lens", outputs.stream().map(RequestOutput::outputTokens).toList());
            j.put("ttfts", outputs.stream().map(RequestOutput::ttft).toList());
            List<Object> itls = new ArrayList<>();
            for (RequestOutput o : outputs) {
                itls.add(o.itl());
            }
            j.put("itls", itls);
            j.put("errors", outputs.stream().map(o -> o.error() == null ? "" : o.error()).toList());
        }
        return j;
    }

    /** Write {@link #json()} to {@code path}. */
    public void save(Path path) throws IOException {
        Path parent = path.toAbsolutePath().getParent();
        if (parent != null) {
            Files.createDirectories(parent);
        }
        Files.writeString(path, BenchJson.write(json()) + "\n", StandardCharsets.UTF_8);
    }

    private Map<String, Object> benchmark() {
        Map<String, Object> b = new LinkedHashMap<>();
        b.put("task", "serve");
        b.put("dataset", config.dataset());
        if (config.datasetPath() != null) {
            b.put("dataset_path", config.datasetPath().toString());
        }
        if (config.dataset().equals("random")) {
            b.put("random_input_len", config.randomInputLen());
            b.put("random_output_len", config.randomOutputLen());
            b.put("random_range_ratio", config.randomRangeRatio());
        } else if (config.dataset().equals("fixed")) {
            b.put("output_len", config.randomOutputLen());
        } else if (config.sharegptOutputLen() > 0) {
            b.put("sharegpt_output_len", config.sharegptOutputLen());
        }
        b.put("shared_prefix_len", config.sharedPrefixLen());
        b.put("seed", config.seed());
        b.put("ignore_eos", config.ignoreEos());
        b.put("warmup_requests", config.warmupRequests());
        List<Object> ps = new ArrayList<>();
        for (double p : config.percentiles()) {
            ps.add(p);
        }
        b.put("percentiles", ps);
        return b;
    }

    private String configuration() {
        if (config.label() != null) {
            return config.label();
        }
        return "serve-"
                + config.dataset()
                + (config.maxConcurrency() > 0 ? "-c" + config.maxConcurrency() : "")
                + (Double.isInfinite(config.requestRate()) ? "" : "-r" + config.requestRate());
    }

    private Object rateValue() {
        return Double.isInfinite(config.requestRate()) ? "inf" : config.requestRate();
    }

    private void metricKeys(Map<String, Object> j, String key, Stats s) {
        j.put("mean_" + key + "_ms", s.mean());
        j.put("median_" + key + "_ms", s.median());
        j.put("std_" + key + "_ms", s.std());
        double[] ps = config.percentiles();
        for (int k = 0; k < ps.length; k++) {
            j.put("p" + percentileWord(ps[k]) + "_" + key + "_ms", s.percentiles()[k]);
        }
    }

    private void section(StringBuilder sb, String header, String name, Stats s) {
        sb.append(center(header, '-')).append('\n');
        row(sb, "Mean " + name + " (ms):", f2(s.mean()));
        row(sb, "Median " + name + " (ms):", f2(s.median()));
        double[] ps = config.percentiles();
        for (int k = 0; k < ps.length; k++) {
            row(sb, "P" + percentileWord(ps[k]) + " " + name + " (ms):", f2(s.percentiles()[k]));
        }
    }

    /** {@code 99} for 99.0, {@code 99.9} for 99.9, as vLLM names its keys. */
    static String percentileWord(double p) {
        return p == Math.rint(p) ? Long.toString((long) p) : Double.toString(p);
    }

    private static void row(StringBuilder sb, String label, String value) {
        sb.append(String.format(Locale.ROOT, "%-40s %s\n", label, value));
    }

    private static String f2(double v) {
        return String.format(Locale.ROOT, "%.2f", v);
    }

    private static String center(String s, char fill) {
        int pad = Math.max(0, WIDTH - s.length());
        int left = pad / 2;
        return String.valueOf(fill).repeat(left) + s + String.valueOf(fill).repeat(pad - left);
    }
}

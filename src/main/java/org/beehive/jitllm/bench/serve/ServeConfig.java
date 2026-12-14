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

import java.nio.file.Path;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;

/**
 * The options of {@code jitllm bench serve}. Names and defaults follow {@code vllm bench serve}
 * where the option exists there.
 */
public record ServeConfig(
        String baseUrl,
        String endpoint,
        String model,
        String dataset,
        Path datasetPath,
        String prompt,
        int randomInputLen,
        int randomOutputLen,
        double randomRangeRatio,
        int sharegptOutputLen,
        int sharedPrefixLen,
        int numPrompts,
        double requestRate,
        int maxConcurrency,
        long seed,
        double[] percentiles,
        Map<String, Double> goodputMs,
        boolean ignoreEos,
        int warmupRequests,
        boolean scrapeMetrics,
        int timeoutSeconds,
        String label,
        Path saveResult,
        boolean saveDetailed) {

    public static final String USAGE =
            """
            usage: jitllm bench serve [options]

            Load-test a running OpenAI-compatible server (jitllm serve, vLLM, llama.cpp ...) with
            streamed requests and report throughput and TTFT/TPOT/ITL/E2EL latency percentiles,
            like vllm bench serve. The model is not loaded here: start the server first.

            Target:
              --base-url URL             server root (default http://127.0.0.1:8080)
              --endpoint PATH            /v1/chat/completions (default) or /v1/completions
              --model NAME               model field of each request (default: the first of
                                         GET /v1/models, or none)
            Workload:
              --dataset NAME             random (default), fixed or sharegpt
              --dataset-path FILE        ShareGPT JSON file (implies --dataset sharegpt)
              --prompt TEXT              prompt of --dataset fixed
              --random-input-len N       prompt words per request, about one token each (1024)
              --random-output-len N      max_tokens per request, random and fixed (128)
              --random-range-ratio R     draw lengths from [N*(1-R), N*(1+R)] (0.0)
              --sharegpt-output-len N    max_tokens for ShareGPT (default: the reply's length)
              --shared-prefix-len N      prepend the same N-word system prompt to every request
                                         (exercises prefix caching)
              --num-prompts N            requests to send (1000)
            Load:
              --request-rate R           requests/s, Poisson arrivals; inf sends all at once (inf)
              --max-concurrency N        at most N requests in flight (default: unbounded)
              --seed N                   seed for prompts and arrivals (0)
              --warmup-requests N        untimed requests sent first (1)
              --ignore-eos               send ignore_eos (vLLM honours it; other servers may not)
              --timeout S                maximum seconds for the whole request, including the stream body
                                         (600)
            Report:
              --percentiles P[,P...]     percentiles to report (99)
              --goodput KEY:MS ...       SLOs for goodput: ttft, tpot and/or e2el in ms
              --save-result FILE         write the result as JSON
              --save-detailed            also store per-request lengths, TTFTs, ITLs and errors
              --label TEXT               configuration label stored in the result
              --no-metrics-scrape        do not read GET /metrics before and after the run
              -h, --help                 show this help
            """;

    /** Thrown for a bad command line; the message says what is wrong. */
    public static final class UsageException extends IllegalArgumentException {
        UsageException(String message) {
            super(message);
        }
    }

    /** The help text was asked for. */
    public static final class HelpRequested extends RuntimeException {
        HelpRequested() {
            super("help");
        }
    }

    /** The options that take a value. */
    private static final java.util.Set<String> VALUED =
            java.util.Set.of(
                    "--base-url",
                    "--endpoint",
                    "--model",
                    "--dataset",
                    "--dataset-name",
                    "--dataset-path",
                    "--prompt",
                    "--random-input-len",
                    "--random-output-len",
                    "--random-range-ratio",
                    "--sharegpt-output-len",
                    "--shared-prefix-len",
                    "--num-prompts",
                    "--request-rate",
                    "--max-concurrency",
                    "--seed",
                    "--warmup-requests",
                    "--timeout",
                    "--percentiles",
                    "--metric-percentiles",
                    "--save-result",
                    "--result-file",
                    "--label");

    public boolean chat() {
        return endpoint.endsWith("chat/completions");
    }

    public static ServeConfig parse(String[] args) {
        String baseUrl = "http://127.0.0.1:8080";
        String endpoint = "/v1/chat/completions";
        String model = null;
        String dataset = null;
        Path datasetPath = null;
        String prompt = null;
        int inLen = 1024;
        int outLen = 128;
        double range = 0.0;
        int sharegptOut = 0;
        int prefix = 0;
        int numPrompts = 1000;
        double rate = Double.POSITIVE_INFINITY;
        int concurrency = 0;
        long seed = 0;
        double[] percentiles = {99};
        Map<String, Double> goodput = new LinkedHashMap<>();
        boolean ignoreEos = false;
        int warmup = 1;
        boolean scrape = true;
        int timeout = 600;
        String label = null;
        Path save = null;
        boolean detailed = false;
        for (int i = 0; i < args.length; i++) {
            String a = args[i];
            String inline = null;
            if (a.startsWith("--") && a.contains("=")) {
                inline = a.substring(a.indexOf('=') + 1);
                a = a.substring(0, a.indexOf('='));
            }
            switch (a) {
                case "-h", "--help" -> throw new HelpRequested();
                case "--ignore-eos" -> ignoreEos = true;
                case "--no-metrics-scrape" -> scrape = false;
                case "--save-detailed" -> detailed = true;
                case "--goodput" -> {
                    // One or more KEY:MS values, as separate arguments or comma-separated.
                    boolean any = false;
                    if (inline != null) {
                        any = addGoodput(goodput, inline);
                    }
                    while (i + 1 < args.length && !args[i + 1].startsWith("--")) {
                        any |= addGoodput(goodput, args[++i]);
                    }
                    if (!any) {
                        throw new UsageException("--goodput needs KEY:MS, e.g. ttft:500 tpot:50");
                    }
                }
                default -> {
                    if (!VALUED.contains(a)) {
                        throw new UsageException("unknown option " + a);
                    }
                    String v = inline != null ? inline : value(args, ++i, a);
                    switch (a) {
                        case "--base-url" -> baseUrl = v.replaceAll("/+$", "");
                        case "--endpoint" -> endpoint = v.startsWith("/") ? v : "/" + v;
                        case "--model" -> model = v;
                        case "--dataset", "--dataset-name" -> dataset = v.toLowerCase(Locale.ROOT);
                        case "--dataset-path" -> datasetPath = Path.of(v);
                        case "--prompt" -> prompt = v;
                        case "--random-input-len" -> inLen = positive(a, v, 1);
                        case "--random-output-len" -> outLen = positive(a, v, 1);
                        case "--random-range-ratio" -> range = number(a, v);
                        case "--sharegpt-output-len" -> sharegptOut = positive(a, v, 1);
                        case "--shared-prefix-len" -> prefix = positive(a, v, 0);
                        case "--num-prompts" -> numPrompts = positive(a, v, 1);
                        case "--request-rate" ->
                                rate =
                                        v.equalsIgnoreCase("inf")
                                                ? Double.POSITIVE_INFINITY
                                                : number(a, v);
                        case "--max-concurrency" -> concurrency = positive(a, v, 1);
                        case "--seed" -> seed = longInteger(a, v);
                        case "--warmup-requests" -> warmup = positive(a, v, 0);
                        case "--timeout" -> timeout = positive(a, v, 1);
                        case "--percentiles", "--metric-percentiles" ->
                                percentiles = percentiles(v);
                        case "--save-result", "--result-file" -> save = Path.of(v);
                        case "--label" -> label = v;
                        default -> throw new UsageException("unknown option " + a);
                    }
                }
            }
        }
        if (dataset == null) {
            dataset = datasetPath != null ? "sharegpt" : "random";
        }
        switch (dataset) {
            case "random" -> {}
            case "fixed" -> {
                if (prompt == null) {
                    throw new UsageException("--dataset fixed needs --prompt TEXT");
                }
            }
            case "sharegpt" -> {
                if (datasetPath == null) {
                    throw new UsageException("--dataset sharegpt needs --dataset-path FILE");
                }
            }
            default ->
                    throw new UsageException(
                            "unknown --dataset " + dataset + " (random, fixed or sharegpt)");
        }
        if (!(range >= 0 && range < 1)) {
            throw new UsageException("--random-range-ratio must be in [0, 1)");
        }
        if (!(rate > 0)) {
            throw new UsageException("--request-rate must be positive or inf");
        }
        if (!endpoint.endsWith("/completions")) {
            throw new UsageException(
                    "--endpoint must be an OpenAI completions endpoint, e.g. /v1/chat/completions");
        }
        return new ServeConfig(
                baseUrl,
                endpoint,
                model,
                dataset,
                datasetPath,
                prompt,
                inLen,
                outLen,
                range,
                sharegptOut,
                prefix,
                numPrompts,
                rate,
                concurrency,
                seed,
                percentiles,
                Map.copyOf(goodput),
                ignoreEos,
                warmup,
                scrape,
                timeout,
                label,
                save,
                detailed);
    }

    private static boolean addGoodput(Map<String, Double> goodput, String values) {
        boolean any = false;
        for (String pair : values.split(",")) {
            if (pair.isBlank()) {
                continue;
            }
            String[] kv = pair.split(":", 2);
            String key = kv[0].trim().toLowerCase(Locale.ROOT);
            if (kv.length != 2
                    || !(key.equals("ttft") || key.equals("tpot") || key.equals("e2el"))) {
                throw new UsageException(
                        "--goodput takes ttft:MS, tpot:MS or e2el:MS, not '" + pair + "'");
            }
            double ms = number("--goodput", kv[1].trim());
            if (!(ms > 0)) {
                throw new UsageException("--goodput SLO must be positive: " + pair);
            }
            goodput.put(key, ms);
            any = true;
        }
        return any;
    }

    private static double[] percentiles(String v) {
        double[] ps =
                Arrays.stream(v.split(","))
                        .map(String::trim)
                        .filter(s -> !s.isEmpty())
                        .mapToDouble(s -> number("--percentiles", s))
                        .toArray();
        for (double p : ps) {
            if (p < 0 || p > 100) {
                throw new UsageException("--percentiles must lie in [0, 100]: " + p);
            }
        }
        if (ps.length == 0) {
            throw new UsageException("--percentiles needs at least one value");
        }
        return ps;
    }

    private static String value(String[] args, int i, String option) {
        if (i >= args.length) {
            throw new UsageException(option + " needs a value");
        }
        return args[i];
    }

    private static double number(String option, String v) {
        try {
            return Double.parseDouble(v);
        } catch (NumberFormatException e) {
            throw new UsageException(option + " expects a number, got '" + v + "'");
        }
    }

    private static long longInteger(String option, String v) {
        try {
            return Long.parseLong(v);
        } catch (NumberFormatException e) {
            throw new UsageException(option + " expects an integer, got '" + v + "'");
        }
    }

    private static int positive(String option, String v, int min) {
        int n;
        try {
            n = Integer.parseInt(v);
        } catch (NumberFormatException e) {
            throw new UsageException(option + " expects an integer, got '" + v + "'");
        }
        if (n < min) {
            throw new UsageException(option + " must be at least " + min);
        }
        return n;
    }
}

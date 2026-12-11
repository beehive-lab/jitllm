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

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * The aggregate of a run, as vLLM's {@code calculate_metrics} computes it: tokens and throughput
 * over successful requests, TPOT only for requests with more than one output token, ITL pooled over
 * every gap of every request, goodput counting requests within all given SLOs (a one-token reply
 * has TPOT 0 for that purpose). Latency statistics are in milliseconds.
 */
record ServeMetrics(
        int completed,
        int failed,
        int totalInput,
        int totalOutput,
        double durationSeconds,
        double requestThroughput,
        double requestGoodput,
        double outputThroughput,
        double totalTokenThroughput,
        double peakOutputThroughput,
        boolean usageReported,
        Stats ttft,
        Stats tpot,
        Stats itl,
        Stats e2el) {

    static ServeMetrics compute(
            List<RequestOutput> outputs,
            double durationSeconds,
            double[] percentiles,
            Map<String, Double> goodputMs) {
        int completed = 0;
        int totalInput = 0;
        int totalOutput = 0;
        int good = 0;
        boolean usage = true;
        List<Double> ttfts = new ArrayList<>();
        List<Double> tpots = new ArrayList<>();
        List<Double> itls = new ArrayList<>();
        List<Double> e2els = new ArrayList<>();
        for (RequestOutput o : outputs) {
            if (!o.success()) {
                continue;
            }
            completed++;
            totalInput += o.promptTokens();
            totalOutput += o.outputTokens();
            usage &= o.usageReported();
            ttfts.add(o.ttft());
            if (o.outputTokens() > 1) {
                tpots.add(o.tpot());
            }
            itls.addAll(o.itl());
            e2els.add(o.e2e());
            if (!goodputMs.isEmpty() && withinSlos(o, goodputMs)) {
                good++;
            }
        }
        double d = durationSeconds > 0 ? durationSeconds : Double.MIN_VALUE;
        return new ServeMetrics(
                completed,
                outputs.size() - completed,
                totalInput,
                totalOutput,
                durationSeconds,
                completed / d,
                good / d,
                totalOutput / d,
                (totalInput + totalOutput) / d,
                peakOutputThroughput(outputs),
                completed > 0 && usage,
                Stats.of(ttfts, percentiles).millis(),
                Stats.of(tpots, percentiles).millis(),
                Stats.of(itls, percentiles).millis(),
                Stats.of(e2els, percentiles).millis());
    }

    static boolean withinSlos(RequestOutput o, Map<String, Double> goodputMs) {
        for (Map.Entry<String, Double> slo : goodputMs.entrySet()) {
            double seconds =
                    switch (slo.getKey()) {
                        case "ttft" -> o.ttft();
                        case "tpot" -> o.tpot();
                        case "e2el" -> o.e2e();
                        default -> throw new IllegalArgumentException(slo.getKey());
                    };
            if (seconds * 1000 > slo.getValue()) {
                return false;
            }
        }
        return true;
    }

    /**
     * The most text chunks received in any one-second window from the first request's send, as
     * vLLM's "peak output token throughput" (which also counts chunks, not usage tokens).
     */
    static double peakOutputThroughput(List<RequestOutput> outputs) {
        double origin = Double.MAX_VALUE;
        double end = 0;
        for (RequestOutput o : outputs) {
            if (o.success()) {
                origin = Math.min(origin, o.startSeconds());
                end = Math.max(end, o.startSeconds() + o.e2e());
            }
        }
        if (end == 0) {
            return 0;
        }
        int[] buckets = new int[(int) Math.ceil(end - origin) + 1];
        for (RequestOutput o : outputs) {
            if (!o.success() || o.generatedText().isEmpty()) {
                continue;
            }
            double t = o.startSeconds() + o.ttft();
            bump(buckets, t - origin);
            for (double gap : o.itl()) {
                t += gap;
                bump(buckets, t - origin);
            }
        }
        int peak = 0;
        for (int b : buckets) {
            peak = Math.max(peak, b);
        }
        return peak;
    }

    private static void bump(int[] buckets, double offset) {
        int b = (int) offset;
        if (b >= 0 && b < buckets.length) {
            buckets[b]++;
        }
    }
}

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
import static org.junit.Assert.assertTrue;

import java.util.List;
import java.util.Map;
import org.junit.Test;

public class ServeMetricsTest {

    private static RequestOutput ok(int in, int out, double ttft, double e2e, Double... itl) {
        return new RequestOutput(true, null, in, out, true, ttft, List.of(itl), e2e, 0, "x");
    }

    @Test
    public void aggregatesLikeVllm() {
        List<RequestOutput> outs =
                List.of(
                        ok(10, 5, 0.1, 0.5, 0.1, 0.1, 0.1, 0.1),
                        ok(20, 1, 0.2, 0.2),
                        RequestOutput.failed("boom", 30, 0, 0.01));
        ServeMetrics m = ServeMetrics.compute(outs, 2.0, new double[] {99}, Map.of());
        assertEquals(2, m.completed());
        assertEquals(1, m.failed());
        assertEquals(30, m.totalInput());
        assertEquals(6, m.totalOutput());
        assertEquals(1.0, m.requestThroughput(), 1e-9);
        assertEquals(3.0, m.outputThroughput(), 1e-9);
        assertEquals(18.0, m.totalTokenThroughput(), 1e-9);
        // TPOT only for requests with more than one output token: (0.5 - 0.1) / 4
        assertEquals(100, m.tpot().mean(), 1e-9);
        assertEquals(150, m.ttft().mean(), 1e-9);
        assertEquals(100, m.itl().median(), 1e-9);
        assertEquals(350, m.e2el().mean(), 1e-9);
        assertTrue(m.usageReported());
    }

    @Test
    public void goodputCountsRequestsWithinEverySlo() {
        List<RequestOutput> outs =
                List.of(
                        ok(1, 11, 0.1, 1.1), // ttft 100 ms, tpot 100 ms
                        ok(1, 11, 0.6, 1.6), // ttft 600 ms: misses the TTFT SLO
                        ok(1, 11, 0.1, 3.1), // tpot 300 ms: misses the TPOT SLO
                        ok(1, 1, 0.2, 0.2)); // one token: tpot counts as 0
        Map<String, Double> slo = Map.of("ttft", 500.0, "tpot", 150.0);
        ServeMetrics m = ServeMetrics.compute(outs, 1.0, new double[] {99}, slo);
        assertEquals(2.0, m.requestGoodput(), 1e-9);
        assertTrue(ServeMetrics.withinSlos(outs.get(0), slo));
        assertFalse(ServeMetrics.withinSlos(outs.get(2), slo));
    }

    @Test
    public void missingUsageIsFlagged() {
        RequestOutput noUsage =
                new RequestOutput(true, null, 5, 3, false, 0.1, List.of(), 0.3, 0, "abc");
        assertFalse(
                ServeMetrics.compute(List.of(noUsage), 1, new double[] {50}, Map.of())
                        .usageReported());
    }

    @Test
    public void peakThroughputBucketsChunksBySecond() {
        RequestOutput a =
                new RequestOutput(
                        true, null, 1, 4, true, 0.1, List.of(0.1, 0.1, 1.0), 1.3, 0, "abcd");
        assertEquals(3.0, ServeMetrics.peakOutputThroughput(List.of(a)), 0);
    }

    @Test
    public void scraperParsesPrometheusTextAndDiffs() {
        String before =
                """
                # HELP jitllm:prefix_cache_queries_total Prompt tokens queried.
                # TYPE jitllm:prefix_cache_queries_total counter
                jitllm:prefix_cache_queries_total{model_name="m"} 100
                jitllm:prefix_cache_hits_total{model_name="m"} 10
                jitllm:request_success_total{finished_reason="stop"} 1
                jitllm:request_success_total{finished_reason="length"} 2
                jitllm:time_to_first_token_seconds_bucket{le="+Inf"} 3
                jitllm:num_requests_running 0
                """;
        String after =
                before.replace("} 100", "} 1100")
                        .replace("} 10\n", "} 760\n")
                        .replace("\"length\"} 2", "\"length\"} 34");
        Map<String, Double> b = MetricsScraper.parse(before);
        assertEquals(3.0, b.get("jitllm:request_success_total"), 0);
        Map<String, Double> d = MetricsScraper.delta(b, MetricsScraper.parse(after));
        assertEquals(1000.0, d.get("jitllm:prefix_cache_queries_total"), 0);
        assertEquals(750.0, d.get("jitllm:prefix_cache_hits_total"), 0);
        assertEquals(0.75, d.get("prefix_cache_hit_rate"), 1e-9);
        assertEquals(32.0, d.get("jitllm:request_success_total"), 0);
        assertFalse(d.containsKey("jitllm:num_requests_running"));
        assertFalse(d.containsKey("jitllm:time_to_first_token_seconds_bucket"));
    }
}

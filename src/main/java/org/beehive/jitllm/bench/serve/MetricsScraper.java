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

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;
import java.util.Map;
import java.util.TreeMap;

/**
 * Reads the server's Prometheus {@code GET /metrics} before and after a run and reports how the
 * counters that explain serving numbers moved: prefix-cache queries and hits, preemptions, prompt
 * and generation tokens. Optional: a server without the endpoint (404, refused, not Prometheus
 * text) just has no such section.
 */
final class MetricsScraper {

    private MetricsScraper() {}

    /** Counter families worth reporting, matched as substrings of the metric name. */
    private static final String[] INTERESTING = {
        "prefix_cache", "preemption", "prompt_tokens", "generation_tokens", "request_success"
    };

    /** Every sample summed over its labels, or {@code null} when there is no usable endpoint. */
    static Map<String, Double> scrape(HttpClient http, String baseUrl) {
        try {
            HttpRequest req =
                    HttpRequest.newBuilder(URI.create(baseUrl + "/metrics"))
                            .timeout(Duration.ofSeconds(10))
                            .GET()
                            .build();
            HttpResponse<String> resp = http.send(req, HttpResponse.BodyHandlers.ofString());
            if (resp.statusCode() != 200) {
                return null;
            }
            Map<String, Double> parsed = parse(resp.body());
            return parsed.isEmpty() ? null : parsed;
        } catch (Exception e) {
            return null;
        }
    }

    /** Prometheus text exposition: {@code name{labels} value [timestamp]}, summed per name. */
    static Map<String, Double> parse(String text) {
        Map<String, Double> out = new TreeMap<>();
        for (String raw : text.split("\n")) {
            String line = raw.trim();
            if (line.isEmpty() || line.startsWith("#")) {
                continue;
            }
            int brace = line.indexOf('{');
            int space;
            String name;
            if (brace >= 0) {
                int close = line.lastIndexOf('}');
                if (close < brace) {
                    continue;
                }
                name = line.substring(0, brace);
                space = close + 1;
            } else {
                space = line.indexOf(' ');
                if (space < 0) {
                    continue;
                }
                name = line.substring(0, space);
            }
            String[] rest = line.substring(space).trim().split("\\s+");
            if (rest.length == 0 || rest[0].isEmpty()) {
                continue;
            }
            try {
                double v = Double.parseDouble(rest[0].replace("+Inf", "Infinity"));
                out.merge(name, v, Double::sum);
            } catch (NumberFormatException e) {
                // not a sample line
            }
        }
        return out;
    }

    /**
     * How the interesting counters moved between two scrapes, plus {@code prefix_cache_hit_rate}
     * when the server reports prefix-cache queries.
     */
    static Map<String, Double> delta(Map<String, Double> before, Map<String, Double> after) {
        Map<String, Double> out = new TreeMap<>();
        double queries = -1;
        double hits = -1;
        for (Map.Entry<String, Double> e : after.entrySet()) {
            String name = e.getKey();
            if (name.endsWith("_bucket") || name.endsWith("_created") || !interesting(name)) {
                continue;
            }
            double d = e.getValue() - before.getOrDefault(name, 0.0);
            out.put(name, d);
            if (name.contains("prefix_cache_queries")) {
                queries = d;
            } else if (name.contains("prefix_cache_hits")) {
                hits = d;
            }
        }
        if (queries > 0 && hits >= 0) {
            out.put("prefix_cache_hit_rate", hits / queries);
        }
        return out;
    }

    private static boolean interesting(String name) {
        for (String s : INTERESTING) {
            if (name.contains(s)) {
                return true;
            }
        }
        return false;
    }
}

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

import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpHandler;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import org.beehive.jitllm.auxiliary.metrics.PrometheusMetricsSink;

/**
 * {@code GET /metrics}: the serving metrics in the Prometheus text format.
 *
 * <p>On by default, as on vLLM: recording is a few counter increments per token. {@code
 * --no-metrics} (or {@code -Djitllm.server.metrics=false}) turns collection off and the endpoint
 * with it.
 */
final class MetricsEndpoint implements HttpHandler {

    /** {@code false} disables collection and {@code /metrics}. */
    static final String ENABLE_PROPERTY = "jitllm.server.metrics";

    private final PrometheusMetricsSink metrics;

    MetricsEndpoint(PrometheusMetricsSink metrics) {
        this.metrics = metrics;
    }

    /** The server's sink, or {@code null} when metrics were turned off. */
    static PrometheusMetricsSink fromSystemProperties(String servedModel) {
        return "false".equalsIgnoreCase(System.getProperty(ENABLE_PROPERTY))
                ? null
                : new PrometheusMetricsSink(servedModel);
    }

    @Override
    public void handle(HttpExchange ex) throws IOException {
        try (ex) {
            String method = ex.getRequestMethod();
            boolean head = "HEAD".equals(method);
            if (!head && !"GET".equals(method)) {
                ex.getResponseHeaders().set("Allow", "GET, HEAD");
                ex.sendResponseHeaders(405, -1);
                return;
            }
            byte[] body = metrics.scrape().getBytes(StandardCharsets.UTF_8);
            ex.getResponseHeaders().set("Content-Type", PrometheusMetricsSink.CONTENT_TYPE);
            ex.sendResponseHeaders(200, head ? -1 : body.length);
            if (!head) {
                try (OutputStream os = ex.getResponseBody()) {
                    os.write(body);
                }
            }
        }
    }
}

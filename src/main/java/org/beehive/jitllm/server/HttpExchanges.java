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
import java.io.IOException;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.Map;

/** The wire helpers every endpoint shares: JSON replies, OpenAI-shaped errors, request bodies. */
final class HttpExchanges {

    private HttpExchanges() {}

    static void sendJson(HttpExchange ex, int status, Map<String, Object> body) throws IOException {
        byte[] bytes = Json.write(body).getBytes(StandardCharsets.UTF_8);
        ex.getResponseHeaders().set("Content-Type", "application/json; charset=utf-8");
        ex.sendResponseHeaders(status, bytes.length);
        try (OutputStream os = ex.getResponseBody()) {
            os.write(bytes);
        }
    }

    /**
     * An OpenAI error object: {@code {"error": {"message": ..., "type": "invalid_request_error"}}}.
     */
    static void sendError(HttpExchange ex, int status, String message) throws IOException {
        Map<String, Object> err =
                Map.of("error", Map.of("message", message, "type", "invalid_request_error"));
        sendJson(ex, status, err);
    }

    /** Answers 405 and returns false unless the request is a POST. */
    static boolean requirePost(HttpExchange ex) throws IOException {
        if (!"POST".equals(ex.getRequestMethod())) {
            sendError(ex, 405, "Method not allowed — use POST");
            return false;
        }
        return true;
    }

    /**
     * The request body as a JSON object, or {@code null} after answering 400 when it is not one.
     */
    static Map<String, Object> readJsonObject(HttpExchange ex) throws IOException {
        try {
            String raw = new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8);
            return Json.parseObject(raw);
        } catch (Exception e) {
            sendError(ex, 400, "Invalid JSON body: " + e.getMessage());
            return null;
        }
    }
}

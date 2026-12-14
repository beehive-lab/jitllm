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
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * {@code GET /v1/models}: the one served model, with the context length it was loaded with, so a
 * client can size its token budget instead of guessing.
 */
final class ModelsHandler implements HttpHandler {

    private final String servedModel;
    private final int contextLength;

    ModelsHandler(String servedModel, int contextLength) {
        this.servedModel = servedModel;
        this.contextLength = contextLength;
    }

    @Override
    public void handle(HttpExchange ex) throws IOException {
        System.err.println(
                "[req] GET /v1/models -> "
                        + servedModel
                        + (contextLength > 0 ? " ctx=" + contextLength : " ctx=unknown"));
        HttpExchanges.sendJson(ex, 200, payload(servedModel, contextLength));
    }

    /**
     * The {@code /v1/models} body: the OpenAI model shape plus {@code context_length}.
     *
     * <p>OpenAI does not specify a context field, so clients read one of a handful of de-facto
     * spellings; {@code context_length} is the one OpenRouter established and the widest set of
     * OpenAI-compatible clients already look for.
     */
    static Map<String, Object> payload(String servedModel, int contextLength) {
        Map<String, Object> entry = new LinkedHashMap<>();
        entry.put("id", servedModel);
        entry.put("object", "model");
        entry.put("created", 0);
        entry.put("owned_by", "jitllm");
        if (contextLength > 0) {
            entry.put("context_length", contextLength);
        }
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("object", "list");
        body.put("data", List.of(entry));
        return body;
    }
}

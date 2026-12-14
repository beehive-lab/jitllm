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

import java.util.LinkedHashMap;
import java.util.Map;

/** {@code POST /v1/chat/completions}: chat, streamed as SSE deltas or as one JSON object. */
final class ChatCompletionsHandler extends GenerationHandler<ChatCompletionRequest> {

    ChatCompletionsHandler(ServerContext context) {
        super(context);
    }

    @Override
    ChatCompletionRequest parse(Map<String, Object> body) {
        return OpenAIRequestParser.chat(body);
    }

    @Override
    String logPath() {
        return "POST /v1/chat/completions";
    }

    @Override
    String idPrefix() {
        return "chatcmpl-";
    }

    @Override
    String object() {
        return "chat.completion";
    }

    @Override
    String chunkObject() {
        return "chat.completion.chunk";
    }

    @Override
    Map<String, Object> fullChoice(String text) {
        return Map.of("message", Map.of("role", "assistant", "content", text));
    }

    /** The first chunk carries the assistant role. */
    @Override
    Map<String, Object> openingChoice() {
        Map<String, Object> d = new LinkedHashMap<>();
        d.put("role", "assistant");
        d.put("content", "");
        return Map.of("delta", d);
    }

    @Override
    Map<String, Object> pieceChoice(String piece) {
        return Map.of("delta", Map.of("content", piece));
    }

    @Override
    Map<String, Object> finishChoice() {
        return Map.of("delta", Map.of());
    }
}

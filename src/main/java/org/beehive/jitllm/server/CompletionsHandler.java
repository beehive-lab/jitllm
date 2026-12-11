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

import java.util.Map;

/**
 * {@code POST /v1/completions}: text completion, the prompt served as a single user turn, streamed
 * as SSE text chunks or as one JSON object.
 */
final class CompletionsHandler extends GenerationHandler<CompletionRequest> {

    CompletionsHandler(ServerContext context) {
        super(context);
    }

    @Override
    CompletionRequest parse(Map<String, Object> body) {
        return OpenAIRequestParser.completion(body);
    }

    @Override
    String logPath() {
        return "POST /v1/completions";
    }

    @Override
    String idPrefix() {
        return "cmpl-";
    }

    @Override
    String object() {
        return "text_completion";
    }

    @Override
    String chunkObject() {
        return "text_completion";
    }

    @Override
    Map<String, Object> fullChoice(String text) {
        return Map.of("text", text);
    }

    /** A text completion stream starts with its first piece. */
    @Override
    Map<String, Object> openingChoice() {
        return null;
    }

    @Override
    Map<String, Object> pieceChoice(String piece) {
        return Map.of("text", piece);
    }

    @Override
    Map<String, Object> finishChoice() {
        return Map.of("text", "");
    }
}

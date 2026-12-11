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

import java.util.Collections;
import java.util.List;
import java.util.Map;
import org.beehive.jitllm.api.ChatMessage;
import org.beehive.jitllm.api.ToolSpec;

/**
 * A parsed {@code POST /v1/chat/completions} body. Built by {@link OpenAIRequestParser#chat}.
 *
 * @param tools the request's {@code tools}, empty when it has none
 * @param toolChoice what the model may do with them; the two settings that need constrained
 *     decoding ({@code required}, a named function) are refused by the parser
 * @param raw the full body, so fields not modelled here stay readable
 */
record ChatCompletionRequest(
        List<ChatMessage> messages,
        String model,
        int maxTokens,
        float temperature,
        float topP,
        long seed,
        boolean stream,
        boolean includeUsage,
        List<ToolSpec> tools,
        ToolChoice toolChoice,
        Map<String, Object> raw)
        implements GenerationRequest {

    /** The {@code tool_choice} values this server serves. */
    enum ToolChoice {
        /** The model decides; its calls are parsed out of the reply. */
        AUTO,
        /** The tools are not offered to the model, and nothing in its reply is read as a call. */
        NONE
    }

    ChatCompletionRequest {
        messages = List.copyOf(messages);
        tools = List.copyOf(tools);
        raw = Collections.unmodifiableMap(raw);
    }

    /** A request without tools. */
    ChatCompletionRequest(
            List<ChatMessage> messages,
            String model,
            int maxTokens,
            float temperature,
            float topP,
            long seed,
            boolean stream,
            boolean includeUsage,
            Map<String, Object> raw) {
        this(
                messages,
                model,
                maxTokens,
                temperature,
                topP,
                seed,
                stream,
                includeUsage,
                List.of(),
                ToolChoice.AUTO,
                raw);
    }

    /** Whether the reply is read for tool calls: tools were given and not switched off. */
    boolean callsTools() {
        return !tools.isEmpty() && toolChoice == ToolChoice.AUTO;
    }

    @Override
    public InferenceService.Request toInferenceRequest() {
        return new InferenceService.Request(
                messages(),
                maxTokens(),
                temperature(),
                topP(),
                seed(),
                callsTools() ? tools : List.of());
    }
}

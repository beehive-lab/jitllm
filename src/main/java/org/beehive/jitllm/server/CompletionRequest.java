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
import org.beehive.jitllm.api.ChatRole;

/**
 * A parsed {@code POST /v1/completions} body. Built by {@link OpenAIRequestParser#completion}. The
 * prompt is served as a single user turn.
 *
 * @param raw the full body, so fields not modelled here stay readable
 */
record CompletionRequest(
        String prompt,
        String model,
        int maxTokens,
        float temperature,
        float topP,
        long seed,
        boolean stream,
        boolean includeUsage,
        Map<String, Object> raw)
        implements GenerationRequest {

    CompletionRequest {
        raw = Collections.unmodifiableMap(raw);
    }

    @Override
    public List<ChatMessage> messages() {
        return List.of(ChatMessage.of(ChatRole.USER, prompt));
    }
}

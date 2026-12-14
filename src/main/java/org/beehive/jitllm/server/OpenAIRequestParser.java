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

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import org.beehive.jitllm.api.ChatMessage;
import org.beehive.jitllm.api.ChatRole;

/**
 * Turns an OpenAI request body, already parsed as JSON, into a typed request.
 *
 * <p>Only what the request structurally needs is refused here, with an {@link
 * InvalidRequestException} carrying the client-facing message. Checks against the served model (its
 * name, its context window) belong to the handler, which knows the model. Scalar fields are read
 * leniently: a missing or mistyped one takes its default, as {@link Json}'s accessors do.
 */
final class OpenAIRequestParser {

    private OpenAIRequestParser() {}

    /** A {@code /v1/chat/completions} body. */
    @SuppressWarnings("unchecked")
    static ChatCompletionRequest chat(Map<String, Object> body) {
        Object msgs = body.get("messages");
        if (!(msgs instanceof List) || ((List<?>) msgs).isEmpty()) {
            throw new InvalidRequestException("'messages' must be a non-empty array");
        }
        List<ChatMessage> messages = new ArrayList<>();
        try {
            for (Object o : (List<Object>) msgs) {
                Map<String, Object> m = (Map<String, Object>) o;
                String role = Json.str(m, "role", "user");
                String content = Json.str(m, "content", "");
                messages.add(ChatMessage.of(chatRole(role), content));
            }
        } catch (Exception e) {
            throw new InvalidRequestException("Malformed request: " + e.getMessage());
        }
        int maxTokens =
                Json.intVal(
                        body,
                        "max_tokens",
                        Json.intVal(
                                body,
                                "max_completion_tokens",
                                GenerationRequest.DEFAULT_MAX_TOKENS));
        boolean stream = stream(body);
        return new ChatCompletionRequest(
                messages,
                model(body),
                maxTokens,
                temperature(body),
                topP(body),
                seed(body),
                stream,
                stream && includeUsage(body),
                body);
    }

    /** A {@code /v1/completions} body. {@code max_completion_tokens} is a chat-only field. */
    static CompletionRequest completion(Map<String, Object> body) {
        String text;
        try {
            Object prompt = body.get("prompt");
            text = prompt instanceof String s ? s : prompt == null ? "" : prompt.toString();
        } catch (Exception e) {
            throw new InvalidRequestException("Malformed request: " + e.getMessage());
        }
        if (text.isEmpty()) {
            throw new InvalidRequestException("'prompt' must be a non-empty string");
        }
        boolean stream = stream(body);
        return new CompletionRequest(
                text,
                model(body),
                Json.intVal(body, "max_tokens", GenerationRequest.DEFAULT_MAX_TOKENS),
                temperature(body),
                topP(body),
                seed(body),
                stream,
                stream && includeUsage(body),
                body);
    }

    /**
     * Whether the client asked for token usage on a streamed reply ({@code
     * stream_options.include_usage}). Usage is optional, so a malformed {@code stream_options}
     * means "no", not a 400.
     */
    @SuppressWarnings("unchecked")
    static boolean includeUsage(Map<String, Object> body) {
        return body.get("stream_options") instanceof Map<?, ?> options
                && Json.bool((Map<String, Object>) options, "include_usage", false);
    }

    /**
     * The OpenAI role names, mapped onto the facade's roles. An unknown role is a client error, not
     * a silent downgrade to "user": a request whose role the server does not understand would be
     * rendered into the wrong place in the chat template.
     */
    static ChatRole chatRole(String role) {
        return switch (role) {
            case "system" -> ChatRole.SYSTEM;
            case "user" -> ChatRole.USER;
            case "assistant" -> ChatRole.ASSISTANT;
            case "tool" -> ChatRole.TOOL;
            default -> throw new IllegalArgumentException("unknown role: " + role);
        };
    }

    private static String model(Map<String, Object> body) {
        return Json.str(body, "model", null);
    }

    private static float temperature(Map<String, Object> body) {
        return (float) Json.num(body, "temperature", GenerationRequest.DEFAULT_TEMPERATURE);
    }

    private static float topP(Map<String, Object> body) {
        return (float) Json.num(body, "top_p", GenerationRequest.DEFAULT_TOP_P);
    }

    private static long seed(Map<String, Object> body) {
        return (long) Json.num(body, "seed", GenerationRequest.DEFAULT_SEED);
    }

    private static boolean stream(Map<String, Object> body) {
        return Json.bool(body, "stream", false);
    }
}

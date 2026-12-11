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
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.beehive.jitllm.api.ChatContent;
import org.beehive.jitllm.api.ChatMessage;
import org.beehive.jitllm.api.ChatRole;
import org.beehive.jitllm.api.ToolSpec;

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
    static ChatCompletionRequest chat(Map<String, Object> body) {
        Object msgs = body.get("messages");
        if (!(msgs instanceof List) || ((List<?>) msgs).isEmpty()) {
            throw new InvalidRequestException("'messages' must be a non-empty array");
        }
        List<ToolSpec> tools = tools(body.get("tools"));
        ChatCompletionRequest.ToolChoice toolChoice = toolChoice(body.get("tool_choice"), tools);
        List<ChatMessage> messages = messages((List<?>) msgs);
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
                tools,
                toolChoice,
                body);
    }

    /**
     * The conversation. An assistant turn's {@code tool_calls} become {@link
     * ChatContent.ToolCall}s, and a {@code tool} turn becomes a {@link ChatContent.ToolResult}
     * named after the call its {@code tool_call_id} answers, since the family templates name the
     * tool and OpenAI's tool message does not.
     */
    @SuppressWarnings("unchecked")
    private static List<ChatMessage> messages(List<?> msgs) {
        List<ChatMessage> messages = new ArrayList<>();
        Map<String, String> callNames = new HashMap<>();
        try {
            for (int i = 0; i < msgs.size(); i++) {
                Map<String, Object> m = (Map<String, Object>) msgs.get(i);
                ChatRole role = chatRole(Json.str(m, "role", "user"));
                String where = "messages[" + i + "]";
                String text = text(m.get("content"), where);
                messages.add(
                        switch (role) {
                            case ASSISTANT -> assistant(m, text, where, callNames);
                            case TOOL -> toolResult(m, text, where, callNames);
                            default -> ChatMessage.of(role, text);
                        });
            }
        } catch (InvalidRequestException e) {
            throw e;
        } catch (Exception e) {
            throw new InvalidRequestException("Malformed request: " + e.getMessage());
        }
        return messages;
    }

    /**
     * A message's {@code content}: a string, absent or {@code null} (an empty turn), or an array of
     * {@code text} parts. Any other part (an image) is refused rather than dropped.
     */
    @SuppressWarnings("unchecked")
    private static String text(Object content, String where) {
        if (content == null) {
            return "";
        }
        if (content instanceof String s) {
            return s;
        }
        if (content instanceof List<?> parts) {
            StringBuilder text = new StringBuilder();
            for (Object part : parts) {
                if (!(part instanceof Map<?, ?> p)
                        || !"text".equals(p.get("type"))
                        || !(p.get("text") instanceof String t)) {
                    throw new InvalidRequestException(
                            where + ".content: only text parts are supported");
                }
                text.append(t);
            }
            return text.toString();
        }
        throw new InvalidRequestException(where + ".content must be a string or an array of parts");
    }

    @SuppressWarnings("unchecked")
    private static ChatMessage assistant(
            Map<String, Object> m, String text, String where, Map<String, String> callNames) {
        Object raw = m.get("tool_calls");
        if (raw == null) {
            return ChatMessage.of(ChatRole.ASSISTANT, text);
        }
        if (!(raw instanceof List<?> list)) {
            throw new InvalidRequestException(where + ".tool_calls must be an array");
        }
        List<ChatContent> content = new ArrayList<>();
        if (!text.isEmpty() || list.isEmpty()) {
            content.add(new ChatContent.Text(text));
        }
        for (int j = 0; j < list.size(); j++) {
            String at = where + ".tool_calls[" + j + "]";
            if (!(list.get(j) instanceof Map<?, ?> call)) {
                throw new InvalidRequestException(at + " must be an object");
            }
            Map<String, Object> c = (Map<String, Object>) call;
            String id = nonBlank(c.get("id"), at + ".id");
            Object type = c.get("type");
            if (type != null && !"function".equals(type)) {
                throw new InvalidRequestException(at + ".type must be 'function'");
            }
            if (!(c.get("function") instanceof Map<?, ?> fn)) {
                throw new InvalidRequestException(at + ".function must be an object");
            }
            Map<String, Object> f = (Map<String, Object>) fn;
            String name = nonBlank(f.get("name"), at + ".function.name");
            String arguments = arguments(f.get("arguments"), at + ".function.arguments");
            content.add(new ChatContent.ToolCall(id, name, arguments));
            callNames.put(id, name);
        }
        return new ChatMessage(ChatRole.ASSISTANT, content);
    }

    /**
     * A call's arguments as a JSON object, serialized. OpenAI sends a string; an object is taken as
     * is, and an empty string means no arguments.
     */
    private static String arguments(Object arguments, String where) {
        if (arguments == null || "".equals(arguments)) {
            return "{}";
        }
        if (arguments instanceof Map<?, ?>) {
            return Json.write(arguments);
        }
        if (arguments instanceof String s) {
            Object parsed;
            try {
                parsed = Json.parse(s);
            } catch (RuntimeException e) {
                parsed = null;
            }
            if (parsed instanceof Map<?, ?>) {
                return s;
            }
        }
        throw new InvalidRequestException(where + " must be a JSON object, as a string");
    }

    private static ChatMessage toolResult(
            Map<String, Object> m, String text, String where, Map<String, String> callNames) {
        String id = nonBlank(m.get("tool_call_id"), where + ".tool_call_id");
        String name = callNames.get(id);
        if (name == null) {
            name = Json.str(m, "name", null);
        }
        if (name == null || name.isBlank()) {
            throw new InvalidRequestException(
                    where
                            + ".tool_call_id '"
                            + id
                            + "' answers no tool call of an earlier assistant message");
        }
        return new ChatMessage(ChatRole.TOOL, List.of(new ChatContent.ToolResult(id, name, text)));
    }

    /**
     * The request's {@code tools}: function tools only, each with a name, and the names distinct,
     * since a call is matched to its tool by name.
     */
    @SuppressWarnings("unchecked")
    static List<ToolSpec> tools(Object raw) {
        if (raw == null) {
            return List.of();
        }
        if (!(raw instanceof List<?> list)) {
            throw new InvalidRequestException("'tools' must be an array");
        }
        List<ToolSpec> tools = new ArrayList<>();
        Set<String> names = new HashSet<>();
        for (int i = 0; i < list.size(); i++) {
            String at = "tools[" + i + "]";
            if (!(list.get(i) instanceof Map<?, ?> tool)) {
                throw new InvalidRequestException(at + " must be an object");
            }
            if (!"function".equals(tool.get("type"))) {
                throw new InvalidRequestException(at + ".type must be 'function'");
            }
            if (!(tool.get("function") instanceof Map<?, ?> fn)) {
                throw new InvalidRequestException(at + ".function must be an object");
            }
            Map<String, Object> f = (Map<String, Object>) fn;
            String name = nonBlank(f.get("name"), at + ".function.name");
            if (!names.add(name)) {
                throw new InvalidRequestException("tools: '" + name + "' is declared twice");
            }
            Object description = f.get("description");
            if (description != null && !(description instanceof String)) {
                throw new InvalidRequestException(at + ".function.description must be a string");
            }
            Object parameters = f.get("parameters");
            if (parameters != null && !(parameters instanceof Map)) {
                throw new InvalidRequestException(
                        at + ".function.parameters must be a JSON Schema object");
            }
            tools.add(
                    new ToolSpec(
                            name,
                            description == null ? "" : (String) description,
                            parameters == null ? EMPTY_PARAMETERS : Json.write(parameters)));
        }
        return tools;
    }

    /** What a function without {@code parameters} takes: nothing. */
    static final String EMPTY_PARAMETERS = "{\"type\":\"object\",\"properties\":{}}";

    /**
     * {@code tool_choice}. {@code required} and a named function promise a call, which only
     * constrained decoding can keep; until the server has it they are refused, not served as {@code
     * auto}.
     */
    static ChatCompletionRequest.ToolChoice toolChoice(Object raw, List<ToolSpec> tools) {
        if (raw == null || "auto".equals(raw)) {
            return ChatCompletionRequest.ToolChoice.AUTO;
        }
        if ("none".equals(raw)) {
            return ChatCompletionRequest.ToolChoice.NONE;
        }
        if ("required".equals(raw)) {
            throw new InvalidRequestException(
                    "tool_choice 'required' is not supported yet: forcing a tool call needs"
                            + " constrained decoding, which this server does not do yet."
                            + " Use 'auto'.");
        }
        if (raw instanceof Map<?, ?> choice
                && "function".equals(choice.get("type"))
                && choice.get("function") instanceof Map<?, ?> fn
                && fn.get("name") instanceof String name) {
            if (tools.stream().noneMatch(t -> t.name().equals(name))) {
                throw new InvalidRequestException(
                        "tool_choice names '" + name + "', which is not in 'tools'");
            }
            throw new InvalidRequestException(
                    "tool_choice naming a function is not supported yet: forcing a call to '"
                            + name
                            + "' needs constrained decoding, which this server does not do yet."
                            + " Use 'auto'.");
        }
        throw new InvalidRequestException(
                "tool_choice must be 'none', 'auto', 'required' or"
                        + " {\"type\":\"function\",\"function\":{\"name\":...}}");
    }

    private static String nonBlank(Object value, String where) {
        if (value instanceof String s && !s.isBlank()) {
            return s;
        }
        throw new InvalidRequestException(where + " must be a non-empty string");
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

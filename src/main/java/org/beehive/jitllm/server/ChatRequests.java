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
import java.util.List;
import java.util.Map;
import org.beehive.jitllm.api.ChatContent;
import org.beehive.jitllm.api.ChatMessage;
import org.beehive.jitllm.api.ChatRole;
import org.beehive.jitllm.api.ToolSpec;

/**
 * Reads an OpenAI-style completion body into an {@link InferenceService.Request}.
 *
 * <p>Pure: no model, no I/O, so the wire contract is testable on its own.
 *
 * <h2>Refusals</h2>
 *
 * <p>A field this server cannot honour is a 400 naming the field, not a value quietly ignored: a
 * client that sent {@code n: 3} and received one choice, or {@code logit_bias} that changed
 * nothing, has been misled rather than served. Fields with no effect on the answer ({@code user},
 * {@code metadata}, {@code parallel_tool_calls}, ...) are accepted.
 */
final class ChatRequests {

    private ChatRequests() {}

    /** A request the server will not serve, with the message for the client. */
    static final class BadRequest extends IllegalArgumentException {
        BadRequest(String message) {
            super(message);
        }
    }

    /** The parsed request plus the transport choices that are not generation options. */
    record Parsed(
            InferenceService.Request request, boolean stream, boolean includeUsage, String model) {}

    static Parsed parse(Map<String, Object> body, boolean chat) {
        List<ChatMessage> messages = chat ? messages(body) : List.of(promptMessage(body));

        refuseUnsupported(body);
        List<ToolSpec> tools = chat ? tools(body) : List.of();
        String jsonSchema = chat ? responseFormat(body) : null;
        String grammar = optionalString(body, "grammar");
        if (jsonSchema != null && grammar != null) {
            throw new BadRequest("'response_format' and 'grammar' are alternatives; send one");
        }
        if (!tools.isEmpty() && (jsonSchema != null || grammar != null)) {
            throw new BadRequest(
                    "'tools' cannot be combined with 'response_format' or 'grammar': the"
                            + " grammar would forbid the tool-call syntax");
        }

        int maxTokens =
                Json.intVal(
                        body,
                        "max_tokens",
                        chat ? Json.intVal(body, "max_completion_tokens", 256) : 256);
        float temperature = (float) Json.num(body, "temperature", 0.0);
        float topP = (float) Json.num(body, "top_p", 0.95);
        long seed = (long) Json.num(body, "seed", 1234);

        InferenceService.Options options =
                new InferenceService.Options(
                        Json.intVal(body, "top_k", 0),
                        (float) Json.num(body, "min_p", 0.0),
                        (float) Json.num(body, "repeat_penalty", 1.0),
                        (float) Json.num(body, "presence_penalty", 0.0),
                        (float) Json.num(body, "frequency_penalty", 0.0),
                        stop(body),
                        tools,
                        jsonSchema,
                        grammar);
        boolean stream = Json.bool(body, "stream", false);
        return new Parsed(
                new InferenceService.Request(messages, maxTokens, temperature, topP, seed, options),
                stream,
                stream && OpenAIServer.includeUsage(body),
                Json.str(body, "model", null));
    }

    private static void refuseUnsupported(Map<String, Object> body) {
        Object n = body.get("n");
        if (n != null && !(n instanceof Number number && number.doubleValue() == 1)) {
            throw new BadRequest("'n' other than 1 is not supported: one choice per request");
        }
        if (body.get("logit_bias") instanceof Map<?, ?> bias && !bias.isEmpty()) {
            throw new BadRequest("'logit_bias' is not supported");
        }
        if (Boolean.TRUE.equals(body.get("logprobs")) || body.get("top_logprobs") != null) {
            throw new BadRequest("'logprobs' and 'top_logprobs' are not supported yet");
        }
        if (body.containsKey("functions") || body.containsKey("function_call")) {
            throw new BadRequest(
                    "the legacy 'functions'/'function_call' fields are not supported; use"
                            + " 'tools'");
        }
    }

    @SuppressWarnings("unchecked")
    private static List<ChatMessage> messages(Map<String, Object> body) {
        if (!(body.get("messages") instanceof List<?> raw) || raw.isEmpty()) {
            throw new BadRequest("'messages' must be a non-empty array");
        }
        List<ChatMessage> messages = new ArrayList<>();
        Map<String, String> toolNamesById = new HashMap<>();
        for (Object o : raw) {
            if (!(o instanceof Map)) {
                throw new BadRequest("every message must be an object");
            }
            Map<String, Object> m = (Map<String, Object>) o;
            ChatRole role = role(Json.str(m, "role", "user"));
            try {
                messages.add(
                        switch (role) {
                            case SYSTEM, USER -> ChatMessage.of(role, text(m.get("content")));
                            case ASSISTANT -> assistant(m, toolNamesById);
                            case TOOL -> toolResult(m, toolNamesById);
                        });
            } catch (BadRequest bad) {
                throw bad;
            } catch (IllegalArgumentException invalid) {
                throw new BadRequest("message " + messages.size() + ": " + invalid.getMessage());
            }
        }
        return messages;
    }

    private static ChatMessage promptMessage(Map<String, Object> body) {
        Object prompt = body.get("prompt");
        if (!(prompt instanceof String text) || text.isEmpty()) {
            throw new BadRequest("'prompt' must be a non-empty string");
        }
        return ChatMessage.of(ChatRole.USER, text);
    }

    /**
     * The OpenAI role names. An unknown role is refused: rendered as "user" it would land in the
     * wrong place in the chat template.
     */
    static ChatRole role(String role) {
        return switch (role) {
            case "system", "developer" -> ChatRole.SYSTEM;
            case "user" -> ChatRole.USER;
            case "assistant" -> ChatRole.ASSISTANT;
            case "tool" -> ChatRole.TOOL;
            default -> throw new BadRequest("unknown role: " + role);
        };
    }

    /** Message content: a string, null, or an array of text parts. */
    @SuppressWarnings("unchecked")
    private static String text(Object content) {
        if (content == null) {
            return "";
        }
        if (content instanceof String s) {
            return s;
        }
        if (content instanceof List<?> parts) {
            StringBuilder sb = new StringBuilder();
            for (Object p : parts) {
                if (!(p instanceof Map)) {
                    throw new BadRequest("a content part must be an object");
                }
                Map<String, Object> part = (Map<String, Object>) p;
                String type = Json.str(part, "type", "");
                if (!type.equals("text")) {
                    throw new BadRequest(
                            "content part type '"
                                    + type
                                    + "' is not supported: this server takes text only");
                }
                sb.append(Json.str(part, "text", ""));
            }
            return sb.toString();
        }
        throw new BadRequest("message content must be a string or an array of parts");
    }

    @SuppressWarnings("unchecked")
    private static ChatMessage assistant(Map<String, Object> m, Map<String, String> toolNames) {
        List<ChatContent> content = new ArrayList<>();
        String text = text(m.get("content"));
        Object calls = m.get("tool_calls");
        if (calls instanceof List<?> list && !list.isEmpty()) {
            if (!text.isEmpty()) {
                content.add(new ChatContent.Text(text));
            }
            for (Object c : list) {
                if (!(c instanceof Map)) {
                    throw new BadRequest("every tool call must be an object");
                }
                Map<String, Object> call = (Map<String, Object>) c;
                if (!(call.get("function") instanceof Map<?, ?> fn)) {
                    throw new BadRequest("a tool call needs a 'function'");
                }
                Map<String, Object> function = (Map<String, Object>) fn;
                String id = Json.str(call, "id", null);
                String name = Json.str(function, "name", null);
                if (id == null || name == null) {
                    throw new BadRequest("a tool call needs an 'id' and a 'function.name'");
                }
                Object args = function.get("arguments");
                String arguments =
                        args == null ? "{}" : args instanceof String s ? s : Json.write(args);
                content.add(new ChatContent.ToolCall(id, name, arguments));
                toolNames.put(id, name);
            }
        } else {
            content.add(new ChatContent.Text(text));
        }
        return new ChatMessage(ChatRole.ASSISTANT, content);
    }

    private static ChatMessage toolResult(Map<String, Object> m, Map<String, String> toolNames) {
        String id = Json.str(m, "tool_call_id", null);
        if (id == null || id.isBlank()) {
            throw new BadRequest("a 'tool' message needs a 'tool_call_id'");
        }
        String name = Json.str(m, "name", toolNames.getOrDefault(id, null));
        if (name == null) {
            throw new BadRequest(
                    "a 'tool' message answers tool call '"
                            + id
                            + "', which no earlier assistant message made");
        }
        return new ChatMessage(
                ChatRole.TOOL,
                List.of(new ChatContent.ToolResult(id, name, text(m.get("content")))));
    }

    @SuppressWarnings("unchecked")
    private static List<ToolSpec> tools(Map<String, Object> body) {
        Object choice = body.get("tool_choice");
        if (choice != null && !"auto".equals(choice) && !"none".equals(choice)) {
            throw new BadRequest(
                    "'tool_choice' "
                            + (choice instanceof String s ? "'" + s + "'" : "naming a function")
                            + " is not supported yet; use 'auto' or 'none'");
        }
        if ("none".equals(choice) || !(body.get("tools") instanceof List<?> list)) {
            return List.of();
        }
        List<ToolSpec> tools = new ArrayList<>();
        for (Object t : list) {
            if (!(t instanceof Map)) {
                throw new BadRequest("every tool must be an object");
            }
            Map<String, Object> tool = (Map<String, Object>) t;
            if (!"function".equals(Json.str(tool, "type", "function"))
                    || !(tool.get("function") instanceof Map<?, ?> fn)) {
                throw new BadRequest("only tools of type 'function' are supported");
            }
            Map<String, Object> function = (Map<String, Object>) fn;
            String name = Json.str(function, "name", null);
            if (name == null || name.isBlank()) {
                throw new BadRequest("a tool needs a 'function.name'");
            }
            Object parameters = function.get("parameters");
            tools.add(
                    new ToolSpec(
                            name,
                            Json.str(function, "description", ""),
                            parameters == null
                                    ? "{\"type\":\"object\",\"properties\":{}}"
                                    : Json.write(parameters)));
        }
        return tools;
    }

    /** The JSON Schema {@code response_format} asks for, or {@code null} for free text. */
    @SuppressWarnings("unchecked")
    private static String responseFormat(Map<String, Object> body) {
        Object format = body.get("response_format");
        if (format == null) {
            return null;
        }
        if (!(format instanceof Map)) {
            throw new BadRequest("'response_format' must be an object");
        }
        Map<String, Object> f = (Map<String, Object>) format;
        String type = Json.str(f, "type", "text");
        return switch (type) {
            case "text" -> null;
            case "json_object" -> "{\"type\":\"object\"}";
            case "json_schema" -> {
                if (!(f.get("json_schema") instanceof Map<?, ?> js)
                        || !(((Map<String, Object>) js).get("schema")
                                instanceof Map<?, ?> schema)) {
                    throw new BadRequest(
                            "'response_format' of type 'json_schema' needs 'json_schema.schema'");
                }
                yield Json.write(schema);
            }
            default -> throw new BadRequest("unknown 'response_format' type: " + type);
        };
    }

    @SuppressWarnings("unchecked")
    private static List<String> stop(Map<String, Object> body) {
        Object stop = body.get("stop");
        if (stop == null) {
            return List.of();
        }
        if (stop instanceof String s) {
            return List.of(s);
        }
        if (stop instanceof List<?> list) {
            List<String> out = new ArrayList<>();
            for (Object o : list) {
                if (!(o instanceof String s)) {
                    throw new BadRequest("'stop' must be a string or an array of strings");
                }
                out.add(s);
            }
            return out;
        }
        throw new BadRequest("'stop' must be a string or an array of strings");
    }

    private static String optionalString(Map<String, Object> body, String key) {
        Object v = body.get(key);
        if (v == null) {
            return null;
        }
        if (!(v instanceof String s)) {
            throw new BadRequest("'" + key + "' must be a string");
        }
        return s;
    }
}

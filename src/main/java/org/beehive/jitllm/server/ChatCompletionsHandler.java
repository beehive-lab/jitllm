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
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.beehive.jitllm.api.ChatContent;
import org.beehive.jitllm.api.ChatMessage;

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

    // ── Tool calls ────────────────────────────────────────────────────────────

    /**
     * Tools, or a conversation that already holds tool calls and results, need a model that can
     * render them and a parser for its calls. Without one they are refused here: the engine path
     * would drop the tool turns from the prompt, and calls would reach the client as plain text.
     */
    @Override
    String rejection(ChatCompletionRequest request, int promptChars) {
        String rejection = super.rejection(request, promptChars);
        if (rejection != null || context.generator().toolCallParser().isPresent()) {
            return rejection;
        }
        if (!request.tools().isEmpty()) {
            return "'tools' cannot be used: " + context.generator().noToolCallingReason();
        }
        if (carriesToolTurns(request.messages())) {
            return "'messages' carry tool calls or tool results, which cannot be used: "
                    + context.generator().noToolCallingReason();
        }
        return null;
    }

    private static boolean carriesToolTurns(List<ChatMessage> messages) {
        for (ChatMessage m : messages) {
            for (ChatContent piece : m.content()) {
                if (!(piece instanceof ChatContent.Text)) {
                    return true;
                }
            }
        }
        return false;
    }

    /**
     * With tools, the reply is split into content and {@code tool_calls}, and a reply that called a
     * tool and then stopped finishes with {@code tool_calls}. Content beside calls is trimmed, and
     * {@code null} when nothing is left, as OpenAI and vLLM send it.
     */
    @Override
    Choice fullChoice(ChatCompletionRequest request, InferenceService.Result result) {
        if (!request.callsTools()) {
            return super.fullChoice(request, result);
        }
        ToolCallStream stream = toolCallStream();
        List<ToolCallStream.Event> events = new ArrayList<>(stream.feed(result.text()));
        events.addAll(stream.finish(result.stopped()));
        StringBuilder content = new StringBuilder();
        List<Object> calls = new ArrayList<>();
        for (ToolCallStream.Event event : events) {
            switch (event) {
                case ToolCallStream.Event.Content c -> content.append(c.text());
                case ToolCallStream.Event.Call call -> calls.add(toolCall(call));
            }
        }
        Map<String, Object> message = new LinkedHashMap<>();
        message.put("role", "assistant");
        if (calls.isEmpty()) {
            message.put("content", content.toString());
            return new Choice(Map.of("message", message), finishReason(result.stopped()));
        }
        String text = content.toString().strip();
        message.put("content", text.isEmpty() ? null : text);
        message.put("tool_calls", calls);
        return new Choice(Map.of("message", message), toolCallsFinish(result.stopped()));
    }

    /**
     * Streamed with tools: content as it comes until a call's marker, then each call as two {@code
     * delta.tool_calls} chunks once its block is complete: the first with its index, id, type and
     * name and empty arguments, the second with the arguments — OpenAI's framing, which a client
     * reads by concatenating {@code arguments} per index.
     */
    @Override
    StreamShaper streamShaper(ChatCompletionRequest request) {
        if (!request.callsTools()) {
            return super.streamShaper(request);
        }
        ToolCallStream stream = toolCallStream();
        return new StreamShaper() {
            @Override
            public List<Map<String, Object>> piece(String piece) {
                return deltas(stream.feed(piece));
            }

            @Override
            public List<Map<String, Object>> end(boolean stopped) {
                return deltas(stream.finish(stopped));
            }

            @Override
            public String finishReason(boolean stopped) {
                return stream.callCount() > 0
                        ? toolCallsFinish(stopped)
                        : GenerationHandler.finishReason(stopped);
            }
        };
    }

    private ToolCallStream toolCallStream() {
        // rejection() refused tools when there is no parser, so there is one here.
        return new ToolCallStream(context.generator().toolCallParser().orElseThrow());
    }

    /**
     * {@code tool_calls} when the model stopped after calling; a cut-off reply is {@code length}.
     */
    private static String toolCallsFinish(boolean stopped) {
        return stopped ? "tool_calls" : "length";
    }

    private List<Map<String, Object>> deltas(List<ToolCallStream.Event> events) {
        List<Map<String, Object>> out = new ArrayList<>();
        for (ToolCallStream.Event event : events) {
            switch (event) {
                case ToolCallStream.Event.Content c -> out.add(pieceChoice(c.text()));
                case ToolCallStream.Event.Call call -> {
                    Map<String, Object> function = new LinkedHashMap<>();
                    function.put("name", call.name());
                    function.put("arguments", "");
                    Map<String, Object> head = new LinkedHashMap<>();
                    head.put("index", call.index());
                    head.put("id", call.id());
                    head.put("type", "function");
                    head.put("function", function);
                    out.add(Map.of("delta", Map.of("tool_calls", List.of(head))));

                    Map<String, Object> arguments = new LinkedHashMap<>();
                    arguments.put("index", call.index());
                    arguments.put("function", Map.of("arguments", call.arguments()));
                    out.add(Map.of("delta", Map.of("tool_calls", List.of(arguments))));
                }
            }
        }
        return out;
    }

    /** One entry of a non-streamed {@code message.tool_calls}. */
    private static Map<String, Object> toolCall(ToolCallStream.Event.Call call) {
        Map<String, Object> function = new LinkedHashMap<>();
        function.put("name", call.name());
        function.put("arguments", call.arguments());
        Map<String, Object> entry = new LinkedHashMap<>();
        entry.put("id", call.id());
        entry.put("type", "function");
        entry.put("function", function);
        return entry;
    }
}

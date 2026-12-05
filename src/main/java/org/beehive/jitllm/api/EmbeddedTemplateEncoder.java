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
package org.beehive.jitllm.api;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.model.template.ChatTemplate;
import org.beehive.jitllm.tokenizer.Tokenizer;

/**
 * Encodes a conversation with the chat template the model file carries ({@code
 * tokenizer.chat_template}), rendered by {@link ChatTemplate}, instead of the family's built-in
 * format.
 *
 * <p>For a file whose template is not the family's stock one, a fine-tune with its own turn markers
 * or system prompt for instance, this is the prompt the model was trained on; the built-in format
 * would encode the stock template. Everything else stays with the family: what a tool call looks
 * like in the output, the stop tokens, the display filter, and the prompt form of {@link
 * GenerationRequest}.
 *
 * <p>The context is the one Hugging Face {@code apply_chat_template} builds: OpenAI-shaped messages
 * with tool-call arguments as objects, {@code tools} as function specifications or None, {@code
 * add_generation_prompt}, the file's {@code bos_token} and {@code eos_token}, and {@code
 * enable_thinking} / {@code reasoning_effort} when the session sets them. {@code strftime_now} is
 * not defined, so date-stamping templates use their own fallback date, as the built-in formats do.
 *
 * <p>Opt-in with {@code -Djitllm.chatTemplate=gguf}.
 */
final class EmbeddedTemplateEncoder {

    static final String PROPERTY = "jitllm.chatTemplate";

    private final ChatTemplate template;
    private final Tokenizer tokenizer;
    private final String bos;
    private final String eos;

    /** Tokens a rendered prompt spells as text but that encode as one id: control and added. */
    private final Map<String, Integer> atomic;

    private EmbeddedTemplateEncoder(
            ChatTemplate template, Model model, Map<String, Object> metadata) {
        this.template = template;
        this.tokenizer = model.tokenizer();
        Map<Integer, String> byId = new HashMap<>();
        tokenizer.getSpecialTokens().forEach((name, id) -> byId.put(id, name));
        // The file's own bos/eos, as Hugging Face takes them from the tokenizer configuration.
        this.bos = byId.getOrDefault(intOf(metadata.get("tokenizer.ggml.bos_token_id")), "");
        this.eos = byId.getOrDefault(intOf(metadata.get("tokenizer.ggml.eos_token_id")), "");
        this.atomic = atomicTokens(metadata, tokenizer);
    }

    /**
     * Control tokens (type 3) and user-defined added tokens (type 4) from the file's vocabulary,
     * such as Qwen3's {@code <think>}: the template writes them as text, and a tokenizer that
     * follows the file (Hugging Face's, llama.cpp's) reads each back as its single id.
     */
    private static Map<String, Integer> atomicTokens(
            Map<String, Object> metadata, Tokenizer tokenizer) {
        Map<String, Integer> out = new HashMap<>(tokenizer.getSpecialTokens());
        if (metadata.get("tokenizer.ggml.token_type") instanceof int[] types
                && metadata.get("tokenizer.ggml.tokens") instanceof String[] tokens) {
            for (int id = 0; id < Math.min(types.length, tokens.length); id++) {
                if ((types[id] == 3 || types[id] == 4) && !tokens[id].isEmpty()) {
                    out.putIfAbsent(tokens[id], id);
                }
            }
        }
        return out;
    }

    private static Integer intOf(Object v) {
        return v instanceof Number n ? n.intValue() : Integer.MIN_VALUE;
    }

    /**
     * The encoder for {@code source}'s template, or {@code null} when the property does not ask for
     * it.
     *
     * @throws IllegalArgumentException when it is asked for and the file has no template, or one
     *     the renderer refuses
     */
    static EmbeddedTemplateEncoder forSession(Model model, Path source) {
        if (!"gguf".equalsIgnoreCase(System.getProperty(PROPERTY)) || source == null) {
            return null;
        }
        return load(model, source);
    }

    /** The encoder for {@code source}'s template, whatever the property says. */
    static EmbeddedTemplateEncoder load(Model model, Path source) {
        Map<String, Object> metadata;
        try {
            metadata = org.beehive.jitllm.model.loader.ModelLoader.metadata(source);
        } catch (IOException e) {
            throw new IllegalArgumentException("cannot read the chat template of " + source, e);
        }
        Object text = metadata.get("tokenizer.chat_template");
        if (!(text instanceof String s) || s.isBlank()) {
            throw new IllegalArgumentException(
                    "-D"
                            + PROPERTY
                            + "=gguf, but "
                            + source.getFileName()
                            + " has no chat template");
        }
        return new EmbeddedTemplateEncoder(ChatTemplate.compile(s), model, metadata);
    }

    /** Renders and tokenizes {@code messages}, ending with the generation prompt. */
    List<Integer> encode(
            List<ChatMessage> messages,
            List<ToolSpec> tools,
            ThinkingMode thinking,
            ReasoningEffort effort) {
        Map<String, Object> context = new LinkedHashMap<>();
        context.put("messages", messages(messages));
        context.put("tools", tools.isEmpty() ? null : tools(tools));
        context.put("add_generation_prompt", true);
        context.put("bos_token", bos);
        context.put("eos_token", eos);
        if (thinking.isExplicit()) {
            context.put("enable_thinking", thinking == ThinkingMode.ENABLED);
        }
        if (effort != null && effort != ReasoningEffort.DEFAULT) {
            context.put("reasoning_effort", effort.name().toLowerCase(java.util.Locale.ROOT));
        }
        return tokenize(template.render(context));
    }

    /**
     * The rendered prompt as tokens: every control or added token written in it becomes that token,
     * the text between them is encoded as ordinary text. The longest special token matching at a
     * position wins. (Split here rather than through {@code Tokenizer.encode(text, allowed)}, whose
     * regex split loses the delimiters in Java.)
     */
    List<Integer> tokenize(String text) {
        Map<String, Integer> special = atomic;
        List<String> byLength = new ArrayList<>(atomic.keySet());
        byLength.sort((a, b) -> Integer.compare(b.length(), a.length()));
        List<Integer> ids = new ArrayList<>();
        int start = 0;
        int i = 0;
        while (i < text.length()) {
            String match = null;
            for (String candidate : byLength) {
                if (!candidate.isEmpty() && text.startsWith(candidate, i)) {
                    match = candidate;
                    break;
                }
            }
            if (match == null) {
                i++;
                continue;
            }
            if (i > start) {
                ids.addAll(tokenizer.encode(text.substring(start, i), java.util.Set.of()));
            }
            ids.add(special.get(match));
            i += match.length();
            start = i;
        }
        if (start < text.length()) {
            ids.addAll(tokenizer.encode(text.substring(start), java.util.Set.of()));
        }
        return ids;
    }

    private static List<Object> messages(List<ChatMessage> messages) {
        List<Object> out = new ArrayList<>();
        for (ChatMessage m : messages) {
            switch (m.role()) {
                case SYSTEM, USER ->
                        out.add(text(m.role() == ChatRole.SYSTEM ? "system" : "user", m));
                case ASSISTANT -> {
                    Map<String, Object> msg = text("assistant", m);
                    List<Object> calls = new ArrayList<>();
                    for (ChatContent piece : m.content()) {
                        if (piece instanceof ChatContent.ToolCall call) {
                            Map<String, Object> fn = new LinkedHashMap<>();
                            fn.put("name", call.name());
                            fn.put("arguments", jsonOrText(call.argumentsJson()));
                            Map<String, Object> wire = new LinkedHashMap<>();
                            wire.put("id", call.id());
                            wire.put("type", "function");
                            wire.put("function", fn);
                            calls.add(wire);
                        }
                    }
                    if (!calls.isEmpty()) {
                        msg.put("tool_calls", calls);
                    }
                    out.add(msg);
                }
                case TOOL -> {
                    for (ChatContent piece : m.content()) {
                        ChatContent.ToolResult result = (ChatContent.ToolResult) piece;
                        Map<String, Object> msg = new LinkedHashMap<>();
                        msg.put("role", "tool");
                        msg.put("tool_call_id", result.id());
                        msg.put("name", result.name());
                        msg.put("content", result.resultJson());
                        out.add(msg);
                    }
                }
            }
        }
        return out;
    }

    private static Map<String, Object> text(String role, ChatMessage m) {
        StringBuilder sb = new StringBuilder();
        for (ChatContent piece : m.content()) {
            if (piece instanceof ChatContent.Text t) {
                sb.append(t.text());
            }
        }
        Map<String, Object> msg = new LinkedHashMap<>();
        msg.put("role", role);
        msg.put("content", sb.toString());
        return msg;
    }

    private static List<Object> tools(List<ToolSpec> tools) {
        List<Object> out = new ArrayList<>();
        for (ToolSpec t : tools) {
            Map<String, Object> fn = new LinkedHashMap<>();
            fn.put("name", t.name());
            fn.put("description", t.description());
            fn.put("parameters", jsonOrText(t.parametersJsonSchema()));
            Map<String, Object> tool = new LinkedHashMap<>();
            tool.put("type", "function");
            tool.put("function", fn);
            out.add(tool);
        }
        return out;
    }

    /** Templates expect arguments and schemas as objects; a string that is not JSON stays text. */
    private static Object jsonOrText(String json) {
        try {
            return ChatTemplate.json(json);
        } catch (RuntimeException notJson) {
            return json;
        }
    }
}

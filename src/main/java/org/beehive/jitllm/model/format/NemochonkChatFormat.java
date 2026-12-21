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
package org.beehive.jitllm.model.format;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.OptionalInt;
import java.util.Set;
import org.beehive.jitllm.tokenizer.DevstralTokenizer;
import org.beehive.jitllm.tokenizer.Vocabulary;

// @formatter:off
/**
 * Mistral 5's turn structure, from the chat template its GGUF files carry:
 *
 * <pre>
 *   &lt;s&gt;[SYSTEM_PROMPT]…[/SYSTEM_PROMPT]
 *   [MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]…[/INST]answer&lt;/s&gt;
 * </pre>
 *
 * <p>The template writes the settings block once, before the first user turn. A {@link ChatFormat}
 * encodes one message at a time and cannot tell the first user turn from a later one, so this
 * writes it before every user turn: exact for a single user turn, with or without a system turn,
 * and a repeated block in a multi-turn conversation. The reasoning effort is the template's
 * default, {@code high}.
 *
 * <p>{@code [THINK]} and {@code [/THINK]} are ordinary tokens in this vocabulary, not control
 * tokens, so the model's reasoning arrives as text. No tool format is rendered.
 */
// @formatter:on
public final class NemochonkChatFormat implements ChatFormat {

    /** The template's default settings, as its {@code tojson} writes them. */
    static final String MODEL_SETTINGS = "{\"reasoning_effort\": \"high\"}";

    private final DevstralTokenizer tokenizer;
    private final int beginOfText;
    private final int endOfText;
    private final int beginOfInstruction;
    private final int endOfInstruction;
    private final int beginOfSystemPrompt;
    private final int endOfSystemPrompt;
    private final OptionalInt beginOfModelSettings;
    private final OptionalInt endOfModelSettings;

    public NemochonkChatFormat(DevstralTokenizer tokenizer, Vocabulary vocabulary) {
        this.tokenizer = tokenizer;
        Map<String, Integer> special = tokenizer.getSpecialTokens();
        this.beginOfText = required(special, vocabulary, "<s>");
        this.endOfText = required(special, vocabulary, "</s>");
        this.beginOfInstruction = required(special, vocabulary, "[INST]");
        this.endOfInstruction = required(special, vocabulary, "[/INST]");
        this.beginOfSystemPrompt = required(special, vocabulary, "[SYSTEM_PROMPT]");
        this.endOfSystemPrompt = required(special, vocabulary, "[/SYSTEM_PROMPT]");
        this.beginOfModelSettings = optional(special, vocabulary, "[MODEL_SETTINGS]");
        this.endOfModelSettings = optional(special, vocabulary, "[/MODEL_SETTINGS]");
    }

    private static OptionalInt optional(
            Map<String, Integer> special, Vocabulary vocabulary, String marker) {
        Integer id = special.get(marker);
        return id != null ? OptionalInt.of(id) : vocabulary.getIndex(marker);
    }

    private static int required(
            Map<String, Integer> special, Vocabulary vocabulary, String marker) {
        return optional(special, vocabulary, marker)
                .orElseThrow(
                        () ->
                                new IllegalArgumentException(
                                        "the vocabulary has no " + marker + " token"));
    }

    @Override
    public int getBeginOfText() {
        return beginOfText;
    }

    @Override
    public Set<Integer> getStopTokens() {
        return Set.of(endOfText);
    }

    /** What opens a turn of this role; an assistant turn has no opening marker. */
    @Override
    public List<Integer> encodeHeader(Message message) {
        List<Integer> tokens = new ArrayList<>();
        if (message.role().equals(Role.SYSTEM)) {
            tokens.add(beginOfSystemPrompt);
        } else if (message.role().equals(Role.USER)) {
            if (beginOfModelSettings.isPresent() && endOfModelSettings.isPresent()) {
                tokens.add(beginOfModelSettings.getAsInt());
                tokens.addAll(tokenizer.encodeAsList(MODEL_SETTINGS));
                tokens.add(endOfModelSettings.getAsInt());
            }
            tokens.add(beginOfInstruction);
        }
        return tokens;
    }

    @Override
    public List<Integer> encodeMessage(Message message) {
        List<Integer> tokens = encodeHeader(message);
        tokens.addAll(tokenizer.encodeAsList(message.content()));
        if (message.role().equals(Role.SYSTEM)) {
            tokens.add(endOfSystemPrompt);
        } else if (message.role().equals(Role.USER)) {
            tokens.add(endOfInstruction);
        } else {
            tokens.add(endOfText);
        }
        return tokens;
    }
}

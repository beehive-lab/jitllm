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

import static org.junit.Assert.assertEquals;
import static org.junit.Assume.assumeTrue;

import java.nio.file.Path;
import java.util.List;
import org.beehive.jitllm.golden.GoldenFixture;
import org.beehive.jitllm.golden.GoldenFixture.Fixture;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.model.loader.ModelLoader;
import org.junit.Test;

/**
 * Class B: needs the pinned fixtures (tokenizer and metadata only; no weights, no device).
 *
 * <p>The file's own template, rendered by the Jinja renderer and tokenized, must give the same
 * token ids as the family's built-in format for every conversation shape the built-in formats are
 * tested on. Where the two agree, the built-in format is a faithful port of the template; where a
 * file carries a different template, the embedded path is the one that follows it.
 */
public class EmbeddedTemplateAccelTest {

    private static final ToolSpec WEATHER =
            new ToolSpec(
                    "getWeather",
                    "Returns the current weather for a city.",
                    "{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\",\"description\":\"The city name\"}},\"required\":[\"city\"]}");

    private static final List<List<ChatMessage>> CONVERSATIONS =
            List.of(
                    List.of(ChatMessage.of(ChatRole.USER, "Hello")),
                    List.of(
                            ChatMessage.of(ChatRole.SYSTEM, "You are helpful."),
                            ChatMessage.of(ChatRole.USER, "Name a colour.")),
                    List.of(
                            ChatMessage.of(ChatRole.SYSTEM, "You are helpful."),
                            ChatMessage.of(ChatRole.USER, "Name a colour."),
                            ChatMessage.of(ChatRole.ASSISTANT, "Blue."),
                            ChatMessage.of(ChatRole.USER, "Another one.")));

    private static final List<ChatMessage> TOOL_TURN =
            List.of(
                    ChatMessage.of(ChatRole.USER, "What is the weather in Paris?"),
                    new ChatMessage(
                            ChatRole.ASSISTANT,
                            List.of(
                                    new ChatContent.ToolCall(
                                            "c1", "getWeather", "{\"city\":\"Paris\"}"))),
                    new ChatMessage(
                            ChatRole.TOOL,
                            List.of(
                                    new ChatContent.ToolResult(
                                            "c1",
                                            "getWeather",
                                            "{\"temperature\":18,\"condition\":\"sunny\"}"))));

    /**
     * Llama 3.2's template writes a date header ("Cutting Knowledge Date … Today Date …") into the
     * system turn of every conversation; the built-in format writes it only when tools are
     * attached. With tools the two agree token for token; without, the template's prompt is the
     * built-in one with that header added, and nothing else differs.
     */
    @Test
    public void llama32TemplateMatchesTheBuiltInFormatExceptTheDateHeader() throws Exception {
        sameTokens(Fixture.LLAMA_3_2_1B_Q8_0);
    }

    @Test
    public void qwen3TemplateMatchesTheBuiltInFormat() throws Exception {
        sameTokens(Fixture.QWEN3_0_6B_F16);
    }

    private static void sameTokens(Fixture fixture) throws Exception {
        Path path = GoldenFixture.locate(fixture);
        assumeTrue("environment absent: " + GoldenFixture.absentMessage(fixture), path != null);
        Model model = ModelLoader.loadModel(path, 4096, false, false);
        EmbeddedTemplateEncoder embedded = EmbeddedTemplateEncoder.load(model, path);
        for (ThinkingMode mode : List.of(ThinkingMode.DEFAULT, ThinkingMode.DISABLED)) {
            if (mode.isExplicit() && !model.chatFormat().supportsThinking()) {
                continue;
            }
            ConversationEncoder builtIn = new ConversationEncoder(model, mode);
            ConversationEncoder viaTemplate =
                    new ConversationEncoder(model, mode, ReasoningEffort.DEFAULT, embedded);
            for (List<ChatMessage> conversation : CONVERSATIONS) {
                compare(model, builtIn, viaTemplate, conversation, List.of(), mode);
                compare(model, builtIn, viaTemplate, conversation, List.of(WEATHER), mode);
            }
            if (model.chatFormat().supportsToolCalling()) {
                compare(model, builtIn, viaTemplate, TOOL_TURN, List.of(WEATHER), mode);
            }
        }
    }

    private static void compare(
            Model model,
            ConversationEncoder builtIn,
            ConversationEncoder viaTemplate,
            List<ChatMessage> conversation,
            List<ToolSpec> tools,
            ThinkingMode mode) {
        if (!tools.isEmpty() && !model.chatFormat().supportsToolCalling()) {
            return;
        }
        List<Integer> expected = builtIn.encode(conversation, tools);
        List<Integer> got = viaTemplate.encode(conversation, tools);
        if (expected.equals(got)) {
            return;
        }
        if (tools.isEmpty() && model.getModelType().name().startsWith("LLAMA")) {
            String builtInText = model.tokenizer().decode(expected);
            String header = "Cutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n";
            String withHeader =
                    builtInText.contains("<|start_header_id|>system<|end_header_id|>\n\n")
                            ? builtInText.replace(
                                    "<|start_header_id|>system<|end_header_id|>\n\n",
                                    "<|start_header_id|>system<|end_header_id|>\n\n" + header)
                            : builtInText.replace(
                                    "<|begin_of_text|>",
                                    "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
                                            + header
                                            + "<|eot_id|>");
            assertEquals(
                    "the only difference is the template's date header",
                    withHeader,
                    model.tokenizer().decode(got));
            return;
        }
        int i = 0;
        while (i < expected.size() && i < got.size() && expected.get(i).equals(got.get(i))) {
            i++;
        }
        throw new AssertionError(
                model.getModelType()
                        + " "
                        + mode
                        + " tools="
                        + tools.size()
                        + " turns="
                        + conversation.size()
                        + ": first difference at token "
                        + i
                        + "\n built-in: "
                        + window(model, expected, i)
                        + "\n template: "
                        + window(model, got, i));
    }

    private static String window(Model model, List<Integer> tokens, int at) {
        StringBuilder sb = new StringBuilder();
        for (int k = Math.max(0, at - 3); k < Math.min(tokens.size(), at + 4); k++) {
            sb.append(k == at ? ">>" : "")
                    .append(tokens.get(k))
                    .append('=')
                    .append(model.tokenizer().decode(List.of(tokens.get(k))).replace("\n", "\\n"))
                    .append(' ');
        }
        return sb.append("(of ").append(tokens.size()).append(')').toString();
    }
}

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

import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.function.Function;
import org.beehive.jitllm.model.format.Gemma4ToolCalls;
import org.beehive.jitllm.model.format.GraniteChatFormat;
import org.beehive.jitllm.model.format.Lfm2ToolCalls;
import org.beehive.jitllm.model.format.Qwen35ToolCalls;
import org.beehive.jitllm.model.format.ToolCallExtract;
import org.beehive.jitllm.model.format.ToolCallParserUtils;

/**
 * The {@link ToolCallParser} of each family whose chat format can call tools, and which one a
 * served model uses.
 *
 * <p>The families are the ones {@code ModelCapabilities.toolCalling()} reports, each with the
 * markers its template writes (docs/architecture/models-and-backends.md, "Tool calling per family")
 * and the library parser that reads them. A model that reports tool calling but has no entry here
 * is refused tools by the server rather than served without a parser: its calls would reach the
 * client as text.
 */
final class ToolCallParsers {

    private ToolCallParsers() {}

    private record Family(
            String name,
            List<Marker> markers,
            boolean bareJsonCall,
            boolean readsUnclosedBlock,
            Function<String, List<ToolCallExtract>> reader)
            implements ToolCallParser {

        @Override
        public List<ToolCallExtract> parse(String block) {
            return reader.apply(block);
        }

        @Override
        public String toString() {
            return name;
        }
    }

    private static final ToolCallParser.Marker TOOL_CALL_TAG =
            new ToolCallParser.Marker("<tool_call>", "</tool_call>");

    /** Qwen 2.5 and Qwen 3 (Hermes style): {@code <tool_call>{"name", "arguments"}</tool_call>}. */
    static final ToolCallParser HERMES =
            new Family(
                    "hermes",
                    List.of(TOOL_CALL_TAG),
                    false,
                    true,
                    ToolCallParserUtils::parseAllToolCalls);

    /**
     * Qwen 3.5 and the Qwen 3.6 MoE: {@code <tool_call><function=…><parameter=…>…}, pseudo-XML in
     * the Hermes tags.
     */
    static final ToolCallParser QWEN35 =
            new Family("qwen3.5", List.of(TOOL_CALL_TAG), false, true, Qwen35ToolCalls::parseAll);

    /**
     * Llama 3.x: a bare {@code {"name", "parameters"}} object as the whole response, or after
     * {@code <|python_tag|>}; the library also reads {@code <tool_call>} tags, so this does.
     */
    static final ToolCallParser LLAMA3_JSON =
            new Family(
                    "llama3_json",
                    List.of(new ToolCallParser.Marker("<|python_tag|>", null), TOOL_CALL_TAG),
                    true,
                    true,
                    ToolCallParserUtils::parseAllToolCalls);

    /**
     * Granite 3.2 ({@code <|tool_call|>} and a JSON list, to the end of the response) and Granite
     * 4.0 ({@code <tool_call>} blocks). The Granite 3.2 reader takes either marker and either a
     * list or one object, so it serves both dialects.
     */
    static final ToolCallParser GRANITE =
            new Family(
                    "granite",
                    List.of(new ToolCallParser.Marker("<|tool_call|>", null), TOOL_CALL_TAG),
                    false,
                    true,
                    block -> {
                        List<ToolCallExtract> calls = GraniteChatFormat.parseGranite32(block);
                        return calls.isEmpty()
                                ? ToolCallParserUtils.parseAllToolCalls(block)
                                : calls;
                    });

    /**
     * Gemma 4: {@code <|tool_call>call:name{…}<tool_call|>}. The model usually stops on {@code
     * <|tool_response>} before writing the close, so an open block is read at the end.
     */
    static final ToolCallParser GEMMA4 =
            new Family(
                    "gemma4",
                    List.of(
                            new ToolCallParser.Marker(
                                    Gemma4ToolCalls.CALL_OPEN, Gemma4ToolCalls.CALL_CLOSE)),
                    false,
                    true,
                    Gemma4ToolCalls::parseAll);

    /** LFM2: a Python-style call list between {@code <|tool_call_start|>} and its end marker. */
    static final ToolCallParser LFM2 =
            new Family(
                    "lfm2",
                    List.of(new ToolCallParser.Marker(Lfm2ToolCalls.START, Lfm2ToolCalls.END)),
                    false,
                    false,
                    Lfm2ToolCalls::parse);

    /**
     * Keyed by {@code ModelInfo.architecture()}, which is the model type's name in lower case.
     * Mistral and Devstral load as other types and report no tool calling, so they have no entry.
     */
    private static final Map<String, ToolCallParser> BY_ARCHITECTURE =
            Map.of(
                    "qwen_2", HERMES,
                    "qwen_2_moe", HERMES,
                    "qwen_3", HERMES,
                    "qwen_3_5", QWEN35,
                    "llama_3", LLAMA3_JSON,
                    "granite", GRANITE,
                    "gemma_4", GEMMA4,
                    "lfm2_moe", LFM2);

    /** The parser for a served model's architecture, or empty when the server has none. */
    static Optional<ToolCallParser> forArchitecture(String architecture) {
        return Optional.ofNullable(architecture).map(BY_ARCHITECTURE::get);
    }
}

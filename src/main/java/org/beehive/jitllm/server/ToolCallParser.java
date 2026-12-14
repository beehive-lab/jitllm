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
import org.beehive.jitllm.model.format.ToolCallExtract;

/**
 * How one model family writes tool calls in its output, as the server needs to know it: where a
 * call starts and ends in the text, and what calls a finished block holds.
 *
 * <p>This is the server's counterpart of vLLM's {@code tool_parsers}. It does not re-implement any
 * family's syntax: {@link #parse} hands a block to the parser the library already uses for that
 * family's {@code GenerationResult.toolCalls()}, so the HTTP server and the Java API read the same
 * text the same way. What a parser adds is the framing, which streaming needs and the library does
 * not expose: {@link ToolCallStream} holds back text from the first marker on, so a client never
 * sees tool-call markup as content.
 *
 * <p>Implementations are in {@link ToolCallParsers}, keyed by the model's architecture.
 */
interface ToolCallParser {

    /**
     * One way a tool-call block opens and closes.
     *
     * @param open the text that starts a block
     * @param close the text that ends it, or {@code null} when the block runs to the end of the
     *     response (Llama 3's {@code <|python_tag|>}, Granite 3.2's {@code <|tool_call|>})
     */
    record Marker(String open, String close) {}

    /** The markers that start a block, in no particular order. */
    List<Marker> markers();

    /**
     * Whether a response whose first non-blank character is {@code {} is one call written as bare
     * JSON. Llama 3's template asks for exactly that; no other family's does.
     */
    default boolean bareJsonCall() {
        return false;
    }

    /**
     * Whether a block left open when generation stopped may still be read. True where the family
     * stops on the token that would close it (Gemma 4 ends a call with {@code <|tool_response>}, a
     * stop token), and for markers that have no close.
     */
    default boolean readsUnclosedBlock() {
        return true;
    }

    /**
     * The calls in one block, markers included, read with the family's library parser. Empty, or an
     * exception, when the block does not parse; the caller then treats it as text.
     */
    List<ToolCallExtract> parse(String block);
}

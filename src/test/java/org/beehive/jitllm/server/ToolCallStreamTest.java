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

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.function.Supplier;
import org.beehive.jitllm.server.ToolCallStream.Event;
import org.junit.Test;

/**
 * Each family's {@link ToolCallParser}, through {@link ToolCallStream}: what is content, what is a
 * call, and that the answer does not depend on how the text was cut into pieces. Every case runs
 * three ways — whole, one character per piece (so every marker is split at every position), and in
 * pieces of three — and must give the same content and calls.
 */
public class ToolCallStreamTest {

    /** A call as asserted: name and parsed arguments, so whitespace in the JSON does not matter. */
    private record Call(int index, String id, String name, Map<String, Object> arguments) {}

    private record Outcome(String content, List<Call> calls) {}

    private static Supplier<String> ids() {
        int[] next = {0};
        return () -> "call_" + next[0]++;
    }

    private static Outcome run(ToolCallParser parser, List<String> pieces, boolean stopped) {
        ToolCallStream stream = new ToolCallStream(parser, ids());
        List<Event> events = new ArrayList<>();
        for (String piece : pieces) {
            events.addAll(stream.feed(piece));
        }
        events.addAll(stream.finish(stopped));
        StringBuilder content = new StringBuilder();
        List<Call> calls = new ArrayList<>();
        for (Event e : events) {
            switch (e) {
                case Event.Content c -> content.append(c.text());
                case Event.Call c ->
                        calls.add(
                                new Call(
                                        c.index(),
                                        c.id(),
                                        c.name(),
                                        Json.parseObject(c.arguments())));
            }
        }
        assertEquals(calls.size(), stream.callCount());
        return new Outcome(content.toString(), calls);
    }

    private static List<String> chunks(String text, int size) {
        List<String> pieces = new ArrayList<>();
        for (int i = 0; i < text.length(); i += size) {
            pieces.add(text.substring(i, Math.min(text.length(), i + size)));
        }
        return pieces;
    }

    /** The outcome, checked to be the same whole, per character and in pieces of three. */
    private static Outcome parse(ToolCallParser parser, String text, boolean stopped) {
        Outcome whole = run(parser, List.of(text), stopped);
        assertEquals("per character", whole, run(parser, chunks(text, 1), stopped));
        assertEquals("in threes", whole, run(parser, chunks(text, 3), stopped));
        return whole;
    }

    private static Outcome parse(ToolCallParser parser, String text) {
        return parse(parser, text, true);
    }

    private static Call call(int index, String name, String argumentsJson) {
        return new Call(index, "call_" + index, name, Json.parseObject(argumentsJson));
    }

    private static final String PARIS = "{\"city\":\"Paris\"}";
    private static final String LONDON = "{\"city\":\"London\"}";

    // ---- Hermes (Qwen 2.5, Qwen 3) -------------------------------------------------------

    @Test
    public void hermesContentThenTwoCalls() {
        Outcome o =
                parse(
                        ToolCallParsers.HERMES,
                        "Checking both.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\":"
                                + " {\"city\": \"Paris\"}}\n</tool_call>\n<tool_call>\n"
                                + "{\"name\": \"get_weather\", \"arguments\": {\"city\":"
                                + " \"London\"}}\n</tool_call>\n");
        assertEquals("Checking both.\n", o.content());
        assertEquals(
                List.of(call(0, "get_weather", PARIS), call(1, "get_weather", LONDON)), o.calls());
    }

    /** The point of holding text back: a marker split over pieces never reaches the client. */
    @Test
    public void aMarkerSplitAcrossPiecesIsNotContent() {
        ToolCallStream stream = new ToolCallStream(ToolCallParsers.HERMES, ids());
        assertEquals(List.of(new Event.Content("Sure")), stream.feed("Sure<tool"));
        assertEquals(List.of(), stream.feed("_ca"));
        assertEquals(List.of(), stream.feed("ll>{\"name\": \"f\", \"arguments\": {}}</tool_"));
        assertEquals(List.of(new Event.Call(0, "call_0", "f", "{}")), stream.feed("call>"));
        assertEquals(List.of(), stream.finish(true));
    }

    /** A held tail that turns out not to be a marker is released, in order. */
    @Test
    public void textThatOnlyLooksLikeAMarkerIsContent() {
        ToolCallStream stream = new ToolCallStream(ToolCallParsers.HERMES, ids());
        assertEquals(List.of(new Event.Content("a ")), stream.feed("a <"));
        assertEquals(List.of(new Event.Content("< b")), stream.feed(" b"));
        assertEquals(List.of(), stream.finish(true));

        ToolCallStream tail = new ToolCallStream(ToolCallParsers.HERMES, ids());
        assertEquals(List.of(new Event.Content("x ")), tail.feed("x <tool"));
        assertEquals(List.of(new Event.Content("<tool")), tail.finish(true));
        Outcome o = parse(ToolCallParsers.HERMES, "1 < 2 and <tool is not a tag <tool");
        assertEquals("1 < 2 and <tool is not a tag <tool", o.content());
        assertEquals(List.of(), o.calls());
    }

    /** Malformed tool-shaped output is text, as the library leaves it. */
    @Test
    public void aBlockThatDoesNotParseIsContent() {
        String text = "<tool_call>\nnot json\n</tool_call>";
        Outcome o = parse(ToolCallParsers.HERMES, text);
        assertEquals(text, o.content());
        assertEquals(List.of(), o.calls());
    }

    /** A call cut off by the token budget is not one a client should run. */
    @Test
    public void anUnclosedBlockIsReadOnlyWhenTheModelStopped() {
        String cut = "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"x\": 1}}";
        assertEquals(new Outcome(cut, List.of()), parse(ToolCallParsers.HERMES, cut, false));
        assertEquals(
                List.of(call(0, "f", "{\"x\":1}")),
                parse(ToolCallParsers.HERMES, cut, true).calls());
    }

    /** Text after a call is content; a blank line between calls is not. */
    @Test
    public void textAfterACallIsContentButBlankLinesAreNot() {
        Outcome o =
                parse(
                        ToolCallParsers.HERMES,
                        "<tool_call>{\"name\": \"f\", \"arguments\": {}}</tool_call>\n\n"
                                + "<tool_call>{\"name\": \"g\", \"arguments\": {}}</tool_call>\nDone.");
        assertEquals("\nDone.", o.content());
        assertEquals(List.of(call(0, "f", "{}"), call(1, "g", "{}")), o.calls());
    }

    @Test
    public void plainTextPassesThroughUntouched() {
        Outcome o = parse(ToolCallParsers.HERMES, "Paris is the capital of France.");
        assertEquals("Paris is the capital of France.", o.content());
        assertEquals(List.of(), o.calls());
    }

    // ---- Qwen 3.5 ------------------------------------------------------------------------

    @Test
    public void qwen35PseudoXml() {
        Outcome o =
                parse(
                        ToolCallParsers.QWEN35,
                        "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n"
                                + "</parameter>\n</function>\n</tool_call>");
        assertEquals("", o.content());
        assertEquals(List.of(call(0, "get_weather", PARIS)), o.calls());
    }

    // ---- Llama 3 JSON --------------------------------------------------------------------

    @Test
    public void llamaBareJsonCall() {
        Outcome o =
                parse(
                        ToolCallParsers.LLAMA3_JSON,
                        "\n{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}}");
        assertEquals("", o.content());
        assertEquals(List.of(call(0, "get_weather", PARIS)), o.calls());
    }

    @Test
    public void llamaPythonTag() {
        Outcome o =
                parse(
                        ToolCallParsers.LLAMA3_JSON,
                        "<|python_tag|>{\"name\": \"get_weather\", \"parameters\": {\"city\":"
                                + " \"Paris\"}}");
        assertEquals(List.of(call(0, "get_weather", PARIS)), o.calls());
    }

    /** JSON that is not a call is the answer; text that is not JSON streams straight away. */
    @Test
    public void llamaJsonThatIsNotACallAndPlainText() {
        Outcome json = parse(ToolCallParsers.LLAMA3_JSON, "{\"answer\": 42}");
        assertEquals(new Outcome("{\"answer\": 42}", List.of()), json);

        ToolCallStream stream = new ToolCallStream(ToolCallParsers.LLAMA3_JSON, ids());
        assertEquals("whitespace may still open a call", List.of(), stream.feed(" \n"));
        assertEquals(List.of(new Event.Content(" \nParis")), stream.feed("Paris"));
    }

    // ---- Granite -------------------------------------------------------------------------

    @Test
    public void granite32ListOfCalls() {
        Outcome o =
                parse(
                        ToolCallParsers.GRANITE,
                        "<|tool_call|>[{\"name\": \"get_weather\", \"arguments\": {\"city\":"
                                + " \"Paris\"}}, {\"name\": \"get_weather\", \"arguments\":"
                                + " {\"city\": \"London\"}}]");
        assertEquals(
                List.of(call(0, "get_weather", PARIS), call(1, "get_weather", LONDON)), o.calls());
    }

    @Test
    public void granite4ToolCallTag() {
        Outcome o =
                parse(
                        ToolCallParsers.GRANITE,
                        "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\":"
                                + " \"Paris\"}}\n</tool_call>");
        assertEquals(List.of(call(0, "get_weather", PARIS)), o.calls());
    }

    // ---- Gemma 4 -------------------------------------------------------------------------

    private static final String Q = "<|\"|>";

    /** Gemma stops on {@code <|tool_response>}, so its last call is usually left open. */
    @Test
    public void gemma4CallsClosedOrLeftOpen() {
        Outcome o =
                parse(
                        ToolCallParsers.GEMMA4,
                        "<|tool_call>call:get_weather{city:"
                                + Q
                                + "Paris"
                                + Q
                                + "}<tool_call|><|tool_call>call:get_weather{city:"
                                + Q
                                + "London"
                                + Q
                                + "}");
        assertEquals("", o.content());
        assertEquals(
                List.of(call(0, "get_weather", PARIS), call(1, "get_weather", LONDON)), o.calls());
    }

    // ---- LFM2 ----------------------------------------------------------------------------

    @Test
    public void lfm2PythonStyleCalls() {
        Outcome o =
                parse(
                        ToolCallParsers.LFM2,
                        "<|tool_call_start|>[get_weather(city=\"Paris\"), get_current_time()]"
                                + "<|tool_call_end|>Checking.");
        assertEquals("Checking.", o.content());
        assertEquals(
                List.of(call(0, "get_weather", PARIS), call(1, "get_current_time", "{}")),
                o.calls());
    }

    /** The LFM2 reader needs the end marker, so an open block stays text. */
    @Test
    public void lfm2UnclosedIsText() {
        String text = "<|tool_call_start|>[get_weather(city=\"Paris\")]";
        assertEquals(new Outcome(text, List.of()), parse(ToolCallParsers.LFM2, text));
    }

    // ---- registry and ids ----------------------------------------------------------------

    @Test
    public void parsersByArchitecture() {
        assertEquals(
                Optional.of(ToolCallParsers.HERMES), ToolCallParsers.forArchitecture("qwen_3"));
        assertEquals(
                Optional.of(ToolCallParsers.HERMES), ToolCallParsers.forArchitecture("qwen_2"));
        assertEquals(
                Optional.of(ToolCallParsers.QWEN35), ToolCallParsers.forArchitecture("qwen_3_5"));
        assertEquals(
                Optional.of(ToolCallParsers.LLAMA3_JSON),
                ToolCallParsers.forArchitecture("llama_3"));
        assertEquals(
                Optional.of(ToolCallParsers.GRANITE), ToolCallParsers.forArchitecture("granite"));
        assertEquals(
                Optional.of(ToolCallParsers.GEMMA4), ToolCallParsers.forArchitecture("gemma_4"));
        assertEquals(
                Optional.of(ToolCallParsers.LFM2), ToolCallParsers.forArchitecture("lfm2_moe"));
        assertEquals(Optional.empty(), ToolCallParsers.forArchitecture("phi_3"));
        assertEquals(Optional.empty(), ToolCallParsers.forArchitecture(null));
    }

    @Test
    public void generatedIdsLookLikeOpenAIs() {
        assertTrue(ToolCallStream.newId().matches("call_[0-9a-f]{24}"));
        ToolCallStream stream = new ToolCallStream(ToolCallParsers.HERMES);
        List<Event> events =
                stream.feed("<tool_call>{\"name\": \"f\", \"arguments\": {}}</tool_call>");
        assertTrue(((Event.Call) events.get(0)).id().matches("call_[0-9a-f]{24}"));
    }
}

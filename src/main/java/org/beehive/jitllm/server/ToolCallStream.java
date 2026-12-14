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
import java.util.UUID;
import java.util.function.Supplier;
import org.beehive.jitllm.model.format.ToolCallExtract;

/**
 * One response's text, split as it arrives into content and tool calls.
 *
 * <p>Text is passed on as content until a {@link ToolCallParser#markers() marker} opens a block. A
 * piece that ends in what could be the start of a marker keeps that tail back until the next piece
 * decides it, so a marker split across tokens ({@code <tool} + {@code _call>}) never leaks out as
 * content. From the marker on, text is held until the block closes; the block is then read with the
 * family's parser and becomes one {@link Event.Call} per call. A block that does not parse is
 * released as content, as the library leaves malformed tool-shaped output as text.
 *
 * <p>A call is therefore reported once its block is complete, with its arguments whole, rather than
 * argument fragment by argument fragment: the arguments of three of the six families are not JSON
 * as written (Qwen 3.5's pseudo-XML, Gemma 4's dictionaries, LFM2's Python calls), and only the
 * finished block converts. The wire framing is still the incremental one, so a client that
 * accumulates fragments reads it unchanged.
 *
 * <p>The non-streamed reply runs the same object over the whole text, so the two forms cannot
 * disagree about what was a call.
 */
final class ToolCallStream {

    /** What a piece of output became. */
    sealed interface Event {

        /** Text for the client. */
        record Content(String text) implements Event {}

        /**
         * One complete call.
         *
         * @param index the call's position in this response, from 0
         * @param arguments the arguments as a JSON object, serialized
         */
        record Call(int index, String id, String name, String arguments) implements Event {}
    }

    /** The marker of a Llama 3 response that is a bare JSON call: it starts at the {@code {}. */
    private static final ToolCallParser.Marker BARE_JSON = new ToolCallParser.Marker("", null);

    private final ToolCallParser parser;
    private final Supplier<String> ids;

    /** Text outside any block that has not been released yet. */
    private final StringBuilder pending = new StringBuilder();

    /** The open block, its marker included, or {@code null} outside one. */
    private StringBuilder block;

    private ToolCallParser.Marker marker;

    /** Whether the start of the response has been seen to be, or not to be, a bare JSON call. */
    private boolean leadingDecided;

    /** Blank text after a call, kept until something non-blank follows it. */
    private final StringBuilder heldBlank = new StringBuilder();

    private int calls;

    ToolCallStream(ToolCallParser parser) {
        this(parser, ToolCallStream::newId);
    }

    /**
     * @param ids where call ids come from when the model wrote none
     */
    ToolCallStream(ToolCallParser parser, Supplier<String> ids) {
        this.parser = parser;
        this.ids = ids;
        this.leadingDecided = !parser.bareJsonCall();
    }

    /** OpenAI's spelling: {@code call_} and 24 hex digits. */
    static String newId() {
        return "call_" + UUID.randomUUID().toString().replace("-", "").substring(0, 24);
    }

    /** How many calls have been reported so far. */
    int callCount() {
        return calls;
    }

    /** What this piece released: nothing, content, calls, or a mix, in order. */
    List<Event> feed(String piece) {
        List<Event> events = new ArrayList<>();
        pending.append(piece);
        drain(events);
        return events;
    }

    /**
     * Whatever was still held, once generation has ended.
     *
     * @param stopped whether the model ended on a stop token. An open block is read only then: a
     *     call cut off by the token budget is not a call a client should run, so it is released as
     *     text.
     */
    List<Event> finish(boolean stopped) {
        List<Event> events = new ArrayList<>();
        leadingDecided = true;
        if (block != null) {
            boolean readable = stopped && (marker.close() == null || parser.readsUnclosedBlock());
            String text = block.toString();
            block = null;
            closeBlock(events, text, readable);
        }
        content(events, pending.toString());
        pending.setLength(0);
        heldBlank.setLength(0);
        return events;
    }

    private void drain(List<Event> events) {
        while (true) {
            if (block == null) {
                if (!leadingDecided) {
                    int first = firstNonBlank(pending);
                    if (first < 0) {
                        return; // only whitespace so far: the response may still be a JSON call
                    }
                    leadingDecided = true;
                    if (pending.charAt(first) == '{') {
                        open(BARE_JSON, pending.toString());
                        pending.setLength(0);
                        continue;
                    }
                }
                int at = -1;
                ToolCallParser.Marker found = null;
                for (ToolCallParser.Marker m : parser.markers()) {
                    int i = pending.indexOf(m.open());
                    if (i >= 0 && (at < 0 || i < at)) {
                        at = i;
                        found = m;
                    }
                }
                if (found != null) {
                    content(events, pending.substring(0, at));
                    open(found, pending.substring(at));
                    pending.setLength(0);
                    continue;
                }
                int release = pending.length() - partialMarkerTail(pending);
                content(events, pending.substring(0, release));
                pending.delete(0, release);
                return;
            }
            block.append(pending);
            pending.setLength(0);
            int cut = blockEnd();
            if (cut < 0) {
                return; // the block is still open
            }
            String text = block.substring(0, cut);
            pending.append(block, cut, block.length());
            block = null;
            closeBlock(events, text, true);
        }
    }

    private void open(ToolCallParser.Marker m, String text) {
        marker = m;
        block = new StringBuilder(text);
    }

    /**
     * Where the open block ends: after its close marker, or where the same marker opens again first
     * (a Gemma 4 call is often left unclosed before the next). {@code -1} while neither has been
     * seen; a marker with no close runs to the end of the response.
     */
    private int blockEnd() {
        if (marker.close() == null) {
            return -1;
        }
        int from = marker.open().length();
        int close = block.indexOf(marker.close(), from);
        int next = block.indexOf(marker.open(), from);
        if (close >= 0 && (next < 0 || close < next)) {
            return close + marker.close().length();
        }
        return next;
    }

    private void closeBlock(List<Event> events, String text, boolean readable) {
        List<ToolCallExtract> parsed = List.of();
        if (readable) {
            try {
                parsed = parser.parse(text);
            } catch (RuntimeException e) {
                parsed = List.of(); // malformed: it is text, as the library treats it
            }
        }
        List<ToolCallExtract> valid = new ArrayList<>();
        for (ToolCallExtract call : parsed) {
            if (call.name() != null && !call.name().isBlank() && call.argumentsJson() != null) {
                valid.add(call);
            }
        }
        if (valid.isEmpty()) {
            content(events, text);
            return;
        }
        heldBlank.setLength(0);
        for (ToolCallExtract call : valid) {
            String id = call.id().filter(s -> !s.isBlank()).orElseGet(ids);
            events.add(new Event.Call(calls++, id, call.name(), call.argumentsJson()));
        }
    }

    /**
     * Releases text as content, merged into a content event just before it. Blank text after a call
     * (the newline between two blocks) is held, and dropped if nothing else follows.
     */
    private void content(List<Event> events, String text) {
        if (text.isEmpty()) {
            return;
        }
        if (calls > 0 && text.isBlank()) {
            heldBlank.append(text);
            return;
        }
        if (!heldBlank.isEmpty()) {
            text = heldBlank + text;
            heldBlank.setLength(0);
        }
        if (!events.isEmpty() && events.getLast() instanceof Event.Content previous) {
            events.set(events.size() - 1, new Event.Content(previous.text() + text));
        } else {
            events.add(new Event.Content(text));
        }
    }

    /** The length of the longest tail of {@code s} that some marker starts with. */
    private int partialMarkerTail(CharSequence s) {
        int longest = 0;
        for (ToolCallParser.Marker m : parser.markers()) {
            String open = m.open();
            for (int k = Math.min(open.length() - 1, s.length()); k > longest; k--) {
                if (endsWithPrefix(s, open, k)) {
                    longest = k;
                    break;
                }
            }
        }
        return longest;
    }

    private static boolean endsWithPrefix(CharSequence s, String marker, int k) {
        int start = s.length() - k;
        for (int i = 0; i < k; i++) {
            if (s.charAt(start + i) != marker.charAt(i)) {
                return false;
            }
        }
        return true;
    }

    private static int firstNonBlank(CharSequence s) {
        for (int i = 0; i < s.length(); i++) {
            if (!Character.isWhitespace(s.charAt(i))) {
                return i;
            }
        }
        return -1;
    }
}

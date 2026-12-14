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
package org.beehive.jitllm.bench.serve;

/**
 * A minimal server-sent-events reader: fed one line at a time, it returns the {@code data} of an
 * event when the blank line that ends it arrives. Several {@code data:} lines join with a newline;
 * comments ({@code :ping}) and the {@code event:}/{@code id:}/{@code retry:} fields are skipped,
 * which is all an OpenAI stream needs.
 */
final class SseParser {

    private final StringBuilder data = new StringBuilder();
    private boolean hasData;

    /**
     * Consume one line (without its terminator).
     *
     * @return the event's data when {@code line} ends an event, else {@code null}
     */
    String accept(String line) {
        if (line.isEmpty()) {
            return flush();
        }
        if (line.startsWith(":")) {
            return null;
        }
        int colon = line.indexOf(':');
        String field = colon < 0 ? line : line.substring(0, colon);
        if (!field.equals("data")) {
            return null;
        }
        String value = colon < 0 ? "" : line.substring(colon + 1);
        if (value.startsWith(" ")) {
            value = value.substring(1);
        }
        if (hasData) {
            data.append('\n');
        }
        data.append(value);
        hasData = true;
        return null;
    }

    /** The pending event at end of stream, if the server did not end it with a blank line. */
    String flush() {
        if (!hasData) {
            return null;
        }
        String event = data.toString();
        data.setLength(0);
        hasData = false;
        return event;
    }
}

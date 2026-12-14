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

import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.function.Consumer;
import java.util.function.IntPredicate;
import org.beehive.jitllm.tokenizer.Tokenizer;

/**
 * Turns the loop's raw token ids into the facade's ordered event stream [A5].
 *
 * <h2>Why a token is held back</h2>
 *
 * <p>The generation loop's internal callback fires <b>before</b> its stop check, so it sees the
 * terminal stop token. That is an accident of ordering rather than a contract, and publishing it
 * would put control-token ids in the public stream forever. So one token is held: when the next
 * arrives, the held one is emitted; at the end, a held terminal stop token is dropped and anything
 * else is emitted.
 *
 * <p>The cost is one token of latency, and it buys two guarantees a consumer can rely on: the
 * stream contains no control tokens, and <b>the number of events equals {@link
 * GenerationResult#generatedTokens()}</b>.
 *
 * <p>A stop token that appears mid-stream — possible only with the ignore-end-of-sequence debug
 * flag, which makes the loop continue past one — is emitted, because it is then genuinely part of
 * the output and is counted as such.
 *
 * <h2>Incremental decoding</h2>
 *
 * <p>A token can carry part of a multi-byte character, and decoding it alone yields a replacement
 * character rather than text. Such a token is held in a pending list and its event carries empty
 * text; when the bytes complete, the text is attached to the event that completes them.
 * Concatenating every non-empty text therefore equals the full response.
 *
 * <h2>Stop sequences</h2>
 *
 * <p>Text that could be the start of a stop sequence is not published yet: the events that carry it
 * wait in a queue until the text either completes a stop sequence or turns out not to. On a match,
 * the queued events are published with their text cut where the stop sequence begins, every later
 * event carries empty text, and {@link #stopSequenceHit()} tells the loop to stop. So the stop
 * sequence never reaches a consumer, the concatenated event text still equals the response, and the
 * number of events still equals the number of generated tokens.
 *
 * <p>A stop sequence that begins in text already published is impossible: the published text has no
 * suffix that begins a stop sequence, because that suffix would have been held.
 */
final class TokenEventStream {

    private static final char REPLACEMENT = '�';

    private final Tokenizer tokenizer;
    private final IntPredicate display;
    private final Set<Integer> stopTokens;
    private final Consumer<GenerationEvent> onEvent;
    private final Consumer<String> onText;

    /** Tokens decoded so far that have not yet produced complete text. */
    private final List<Integer> pending = new ArrayList<>();

    private final StringBuilder text = new StringBuilder();

    private boolean holding;
    private int heldToken;

    private final List<String> stopSequences;

    /** Events whose text might be the start of a stop sequence, oldest first. */
    private final List<GenerationEvent> queued = new ArrayList<>();

    /** The concatenated text of {@link #queued}. */
    private final StringBuilder undecided = new StringBuilder();

    private boolean stopSequenceHit;

    TokenEventStream(
            Tokenizer tokenizer,
            Set<Integer> stopTokens,
            Consumer<GenerationEvent> onEvent,
            Consumer<String> onText) {
        this(tokenizer, tokenizer::shouldDisplayToken, stopTokens, List.of(), onEvent, onText);
    }

    /**
     * @param display which tokens show text, for this response: the chat format's filter, which a
     *     structured format (Harmony's channels) keeps state in
     */
    TokenEventStream(
            Tokenizer tokenizer,
            IntPredicate display,
            Set<Integer> stopTokens,
            Consumer<GenerationEvent> onEvent,
            Consumer<String> onText) {
        this(tokenizer, display, stopTokens, List.of(), onEvent, onText);
    }

    /**
     * @param stopSequences text that ends the response where it begins; empty strings are ignored
     */
    TokenEventStream(
            Tokenizer tokenizer,
            IntPredicate display,
            Set<Integer> stopTokens,
            List<String> stopSequences,
            Consumer<GenerationEvent> onEvent,
            Consumer<String> onText) {
        this.tokenizer = tokenizer;
        this.display = display;
        this.stopTokens = stopTokens;
        this.stopSequences = stopSequences.stream().filter(x -> x != null && !x.isEmpty()).toList();
        this.onEvent = onEvent;
        this.onText = onText;
    }

    /**
     * A stop sequence has appeared in the text. The loop reads this after delivering each token and
     * stops; the response text ends where the stop sequence began.
     */
    boolean stopSequenceHit() {
        return stopSequenceHit;
    }

    /** Called for every token the loop produces, terminal stop token included. */
    void accept(int token) {
        if (holding) {
            emit(heldToken);
        }
        heldToken = token;
        holding = true;
    }

    /**
     * Generation is over. A held terminal stop token is dropped; anything else is emitted.
     *
     * @return the complete response text
     */
    String finish() {
        if (holding && !stopTokens.contains(heldToken)) {
            emit(heldToken);
        }
        holding = false;
        // Generation ended without completing a stop sequence: what was held is plain text.
        releaseQueued(queued.size());
        return text.toString();
    }

    private void emit(int token) {
        String piece = decodeIncrementally(token);
        if (stopSequences.isEmpty()) {
            publish(new GenerationEvent(token, piece));
            return;
        }
        if (stopSequenceHit) {
            // Past the stop sequence: still a generated token, so still an event, but no text.
            publish(new GenerationEvent(token, ""));
            return;
        }
        queued.add(new GenerationEvent(token, piece));
        undecided.append(piece);

        int match = earliestMatch(undecided);
        if (match >= 0) {
            stopSequenceHit = true;
            publishQueuedUpTo(match);
            return;
        }
        // Publish every queued event whose text lies wholly before the longest suffix that could
        // still grow into a stop sequence.
        int releasable = undecided.length() - longestStopPrefixSuffix(undecided);
        int count = 0;
        int end = 0;
        while (count < queued.size() && end + queued.get(count).text().length() <= releasable) {
            end += queued.get(count).text().length();
            count++;
        }
        releaseQueued(count);
    }

    /** Publishes the first {@code count} queued events unchanged. */
    private void releaseQueued(int count) {
        int length = 0;
        for (int i = 0; i < count; i++) {
            GenerationEvent event = queued.get(i);
            length += event.text().length();
            publish(event);
        }
        queued.subList(0, count).clear();
        undecided.delete(0, length);
    }

    /** Publishes every queued event, with text cut at {@code limit} characters of the queue. */
    private void publishQueuedUpTo(int limit) {
        int offset = 0;
        for (GenerationEvent event : queued) {
            String piece = event.text();
            int keep = Math.max(0, Math.min(piece.length(), limit - offset));
            offset += piece.length();
            publish(new GenerationEvent(event.tokenId(), piece.substring(0, keep)));
        }
        queued.clear();
        undecided.setLength(0);
    }

    /** Where the earliest stop sequence begins in {@code text}, or -1. */
    private int earliestMatch(CharSequence text) {
        String haystack = text.toString();
        int earliest = -1;
        for (String stop : stopSequences) {
            int index = haystack.indexOf(stop);
            if (index >= 0 && (earliest < 0 || index < earliest)) {
                earliest = index;
            }
        }
        return earliest;
    }

    /** The length of the longest suffix of {@code text} that is a proper prefix of a stop. */
    private int longestStopPrefixSuffix(CharSequence text) {
        int longest = 0;
        int n = text.length();
        for (String stop : stopSequences) {
            for (int length = Math.min(stop.length() - 1, n); length > longest; length--) {
                if (stop.regionMatches(0, text.toString(), n - length, length)) {
                    longest = length;
                    break;
                }
            }
        }
        return longest;
    }

    private void publish(GenerationEvent event) {
        int token = event.tokenId();
        String piece = event.text();
        text.append(piece);
        // onEvent first, then onToken for the same event [A5]. A throwing onEvent means
        // onToken does not see this token: the exception propagates, and no later callback for the
        // event runs.
        if (onEvent != null) {
            onEvent.accept(event);
        }
        if (onText != null && !piece.isEmpty()) {
            onText.accept(piece);
        }
    }

    /**
     * The text this token completed — empty while a character is still incomplete, or for a token
     * the tokenizer does not display.
     */
    private String decodeIncrementally(int token) {
        if (!display.test(token)) {
            return "";
        }
        pending.add(token);
        String decoded = tokenizer.decode(pending);
        if (decoded.indexOf(REPLACEMENT) >= 0) {
            // Still mid-character. The id is real; the text is not there yet.
            return "";
        }
        pending.clear();
        return decoded;
    }
}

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
package org.beehive.jitllm.inference.speculative;

// @formatter:off
/**
 * Greedy decoding with speculative verification: the output is the target's greedy output, in fewer
 * target passes where the drafter guesses right.
 *
 * <p>Each step starts from the last token {@code t}, not yet fed, at position {@code p}:
 *
 * <ol>
 *   <li>The drafter proposes {@code d1..dk}. With no proposal the step is a plain decode: feed
 *       {@code t}, emit the target's next token.
 *   <li>Otherwise the target runs {@code t, d1..dk} at positions {@code p..p+k} in one pass and
 *       returns its choice after each: {@code c0..ck}.
 *   <li>{@code d(i+1)} is accepted while it equals {@code c(i)}; with {@code a} accepted, the step
 *       emits {@code d1..da} and then {@code ca}, the target's own token where the draft first went
 *       wrong (or after the last draft, when all were right).
 *   <li>The next step feeds {@code ca} at {@code p + a + 1}. The keys and values written for the
 *       rejected rows lie at or past that position: each is written again before anything reads it,
 *       so nothing needs to be undone.
 * </ol>
 *
 * <p>Every emitted token is a {@code c}, the target's argmax given the tokens before it, so the
 * sequence is the one plain greedy decoding produces through the same arithmetic. The verifier's
 * kernels are not decode's, so at a position whose top two logits nearly tie the two paths can
 * differ, as a batched prefill already can.
 *
 * <p><b>Backoff.</b> A verification whose drafts are all rejected cost more than the decode step it
 * replaced and produced the same one token. After one, the drafter sits out the next step; after
 * another in a row, two, then four, up to {@link #MAX_BACKOFF}; any accepted draft resets it. Text
 * that does not repeat its context then pays for a verification now and then instead of on every
 * step that happens to match a short n-gram. It changes how many passes a sequence takes, never the
 * sequence.
 *
 * <p>The loop knows positions and tokens only; the caller's {@link Emitter} owns stop tokens,
 * budgets and cancellation, and is consulted after every emitted token exactly as a plain loop
 * would after each step.
 */
// @formatter:on
public final class SpeculativeDecodeLoop {

    /** The most plain steps a run of rejected verifications makes the drafter sit out. */
    public static final int MAX_BACKOFF = 16;

    private SpeculativeDecodeLoop() {}

    /** The model being decoded. */
    public interface Target {

        /** Feeds {@code token} at {@code position} and returns the greedy next token. */
        int decode(int token, int position);

        /**
         * Feeds {@code rows[0..count)} at {@code position..position+count)} in one pass and returns
         * the greedy next token after each.
         */
        int[] verify(int[] rows, int position, int count);
    }

    /** Receives each emitted token; returns false to end generation after it. */
    @FunctionalInterface
    public interface Emitter {
        boolean emit(int token);
    }

    /**
     * Generates from {@code history[length - 1]}, the last token, at {@code position}, until the
     * emitter stops or {@code endPosition} is reached (no token is fed at or past it).
     *
     * @param history the sequence so far, prompt then generated; tokens are appended as emitted, so
     *     it must have room for them ({@code endPosition - position} more)
     * @param length the tokens in {@code history}
     * @param maxDrafts the most tokens a step proposes
     * @return what the drafter proposed and the target accepted
     */
    public static SpeculativeStats generate(
            Target target,
            Drafter drafter,
            int maxDrafts,
            int[] history,
            int length,
            int position,
            int endPosition,
            Emitter emitter) {
        int[] drafts = new int[maxDrafts];
        int[] rows = new int[maxDrafts + 1];
        long proposed = 0;
        long accepted = 0;
        long verifications = 0;
        long decodes = 0;
        int token = history[length - 1];
        int backoff = 0;
        int skip = 0;
        while (position < endPosition) {
            // Rows sit at position..position+k, all of which must be inside the context.
            int room = Math.min(maxDrafts, endPosition - position - 1);
            int k = 0;
            if (skip > 0) {
                skip--;
            } else if (room > 0) {
                k = drafter.propose(history, length, room, drafts);
            }
            if (k == 0) {
                int next = target.decode(token, position);
                decodes++;
                position++;
                history[length++] = next;
                if (!emitter.emit(next)) {
                    break;
                }
                token = next;
                continue;
            }
            rows[0] = token;
            System.arraycopy(drafts, 0, rows, 1, k);
            int[] chosen = target.verify(rows, position, k + 1);
            verifications++;
            proposed += k;
            int a = 0;
            while (a < k && drafts[a] == chosen[a]) {
                a++;
            }
            accepted += a;
            if (a == 0) {
                backoff = backoff == 0 ? 1 : Math.min(MAX_BACKOFF, backoff * 2);
                skip = backoff;
            } else {
                backoff = 0;
            }
            boolean more = true;
            for (int i = 0; i <= a && more; i++) {
                int next = i < a ? drafts[i] : chosen[a];
                position++;
                history[length++] = next;
                more = emitter.emit(next);
                token = next;
            }
            if (!more) {
                break;
            }
        }
        return new SpeculativeStats(proposed, accepted, verifications, decodes);
    }
}

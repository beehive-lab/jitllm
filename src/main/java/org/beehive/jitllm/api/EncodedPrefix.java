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

/**
 * The tokens a session has already fed to the model, and what of a new input it can skip.
 *
 * <p>The unit of prefix reuse [A1]. It holds <b>encoded tokens</b>, not messages: attaching a tool
 * changes the encoded system content, so an input diverges from its first tokens while the message
 * list looks unchanged. A message-level comparison would reuse a prefix that no longer exists and
 * produce an answer conditioned on the wrong context — silently, and only sometimes.
 *
 * <p>Its contents track the session's position exactly, because position is what the key/value
 * cache holds.
 */
final class EncodedPrefix {

    private final List<Integer> tokens = new ArrayList<>();

    /** What is retained. Package-private for tests and for the session's accounting. */
    int size() {
        return tokens.size();
    }

    /**
     * Whether anything is retained at all.
     *
     * <p>Distinct from divergence, and the distinction matters: a fresh session has nothing to
     * diverge <i>from</i>, so it must not be reset. Resetting one anyway was a defect — it
     * discarded the start token the model seeded the state with, and the first token fed was then
     * the "not yet set" sentinel.
     */
    boolean isEmpty() {
        return tokens.isEmpty();
    }

    /** Records tokens the model has now consumed — prompt tokens, then generated tokens. */
    void append(List<Integer> consumed) {
        tokens.addAll(consumed);
    }

    void clear() {
        tokens.clear();
    }

    /** Forgets everything from {@code size} on: the cache is rewound to that position. */
    void truncate(int size) {
        tokens.subList(size, tokens.size()).clear();
    }

    /** The retained tokens, in order. */
    List<Integer> tokens() {
        return List.copyOf(tokens);
    }

    /**
     * How many leading tokens of {@code full} match what is retained: the longest common prefix.
     *
     * <p>Equal to {@link #size()} exactly when {@code full} extends the retained tokens (or repeats
     * them). Anything less is where the two diverge, and only a session that can rewind its
     * key/value cache can keep that much.
     */
    int commonPrefixLength(List<Integer> full) {
        int limit = Math.min(tokens.size(), full.size());
        int i = 0;
        while (i < limit && tokens.get(i).equals(full.get(i))) {
            i++;
        }
        return i;
    }

    /**
     * How many retained tokens a request for {@code full} keeps; the rest of {@code full} is fed.
     *
     * <ul>
     *   <li>An exact extension keeps everything — but only after a complete turn: a turn that ended
     *       without a stop token (maxNewTokens, a stop sequence, a cancellation) ends with a
     *       sampled token the model never consumed, so it is not in the key/value cache.
     *   <li>Otherwise a session that can rewind keeps the longest common prefix, less that
     *       unconsumed token.
     *   <li>One that cannot rewind keeps nothing, and starts over.
     * </ul>
     *
     * <p>At least {@code minimumFed} tokens of {@code full} are always left to feed, since a turn
     * needs a prompt to generate from; keeping fewer than that needs a rewind too.
     *
     * @param lastTurnComplete whether the last turn ended on a stop token
     * @param canRewind whether the session can return its cache to an earlier position
     * @param minimumFed the fewest tokens the next turn may be given
     * @return the tokens to keep; {@code 0} means start over (or, with nothing retained, start)
     */
    int keepFor(List<Integer> full, boolean lastTurnComplete, boolean canRewind, int minimumFed) {
        int retained = tokens.size();
        int common = commonPrefixLength(full);
        int fedLimit = full.size() - minimumFed;
        if (retained > 0 && common == retained && lastTurnComplete && retained <= fedLimit) {
            return retained;
        }
        if (!canRewind) {
            return 0;
        }
        int keep = lastTurnComplete ? common : Math.min(common, retained - 1);
        return Math.max(0, Math.min(keep, fedLimit));
    }
}

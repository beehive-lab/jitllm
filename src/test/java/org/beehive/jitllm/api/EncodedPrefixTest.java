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

import java.util.List;
import org.junit.Test;

/**
 * These are the correctness cases. Reuse that is wrong does not fail loudly: it answers a question
 * conditioned on a context the caller did not send, and only when the conversation happens to have
 * been edited.
 */
public class EncodedPrefixTest {

    private static final boolean COMPLETE = true;
    private static final boolean CUT = false;
    private static final boolean REWINDS = true;
    private static final boolean RECURRENT = false;

    private static EncodedPrefix retaining(Integer... tokens) {
        EncodedPrefix prefix = new EncodedPrefix();
        prefix.append(List.of(tokens));
        return prefix;
    }

    @Test
    public void nothingRetainedKeepsNothing() {
        assertEquals(0, new EncodedPrefix().keepFor(List.of(1, 2, 3), COMPLETE, REWINDS, 1));
        assertEquals(0, new EncodedPrefix().keepFor(List.of(1, 2, 3), COMPLETE, RECURRENT, 1));
    }

    @Test
    public void anExactExtensionKeepsEverythingRetained() {
        EncodedPrefix prefix = retaining(1, 2, 3);
        assertEquals(3, prefix.keepFor(List.of(1, 2, 3, 4, 5), COMPLETE, REWINDS, 1));
        assertEquals(
                "extension needs no rewind, so a recurrent family keeps it too",
                3,
                prefix.keepFor(List.of(1, 2, 3, 4, 5), COMPLETE, RECURRENT, 1));
    }

    @Test
    public void anIdenticalInputStillLeavesATokenToFeed() {
        // Re-sending the same conversation: everything is cached, but a turn needs a prompt.
        assertEquals(2, retaining(1, 2, 3).keepFor(List.of(1, 2, 3), COMPLETE, REWINDS, 1));
        assertEquals(
                "a family that cannot rewind starts over instead",
                0,
                retaining(1, 2, 3).keepFor(List.of(1, 2, 3), COMPLETE, RECURRENT, 1));
    }

    @Test
    public void aLoopThatFeedsASeedIsLeftTwoTokens() {
        EncodedPrefix prefix = retaining(1, 2, 3);
        // The seed-feeding loops take the turn's first token as their seed and need a prompt
        // after it.
        assertEquals(3, prefix.keepFor(List.of(1, 2, 3, 4, 5), COMPLETE, REWINDS, 2));
        assertEquals(
                "one new token is not enough: keep one fewer",
                2,
                prefix.keepFor(List.of(1, 2, 3, 4), COMPLETE, REWINDS, 2));
        assertEquals(0, prefix.keepFor(List.of(1, 2, 3, 4), COMPLETE, RECURRENT, 2));
    }

    @Test
    public void generatedTokensJoinTheRetainedPrefix() {
        EncodedPrefix prefix = retaining(1, 2); // prompt
        prefix.append(List.of(3, 4)); // what the model produced
        assertEquals(4, prefix.keepFor(List.of(1, 2, 3, 4, 5), COMPLETE, REWINDS, 1));
    }

    @Test
    public void divergenceKeepsTheLongestCommonPrefix() {
        EncodedPrefix prefix = retaining(1, 2, 3, 4);
        assertEquals(1, prefix.keepFor(List.of(1, 9, 3, 4, 5), COMPLETE, REWINDS, 1));
        assertEquals(
                "divergence at the very end keeps everything before it",
                3,
                prefix.keepFor(List.of(1, 2, 3, 9, 5), COMPLETE, REWINDS, 1));
    }

    @Test
    public void divergenceAtTheFirstTokenStartsOver() {
        // A tool specification changes the encoded system content, so the input can diverge from
        // its first tokens while the message list looks untouched.
        assertEquals(0, retaining(1, 2, 3).keepFor(List.of(9, 2, 3, 4), COMPLETE, REWINDS, 1));
    }

    @Test
    public void aFamilyThatCannotRewindStartsOverOnDivergence() {
        EncodedPrefix prefix = retaining(1, 2, 3, 4);
        assertEquals(0, prefix.keepFor(List.of(1, 2, 3, 9, 5), COMPLETE, RECURRENT, 1));
        assertEquals(0, prefix.keepFor(List.of(1, 2), COMPLETE, RECURRENT, 1));
        assertEquals(0, prefix.keepFor(List.of(1, 2, 3, 4, 5), CUT, RECURRENT, 1));
    }

    @Test
    public void anInputShorterThanTheRetainedPrefixRewindsAndLeavesATokenToFeed() {
        EncodedPrefix prefix = retaining(1, 2, 3, 4, 5);
        // A caller that dropped the last turn: everything it sends is cached, but the session
        // still has to feed a token to start generating from.
        assertEquals(2, prefix.keepFor(List.of(1, 2, 3), COMPLETE, REWINDS, 1));
        assertEquals(0, prefix.keepFor(List.of(1), COMPLETE, REWINDS, 1));
    }

    @Test
    public void aCutTurnNeverKeepsItsUnconsumedLastToken() {
        EncodedPrefix prefix = retaining(1, 2, 3, 4);
        // The turn ended on maxNewTokens, a stop sequence or a cancellation: token 4 was sampled
        // but never fed, so the cache does not hold it even when the input repeats it.
        assertEquals(3, prefix.keepFor(List.of(1, 2, 3, 4, 5), CUT, REWINDS, 1));
        assertEquals(
                "a caller that replays the cut answer differently diverges earlier",
                2,
                prefix.keepFor(List.of(1, 2, 7, 8), CUT, REWINDS, 1));
    }

    @Test
    public void commonPrefixLengthStopsAtTheFirstDifferenceOrTheShorterInput() {
        EncodedPrefix prefix = retaining(1, 2, 3);
        assertEquals(3, prefix.commonPrefixLength(List.of(1, 2, 3, 4)));
        assertEquals(2, prefix.commonPrefixLength(List.of(1, 2)));
        assertEquals(1, prefix.commonPrefixLength(List.of(1, 9, 3)));
        assertEquals(0, prefix.commonPrefixLength(List.of()));
    }

    @Test
    public void truncationForgetsTheRewoundTokens() {
        EncodedPrefix prefix = retaining(1, 2, 3, 4);
        prefix.truncate(2);
        assertEquals(List.of(1, 2), prefix.tokens());
        assertEquals(2, prefix.keepFor(List.of(1, 2, 3, 4), COMPLETE, REWINDS, 1));
    }

    @Test
    public void clearingDropsEverything() {
        EncodedPrefix prefix = retaining(1, 2);
        prefix.clear();
        assertEquals(0, prefix.size());
        assertEquals(0, prefix.keepFor(List.of(1, 2, 3), COMPLETE, REWINDS, 1));
    }
}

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

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertThrows;

import java.util.Arrays;
import org.junit.Test;

public class NgramDrafterTest {

    private static int[] propose(NgramDrafter drafter, int[] history, int maxTokens) {
        int[] out = new int[maxTokens];
        int n = drafter.propose(history, history.length, maxTokens, out);
        return Arrays.copyOf(out, n);
    }

    @Test
    public void proposesWhatFollowedTheLastEarlierOccurrence() {
        // a b c d a b -> suffix "a b" last seen at 0, followed by c d a b.
        int[] history = {1, 2, 3, 4, 1, 2};
        assertArrayEquals(new int[] {3, 4, 1, 2}, propose(new NgramDrafter(1, 2), history, 4));
        assertArrayEquals(new int[] {3, 4}, propose(new NgramDrafter(1, 2), history, 2));
    }

    @Test
    public void theMostRecentOccurrenceWins() {
        // "7" occurs at 0 (followed by 8) and at 3 (followed by 9).
        int[] history = {7, 8, 5, 7, 9, 5, 7};
        assertArrayEquals(new int[] {9, 5}, propose(new NgramDrafter(1, 1), history, 2));
    }

    @Test
    public void longerNgramsAreTriedFirst() {
        // Suffix "2 7": the 2-gram matches at 1 (followed by 4); the 1-gram "7" would match at 5
        // (followed by 6) first.
        int[] history = {1, 2, 7, 4, 3, 7, 6, 2, 7};
        assertArrayEquals(new int[] {4}, propose(new NgramDrafter(1, 2), history, 1));
        assertArrayEquals(new int[] {6}, propose(new NgramDrafter(1, 1), history, 1));
    }

    @Test
    public void nothingIsProposedWithoutAMatch() {
        assertEquals(0, propose(new NgramDrafter(1, 3), new int[] {1, 2, 3, 4}, 4).length);
        assertEquals(0, propose(new NgramDrafter(2, 3), new int[] {1, 2, 3, 1}, 4).length);
        assertEquals(0, propose(new NgramDrafter(1, 3), new int[] {5}, 4).length);
        assertEquals(0, propose(new NgramDrafter(1, 3), new int[] {5, 5}, 0).length);
    }

    @Test
    public void aMatchMayRunIntoTheSuffixItself() {
        // 5 5 5: the 1-gram "5" last occurred at 1, followed only by the final 5.
        assertArrayEquals(new int[] {5}, propose(new NgramDrafter(1, 1), new int[] {5, 5, 5}, 4));
        // 1 2 1 2 1: the 2-gram "2 1" occurred at 1, followed by 2 1.
        assertArrayEquals(
                new int[] {2, 1}, propose(new NgramDrafter(2, 2), new int[] {1, 2, 1, 2, 1}, 4));
    }

    @Test
    public void rejectsAnEmptyRange() {
        assertThrows(IllegalArgumentException.class, () -> new NgramDrafter(0, 2));
        assertThrows(IllegalArgumentException.class, () -> new NgramDrafter(3, 2));
    }
}

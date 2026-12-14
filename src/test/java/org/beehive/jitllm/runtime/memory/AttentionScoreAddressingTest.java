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
package org.beehive.jitllm.runtime.memory;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import org.junit.Test;

/**
 * How long a context one batched-prefill score array holds. Qwen3.8-27B with a 512-token prefill
 * chunk failed with a bare "ArithmeticException: integer overflow" asked for its 262,144-token
 * window.
 */
public class AttentionScoreAddressingTest {

    /** Qwen3.8-27B: 24 heads × a 512-token chunk = 12,288 query rows. */
    private static final int QWEN38_ROWS = 512 * 24;

    @Test
    public void qwen38FitsTheReviewersContext() {
        assertEquals(805_306_368, AttentionScoreAddressing.elements(QWEN38_ROWS, 65_536, 65_536));
    }

    @Test
    public void qwen38StopsShortOfItsWindow() {
        int largest = AttentionScoreAddressing.largestContext(QWEN38_ROWS);
        assertEquals(174_720, largest);
        assertEquals(0, largest % 128);
        assertTrue((long) QWEN38_ROWS * largest <= KeyValueAddressing.MAX_ARRAY_ELEMENTS);
        assertTrue((long) QWEN38_ROWS * (largest + 128) > KeyValueAddressing.MAX_ARRAY_ELEMENTS);
    }

    /** The refusal is coded and names a context that fits, not the product that overflowed. */
    @Test
    public void refusalNamesTheLongestContextThatFits() {
        IllegalArgumentException refused =
                assertThrows(
                        IllegalArgumentException.class,
                        () -> AttentionScoreAddressing.elements(QWEN38_ROWS, 262_144, 262_144));
        assertTrue(refused.getMessage(), refused.getMessage().startsWith("[GPUL-MEM-004]"));
        assertTrue(refused.getMessage(), refused.getMessage().contains("262144 tokens"));
        assertTrue(refused.getMessage(), refused.getMessage().contains("--ctx-size 174720"));
    }

    /**
     * An int product of these wrapped to a small positive size: an array too short, not a crash.
     */
    @Test
    public void productsPastIntAreRefusedNotWrapped() {
        int rows = 128 * 64;
        int keys = 524_288 + 128;
        assertTrue(rows * keys > 0);
        assertThrows(
                IllegalArgumentException.class,
                () -> AttentionScoreAddressing.elements(rows, keys, keys));
    }
}

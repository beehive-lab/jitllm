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
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import org.junit.Test;

/**
 * How long a context one key/value array holds, with the shapes of real models: the server crashed
 * with "Invalid number of elements (-536870912)" loading Llama-3.2-3B at its full window.
 */
public class KeyValueAddressingTest {

    private static final int BLOCK = 16;

    /** Llama-3.2-1B: 16 key/value layers × 8 heads × 64 = 512 values per token. */
    @Test
    public void llama1bHoldsItsWholeWindow() {
        int largest = KeyValueAddressing.largestPrivateContext(16, 512, BLOCK);
        assertEquals(262_128, largest);
        assertTrue(largest >= 131_072);
        assertTrue(
                KeyValueAddressing.privateElements(131_072, 16, 512, BLOCK)
                        <= KeyValueAddressing.MAX_ARRAY_ELEMENTS);
    }

    /** Llama-3.2-3B: 28 layers × 1024. Its 131,072-token window is 3.76e9 elements per array. */
    @Test
    public void llama3bStopsShortOfItsWindow() {
        assertEquals(3_758_096_384L, KeyValueAddressing.privateElements(131_072, 28, 1024, BLOCK));
        int largest = KeyValueAddressing.largestPrivateContext(28, 1024, BLOCK);
        assertEquals(74_896, largest);
        assertTrue(
                KeyValueAddressing.privateElements(largest, 28, 1024, BLOCK)
                        <= KeyValueAddressing.MAX_ARRAY_ELEMENTS);
        assertTrue(
                KeyValueAddressing.privateElements(largest + 1, 28, 1024, BLOCK)
                        > KeyValueAddressing.MAX_ARRAY_ELEMENTS);
    }

    /** Partial blocks count whole: the cache is allocated in blocks. */
    @Test
    public void contextsRoundUpToWholeBlocks() {
        assertEquals(
                KeyValueAddressing.privateElements(32, 2, 4, BLOCK),
                KeyValueAddressing.privateElements(17, 2, 4, BLOCK));
    }

    /**
     * Continuous batching keeps all slots in one array plus a scratch block: 4 slots of Llama-1B
     * hold 65,520 tokens each, which is why the stress matrix's cb-4 at 131,072 could not start.
     */
    @Test
    public void pooledSlotsShareOneArray() {
        int perSlot = KeyValueAddressing.largestPooledContext(16, 512, BLOCK, 4);
        assertEquals(65_520, perSlot);
        long elements = ((long) 4 * (perSlot / BLOCK) + 1) * 16 * BLOCK * 512;
        assertTrue(elements <= KeyValueAddressing.MAX_ARRAY_ELEMENTS);
        assertFalse(perSlot >= 131_072);
    }

    @Test
    public void theRefusalIsCodedAndNamesTheLargest() {
        String message = KeyValueAddressing.tooLongMessage(131_072, 74_896);
        assertTrue(message, message.startsWith("[GPUL-MEM-004] "));
        assertTrue(message, message.contains("74896") && message.contains("131072"));
    }
}

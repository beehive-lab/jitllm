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
package org.beehive.jitllm.backend.tornado.batch;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertThrows;

import org.beehive.jitllm.runtime.batch.BatchSlots;
import org.beehive.jitllm.runtime.batch.SlotSampling;
import org.junit.Test;

/** The per-slot layout the device sampler reads; inactive slots are written greedy. */
public class BatchSamplingParamsTest {

    @Test
    public void stagesEachSlotInTheKernelLayout() {
        BatchSamplingParams params = new BatchSamplingParams(3);
        SlotSampling sampled = new SlotSampling(0.7f, 40, 0.9f, 0.05f, 0x1_0000_0002L, 5);
        params.stage(
                new BatchSlots(
                        new boolean[] {true, false, true},
                        new int[3],
                        new int[3],
                        new int[] {0, 1, 2},
                        new SlotSampling[] {sampled, sampled, SlotSampling.GREEDY}));
        assertEquals(0.7f, params.floats().get(0), 0f);
        assertEquals(0.9f, params.floats().get(1), 0f);
        assertEquals(0.05f, params.floats().get(2), 0f);
        assertEquals(40, params.ints().get(0));
        assertEquals(2, params.ints().get(1));
        assertEquals(1, params.ints().get(2));
        assertEquals(5, params.ints().get(3));
        assertEquals("inactive slot 1 is greedy", 0f, params.floats().get(4), 0f);
        assertEquals("greedy slot 2", 0f, params.floats().get(8), 0f);
    }

    @Test
    public void refusesAnotherWidth() {
        BatchSamplingParams params = new BatchSamplingParams(2);
        assertThrows(
                IllegalArgumentException.class,
                () ->
                        params.stage(
                                new BatchSlots(
                                        new boolean[3], new int[3], new int[3], new int[3])));
    }
}

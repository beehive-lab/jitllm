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
package org.beehive.jitllm.backend.tornado.layers;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import org.beehive.jitllm.model.qwen35moe.Qwen35Experts;
import org.junit.Test;

/**
 * The batched expert path's split partial sums fit the arrays the workspace allocates for every
 * prefill family of a plan, so no family has to replace an array its twin's graphs already hold.
 *
 * <p>Example: on a device of 46 multiprocessors, Qwen4 35B-A3B's router splits in five at a narrow
 * 128-row chunk and not at all at the plan's 512 rows, so the narrow family needs 640 rows of
 * logits where the plan's width alone would allocate 512.
 */
public class Qwen35MoeBatchWorkspaceSizingTest {

    /** Qwen4 35B-A3B: 256 experts, 8 used, 512 wide, a 512-wide shared expert, a 2,048 model. */
    private static final Qwen35Experts QWEN4 = new Qwen35Experts(256, 8, 512, 512);

    private static final int DIM = 2048;
    private static final int PLAN = 512;
    private static final int NARROW = 128;

    /** An RTX 5090, an A100-class part, and two smaller devices. */
    private static final int[] SMS = {170, 84, 46, 28};

    @Test
    public void everyFamilyWidthFitsTheRouterLogits() {
        for (int sms : SMS) {
            int allocated = Qwen35MoeBatchFeedForward.routerLogitsElements(QWEN4, DIM, PLAN, sms);
            for (int rows = 64; rows <= PLAN; rows += 64) {
                int needed =
                        Qwen35MoeBatchFeedForward.routerSplits(QWEN4, DIM, rows, sms)
                                * rows
                                * QWEN4.count();
                assertTrue(
                        sms + " SMs, " + rows + " rows: " + needed + " > " + allocated,
                        needed <= allocated);
            }
        }
    }

    @Test
    public void everyFamilyWidthFitsTheSharedPartials() {
        for (int sms : SMS) {
            int allocated =
                    Qwen35MoeBatchFeedForward.sharedPartialsElements(
                            QWEN4, DIM, PLAN, PLAN * QWEN4.sharedHiddenDim(), sms);
            for (int rows = 64; rows <= PLAN; rows += 64) {
                int needed =
                        Qwen35MoeBatchFeedForward.sharedSplits(QWEN4, DIM, rows, sms)
                                * rows
                                * QWEN4.sharedHiddenDim();
                assertTrue(
                        sms + " SMs, " + rows + " rows: " + needed + " > " + allocated,
                        needed <= allocated);
            }
        }
    }

    /** The case a primary-first sizing missed: the narrow family splits more than the plan's. */
    @Test
    public void aNarrowFamilyThatSplitsMoreThanThePlanStillFits() {
        int sms = 46;
        assertEquals(1, Qwen35MoeBatchFeedForward.routerSplits(QWEN4, DIM, PLAN, sms));
        assertEquals(5, Qwen35MoeBatchFeedForward.routerSplits(QWEN4, DIM, NARROW, sms));
        int allocated = Qwen35MoeBatchFeedForward.routerLogitsElements(QWEN4, DIM, PLAN, sms);
        assertTrue(allocated >= 5 * NARROW * QWEN4.count());
        assertTrue(allocated > PLAN * QWEN4.count());
    }

    /** Without a device count nothing splits, and the arrays are the plan's own width. */
    @Test
    public void anUnknownDeviceAllocatesThePlanWidth() {
        assertEquals(
                PLAN * QWEN4.count(),
                Qwen35MoeBatchFeedForward.routerLogitsElements(QWEN4, DIM, PLAN, 0));
        assertEquals(
                PLAN * QWEN4.sharedHiddenDim(),
                Qwen35MoeBatchFeedForward.sharedPartialsElements(
                        QWEN4, DIM, PLAN, PLAN * QWEN4.sharedHiddenDim(), 0));
    }
}

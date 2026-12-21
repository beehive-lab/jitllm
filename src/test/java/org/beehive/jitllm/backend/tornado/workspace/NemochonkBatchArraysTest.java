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
package org.beehive.jitllm.backend.tornado.workspace;

import static org.junit.Assert.assertEquals;

import org.beehive.jitllm.model.nemochonk.NemochonkConfiguration;
import org.beehive.jitllm.model.nemochonk.NemochonkConfiguration.FeedForward;
import org.beehive.jitllm.model.nemochonk.NemochonkConfiguration.Mixer;
import org.junit.Test;
import uk.ac.manchester.tornado.api.types.arrays.TornadoNativeArray;

/**
 * The memory the {@code nemochonk} configuration predicts for a batched prefill chunk is what the
 * chunk's arrays allocate, and the plan holds the weights once.
 *
 * <p>Both predictions decide whether batched prefill is the default: the preflight refuses a policy
 * it predicts will not fit, and the run then falls back to one prompt token at a time without a
 * word.
 */
public class NemochonkBatchArraysTest {

    /** Mistral 5 Nano's widths; the number of blocks does not enter the chunk's arrays. */
    private static NemochonkConfiguration nano() {
        return new NemochonkConfiguration(
                "FP16",
                3072,
                new Mixer[] {Mixer.DELTA_PRODUCT, Mixer.ATTENTION},
                new FeedForward[] {FeedForward.DENSE, FeedForward.EXPERTS},
                16,
                256,
                12288,
                512,
                10,
                4096,
                768,
                2.5f,
                true,
                24,
                128,
                64,
                4,
                3,
                -5f,
                3,
                16f,
                2048,
                131072,
                262144,
                2048,
                1e-5f);
    }

    private static long allocated(NemochonkBatchArrays arrays) {
        long bytes = 0;
        for (Object array : arrays.all()) {
            bytes += ((TornadoNativeArray) array).getNumBytesOfSegment();
        }
        return bytes;
    }

    @Test
    public void theChunkWorkspaceIsPredictedExactlyAtEveryPaddedWidth() {
        NemochonkConfiguration c = nano();
        for (int width : new int[] {2, 7, 128, 129, 512}) {
            assertEquals(
                    "width " + width,
                    allocated(NemochonkBatchArrays.forChunk(c, width)),
                    c.additionalBatchWorkspaceBytes(width));
        }
    }

    @Test
    public void aSingleTokenPlanAllocatesNoChunkWorkspace() {
        assertEquals(0L, nano().additionalBatchWorkspaceBytes(1));
    }

    @Test
    public void theDecodeGraphsTakeTheWeightsThePrefillGraphUploaded() {
        assertEquals(1, nano().weightBindingFamilies(2));
    }
}

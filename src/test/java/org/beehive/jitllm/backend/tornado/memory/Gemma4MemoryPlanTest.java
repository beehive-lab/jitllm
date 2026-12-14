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
package org.beehive.jitllm.backend.tornado.memory;

import static org.junit.Assert.assertEquals;

import java.util.Optional;
import org.beehive.jitllm.model.Configuration;
import org.beehive.jitllm.model.gemma4.Gemma4Configuration;
import org.beehive.jitllm.model.llama.LlamaConfiguration;
import org.beehive.jitllm.runtime.backend.BackendId;
import org.beehive.jitllm.runtime.backend.Device;
import org.beehive.jitllm.runtime.backend.DeviceCapabilities;
import org.beehive.jitllm.runtime.backend.DeviceId;
import org.beehive.jitllm.runtime.memory.BufferClass;
import org.beehive.jitllm.runtime.memory.KeyValueReservation;
import org.beehive.jitllm.runtime.memory.MemoryComponent;
import org.beehive.jitllm.runtime.memory.MemoryPlan;
import org.beehive.jitllm.runtime.memory.WeightFootprint;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.junit.Test;

/**
 * The memory prediction for a family whose layers differ in shape. Gemma 4's {@code kvDim()},
 * {@code hiddenDim()} and {@code headSize()} refuse to answer, and the prediction used to call
 * them, so it threw; the preflight then treated the model as fitting any budget and the server
 * chose the longest context the cache could address (119,808 tokens for E2B), which ran the host
 * out of direct memory.
 */
public class Gemma4MemoryPlanTest {

    private static final int CONTEXT = 4096;

    /**
     * Four layers, two of which own a cache: layer 0 sliding-window (2 heads x 4) and layer 1 full
     * attention (2 heads x 6); layers 2 and 3 reuse them.
     */
    private static final Gemma4Configuration GEMMA4 =
            new Gemma4Configuration(
                    "Q8_0",
                    32,
                    4,
                    4,
                    2,
                    4,
                    6,
                    new int[] {24, 24, 48, 48},
                    new boolean[] {true, false, true, false},
                    3,
                    2,
                    8,
                    20,
                    CONTEXT,
                    CONTEXT,
                    1e-5f,
                    10000f,
                    10000f,
                    5.0f);

    private static final LlamaConfiguration LLAMA_1B =
            new LlamaConfiguration("Q4_0", 2048, 8192, 16, 32, 8, 128256, CONTEXT, 1e-5f, 500000f);

    private static final WeightFootprint FOOTPRINT =
            new WeightFootprint(600L << 20, 16 * 9, 280L << 20, 3);

    private static final Device CUDA =
            new Device() {
                @Override
                public DeviceId id() {
                    return DeviceId.of(BackendId.CUDA, "0");
                }

                @Override
                public DeviceCapabilities capabilities() {
                    return DeviceCapabilities.of();
                }

                @Override
                public String displayName() {
                    return "test device";
                }
            };

    private static final KeyValueReservation ONE_SESSION =
            new KeyValueReservation(1, false, KeyValueReservation.BLOCK_SIZE_TOKENS, false);

    private static MemoryPlan predict(Configuration config) {
        return TornadoMemoryModel.predict(
                FOOTPRINT,
                config,
                ExecutionPolicy.builder().build(),
                CUDA,
                0,
                ONE_SESSION,
                Optional.empty(),
                0);
    }

    private static long keyValueBytes(MemoryPlan plan) {
        return plan.components().stream()
                .filter(c -> c.bufferClass() == BufferClass.KV_CACHE)
                .mapToLong(MemoryComponent::logicalBytes)
                .sum();
    }

    @Test
    public void gemma4StatesTheSizesOfItsWidestAndCacheOwningLayers() {
        // Layer 0 stores 2 x 4 per position, layer 1 stores 2 x 6; layers 2 and 3 add nothing.
        assertEquals(8 + 12, GEMMA4.keyValueElementsPerPosition());
        assertEquals(12, GEMMA4.keyValueAddressingWidth());
        assertEquals(48, GEMMA4.widestFeedForwardLength());
        assertEquals(6, GEMMA4.widestHeadSize());
        assertEquals(4 * 6, GEMMA4.queryWidth());
    }

    @Test
    public void gemma4IsPredictedWithItsOwnCacheSize() {
        MemoryPlan plan = predict(GEMMA4);

        long positions = ONE_SESSION.elementsPerArray(CONTEXT, 1, 1);
        assertEquals(positions * 20 * 2 * Float.BYTES, keyValueBytes(plan));
    }

    @Test
    public void aFamilyWithOneLayerShapePredictsWhatItDidBefore() {
        // The defaults are the expressions the prediction used to inline.
        assertEquals(16L * 512, LLAMA_1B.keyValueElementsPerPosition());
        assertEquals(8192, LLAMA_1B.widestFeedForwardLength());
        assertEquals(64, LLAMA_1B.widestHeadSize());
        assertEquals(2048, LLAMA_1B.queryWidth());

        long elements = ONE_SESSION.elementsPerArray(CONTEXT, 16, 512);
        assertEquals(elements * 2 * Float.BYTES, keyValueBytes(predict(LLAMA_1B)));
    }
}

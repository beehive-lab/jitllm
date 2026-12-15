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
import org.beehive.jitllm.model.kimilinear.KimiLinearConfiguration;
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
 * The memory prediction for {@code kimi-linear} batched prefill. Its decode layers take the weights
 * the prefill graph binds, so batched prefill must not charge a second copy of them: counting it
 * predicted 96.75 GiB for Kimi-Linear-48B-A3B Q8_0, which peaks at 51,075 MiB, and the default then
 * fell back to single-token prefill.
 */
public class KimiLinearMemoryPlanTest {

    private static final int CONTEXT = 4096;

    /** Four layers: three KDA, one MLA; the first dense, the rest mixtures of experts. */
    private static final KimiLinearConfiguration KIMI =
            new KimiLinearConfiguration(
                    "Q8_0",
                    32,
                    64,
                    4,
                    new int[] {
                        KimiLinearConfiguration.KDA,
                        KimiLinearConfiguration.KDA,
                        KimiLinearConfiguration.KDA,
                        KimiLinearConfiguration.MLA
                    },
                    1,
                    2,
                    8,
                    4,
                    2,
                    16,
                    8,
                    4,
                    8,
                    4,
                    2,
                    16,
                    1,
                    1.0f,
                    true,
                    100,
                    CONTEXT,
                    CONTEXT,
                    1e-5f);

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

    private static MemoryPlan predict(ExecutionPolicy policy) {
        return TornadoMemoryModel.predict(
                FOOTPRINT, KIMI, policy, CUDA, 0, ONE_SESSION, Optional.empty(), 0);
    }

    private static long perLayerWeightBytes(MemoryPlan plan) {
        return plan.components().stream()
                .filter(c -> c.bufferClass() == BufferClass.WEIGHTS_PER_LAYER)
                .mapToLong(MemoryComponent::predictedBytes)
                .sum();
    }

    @Test
    public void batchedPrefillBindsTheWeightsOnce() {
        assertEquals(1, KIMI.weightBindingFamilies(2));
    }

    @Test
    public void batchedPrefillIsNotChargedASecondCopyOfTheWeights() {
        ExecutionPolicy batched =
                ExecutionPolicy.builder()
                        .phaseStrategy(ExecutionPolicy.PhaseStrategy.PREFILL_DECODE)
                        .prefillBatchSize(512)
                        .build();
        long single = perLayerWeightBytes(predict(ExecutionPolicy.builder().build()));
        assertEquals(single, perLayerWeightBytes(predict(batched)));
    }
}

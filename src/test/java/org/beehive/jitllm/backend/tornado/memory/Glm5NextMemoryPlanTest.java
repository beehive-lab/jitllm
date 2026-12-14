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

import org.beehive.jitllm.model.glm5next.Glm5NextConfiguration;
import org.junit.Test;

/**
 * The memory prediction for {@code glm5-next} batched prefill. Its decode layers take every weight
 * from the prefill graph, so batched prefill must not charge a second copy: counting it predicted
 * 17.86 GiB for a four-layer GLM-5.3 Q8_0 that peaks at 10,639 MiB.
 */
public class Glm5NextMemoryPlanTest {

    /** Two layers: one KDA with a dense feed-forward, one sparse attention with experts. */
    private static final Glm5NextConfiguration GLM =
            new Glm5NextConfiguration(
                    "Q8_0",
                    32,
                    64,
                    2,
                    0,
                    new int[] {Glm5NextConfiguration.KDA, Glm5NextConfiguration.SPARSE_ATTENTION},
                    new int[] {Glm5NextConfiguration.DENSE_FFN, Glm5NextConfiguration.MOE_FFN},
                    100,
                    4096,
                    4096,
                    1e-5f,
                    1,
                    1,
                    1e-6f,
                    1.0f,
                    2,
                    8,
                    4,
                    0f,
                    2,
                    16,
                    16,
                    8,
                    8,
                    2,
                    8,
                    4,
                    4,
                    false,
                    4,
                    2,
                    16,
                    1,
                    4,
                    1.0f,
                    true,
                    0f);

    @Test
    public void batchedPrefillBindsTheWeightsOnce() {
        assertEquals(1, GLM.weightBindingFamilies(2));
    }
}

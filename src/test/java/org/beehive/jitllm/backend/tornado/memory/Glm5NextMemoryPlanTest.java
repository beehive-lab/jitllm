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
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import org.beehive.jitllm.model.glm5next.Glm5NextConfiguration;
import org.junit.Test;

/**
 * The memory prediction for {@code glm5-next} batched prefill. Its decode layers take every weight
 * from the prefill graph, so batched prefill must not charge a second copy: counting it predicted
 * 17.86 GiB for a four-layer GLM-5.3 Q8_0 that peaks at 10,639 MiB. It must charge the FP16
 * attention weights the tensor-core sparse attention decodes for itself.
 */
public class Glm5NextMemoryPlanTest {

    /** Two layers: one KDA with a dense feed-forward, one sparse attention with experts. */
    private static final Glm5NextConfiguration GLM = glm(16, 8, 8);

    /** The same, with widths the tensor-core sparse attention takes. */
    private static final Glm5NextConfiguration GLM_TENSOR_CORE = glm(128, 16, 128);

    private static Glm5NextConfiguration glm(int kvLoraRank, int keyHeadDim, int valueHeadDim) {
        return new Glm5NextConfiguration(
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
                kvLoraRank,
                keyHeadDim,
                valueHeadDim,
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
    }

    @Test
    public void batchedPrefillBindsTheWeightsOnce() {
        assertEquals(1, GLM.weightBindingFamilies(2));
    }

    @Test
    public void tensorCoreAttentionChargesItsFp16AttentionWeights() {
        // one sparse layer, two heads: k_b is 128 x 16 and v_b 128 x 128 per head, two bytes each
        assertTrue(GLM_TENSOR_CORE.tensorCoreAttention());
        assertEquals(2L * 128 * (16 + 128) * 2, GLM_TENSOR_CORE.additionalBatchWorkspaceBytes(512));
        assertEquals(0L, GLM_TENSOR_CORE.additionalBatchWorkspaceBytes(0));
    }

    @Test
    public void withoutTensorCoreAttentionThereAreNoFp16Copies() {
        assertFalse(GLM.tensorCoreAttention());
        assertEquals(0L, GLM.additionalBatchWorkspaceBytes(512));
    }
}

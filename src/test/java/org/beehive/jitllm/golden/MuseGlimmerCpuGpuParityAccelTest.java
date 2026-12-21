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
package org.beehive.jitllm.golden;

import org.beehive.jitllm.golden.GoldenFixture.Fixture;
import org.junit.Test;

/** Muse Glimmer's logits against the CPU reference. See {@link CpuGpuParity}. */
public class MuseGlimmerCpuGpuParityAccelTest extends CpuGpuParity {

    // @formatter:off
    /**
     * For Q4_K projections that take a block-quantized eight-bit activation, over 52 layers.
     *
     * <p>Measured on CUDA, teacher-forced over 63 rows, single-token and with a batched prefill of
     * 32: elementwise 6.05% and 5.16%, largest absolute difference 0.048 of the reference RMS in
     * both, relative L2 0.0188 and 0.0092, cosine deficit 7.6e-5 and 4.1e-5, argmax 0/63 in both.
     * The limits are about twice the larger of each; {@code decisionGap} is every other family's.
     */
    // @formatter:on
    private static final Bounds PACKED = new Bounds(1.7e-4, 1e-2, 0.1, 0.04, 0.99985, 0.12, 0.5);

    @Test
    public void muse_glimmer_1_5_30b_cpuGpuParity() throws Exception {
        assertParity(Fixture.MUSE_GLIMMER_1_5_30B_Q4_K, PACKED);
    }

    @Test
    public void muse_glimmer_1_5_30b_batchedParity() throws Exception {
        assertParityBatched(Fixture.MUSE_GLIMMER_1_5_30B_Q4_K, PACKED, 32);
    }
}

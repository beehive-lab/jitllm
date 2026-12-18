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

import org.junit.Test;

/**
 * FP16 against FP32 key/value cache on the GPU for {@code nemochonk}, batched prefill then decode;
 * see {@link GpuFp16KvPrecision}. One mode per class: the surefire fork is per class, and the
 * model's weights take most of an 80 GB device.
 *
 * <p>Wider bounds than single-token decode: the batched prefill feeds its projections FP16
 * activations, which turn a small change anywhere into a larger one in the logits. With the FP32
 * cache, each decode row after a 298-token batched prefill lands within relative L2 0.04 of the
 * CPU, against 0.0004 after single-token prefill. The two runs compared here each carry that
 * spread, so they can sit up to about 0.08 apart while the cache itself adds little. On an A100,
 * kernels that compute the same sums but round them differently move this comparison between cosine
 * 0.99935 / relative L2 0.036 and 0.99893 / 0.060, with top-1 agreement 100% throughout.
 */
public class GpuFp16KvNemochonkBatchedAccelTest {

    private static final double MIN_COSINE = 0.995;
    private static final double MAX_RELATIVE_L2 = 0.1;

    @Test
    public void batchedPrefill() throws Exception {
        GpuFp16KvPrecision.check(
                NemochonkCpuGpuParityAccelTest.model(),
                GpuFp16KvPrecision.Mode.BATCHED,
                MIN_COSINE,
                MAX_RELATIVE_L2);
    }
}

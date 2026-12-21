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

import static org.junit.Assert.assertTrue;
import static org.junit.Assume.assumeTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import org.beehive.jitllm.auxiliary.RunMetrics;
import org.junit.ClassRule;
import org.junit.Test;

/**
 * Mistral 5 Nano's ({@code nemochonk}) logits on CUDA against the CPU reference with the prompt
 * ingested through the batched prefill graph, then decoded one token at a time.
 *
 * <p>A width of seven: the prompt becomes several whole chunks and a partial final one, so the
 * compared decode rows depend on every chunk boundary the prefill crossed: the positions each row
 * believes it is at, what the key/value cache holds, and the convolution windows and delta-rule
 * state each chunk hands the next.
 *
 * <p>Its own measured envelope, {@link CpuGpuParity#NEMOCHONK_BATCHED}: the prompt rows go through
 * FP16-operand GEMMs, which the single-token bounds were never set for.
 *
 * <p>The rows alone cannot show that the prefill ran, since the decode graphs reach the same logits
 * one token at a time; the test also asserts the prefill phase.
 *
 * <p>Its own class, and therefore its own JVM: the device holds about 60 GB of the model, and
 * memory a closed session frees returns to TornadoVM's buffer provider rather than to the driver.
 * The file is located as {@link NemochonkCpuGpuParityAccelTest} locates it.
 */
public class NemochonkBatchedPrefillParityAccelTest extends CpuGpuParity {

    /** The layers keep an FP32 cache unless asked; the reference is captured with one. */
    @ClassRule public static final Fp32KeyValueCache FP32_KEY_VALUE_CACHE = new Fp32KeyValueCache();

    @Test
    public void nemochonkBf16Mxfp4BatchedPrefillParity() throws Exception {
        Path model = NemochonkCpuGpuParityAccelTest.model();
        if (!Files.isRegularFile(model)) {
            System.out.println("[SKIP] environment absent — " + model);
            assumeTrue("environment absent: " + model, false);
        }
        RunMetrics.setHasPrefillPhase(false);
        assertParityBatched(model, "nemochonk BF16+MXFP4, batched prefill", NEMOCHONK_BATCHED, 7);
        // The decode graphs alone produce the same rows token by token, so the comparison passes
        // whether or not the prompt went through the prefill graph: assert that it did.
        assertTrue(
                "the prompt was ingested by the batched prefill, not one token at a time",
                RunMetrics.snapshot().hasPrefillPhase());
    }
}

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

import static org.junit.Assume.assumeTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.ClassRule;
import org.junit.Test;

/**
 * Mistral 5 Nano's ({@code nemochonk}) logits on CUDA against the CPU reference. See {@link
 * CpuGpuParity}.
 *
 * <p>The model is 95B parameters, BF16 with MXFP4 experts, and too large to pin as a fixture: its
 * first part is located by {@code -Djitllm.test.nemochonk}, or under {@code
 * ~/.jitllm/models/nemochonk/}, and an absent file skips by name. The device holds about 60 GB of
 * it, so the run needs {@code -Daccel.device.memory} raised to match.
 */
public class NemochonkCpuGpuParityAccelTest extends CpuGpuParity {

    private static final String FIRST_PART =
            "NemoChonk-Nano-95B-A7B-Preview-BF16-MXFP4-00001-of-00002.gguf";

    /** The layers keep an FP32 cache unless asked; the reference is captured with one. */
    @ClassRule public static final Fp32KeyValueCache FP32_KEY_VALUE_CACHE = new Fp32KeyValueCache();

    static Path model() {
        String stated = System.getProperty("jitllm.test.nemochonk");
        return stated != null
                ? Path.of(stated)
                : Path.of(System.getProperty("user.home"), ".jitllm", "models", "nemochonk")
                        .resolve(FIRST_PART);
    }

    /** The file is BF16; the plan it selects is the FP16 one, so these are the FP16 bounds. */
    @Test
    public void nemochonkBf16Mxfp4CpuGpuParity() throws Exception {
        Path model = model();
        if (!Files.isRegularFile(model)) {
            System.out.println("[SKIP] environment absent — " + model);
            assumeTrue("environment absent: " + model, false);
        }
        assertParity(model, "nemochonk BF16+MXFP4", FP16);
    }
}

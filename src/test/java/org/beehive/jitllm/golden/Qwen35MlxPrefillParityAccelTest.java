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
import org.junit.Test;

/**
 * Qwen3.5-0.8B against the CPU reference with its batched prefill projections on MLX; see {@link
 * MlxPrefillParity}. The attention, the delta rule and the norms stay on the Metal kernels, so the
 * MLX-only tasks checked are the projections' glue.
 *
 * <p>Uses {@code Qwen3.5-0.8B-Q8_0.gguf} and {@code Qwen3.5-0.8B-Q4_0.gguf} under the fixture
 * directory, by name; each skips when its file is absent.
 */
public class Qwen35MlxPrefillParityAccelTest extends MlxPrefillParity {

    /** Compared against references captured with an FP32 key/value cache. */
    @org.junit.ClassRule
    public static final Fp32KeyValueCache FP32_KEY_VALUE_CACHE = new Fp32KeyValueCache();

    @Override
    String[] mlxTasks() {
        return new String[] {".mlx_attn_q_split", ".mlx_ssm_qkv_split", ".mlx_ffn_residual"};
    }

    @Test
    public void q8_0Fp16Copies() throws Exception {
        assertMlxParity(model("Qwen3.5-0.8B-Q8_0.gguf"), "Q8_0", FP16, Weights.FP16_COPIES);
    }

    @Test
    public void q8_0Affine() throws Exception {
        assertMlxParity(model("Qwen3.5-0.8B-Q8_0.gguf"), "Q8_0", FP16, Weights.AFFINE);
    }

    @Test
    public void q4_0Fp16Copies() throws Exception {
        assertMlxParity(model("Qwen3.5-0.8B-Q4_0.gguf"), "Q4_0", FP16, Weights.FP16_COPIES);
    }

    private static Path model(String name) {
        Path file = GoldenFixture.modelsRoot().resolve(name);
        assumeTrue("environment absent: " + file, Files.isRegularFile(file));
        return file;
    }
}

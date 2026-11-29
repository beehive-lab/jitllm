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
 * Llama with 128-wide heads, whose Q8_0 decode attention over the FP16 cache runs split-KV with the
 * lane-cooperative kernel on Metal as well as NVIDIA. The 1B fixtures have 64-wide heads and never
 * reach that kernel on Metal.
 */
public class GpuFp16KvLlama3BQ8AccelTest {

    @Test
    public void singleToken() throws Exception {
        GpuFp16KvPrecision.check(
                "Llama-3.2-3B-Instruct-Q8_0.gguf", GpuFp16KvPrecision.Mode.SINGLE_TOKEN);
    }

    @Test
    public void batchedPrefill() throws Exception {
        GpuFp16KvPrecision.check(
                "Llama-3.2-3B-Instruct-Q8_0.gguf", GpuFp16KvPrecision.Mode.BATCHED);
    }
}

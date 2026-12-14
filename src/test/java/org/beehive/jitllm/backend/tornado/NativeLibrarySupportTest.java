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
package org.beehive.jitllm.backend.tornado;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import java.util.Optional;
import org.beehive.jitllm.backend.tornado.Fp16KeyValueSupport.Combination;
import org.beehive.jitllm.backend.tornado.plan.ExecutionMode;
import org.beehive.jitllm.runtime.backend.BackendId;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.junit.Test;

/**
 * Where --with-native-libraries has an implementation, as a pure function of the resolved facts.
 */
public class NativeLibrarySupportTest {

    private static Optional<String> check(
            String arch, DataType weights, ExecutionMode mode, BackendId backend, boolean tc) {
        return NativeLibrarySupport.unsupported(
                new Combination(arch, weights, mode, backend, true, tc, true));
    }

    @Test
    public void qwen3F16BatchedPrefillOnTensorCoresIsTheImplementedPath() {
        assertEquals(
                Optional.empty(),
                check(
                        "qwen3",
                        DataType.F16,
                        ExecutionMode.BATCH_PREFILL_DECODE,
                        BackendId.CUDA,
                        true));
    }

    @Test
    public void gemma4QuantizedBatchedPrefillOnTensorCoresIsImplemented() {
        for (DataType weights : new DataType[] {DataType.Q8_0, DataType.Q4_0}) {
            assertEquals(
                    Optional.empty(),
                    check(
                            "gemma4",
                            weights,
                            ExecutionMode.BATCH_PREFILL_DECODE,
                            BackendId.CUDA,
                            true));
        }
        assertTrue(
                check(
                                "gemma4",
                                DataType.F16,
                                ExecutionMode.BATCH_PREFILL_DECODE,
                                BackendId.CUDA,
                                true)
                        .isPresent());
        assertTrue(
                check("gemma4", DataType.Q8_0, ExecutionMode.STANDARD, BackendId.CUDA, true)
                        .isPresent());
    }

    @Test
    public void llamaQ4_0BatchedPrefillOnTensorCoresIsImplemented() {
        assertEquals(
                Optional.empty(),
                check(
                        "llama",
                        DataType.Q4_0,
                        ExecutionMode.BATCH_PREFILL_DECODE,
                        BackendId.CUDA,
                        true));
        assertTrue(
                check(
                                "llama",
                                DataType.Q4_0,
                                ExecutionMode.BATCH_PREFILL_DECODE,
                                BackendId.CUDA,
                                false)
                        .isPresent());
        assertTrue(
                check("llama", DataType.Q4_0, ExecutionMode.STANDARD, BackendId.CUDA, true)
                        .isPresent());
    }

    @Test
    public void qwen35Q8_0BatchedPrefillOnTensorCoresIsImplemented() {
        assertEquals(
                Optional.empty(),
                check(
                        "qwen35",
                        DataType.Q8_0,
                        ExecutionMode.BATCH_PREFILL_DECODE,
                        BackendId.CUDA,
                        true));
        assertTrue(
                check(
                                "qwen35",
                                DataType.Q4_0,
                                ExecutionMode.BATCH_PREFILL_DECODE,
                                BackendId.CUDA,
                                true)
                        .isPresent());
    }

    @Test
    public void decodedWeightProjectionsOnTensorCoresAreImplemented() {
        for (String family : new String[] {"llama", "qwen2", "phi3", "granite", "mistral"}) {
            for (DataType weights : new DataType[] {DataType.Q8_0, DataType.F16}) {
                assertEquals(
                        family + " " + weights,
                        Optional.empty(),
                        check(
                                family,
                                weights,
                                ExecutionMode.BATCH_PREFILL_DECODE,
                                BackendId.CUDA,
                                true));
            }
        }
        // Qwen3 decodes every quantized type it keeps to FP16 for cuBLAS.
        for (DataType weights :
                new DataType[] {
                    DataType.Q8_0,
                    DataType.Q4_0,
                    DataType.Q4_1,
                    DataType.Q4_K,
                    DataType.Q5_K,
                    DataType.Q6_K
                }) {
            assertEquals(
                    weights.toString(),
                    Optional.empty(),
                    check(
                            "qwen3",
                            weights,
                            ExecutionMode.BATCH_PREFILL_DECODE,
                            BackendId.CUDA,
                            true));
        }
    }

    @Test
    public void everythingElseIsRefused() {
        // MLX takes no quantized Qwen3 file but Q8_0 until part 5 (decision 2).
        for (DataType weights :
                new DataType[] {
                    DataType.Q4_0, DataType.Q4_1, DataType.Q4_K, DataType.Q5_K, DataType.Q6_K
                }) {
            assertTrue(
                    weights.toString(),
                    check(
                                    "qwen3",
                                    weights,
                                    ExecutionMode.BATCH_PREFILL_DECODE,
                                    BackendId.METAL,
                                    false)
                            .isPresent());
        }
        assertTrue(
                check(
                                "llama",
                                DataType.F16,
                                ExecutionMode.BATCH_PREFILL_DECODE,
                                BackendId.CUDA,
                                false)
                        .isPresent());
        assertTrue(
                check("qwen3", DataType.F16, ExecutionMode.STANDARD, BackendId.CUDA, true)
                        .isPresent());
        assertTrue(
                check("qwen3", DataType.F16, ExecutionMode.PREFILL_DECODE, BackendId.CUDA, true)
                        .isPresent());
        assertTrue(
                check(
                                "qwen3",
                                DataType.F16,
                                ExecutionMode.BATCH_PREFILL_DECODE,
                                BackendId.CUDA,
                                false)
                        .isPresent());
        assertTrue(
                check(
                                "qwen3",
                                DataType.F16,
                                ExecutionMode.BATCH_PREFILL_DECODE,
                                BackendId.OPENCL,
                                false)
                        .isPresent());
        assertTrue(
                check("phi3", DataType.F16, ExecutionMode.STANDARD, BackendId.CPU, false)
                        .isPresent());
    }

    @Test
    public void qwen3AndLlamaBatchedPrefillIsAdmittedOnHipOtherFamiliesAreNot() {
        assertEquals(
                Optional.empty(),
                check("qwen3", DataType.F16, ExecutionMode.BATCH_PREFILL_DECODE, BackendId.HIP, true));
        assertEquals(
                Optional.empty(),
                check("qwen3", DataType.Q8_0, ExecutionMode.BATCH_PREFILL_DECODE, BackendId.HIP, true));
        assertTrue(
                check("qwen3", DataType.F16, ExecutionMode.BATCH_PREFILL_DECODE, BackendId.HIP, false)
                        .isPresent());
        assertEquals(
                Optional.empty(),
                check("llama", DataType.F16, ExecutionMode.BATCH_PREFILL_DECODE, BackendId.HIP, true));
        assertEquals(
                Optional.empty(),
                check("llama", DataType.Q8_0, ExecutionMode.BATCH_PREFILL_DECODE, BackendId.HIP, true));
        assertTrue(
                check("mistral", DataType.F16, ExecutionMode.BATCH_PREFILL_DECODE, BackendId.HIP, true)
                        .isPresent());
    }

    // ── Metal: each provider declares what its MLX prefill implements ──────────

    @Test
    public void mlxFamiliesAreAdmittedOnMetalForTheWeightsTheirProvidersDeclare() {
        for (String family :
                new String[] {
                    "llama",
                    "mistral",
                    "qwen2",
                    "deepseek-r1-distill-qwen",
                    "qwen3",
                    "phi3",
                    "granite"
                }) {
            for (DataType weights : new DataType[] {DataType.F16, DataType.Q8_0}) {
                assertEquals(
                        family + " " + weights,
                        Optional.empty(),
                        check(
                                family,
                                weights,
                                ExecutionMode.BATCH_PREFILL_DECODE,
                                BackendId.METAL,
                                false));
            }
        }
        assertEquals(
                "gemma4 Q8_0 has an MLX path for its projections",
                Optional.empty(),
                check(
                        "gemma4",
                        DataType.Q8_0,
                        ExecutionMode.BATCH_PREFILL_DECODE,
                        BackendId.METAL,
                        false));
        assertEquals(
                "llama retains Q4_0 and has an MLX path for it",
                Optional.empty(),
                check(
                        "llama",
                        DataType.Q4_0,
                        ExecutionMode.BATCH_PREFILL_DECODE,
                        BackendId.METAL,
                        false));
    }

    @Test
    public void onMetalWhatNoProviderDeclaresIsRefused() {
        // Q4_0 for a family whose provider lists no Q4_0 MLX path, and families with none at all.
        for (String family : new String[] {"qwen3", "qwen2", "phi3", "granite", "mistral"}) {
            Optional<String> reason =
                    check(
                            family,
                            DataType.Q4_0,
                            ExecutionMode.BATCH_PREFILL_DECODE,
                            BackendId.METAL,
                            false);
            assertTrue(family + " Q4_0", reason.isPresent());
            assertTrue(reason.get(), reason.get().contains("on metal"));
        }
        for (DataType weights : new DataType[] {DataType.F16, DataType.Q4_0}) {
            assertTrue(
                    "gemma4 " + weights,
                    check(
                                    "gemma4",
                                    weights,
                                    ExecutionMode.BATCH_PREFILL_DECODE,
                                    BackendId.METAL,
                                    false)
                            .isPresent());
        }
        for (String family : new String[] {"devstral", "qwen35", "qwen2-moe"}) {
            for (DataType weights : new DataType[] {DataType.F16, DataType.Q8_0, DataType.Q4_0}) {
                assertTrue(
                        family + " " + weights,
                        check(
                                        family,
                                        weights,
                                        ExecutionMode.BATCH_PREFILL_DECODE,
                                        BackendId.METAL,
                                        false)
                                .isPresent());
            }
        }
    }

    @Test
    public void onMetalOnlyTheBatchedPrefillRunsOnMlx() {
        for (ExecutionMode mode :
                new ExecutionMode[] {ExecutionMode.STANDARD, ExecutionMode.PREFILL_DECODE}) {
            Optional<String> reason = check("llama", DataType.F16, mode, BackendId.METAL, false);
            assertTrue(mode.toString(), reason.isPresent());
            assertTrue(reason.get(), reason.get().contains("--batch-prefill-size"));
        }
    }

    @Test
    public void theMetalCapabilityIsNotTheCudaOne() {
        // Gemma 4 has a cuBLAS path for Q4_0 and none on MLX; Llama has both.
        assertEquals(
                Optional.empty(),
                check(
                        "gemma4",
                        DataType.Q8_0,
                        ExecutionMode.BATCH_PREFILL_DECODE,
                        BackendId.CUDA,
                        true));
        assertEquals(
                Optional.empty(),
                check(
                        "gemma4",
                        DataType.Q4_0,
                        ExecutionMode.BATCH_PREFILL_DECODE,
                        BackendId.CUDA,
                        true));
        assertTrue(
                check(
                                "gemma4",
                                DataType.Q4_0,
                                ExecutionMode.BATCH_PREFILL_DECODE,
                                BackendId.METAL,
                                false)
                        .isPresent());
        assertEquals(
                java.util.Set.of(DataType.F16, DataType.Q8_0, DataType.Q4_0),
                org.beehive.jitllm.backend.tornado.plan.TornadoPlanRegistry.provider("llama")
                        .orElseThrow()
                        .nativeLibraryWeights(BackendId.METAL));
        assertEquals(
                java.util.Set.of(),
                org.beehive.jitllm.backend.tornado.plan.TornadoPlanRegistry.provider("llama")
                        .orElseThrow()
                        .nativeLibraryWeights(BackendId.OPENCL));
    }

    @Test
    public void theRefusalNamesTheWayOut() {
        String message =
                NativeLibrarySupport.refusal(
                        new Combination(
                                "llama",
                                DataType.F16,
                                ExecutionMode.STANDARD,
                                BackendId.CUDA,
                                true,
                                true,
                                true),
                        "no native-library path");
        assertTrue(message, message.startsWith("[GPUL-CFG-002]"));
        assertTrue(message, message.contains("llama / F16 / STANDARD on cuda"));
        assertTrue(message, message.contains("Drop --with-native-libraries"));
    }
}

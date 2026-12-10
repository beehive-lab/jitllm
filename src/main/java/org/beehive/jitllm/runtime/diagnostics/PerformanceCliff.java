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
package org.beehive.jitllm.runtime.diagnostics;

/**
 * A configuration that runs correctly but much slower than the same model on the same machine would
 * otherwise run, with what to change. Reported once per process, when a session first prepares its
 * plan; see {@link PerformanceCliffs}.
 */
public enum PerformanceCliff {
    JIT_DISABLED(
            "GPUL-PERF-001",
            "the JVM runs without its optimising JIT compiler, so every host loop is interpreted or"
                    + " barely compiled",
            "remove -Xint, -XX:TieredStopAtLevel or -XX:-UseCompiler"),
    VECTOR_API_MISSING(
            "GPUL-PERF-002",
            "the CPU path runs without the Vector API, so its matrix kernels are scalar",
            "add --add-modules jdk.incubator.vector (the jitllm launchers do), or run with --gpu"),
    NATIVE_IMAGE_CPU(
            "GPUL-PERF-003",
            "a native image runs the CPU path without the Vector API, so its kernels are scalar",
            "run on the JVM for CPU inference, or use --gpu"),
    BATCH_PREFILL_OFF(
            "GPUL-PERF-004",
            "the GPU ingests the prompt one token at a time (about 5x slower to the first token at"
                    + " 1,700 prompt tokens on an RTX 4090)",
            "drop --no-batch-prefill / -Djitllm.withPrefillDecode=false"),
    CUDA_GRAPHS_OFF(
            "GPUL-PERF-005",
            "CUDA graphs are off, so every decode step launches its kernels one by one",
            "drop --no-cuda-graphs / -Djitllm.cudaGraphs=false"),
    FP32_KV_FORCED(
            "GPUL-PERF-006",
            "the key/value cache is forced to FP32 where the GPU runs it in FP16: twice the"
                    + " memory and attention bandwidth",
            "drop --fp32-kv-cache / -Djitllm.kvcache.fp32=true, or load with"
                    + " StorageOptions.fp16()"),
    NATIVE_IMAGE_METAL(
            "GPUL-PERF-007",
            "a native image on Metal decodes several times slower than the JVM on the same Mac",
            "run on the JVM with --metal");

    private final String code;
    private final String problem;
    private final String remedy;

    PerformanceCliff(String code, String problem, String remedy) {
        this.code = code;
        this.problem = problem;
        this.remedy = remedy;
    }

    public String code() {
        return code;
    }

    public String problem() {
        return problem;
    }

    public String remedy() {
        return remedy;
    }

    /** The one line a log gets: code, what is slow and why, and what to change. */
    public String message() {
        return "[" + code + "] performance: " + problem + ". To fix: " + remedy + ".";
    }
}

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

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import jdk.jfr.Recording;
import jdk.jfr.consumer.RecordedEvent;
import jdk.jfr.consumer.RecordingFile;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;

/** Each cliff rule, and that a cliff is reported once, to stderr and as a JFR event. */
public class PerformanceCliffsTest {

    /** A GPU plan with nothing explicitly declined, on a JVM with its JIT and the Vector API. */
    private static PerformanceCliffs.Facts gpu(
            String backend, int prefill, boolean graphs, String kv, boolean fp32Asked) {
        return new PerformanceCliffs.Facts(
                true, backend, prefill, false, graphs, kv, fp32Asked, false, true, false);
    }

    private static PerformanceCliffs.Facts host(boolean jitDisabled, boolean vector, boolean ni) {
        return new PerformanceCliffs.Facts(
                false, "CPU", 1, false, false, "FP32", false, jitDisabled, vector, ni);
    }

    /**
     * Process-global: a cliff an earlier test in the same fork reported would suppress the ones
     * these tests assert on, so it is cleared before each test as well as after.
     */
    @Before
    @After
    public void forget() {
        PerformanceCliffs.resetForTests();
        System.clearProperty(PerformanceCliffs.PROPERTY);
        System.clearProperty(PerformanceCliffs.PREFILL_DECODE_PROPERTY);
    }

    @Test
    public void aWellConfiguredGpuPlanHasNone() {
        assertEquals(List.of(), PerformanceCliffs.detect(gpu("CUDA", 512, true, "FP16", false)));
        assertEquals(
                "OpenCL has no CUDA graphs to turn off",
                List.of(),
                PerformanceCliffs.detect(gpu("OpenCL", 512, false, "FP32", false)));
    }

    @Test
    public void eachGpuRuleFires() {
        assertEquals(
                List.of(PerformanceCliff.BATCH_PREFILL_OFF),
                PerformanceCliffs.detect(
                        new PerformanceCliffs.Facts(
                                true, "CUDA", 1, true, true, "FP16", false, false, true, false)));
        assertEquals(
                List.of(PerformanceCliff.CUDA_GRAPHS_OFF),
                PerformanceCliffs.detect(gpu("CUDA (PTX)", 512, false, "FP16", false)));
        assertEquals(
                List.of(PerformanceCliff.FP32_KV_FORCED),
                PerformanceCliffs.detect(gpu("CUDA", 512, true, "FP32", true)));
        assertEquals(
                "FP32 forced is a cliff on any GPU backend, not only CUDA",
                List.of(PerformanceCliff.FP32_KV_FORCED),
                PerformanceCliffs.detect(gpu("OpenCL", 512, false, "FP32", true)));
        assertEquals(
                "FP32 because the device needs it is not a cliff",
                List.of(),
                PerformanceCliffs.detect(gpu("CUDA", 512, true, "FP32", false)));
        assertEquals(
                List.of(PerformanceCliff.NATIVE_IMAGE_METAL),
                PerformanceCliffs.detect(
                        new PerformanceCliffs.Facts(
                                true, "Metal", 512, false, false, "FP16", false, false, false,
                                true)));
    }

    @Test
    public void aSingleTokenPrefillTheDeviceDefaultChoseIsNotACliff() {
        assertEquals(
                "a family without a batched prefill, or one predicted not to fit, runs single-token"
                        + " with no flag the caller could drop",
                List.of(),
                PerformanceCliffs.detect(gpu("CUDA", 1, true, "FP16", false)));
    }

    @Test
    public void factsReadTheDeclinedPrefillAndTheModelsStorage() {
        org.beehive.jitllm.runtime.backend.ExecutionInfo info =
                new org.beehive.jitllm.runtime.backend.ExecutionInfo(
                        "CUDA",
                        "device",
                        "driver",
                        "single-token",
                        1,
                        "FP32",
                        "mma",
                        "attn",
                        true,
                        false);
        PerformanceCliffs.Facts defaults =
                PerformanceCliffs.factsOf(
                        info, true, org.beehive.jitllm.runtime.policy.StorageOptions.fp16());
        assertFalse(defaults.batchPrefillDeclined());
        assertFalse(defaults.fp32KvRequested());

        System.setProperty(PerformanceCliffs.PREFILL_DECODE_PROPERTY, "false");
        PerformanceCliffs.Facts declined =
                PerformanceCliffs.factsOf(
                        info, true, org.beehive.jitllm.runtime.policy.StorageOptions.fp32());
        assertTrue(declined.batchPrefillDeclined());
        assertTrue("FP32 through StorageOptions, no property", declined.fp32KvRequested());
        assertEquals(
                List.of(PerformanceCliff.BATCH_PREFILL_OFF, PerformanceCliff.FP32_KV_FORCED),
                PerformanceCliffs.detect(declined));
    }

    @Test
    public void hostRules() {
        assertEquals(
                List.of(PerformanceCliff.VECTOR_API_MISSING),
                PerformanceCliffs.detect(host(false, false, false)));
        assertEquals(
                List.of(PerformanceCliff.NATIVE_IMAGE_CPU),
                PerformanceCliffs.detect(host(false, false, true)));
        assertEquals(
                List.of(PerformanceCliff.JIT_DISABLED),
                PerformanceCliffs.detect(host(true, true, false)));
        assertEquals(List.of(), PerformanceCliffs.detect(host(false, true, false)));
    }

    /** Effective flag values, as -XX:+PrintFlagsFinal and the HotSpot bean report them. */
    private static java.util.function.Function<String, String> flags(
            String useCompiler, String tiered, String stopAt) {
        Map<String, String> values =
                Map.of(
                        "UseCompiler", useCompiler,
                        "TieredCompilation", tiered,
                        "TieredStopAtLevel", stopAt);
        return values::get;
    }

    @Test
    public void theJitRuleReadsEffectiveFlags() {
        assertFalse("defaults", PerformanceCliffs.jitDisabled(flags("true", "true", "4")));
        assertTrue("-Xint", PerformanceCliffs.jitDisabled(flags("false", "false", "4")));
        assertTrue("-XX:-UseCompiler", PerformanceCliffs.jitDisabled(flags("false", "true", "4")));
        assertTrue(
                "-XX:TieredStopAtLevel=1",
                PerformanceCliffs.jitDisabled(flags("true", "true", "1")));
        assertFalse(
                "-XX:-TieredCompilation -XX:TieredStopAtLevel=1 runs C2 only",
                PerformanceCliffs.jitDisabled(flags("true", "false", "1")));
        assertFalse(
                "no flags to read (a native image)", PerformanceCliffs.jitDisabled(name -> null));
    }

    @Test
    public void eachCliffIsReportedOnceWithItsCodeAndRemedy() {
        List<String> warnings = new java.util.ArrayList<>();
        List<PerformanceCliff> found =
                List.of(PerformanceCliff.BATCH_PREFILL_OFF, PerformanceCliff.CUDA_GRAPHS_OFF);
        PerformanceCliffs.report(found, warnings::add);
        PerformanceCliffs.report(found, warnings::add);
        String printed = String.join("\n", warnings);
        assertEquals(2, warnings.size());
        assertTrue(printed, printed.contains("[GPUL-PERF-004]"));
        assertTrue(printed, printed.contains("--no-batch-prefill"));
    }

    @Test
    public void thePropertySilencesStderr() {
        System.setProperty(PerformanceCliffs.PROPERTY, "false");
        List<String> warnings = new java.util.ArrayList<>();
        PerformanceCliffs.report(List.of(PerformanceCliff.JIT_DISABLED), warnings::add);
        assertEquals(List.of(), warnings);
    }

    @Test
    public void aCliffIsAFlightRecorderEvent() throws Exception {
        Path file = Files.createTempFile("cliff", ".jfr");
        try (Recording recording = new Recording()) {
            recording.enable("jitllm.PerformanceCliff");
            recording.start();
            System.setProperty(PerformanceCliffs.PROPERTY, "false");
            PerformanceCliffs.report(
                    List.of(PerformanceCliff.CUDA_GRAPHS_OFF),
                    (java.util.function.Consumer<String>) null);
            recording.stop();
            recording.dump(file);
        }
        List<RecordedEvent> events = RecordingFile.readAllEvents(file);
        Files.deleteIfExists(file);
        List<RecordedEvent> cliffs =
                events.stream()
                        .filter(e -> e.getEventType().getName().equals("jitllm.PerformanceCliff"))
                        .toList();
        assertEquals(1, cliffs.size());
        assertEquals("GPUL-PERF-005", cliffs.get(0).getString("code"));
    }
}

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
import static org.junit.Assert.assertTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import jdk.jfr.Recording;
import jdk.jfr.consumer.RecordedEvent;
import jdk.jfr.consumer.RecordingFile;
import org.junit.After;
import org.junit.Test;

/** Each cliff rule, and that a cliff is reported once, to stderr and as a JFR event. */
public class PerformanceCliffsTest {

    private static PerformanceCliffs.Facts gpu(
            String backend, int prefill, boolean graphs, String kv, boolean fp32Asked) {
        return new PerformanceCliffs.Facts(
                true, backend, prefill, graphs, kv, fp32Asked, List.of(), true, false);
    }

    @After
    public void forget() {
        PerformanceCliffs.resetForTests();
        System.clearProperty(PerformanceCliffs.PROPERTY);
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
                PerformanceCliffs.detect(gpu("CUDA", 1, true, "FP16", false)));
        assertEquals(
                List.of(PerformanceCliff.CUDA_GRAPHS_OFF),
                PerformanceCliffs.detect(gpu("CUDA (PTX)", 512, false, "FP16", false)));
        assertEquals(
                List.of(PerformanceCliff.FP32_KV_FORCED),
                PerformanceCliffs.detect(gpu("CUDA", 512, true, "FP32", true)));
        assertEquals(
                "FP32 because the device needs it is not a cliff",
                List.of(),
                PerformanceCliffs.detect(gpu("CUDA", 512, true, "FP32", false)));
        assertEquals(
                List.of(PerformanceCliff.NATIVE_IMAGE_METAL),
                PerformanceCliffs.detect(
                        new PerformanceCliffs.Facts(
                                true, "Metal", 512, false, "FP16", false, List.of(), false, true)));
    }

    @Test
    public void hostAndJvmRules() {
        assertEquals(
                List.of(PerformanceCliff.VECTOR_API_MISSING),
                PerformanceCliffs.detect(
                        new PerformanceCliffs.Facts(
                                false, "CPU", 1, false, "FP32", false, List.of(), false, false)));
        assertEquals(
                List.of(PerformanceCliff.NATIVE_IMAGE_CPU),
                PerformanceCliffs.detect(
                        new PerformanceCliffs.Facts(
                                false, "CPU", 1, false, "FP32", false, List.of(), false, true)));
        assertEquals(
                List.of(PerformanceCliff.JIT_DISABLED),
                PerformanceCliffs.detect(
                        new PerformanceCliffs.Facts(
                                false,
                                "CPU",
                                1,
                                false,
                                "FP32",
                                false,
                                List.of("-Xint"),
                                true,
                                false)));
        assertEquals(
                List.of(PerformanceCliff.JIT_DISABLED, PerformanceCliff.BATCH_PREFILL_OFF),
                PerformanceCliffs.detect(
                        new PerformanceCliffs.Facts(
                                true,
                                "CUDA",
                                1,
                                true,
                                "FP16",
                                false,
                                List.of("-XX:TieredStopAtLevel=1"),
                                true,
                                false)));
        assertEquals(
                List.of(),
                PerformanceCliffs.detect(
                        new PerformanceCliffs.Facts(
                                false,
                                "CPU",
                                1,
                                false,
                                "FP32",
                                false,
                                List.of("-XX:TieredStopAtLevel=4"),
                                true,
                                false)));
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

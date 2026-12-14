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
package org.beehive.jitllm.api;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;
import static org.junit.Assume.assumeTrue;

import java.nio.file.Path;
import org.beehive.jitllm.golden.GoldenFixture;
import org.beehive.jitllm.golden.GoldenFixture.Fixture;
import org.junit.Test;

/**
 * {@code ResolvedPolicyReachesThePlanAccelTest.bothResidenciesReachThePlan} already proves the
 * policy reaches the task graph (the {@code logits.argmax_sample} task is present only when
 * requested). What it cannot prove is that the on-device argmax computes the right token and that
 * {@code state.workspace.deviceSampledToken()} correctly carries it back to the host across a full
 * multi-step generation — {@link org.beehive.jitllm.golden.GoldenCapture} deliberately forbids
 * {@code deviceSample=true} ({@code assertHostLogitsAvailable()}) because its capture hook needs
 * the host-visible logits row, so this is the only place that exercises it end to end.
 */
public class DeviceResidentSamplingAccelTest {

    private static final int MAX_TOKENS = 64;

    @Test
    public void deviceResidentArgmaxMatchesHostResidentArgmax() throws Exception {
        assertDeviceMatchesHost(Fixture.LLAMA_3_2_1B_F16);
    }

    /** LFM2's logits: a tied Q6_K vocabulary projection over 65536 tokens. */
    @Test
    public void lfm2DeviceResidentArgmaxMatchesHostResidentArgmax() throws Exception {
        assertDeviceMatchesHost(Fixture.LFM2_8B_A1B_Q4_K_XL);
    }

    /**
     * A policy that samples on the device, built through the API with no {@code
     * -Djitllm.deviceSample}, still refuses the host-only processors: the refusal reads the
     * session's resolved policy, which is what the decode loop and the logits layers read.
     */
    @Test
    public void hostOnlyProcessorsAreRefusedWhenThePolicySamplesOnTheDevice() throws Exception {
        Path model = GoldenFixture.locate(Fixture.LLAMA_3_2_1B_F16);
        if (model == null) {
            assumeTrue(
                    "environment absent: " + GoldenFixture.absentMessage(Fixture.LLAMA_3_2_1B_F16),
                    false);
        }
        String previousGpu = System.getProperty("use.tornadovm");
        String previousDeviceSample = System.getProperty("jitllm.deviceSample");
        System.setProperty("use.tornadovm", "true");
        System.clearProperty("jitllm.deviceSample");
        try (LocalModel loaded =
                LocalModels.load(
                        model,
                        ModelOptions.builder()
                                .contextLength(512)
                                .executionPolicy(
                                        org.beehive.jitllm.runtime.policy.ExecutionPolicy.builder()
                                                .samplingResidency(
                                                        org.beehive.jitllm.runtime.policy
                                                                .ExecutionPolicy.SamplingResidency
                                                                .DEVICE)
                                                .build())
                                .build())) {
            try (GenerationSession session = ((TextGenerationModel) loaded).newSession()) {
                IllegalArgumentException refused =
                        org.junit.Assert.assertThrows(
                                IllegalArgumentException.class,
                                () ->
                                        session.generate(
                                                GenerationRequest.builder()
                                                        .prompt("Hello")
                                                        .maxNewTokens(4)
                                                        .repeatPenalty(1.3f)
                                                        .build()));
                assertTrue(refused.getMessage(), refused.getMessage().contains("host sampling"));
                GenerationResult plain =
                        session.generate(
                                GenerationRequest.builder()
                                        .prompt("Hello")
                                        .maxNewTokens(4)
                                        .temperature(0f)
                                        .build());
                assertTrue(
                        "a plain request on the same session still generates",
                        plain.generatedTokens() > 0);
            }
        } finally {
            restore("use.tornadovm", previousGpu);
            restore("jitllm.deviceSample", previousDeviceSample);
        }
    }

    private static void assertDeviceMatchesHost(Fixture fixture) throws Exception {
        Path model = GoldenFixture.locate(fixture);
        if (model == null) {
            assumeTrue("environment absent: " + GoldenFixture.absentMessage(fixture), false);
        }
        String previousGpu = System.getProperty("use.tornadovm");
        String previousDeviceSample = System.getProperty("jitllm.deviceSample");
        System.setProperty("use.tornadovm", "true");
        try {
            System.clearProperty("jitllm.deviceSample");
            String hostText = generate(model);

            System.setProperty("jitllm.deviceSample", "true");
            String deviceText = generate(model);

            assertTrue(
                    "device-resident sampling must produce a non-empty continuation",
                    !deviceText.isBlank());
            assertEquals(
                    "host- and device-resident argmax sampling must pick the identical greedy"
                            + " token sequence — a difference means the on-device argmax result did"
                            + " not cross the invocation boundary correctly",
                    hostText,
                    deviceText);
        } finally {
            restore("use.tornadovm", previousGpu);
            restore("jitllm.deviceSample", previousDeviceSample);
        }
    }

    private static void restore(String key, String previous) {
        if (previous == null) {
            System.clearProperty(key);
        } else {
            System.setProperty(key, previous);
        }
    }

    private static String generate(Path model) throws Exception {
        try (LocalModel loaded =
                LocalModels.load(model, ModelOptions.builder().contextLength(512).build())) {
            TextGenerationModel generator = (TextGenerationModel) loaded;
            try (GenerationSession session = generator.newSession()) {
                GenerationResult result =
                        session.generate(
                                GenerationRequest.builder()
                                        .prompt(
                                                "Explain what a matrix multiplication is in one paragraph.")
                                        .maxNewTokens(MAX_TOKENS)
                                        .temperature(0.0f)
                                        .build());
                return result.text();
            }
        }
    }
}

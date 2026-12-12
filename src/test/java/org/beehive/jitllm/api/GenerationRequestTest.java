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
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import org.junit.Test;

public class GenerationRequestTest {

    @Test
    public void aPromptIsEnough() {
        GenerationRequest request = GenerationRequest.of("Why is the sky blue?");
        assertEquals("Why is the sky blue?", request.prompt());
        assertNull("no system prompt unless one is set", request.systemPrompt());
        assertTrue(request.maxNewTokens() > 0);
        assertEquals(List.of(), request.stopSequences());
    }

    /** A request with neither form is rejected at build time. */
    @Test
    public void aRequestWithNeitherFormIsRejectedAtBuildTime() {
        IllegalArgumentException thrown =
                assertThrows(
                        IllegalArgumentException.class, () -> GenerationRequest.builder().build());
        assertTrue(thrown.getMessage(), thrown.getMessage().contains("messages"));
    }

    @Test
    public void nonsensicalSamplingSettingsAreRejectedWhereTheyAreSet() {
        // Better a failure at build time than a sampler that silently does something else.
        assertThrows(
                IllegalArgumentException.class,
                () -> GenerationRequest.builder().prompt("x").maxNewTokens(0).build());
        assertThrows(
                IllegalArgumentException.class,
                () -> GenerationRequest.builder().prompt("x").temperature(-1).build());
        assertThrows(
                IllegalArgumentException.class,
                () -> GenerationRequest.builder().prompt("x").topP(0).build());
        assertThrows(
                IllegalArgumentException.class,
                () -> GenerationRequest.builder().prompt("x").topP(1.5f).build());
        // NaN fails every comparison, so a range check written the obvious way lets it through.
        assertThrows(
                IllegalArgumentException.class,
                () -> GenerationRequest.builder().prompt("x").temperature(Float.NaN).build());
        assertThrows(
                IllegalArgumentException.class,
                () -> GenerationRequest.builder().prompt("x").topP(Float.NaN).build());
    }

    @Test
    public void samplerProcessorsAreOffByDefaultAndRangeChecked() {
        GenerationRequest plain = GenerationRequest.of("x");
        assertEquals(0, plain.topK());
        assertEquals(0f, plain.minP(), 0f);
        assertEquals(1f, plain.repeatPenalty(), 0f);
        assertEquals(0f, plain.presencePenalty(), 0f);
        assertEquals(0f, plain.frequencyPenalty(), 0f);

        GenerationRequest tuned =
                GenerationRequest.builder()
                        .prompt("x")
                        .topK(40)
                        .minP(0.05f)
                        .repeatPenalty(1.1f)
                        .presencePenalty(-2f)
                        .frequencyPenalty(2f)
                        .build();
        assertEquals(40, tuned.topK());
        assertEquals(1.1f, tuned.repeatPenalty(), 0f);

        assertThrows(
                IllegalArgumentException.class,
                () -> GenerationRequest.builder().prompt("x").topK(-1).build());
        assertThrows(
                IllegalArgumentException.class,
                () -> GenerationRequest.builder().prompt("x").minP(1f).build());
        assertThrows(
                IllegalArgumentException.class,
                () -> GenerationRequest.builder().prompt("x").minP(Float.NaN).build());
        assertThrows(
                IllegalArgumentException.class,
                () -> GenerationRequest.builder().prompt("x").repeatPenalty(0f).build());
        assertThrows(
                IllegalArgumentException.class,
                () -> GenerationRequest.builder().prompt("x").presencePenalty(2.5f).build());
        assertThrows(
                IllegalArgumentException.class,
                () -> GenerationRequest.builder().prompt("x").frequencyPenalty(Float.NaN).build());
    }

    @Test
    public void aBuiltRequestDoesNotSeeLaterChangesToWhatItWasGiven() {
        List<String> stops = new ArrayList<>(List.of("</s>"));
        GenerationRequest request =
                GenerationRequest.builder().prompt("x").stopSequences(stops).build();
        stops.add("STOP");
        assertEquals(List.of("</s>"), request.stopSequences());
        assertThrows(
                UnsupportedOperationException.class, () -> request.stopSequences().add("STOP"));
    }

    @Test
    public void timingsDeriveRatesAndNeverDivideByZero() {
        GenerationTimings timings =
                new GenerationTimings(Duration.ofMillis(100), Duration.ofMillis(500), 21, 64);
        assertEquals(210.0, timings.promptTokensPerSecond(), 1e-6);
        assertEquals(128.0, timings.generatedTokensPerSecond(), 1e-6);

        GenerationTimings untimed = new GenerationTimings(Duration.ZERO, Duration.ZERO, 21, 64);
        assertEquals(
                "a run too short to time is not a run of infinite speed",
                0.0,
                untimed.generatedTokensPerSecond(),
                1e-9);
    }

    @Test
    public void timingsReportWhatSpeculativeDecodingDid() {
        GenerationTimings plain =
                new GenerationTimings(Duration.ofMillis(100), Duration.ofMillis(500), 21, 64);
        assertFalse(plain.speculative());
        assertEquals(0.0, plain.draftAcceptanceRate(), 0.0);

        GenerationTimings speculative =
                new GenerationTimings(
                        Duration.ofMillis(100), Duration.ofMillis(300), 21, 64, 0, 40, 30, 34);
        assertTrue(speculative.speculative());
        assertEquals(40, speculative.draftedTokens());
        assertEquals(30, speculative.acceptedDraftTokens());
        assertEquals(34, speculative.targetPasses());
        assertEquals(0.75, speculative.draftAcceptanceRate(), 1e-9);
        assertTrue(speculative.toString().contains("30 of 40 drafts accepted in 34 passes"));
    }

    @Test
    public void aResultCarriesWhatItProducedAndWhyItStopped() {
        GenerationResult result =
                new GenerationResult(
                        "blue",
                        3,
                        1,
                        FinishReason.STOP_TOKEN,
                        new GenerationTimings(Duration.ofMillis(1), Duration.ofMillis(1), 3, 1));
        assertEquals("blue", result.text());
        assertEquals(FinishReason.STOP_TOKEN, result.finishReason());
        assertEquals(1, result.generatedTokens());
    }
}

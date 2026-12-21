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
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;
import static org.junit.Assume.assumeTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.Test;

// @formatter:off
/**
 * Mistral 5 Nano's ({@code nemochonk}) session lifecycle on CUDA with nothing chosen: load,
 * session, generate, repeat, reset, close.
 *
 * <p>Nothing chosen, so the device's default runs, and the test asserts that default is the batched
 * prefill. A prediction that the batched plan will not fit makes the default fall back to one
 * prompt token at a time without a word, and the generated text cannot tell the two apart.
 *
 * <p>Thirty-two of its forty blocks are recurrent. A recurrent state has no position mask: what one
 * sequence summed into the convolution windows and delta-rule matrices conditions the next, and on
 * the device those are buffers the prefill chunks and the decode graphs both advance in place. A
 * reset that cleared only the host copy would leave the second answer conditioned on the first,
 * fluent and subtly wrong. So the same request three times, the second as an ordinary second turn
 * and the third after an explicit reset, must produce the same tokens.
 *
 * <p>The file is located as {@code NemochonkCpuGpuParityAccelTest} locates it; the device holds
 * about 60 GB of it, so the run needs {@code -Daccel.device.memory=72GB}. Its own class, and
 * therefore its own JVM. Greedy at a fixed seed throughout.
 */
// @formatter:on
public class NemochonkBatchedLifecycleAccelTest {

    private static final String GPU_PROPERTY = "use.tornadovm";
    private static final int CONTEXT = 512;
    private static final int MAX_NEW = 24;
    private static final String FIRST_PART =
            "NemoChonk-Nano-95B-A7B-Preview-BF16-MXFP4-00001-of-00002.gguf";

    private static final String PROMPT = "What is the capital of France? Answer in one word.";

    @Test
    public void theDefaultSessionPrefillsInChunksResetsAndClosesOnTheDevice() throws Exception {
        Path modelPath = modelOrSkip();
        String previous = System.getProperty(GPU_PROPERTY);
        System.setProperty(GPU_PROPERTY, "true");
        try (LocalModel model = LocalModels.load(modelPath, options())) {
            TextGenerationModel generation = (TextGenerationModel) model;
            GenerationSession session = generation.newSession(SessionOptions.builder().build());
            String first;
            String repeated;
            String afterReset;
            try {
                first = session.generate(request()).text();
                assertFalse("nothing was generated, so the case proves nothing", first.isEmpty());

                // Proved, not assumed: a silent fallback produces the same kind of text.
                var snapshot = org.beehive.jitllm.auxiliary.RunMetrics.snapshot();
                assertEquals("the plan that ran", "legacy", snapshot.executionPath());
                assertEquals(
                        "the device's default for this model is the batched prefill",
                        "nemochonk/F16/BATCH_PREFILL_DECODE",
                        snapshot.executionCombination());
                assertTrue("the prompt went through the prefill", snapshot.hasPrefillPhase());

                repeated = session.generate(request()).text();

                session.reset();
                afterReset = session.generate(request()).text();
            } finally {
                session.close();
            }

            assertEquals(
                    "a second identical request answers the same way, so nothing carried over"
                            + " from the first: on the device, the recurrent state was cleared"
                            + " there and not only on the host",
                    first,
                    repeated);
            assertEquals("an explicit reset returns the session to a new one", first, afterReset);

            assertThrows(
                    "a closed session must refuse work rather than use freed device buffers",
                    IllegalStateException.class,
                    () -> session.generate(request()));
        } finally {
            if (previous == null) {
                System.clearProperty(GPU_PROPERTY);
            } else {
                System.setProperty(GPU_PROPERTY, previous);
            }
        }
    }

    private static GenerationRequest request() {
        return GenerationRequest.builder()
                .messages(List.of(ChatMessage.of(ChatRole.USER, PROMPT)))
                .maxNewTokens(MAX_NEW)
                .temperature(0.0f)
                .seed(1234L)
                .build();
    }

    private static ModelOptions options() {
        return ModelOptions.builder().contextLength(CONTEXT).build();
    }

    private static Path modelOrSkip() {
        String stated = System.getProperty("jitllm.test.nemochonk");
        Path model =
                stated != null
                        ? Path.of(stated)
                        : Path.of(System.getProperty("user.home"), ".jitllm", "models", "nemochonk")
                                .resolve(FIRST_PART);
        if (!Files.isRegularFile(model)) {
            System.out.println("[SKIP] environment absent — " + model);
            assumeTrue("environment absent: " + model, false);
        }
        return model;
    }
}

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
import static org.junit.Assert.assertTrue;
import static org.junit.Assume.assumeTrue;

import java.nio.file.Path;
import org.beehive.jitllm.golden.GoldenFixture;
import org.beehive.jitllm.golden.GoldenFixture.Fixture;
import org.junit.Test;

/**
 * Speculative decoding chosen through {@link ModelOptions.Builder#speculativeTokens}, the way the
 * Spring AI, LangChain4j and Quarkus integrations choose it: no system property, the device's
 * default policy otherwise, and a session opened through the facade.
 *
 * <p>The property is deliberately left unset: setting it would build the verifier for the wrong
 * reason, and the test would pass with the builder value dropped on its way to the plan.
 */
public class SpeculativeSessionAccelTest {

    private static final String GPU_PROPERTY = "use.tornadovm";
    private static final String TOKENS_PROPERTY = "jitllm.speculative.tokens";

    /** An answer that copies most of its prompt, so prompt lookup has drafts to propose. */
    private static final String PROMPT =
            "Rename the variable total to sum in this Java method and print the whole method:\n"
                    + "public static int add(int[] values) {\n"
                    + "    int total = 0;\n"
                    + "    for (int value : values) {\n"
                    + "        total += value;\n"
                    + "    }\n"
                    + "    return total;\n"
                    + "}";

    @Test
    public void speculativeTokensFromTheFacadeSpeculateAndMatchPlainGreedy() throws Exception {
        Path model = GoldenFixture.locate(Fixture.LLAMA_3_2_1B_F16);
        assumeTrue(
                "environment absent: " + GoldenFixture.absentMessage(Fixture.LLAMA_3_2_1B_F16),
                model != null);
        String previousGpu = System.getProperty(GPU_PROPERTY);
        String previousTokens = System.getProperty(TOKENS_PROPERTY);
        System.setProperty(GPU_PROPERTY, "true");
        System.clearProperty(TOKENS_PROPERTY);
        try {
            GenerationResult plain = generate(model, 0);
            GenerationResult speculative = generate(model, 3);

            assertFalse("plain decoding speculated", plain.timings().speculative());
            assertTrue(
                    "speculativeTokens(3) did not speculate: " + speculative.timings(),
                    speculative.timings().speculative());
            assertTrue(
                    "no draft was accepted on an answer that copies its prompt: "
                            + speculative.timings(),
                    speculative.timings().acceptedDraftTokens() > 0);
            assertTrue(
                    "speculation took no fewer passes than tokens: " + speculative.timings(),
                    speculative.timings().targetPasses() < speculative.generatedTokens());
            // F16 weights: the verifier and decode agree away from exact ties, so greedy text is
            // the same with and without speculation on this prompt.
            assertEquals(plain.text(), speculative.text());
            System.out.println("SPECULATIVE facade: " + speculative.timings());
        } finally {
            restore(GPU_PROPERTY, previousGpu);
            restore(TOKENS_PROPERTY, previousTokens);
        }
    }

    private static GenerationResult generate(Path model, int speculativeTokens) throws Exception {
        ModelOptions.Builder options = ModelOptions.builder().contextLength(1024);
        if (speculativeTokens > 0) {
            options.speculativeTokens(speculativeTokens);
        }
        try (LocalModel loaded = LocalModels.load(model, options.build());
                GenerationSession session = ((TextGenerationModel) loaded).newSession()) {
            return session.generate(
                    GenerationRequest.builder()
                            .prompt(PROMPT)
                            .maxNewTokens(120)
                            .temperature(0f)
                            .build());
        }
    }

    private static void restore(String key, String previous) {
        if (previous == null) {
            System.clearProperty(key);
        } else {
            System.setProperty(key, previous);
        }
    }
}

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
import static org.junit.Assume.assumeTrue;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import org.beehive.jitllm.golden.GoldenFixture;
import org.beehive.jitllm.golden.GoldenFixture.Fixture;
import org.junit.Test;

/**
 * Every turn of a session generates exactly the tokens it asked for, when nothing stops it sooner.
 *
 * <p>The session turns a request's {@code maxNewTokens} into the position bound the loops take, by
 * adding the positions the prompt occupies. At the first turn it counted a prompt that opens with
 * the state's seed token as one position shorter, because a loop that feeds the seed feeds that
 * token once. The Qwen-style loops do not feed the seed: they feed the whole prompt and charge all
 * of it, so on Qwen3 and Qwen2 the first turn of every session came back one token short.
 */
public class TurnBudgetAccelTest {

    private static final String GPU_PROPERTY = "use.tornadovm";
    private static final int CONTEXT = 1024;
    private static final int MAX_NEW = 8;
    private static final int TURNS = 3;

    @Test
    public void qwen3EveryConversationTurnGeneratesWhatItAskedFor() throws Exception {
        assertConversationTurns(Fixture.QWEN3_0_6B_Q8_0);
    }

    @Test
    public void qwen2EveryConversationTurnGeneratesWhatItAskedFor() throws Exception {
        assertConversationTurns(Fixture.QWEN2_5_0_5B_Q8_0);
    }

    @Test
    public void qwen3EveryPromptTurnGeneratesWhatItAskedFor() throws Exception {
        assertPromptTurns(Fixture.QWEN3_0_6B_Q8_0);
    }

    @Test
    public void qwen2EveryPromptTurnGeneratesWhatItAskedFor() throws Exception {
        assertPromptTurns(Fixture.QWEN2_5_0_5B_Q8_0);
    }

    private static void assertConversationTurns(Fixture fixture) throws Exception {
        try (LocalModel model = load(fixture);
                GenerationSession session =
                        ((TextGenerationModel) model)
                                .newSession(SessionOptions.builder().build())) {
            List<ChatMessage> messages = new ArrayList<>();
            messages.add(
                    ChatMessage.of(
                            ChatRole.USER, "Write the numbers from 1 to 200 separated by commas."));
            for (int turn = 0; turn < TURNS; turn++) {
                GenerationResult result =
                        session.generate(
                                GenerationRequest.builder()
                                        .messages(messages)
                                        .maxNewTokens(MAX_NEW)
                                        .temperature(0.0f)
                                        .build());
                assertFull(fixture, turn, result);
                messages.add(ChatMessage.of(ChatRole.ASSISTANT, result.text()));
                messages.add(ChatMessage.of(ChatRole.USER, "Continue with more numbers."));
            }
        }
    }

    private static void assertPromptTurns(Fixture fixture) throws Exception {
        try (LocalModel model = load(fixture);
                GenerationSession session =
                        ((TextGenerationModel) model)
                                .newSession(SessionOptions.builder().build())) {
            for (int turn = 0; turn < TURNS; turn++) {
                GenerationResult result =
                        session.generate(
                                GenerationRequest.builder()
                                        .prompt("1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,")
                                        .maxNewTokens(MAX_NEW)
                                        .temperature(0.0f)
                                        .build());
                assertFull(fixture, turn, result);
            }
        }
    }

    private static void assertFull(Fixture fixture, int turn, GenerationResult result) {
        assertEquals(
                fixture + " turn " + turn + " must not stop early, or the count says nothing",
                FinishReason.MAX_TOKENS,
                result.finishReason());
        assertEquals(
                fixture + " turn " + turn + " generates what it asked for",
                MAX_NEW,
                result.generatedTokens());
    }

    private static LocalModel load(Fixture fixture) throws Exception {
        Path modelPath = GoldenFixture.locate(fixture);
        if (modelPath == null) {
            System.out.println(
                    "[SKIP] environment absent — " + GoldenFixture.absentMessage(fixture));
            assumeTrue("environment absent: fixture " + fixture.fileName, false);
        }
        String previous = System.getProperty(GPU_PROPERTY);
        System.setProperty(GPU_PROPERTY, "false");
        try {
            return LocalModels.load(
                    modelPath, ModelOptions.builder().contextLength(CONTEXT).build());
        } finally {
            if (previous == null) {
                System.clearProperty(GPU_PROPERTY);
            } else {
                System.setProperty(GPU_PROPERTY, previous);
            }
        }
    }
}

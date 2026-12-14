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
import java.util.ArrayList;
import java.util.List;
import org.beehive.jitllm.golden.GoldenFixture;
import org.beehive.jitllm.golden.GoldenFixture.Fixture;
import org.junit.Test;

/**
 * Class B: runs under {@code -Paccel-tests} with the pinned fixture, skipping when it is absent.
 *
 * <p>Everything here is greedy (temperature 0) with a fixed seed, which is what makes
 * token-identity a property rather than a wish [A2]: prefix reuse and {@code reset()} change how
 * long a request takes, and the amendment is explicit that they preserve <i>output</i> only under
 * greedy or a fixed seed with a deterministic execution tuple.
 */
public class ConversationAccelTest {

    private static final String GPU_PROPERTY = "use.tornadovm";
    private static final int CONTEXT = 512;
    private static final int MAX_NEW = 24;
    private static final int LONG_NEW = 64;
    private static final int REASONING_NEW = 1024;

    private static final ChatMessage FIRST_USER =
            ChatMessage.of(ChatRole.USER, "Name one colour. Answer with just the word.");
    private static final ChatMessage SECOND_USER =
            ChatMessage.of(ChatRole.USER, "Name a different one. Just the word.");

    /**
     * Acceptance: a conversation continued on one session equals the same conversation sent whole
     * to a fresh session.
     *
     * <p>This is the whole claim of "the session is a cache, not a memory". If reuse ever changed
     * the answer, these two would differ.
     */
    @Test
    public void aReusedPrefixProducesWhatAFreshSessionProduces() throws Exception {
        Path modelPath = fixtureOrSkip();
        String previous = System.getProperty(GPU_PROPERTY);
        System.setProperty(GPU_PROPERTY, "false");
        try (LocalModel model = LocalModels.load(modelPath, options())) {
            TextGenerationModel generation = (TextGenerationModel) model;

            String reused;
            List<ChatMessage> whole = new ArrayList<>();
            try (GenerationSession session =
                    generation.newSession(SessionOptions.builder().build())) {
                whole.add(FIRST_USER);
                GenerationResult first = session.generate(request(whole));
                // The assistant turn joins the conversation, exactly as a caller would replay it.
                whole.add(ChatMessage.of(ChatRole.ASSISTANT, first.text()));
                whole.add(SECOND_USER);
                reused = session.generate(request(whole)).text();
            }

            String fresh;
            try (GenerationSession session =
                    generation.newSession(SessionOptions.builder().build())) {
                fresh = session.generate(request(whole)).text();
            }

            assertTrue("the comparison is worthless if nothing was generated", !reused.isEmpty());
            assertEquals("prefix reuse is a timing property, never a semantic one", fresh, reused);
        } finally {
            restore(previous);
        }
    }

    /**
     * Acceptance: an edited earlier turn diverges, rewinds transparently to the shared prefix, and
     * answers the conversation that was actually sent.
     */
    @Test
    public void divergenceRewindsAndAnswersTheConversationThatWasSent() throws Exception {
        Path modelPath = fixtureOrSkip();
        String previous = System.getProperty(GPU_PROPERTY);
        System.setProperty(GPU_PROPERTY, "false");
        try (LocalModel model = LocalModels.load(modelPath, options())) {
            TextGenerationModel generation = (TextGenerationModel) model;

            List<ChatMessage> edited =
                    List.of(
                            ChatMessage.of(
                                    ChatRole.USER, "Name one animal. Answer with just the word."));

            String afterDivergence;
            try (GenerationSession session =
                    generation.newSession(SessionOptions.builder().build())) {
                session.generate(request(List.of(FIRST_USER))); // retains a colour prefix
                afterDivergence = session.generate(request(edited)).text();
            }

            String fresh;
            try (GenerationSession session =
                    generation.newSession(SessionOptions.builder().build())) {
                fresh = session.generate(request(edited)).text();
            }

            assertEquals(
                    "a diverged conversation keeps only the shared prefix, so it must equal a fresh"
                            + " session",
                    fresh,
                    afterDivergence);
        } finally {
            restore(previous);
        }
    }

    /**
     * A diverging conversation keeps its longest common prefix, and the rewound session answers
     * token for token as a fresh one does.
     *
     * <p>Llama's loop feeds the session's seed before the prompt, so this is the case where the
     * seed has to be the token the rewound slot holds. The answers are open-ended on purpose: a
     * one-word answer survived a misplaced token (the earlier continuation shape double-fed the
     * previous answer's last token, and {@link #aReusedPrefixProducesWhatAFreshSessionProduces}
     * never noticed), a few sentences do not.
     */
    @Test
    public void anEditedLastTurnRewindsToTheCommonPrefixAndAnswersLikeAFreshSession()
            throws Exception {
        Path modelPath = fixtureOrSkip();
        String previous = System.getProperty(GPU_PROPERTY);
        System.setProperty(GPU_PROPERTY, "false");
        try (LocalModel model = LocalModels.load(modelPath, options())) {
            TextGenerationModel generation = (TextGenerationModel) model;
            ChatMessage first = ChatMessage.of(ChatRole.USER, "Write two sentences about the sea.");
            ChatMessage second =
                    ChatMessage.of(ChatRole.USER, "Now two sentences about mountains.");
            ChatMessage edited = ChatMessage.of(ChatRole.USER, "Now two sentences about deserts.");

            Turn continued;
            Turn rewound;
            List<ChatMessage> whole = new ArrayList<>();
            List<ChatMessage> divergent;
            try (GenerationSession session =
                    generation.newSession(SessionOptions.builder().build())) {
                whole.add(first);
                Turn one = turn(session, whole, LONG_NEW);
                whole.add(ChatMessage.of(ChatRole.ASSISTANT, one.result().text()));
                divergent = new ArrayList<>(whole);
                whole.add(second);
                divergent.add(edited);
                continued = turn(session, whole, LONG_NEW);
                rewound = turn(session, divergent, LONG_NEW);
            }

            Turn freshContinued = freshTurn(generation, whole, LONG_NEW);
            Turn freshDivergent = freshTurn(generation, divergent, LONG_NEW);
            System.out.printf(
                    "[REUSE] llama edited last turn: re-encoded %d of %d prompt tokens%n",
                    rewound.result().promptTokens(), freshDivergent.result().promptTokens());

            assertTrue("nothing was generated", !rewound.tokens().isEmpty());
            assertEquals(
                    "an exact-prefix continuation answers as a fresh session does",
                    freshContinued.tokens(),
                    continued.tokens());
            assertEquals(
                    "a rewound session answers as a fresh session does",
                    freshDivergent.tokens(),
                    rewound.tokens());
            assertTrue(
                    "only the tokens after the common prefix are encoded again",
                    rewound.result().promptTokens() < freshDivergent.result().promptTokens() / 2);
        } finally {
            restore(previous);
        }
    }

    /**
     * The case the rewind exists for: a reasoning model's answer comes back without its {@code
     * <think>} block, so the request diverges from the cache at the previous answer. Qwen 3's loop
     * feeds the prompt only and ignores the seed — the other convention — so this pins it too.
     */
    @Test
    public void aReasoningAnswerReplayedWithoutItsThinkingRewindsAndAnswersLikeAFreshSession()
            throws Exception {
        Path modelPath = GoldenFixture.locate(Fixture.QWEN3_0_6B_Q8_0);
        assumeTrue(
                "environment absent: fixture " + Fixture.QWEN3_0_6B_Q8_0.fileName,
                modelPath != null);
        String previous = System.getProperty(GPU_PROPERTY);
        System.setProperty(GPU_PROPERTY, "false");
        try (LocalModel model =
                LocalModels.load(modelPath, ModelOptions.builder().contextLength(2048).build())) {
            TextGenerationModel generation = (TextGenerationModel) model;
            String[] users = {
                "Say hello in one word.",
                "Now say goodbye in one word.",
                "Now say thank you in one word."
            };
            List<ChatMessage> conversation = new ArrayList<>();
            List<Turn> turns = new ArrayList<>();
            try (GenerationSession session =
                    generation.newSession(SessionOptions.builder().build())) {
                for (String user : users) {
                    conversation.add(ChatMessage.of(ChatRole.USER, user));
                    Turn t = turn(session, conversation, REASONING_NEW);
                    turns.add(t);
                    // What a chat client sends back: the answer, without the reasoning.
                    conversation.add(
                            ChatMessage.of(ChatRole.ASSISTANT, answerOf(t.result().text())));
                }
            }
            List<ChatMessage> sent = new ArrayList<>();
            int previousInput = 0;
            for (int i = 0; i < users.length; i++) {
                sent.add(conversation.get(2 * i));
                Turn fresh = freshTurn(generation, sent, REASONING_NEW);
                System.out.printf(
                        "[REUSE] qwen3 turn %d: re-encoded %d of %d prompt tokens"
                                + " (%s, %d generated)%n",
                        i + 1,
                        turns.get(i).result().promptTokens(),
                        fresh.result().promptTokens(),
                        turns.get(i).result().finishReason(),
                        turns.get(i).result().generatedTokens());
                assertEquals(
                        "turn "
                                + (i + 1)
                                + " must finish its reasoning for the case to mean anything",
                        FinishReason.STOP_TOKEN,
                        turns.get(i).result().finishReason());
                assertEquals(
                        "turn " + (i + 1) + " answers as a fresh session does",
                        fresh.tokens(),
                        turns.get(i).tokens());
                if (i > 0) {
                    // The cache holds the previous answer with its reasoning and the request has it
                    // without, so they part exactly where that answer began: everything the
                    // previous request sent is reused, and nothing after it.
                    assertEquals(
                            "turn " + (i + 1) + " reuses everything up to the previous answer",
                            previousInput,
                            fresh.result().promptTokens() - turns.get(i).result().promptTokens());
                }
                previousInput = fresh.result().promptTokens();
                sent.add(conversation.get(2 * i + 1));
            }
        } finally {
            restore(previous);
        }
    }

    private static String answerOf(String text) {
        int end = text.lastIndexOf("</think>");
        return end < 0 ? text.strip() : text.substring(end + "</think>".length()).strip();
    }

    private record Turn(GenerationResult result, List<Integer> tokens) {}

    private static Turn turn(GenerationSession session, List<ChatMessage> messages, int maxNew) {
        List<Integer> tokens = new ArrayList<>();
        GenerationResult result =
                session.generate(
                        GenerationRequest.builder()
                                .messages(List.copyOf(messages))
                                .maxNewTokens(maxNew)
                                .temperature(0.0f)
                                .seed(1234L)
                                .onEvent(event -> tokens.add(event.tokenId()))
                                .build());
        return new Turn(result, tokens);
    }

    private static Turn freshTurn(
            TextGenerationModel generation, List<ChatMessage> messages, int maxNew) {
        try (GenerationSession session = generation.newSession(SessionOptions.builder().build())) {
            return turn(session, messages, maxNew);
        }
    }

    /**
     * Acceptance A2: an explicit {@code reset()} changes nothing about the answer, at greedy and a
     * fixed seed.
     *
     * <p>The ADR's first draft claimed this unconditionally. It is only true under these
     * conditions, because discarding a retained prefix cannot restore draws a random source has
     * already made — which is exactly why the test states them.
     */
    @Test
    public void explicitResetDoesNotChangeTheAnswerAtGreedyAndAFixedSeed() throws Exception {
        Path modelPath = fixtureOrSkip();
        String previous = System.getProperty(GPU_PROPERTY);
        System.setProperty(GPU_PROPERTY, "false");
        try (LocalModel model = LocalModels.load(modelPath, options())) {
            TextGenerationModel generation = (TextGenerationModel) model;

            String withoutReset;
            try (GenerationSession session =
                    generation.newSession(SessionOptions.builder().build())) {
                withoutReset = session.generate(request(List.of(FIRST_USER))).text();
            }

            String withReset;
            try (GenerationSession session =
                    generation.newSession(SessionOptions.builder().build())) {
                session.generate(request(List.of(FIRST_USER)));
                session.reset();
                withReset = session.generate(request(List.of(FIRST_USER))).text();
            }

            assertEquals(
                    "reset never changes the encoded input or the sampling initialization",
                    withoutReset,
                    withReset);
        } finally {
            restore(previous);
        }
    }

    /**
     * A defect this milestone found rather than caused: {@code reset()} followed by {@code
     * generate()} threw on the CPU path.
     *
     * <p>{@code LegacySessionRuntime.reset()} set {@code latestToken = -1} — {@code State}'s "not
     * yet set" constructor value — but every family's {@code createNewState} seeds a real start
     * token over it, and {@code PromptIngestion} reads that seed as the first token to feed. After
     * a reset it read {@code -1}, and {@code -1} reached the embedding table as an index: an {@code
     * AssertionError} from {@code Q8_0FloatTensor.getFloat} with assertions on, and an
     * out-of-bounds read without them.
     *
     * <p>It is written with the <b>prompt</b> form deliberately. The conversation surface reached
     * this through a transparent reset, which is how it was found, but the defect is older than
     * that surface and has always been reachable through an explicit {@code reset()}.
     */
    @Test
    public void resetThenGenerateWorksOnThePromptForm() throws Exception {
        Path modelPath = fixtureOrSkip();
        String previous = System.getProperty(GPU_PROPERTY);
        System.setProperty(GPU_PROPERTY, "false");
        try (LocalModel model = LocalModels.load(modelPath, options())) {
            TextGenerationModel generation = (TextGenerationModel) model;
            try (GenerationSession session = generation.newSession()) {
                GenerationRequest request =
                        GenerationRequest.builder()
                                .prompt("Name one colour. Answer with just the word.")
                                .maxNewTokens(MAX_NEW)
                                .temperature(0.0f)
                                .seed(1234L)
                                .build();
                String before = session.generate(request).text();
                session.reset();
                String after = session.generate(request).text();
                assertTrue("nothing was generated, so the case proves nothing", !before.isEmpty());
                assertEquals(
                        "reset returns the session to a new one, so the same request answers"
                                + " the same way",
                        before,
                        after);
            }
        } finally {
            restore(previous);
        }
    }

    /**
     * The count equality is the one worth having end to end: the stub-based unit tests can prove
     * the stream drops a terminal stop token, but only a real run proves the number it drops
     * matches what the result reports as generated.
     */
    @Test
    public void everyEmittedTokenIsOneEventAndTheCountsAgree() throws Exception {
        Path modelPath = fixtureOrSkip();
        String previous = System.getProperty(GPU_PROPERTY);
        System.setProperty(GPU_PROPERTY, "false");
        try (LocalModel model = LocalModels.load(modelPath, options())) {
            TextGenerationModel generation = (TextGenerationModel) model;
            List<GenerationEvent> events = new ArrayList<>();
            List<String> streamedText = new ArrayList<>();

            try (GenerationSession session = generation.newSession()) {
                GenerationResult result =
                        session.generate(
                                GenerationRequest.builder()
                                        .messages(
                                                List.of(
                                                        ChatMessage.of(
                                                                ChatRole.USER,
                                                                "Count from one to five, in words.")))
                                        .maxNewTokens(48)
                                        .temperature(0.0f)
                                        .seed(99L)
                                        .onEvent(events::add)
                                        .onToken(streamedText::add)
                                        .build());

                assertTrue(
                        "nothing was generated, so the invariants prove nothing",
                        result.generatedTokens() > 0);
                assertEquals(
                        "one event per emitted completion token",
                        result.generatedTokens(),
                        events.size());
                assertEquals(
                        "concatenated event text equals the result text",
                        String.join("", events.stream().map(GenerationEvent::text).toList()),
                        result.text());
                assertEquals(
                        "onToken sees exactly the non-empty texts, in the same order",
                        events.stream()
                                .map(GenerationEvent::text)
                                .filter(t -> !t.isEmpty())
                                .toList(),
                        streamedText);
                assertTrue(
                        "no terminal stop token reaches the stream",
                        events.stream().map(GenerationEvent::tokenId).noneMatch(id -> id < 0));
            }
        } finally {
            restore(previous);
        }
    }

    /** A system prompt long enough that its shared prefix is worth rewinding to. */
    private static final ChatMessage SYSTEM =
            ChatMessage.of(
                    ChatRole.SYSTEM,
                    "You are a terse assistant for a paint shop. Answer every question with a"
                            + " single word, never a sentence, and never explain the answer. If the"
                            + " question is about colours, name a common colour.");

    /**
     * The next turn of a chat repeats the conversation so far, which the session already holds:
     * only the new part is fed, the reuse is reported, and the answer equals a fresh session's, on
     * the host and on the GPU. A request that diverges early (same system prompt, different
     * question) rewinds to the shared prefix, reports that much reuse and no more, and also answers
     * as a fresh session does.
     */
    @Test
    public void theNextTurnReusesTheConversationOnTheHost() throws Exception {
        nextTurnReuses(false);
    }

    @Test
    public void theNextTurnReusesTheConversationOnTheGpu() throws Exception {
        nextTurnReuses(true);
    }

    private void nextTurnReuses(boolean gpu) throws Exception {
        Path modelPath = fixtureOrSkip();
        String previous = System.getProperty(GPU_PROPERTY);
        System.setProperty(GPU_PROPERTY, Boolean.toString(gpu));
        try (LocalModel model = LocalModels.load(modelPath, options())) {
            TextGenerationModel generation = (TextGenerationModel) model;
            List<ChatMessage> whole = new ArrayList<>(List.of(SYSTEM, FIRST_USER));
            GenerationResult second;
            int firstPrompt;
            try (GenerationSession session =
                    generation.newSession(SessionOptions.builder().build())) {
                GenerationResult first = session.generate(request(whole));
                firstPrompt = first.promptTokens();
                assertEquals(
                        "a fresh session reuses nothing", 0, first.timings().reusedPromptTokens());
                whole.add(ChatMessage.of(ChatRole.ASSISTANT, first.text()));
                whole.add(SECOND_USER);
                second = session.generate(request(whole));
            }
            assertTrue(
                    "the whole first prompt is reused, got "
                            + second.timings().reusedPromptTokens()
                            + " of "
                            + firstPrompt,
                    second.timings().reusedPromptTokens() >= firstPrompt);

            GenerationResult fresh;
            try (GenerationSession session =
                    generation.newSession(SessionOptions.builder().build())) {
                fresh = session.generate(request(whole));
            }
            assertEquals(
                    "the full prompt is the same however much was reused",
                    fresh.promptTokens(),
                    second.promptTokens() + second.timings().reusedPromptTokens());
            assertEquals(
                    "a reused prefix answers as a fresh session does", fresh.text(), second.text());

            // A different question after the same system prompt diverges inside the cache.
            List<ChatMessage> metal =
                    List.of(SYSTEM, ChatMessage.of(ChatRole.USER, "Name a metal. Just the word."));
            GenerationResult other;
            int colourPrompt;
            try (GenerationSession session =
                    generation.newSession(SessionOptions.builder().build())) {
                colourPrompt =
                        session.generate(request(List.of(SYSTEM, FIRST_USER))).promptTokens();
                other = session.generate(request(metal));
            }
            int kept = other.timings().reusedPromptTokens();
            assertTrue(
                    "a diverged request keeps the shared system prompt, got " + kept,
                    kept > 0 && kept < colourPrompt);
            try (GenerationSession clean =
                    generation.newSession(SessionOptions.builder().build())) {
                GenerationResult metalFresh = clean.generate(request(metal));
                assertEquals(
                        "only the tokens after the shared prefix are fed",
                        metalFresh.promptTokens(),
                        other.promptTokens() + kept);
                assertEquals(
                        "a rewound request answers as a fresh session does",
                        metalFresh.text(),
                        other.text());
            }
        } finally {
            restore(previous);
        }
    }

    /**
     * A turn cut short by {@code maxNewTokens} ends with a token the model never consumed, so the
     * next turn must not keep that token: it rewinds to before it, keeps the prompt, and answers as
     * a fresh session. (Continuing from it used to resume one position off and change the answer.)
     */
    @Test
    public void aTruncatedTurnKeepsOnlyWhatTheCacheHoldsOnTheHost() throws Exception {
        truncatedTurnRewinds(false);
    }

    @Test
    public void aTruncatedTurnKeepsOnlyWhatTheCacheHoldsOnTheGpu() throws Exception {
        truncatedTurnRewinds(true);
    }

    private void truncatedTurnRewinds(boolean gpu) throws Exception {
        Path modelPath = fixtureOrSkip();
        String previous = System.getProperty(GPU_PROPERTY);
        System.setProperty(GPU_PROPERTY, Boolean.toString(gpu));
        try (LocalModel model = LocalModels.load(modelPath, options())) {
            TextGenerationModel generation = (TextGenerationModel) model;
            List<ChatMessage> whole =
                    new ArrayList<>(
                            List.of(
                                    ChatMessage.of(
                                            ChatRole.USER,
                                            "Describe the colour of the sea in three sentences.")));
            GenerationResult second;
            GenerationResult cut;
            try (GenerationSession session =
                    generation.newSession(SessionOptions.builder().build())) {
                cut =
                        session.generate(
                                GenerationRequest.builder()
                                        .messages(whole)
                                        .maxNewTokens(5)
                                        .temperature(0.0f)
                                        .seed(1234L)
                                        .build());
                assertEquals(FinishReason.MAX_TOKENS, cut.finishReason());
                whole.add(ChatMessage.of(ChatRole.ASSISTANT, cut.text()));
                whole.add(SECOND_USER);
                second = session.generate(request(whole));
            }
            int kept = second.timings().reusedPromptTokens();
            assertTrue(
                    "the shared prefix is kept, but not the cut turn's unconsumed last token, got "
                            + kept,
                    kept > 0 && kept < cut.promptTokens() + cut.generatedTokens());
            try (GenerationSession session =
                    generation.newSession(SessionOptions.builder().build())) {
                assertEquals(session.generate(request(whole)).text(), second.text());
            }
        } finally {
            restore(previous);
        }
    }

    private static GenerationRequest request(List<ChatMessage> messages) {
        return GenerationRequest.builder()
                .messages(messages)
                .maxNewTokens(MAX_NEW)
                .temperature(0.0f) // greedy: A2's first condition
                .seed(1234L) // and its second, for good measure
                .build();
    }

    private static ModelOptions options() {
        return ModelOptions.builder().contextLength(CONTEXT).build();
    }

    private static void restore(String previous) {
        if (previous == null) {
            System.clearProperty(GPU_PROPERTY);
        } else {
            System.setProperty(GPU_PROPERTY, previous);
        }
    }

    private static Path fixtureOrSkip() {
        Path modelPath = GoldenFixture.locate(Fixture.LLAMA_3_2_1B_Q8_0);
        if (modelPath == null) {
            System.out.println(
                    "[SKIP] environment absent — "
                            + GoldenFixture.absentMessage(Fixture.LLAMA_3_2_1B_Q8_0));
            assumeTrue("environment absent: fixture " + Fixture.LLAMA_3_2_1B_Q8_0.fileName, false);
        }
        return modelPath;
    }
}

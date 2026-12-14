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
import java.util.Set;
import org.beehive.jitllm.golden.GoldenFixture;
import org.beehive.jitllm.golden.GoldenFixture.Fixture;
import org.beehive.jitllm.inference.sampler.Sampler;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.model.format.ChatFormat;
import org.beehive.jitllm.model.loader.ModelLoader;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.junit.Test;

/**
 * A prompt-form turn answers as the same token sequence fed whole from position 0 does, whether the
 * turn before it ended on a stop token or was cut short.
 *
 * <p>A turn that ends without a stop token (the budget, a stop sequence, a cancellation) ends with
 * a sampled token the model never consumed, so it is not in the key/value cache. The conversation
 * form keeps only the tokens before it ({@code EncodedPrefix.keepFor}). The prompt form continues
 * at the session's position, which counts that token; unless the token is fed again, its slot is
 * never written and every later token attends to whatever the slot held. So the prompt form feeds
 * it again too, ahead of the next prompt.
 *
 * <p>The reference rebuilds the session's token sequence the way {@code
 * DelegatingSession.encodePrompt} does — first prompt, the first turn's tokens, then the closed
 * assistant turn and the second prompt — and runs it through the family's own loop from position 0
 * on a fresh state. Its lengths are checked against what the session reports, so a reference that
 * encoded a different history fails that check rather than the comparison. The case whose first
 * turn ends on a stop token is the control: it has no unconsumed token.
 */
public class PromptFormContinuationAccelTest {

    private static final String GPU_PROPERTY = "use.tornadovm";
    private static final int CONTEXT = 1024;
    private static final int CUT_NEW = 6;
    private static final int COMPLETE_NEW = 24;
    private static final int SECOND_NEW = 48;

    private static final String OPEN_ENDED = "Write two sentences about the sea.";
    private static final String ONE_WORD = "Name one colour. Answer with just the word.";
    private static final String SECOND = "Now write two sentences about mountains.";

    @Test
    public void llamaAfterACompleteTurnAnswersLikeTheWholeSequence() throws Exception {
        assertSecondTurnMatches(Fixture.LLAMA_3_2_1B_Q8_0, false, false);
    }

    @Test
    public void llamaAfterABudgetCutTurnAnswersLikeTheWholeSequence() throws Exception {
        assertSecondTurnMatches(Fixture.LLAMA_3_2_1B_Q8_0, true, false);
    }

    /** Qwen 3's loop feeds the prompt only, the other convention: the carried token leads it. */
    @Test
    public void qwen3AfterABudgetCutTurnAnswersLikeTheWholeSequence() throws Exception {
        assertSecondTurnMatches(Fixture.QWEN3_0_6B_Q8_0, true, false);
    }

    /**
     * The two forms keep one history, so the turn cut short may be a conversation-form one: its
     * unconsumed token must be carried into a prompt-form turn after it just the same.
     */
    @Test
    public void llamaAfterABudgetCutConversationTurnAnswersLikeTheWholeSequence() throws Exception {
        assertSecondTurnMatches(Fixture.LLAMA_3_2_1B_Q8_0, true, true);
    }

    @Test
    public void qwen3AfterABudgetCutConversationTurnAnswersLikeTheWholeSequence() throws Exception {
        assertSecondTurnMatches(Fixture.QWEN3_0_6B_Q8_0, true, true);
    }

    /**
     * A continued turn on a loop that feeds its seed generates exactly the tokens it was allowed.
     * It used to count its whole prompt against the budget, one token more than the first turn
     * counts, and so generated one token too many.
     */
    @Test
    public void llamaContinuedTurnGeneratesExactlyItsBudget() throws Exception {
        Path path = GoldenFixture.locate(Fixture.LLAMA_3_2_1B_Q8_0);
        assumeTrue(
                "environment absent: " + GoldenFixture.absentMessage(Fixture.LLAMA_3_2_1B_Q8_0),
                path != null);
        String previous = System.getProperty(GPU_PROPERTY);
        System.setProperty(GPU_PROPERTY, "false");
        try (LocalModel model =
                        LocalModels.load(
                                path, ModelOptions.builder().contextLength(CONTEXT).build());
                GenerationSession session = ((TextGenerationModel) model).newSession()) {
            Turn one = promptTurn(session, OPEN_ENDED, CUT_NEW);
            Turn two = promptTurn(session, SECOND, CUT_NEW);
            for (Turn turn : List.of(one, two)) {
                assertEquals(FinishReason.MAX_TOKENS, turn.result().finishReason());
                assertEquals(
                        "a cut turn generates exactly maxNewTokens",
                        CUT_NEW,
                        turn.result().generatedTokens());
                assertEquals(CUT_NEW, turn.tokens().size());
            }
        } finally {
            restore(previous);
        }
    }

    /**
     * A reasoning turn cut right after {@code </think>} keeps an empty answer. Dropping the
     * reasoning rewinds the position to where the response began, and that rewind already accounts
     * for the unconsumed last token. Stepping back over it again would move the position into the
     * prompt, so the next turn would overwrite the slot of a prompt token the model did consume.
     */
    @Test
    public void qwen3AfterATurnCutRightAfterReasoningAnswersLikeTheWholeSequence()
            throws Exception {
        Path path = GoldenFixture.locate(Fixture.QWEN3_0_6B_Q8_0);
        assumeTrue(
                "environment absent: " + GoldenFixture.absentMessage(Fixture.QWEN3_0_6B_Q8_0),
                path != null);
        String previous = System.getProperty(GPU_PROPERTY);
        System.setProperty(GPU_PROPERTY, "false");
        try {
            Model model = ModelLoader.loadModel(path, CONTEXT, true, false);
            ChatFormat format = model.chatFormat();
            int reasoningEnd = format.reasoningEndToken();
            assumeTrue("the format has a reasoning end token", reasoningEnd >= 0);

            ModelOptions options = ModelOptions.builder().contextLength(CONTEXT).build();
            // Where the greedy first turn closes its reasoning.
            Turn probe;
            try (LocalModel loaded = LocalModels.load(path, options);
                    GenerationSession session = ((TextGenerationModel) loaded).newSession()) {
                probe = promptTurn(session, ONE_WORD, 512);
            }
            int close = probe.tokens().indexOf(reasoningEnd);
            assumeTrue("the probe turn closed its reasoning: " + probe.tokens(), close >= 0);

            Turn one = null;
            Turn two = null;
            int reused = -1;
            // The first turn of this loop may stop one token short of its budget, so try the
            // budget that ends on the reasoning end token and the one after it.
            for (int budget = close + 1; budget <= close + 2 && one == null; budget++) {
                try (LocalModel loaded = LocalModels.load(path, options);
                        GenerationSession session = ((TextGenerationModel) loaded).newSession()) {
                    Turn first = promptTurn(session, ONE_WORD, budget);
                    if (first.tokens().isEmpty() || first.tokens().getLast() != reasoningEnd) {
                        continue;
                    }
                    one = first;
                    two = promptTurn(session, SECOND, SECOND_NEW);
                    reused = two.result().timings().reusedPromptTokens();
                }
            }
            assumeTrue("no budget cut the first turn right after its reasoning", one != null);
            assertEquals(FinishReason.MAX_TOKENS, one.result().finishReason());

            List<Integer> firstPrompt = new ArrayList<>();
            if (model.shouldAddBeginOfText()) {
                firstPrompt.addAll(format.beginOfTextTokens());
            }
            firstPrompt.addAll(userTurn(format, ONE_WORD));
            List<Integer> secondPrompt = new ArrayList<>(assistantTerminator(format));
            secondPrompt.addAll(userTurn(format, SECOND));

            assertEquals("first prompt length", one.result().promptTokens(), firstPrompt.size());
            // The whole response is dropped: the next turn continues right after the first prompt.
            assertEquals("tokens the second turn reuses", firstPrompt.size(), reused);
            assertEquals("second prompt length", secondPrompt.size(), two.result().promptTokens());

            List<Integer> whole = new ArrayList<>(firstPrompt);
            whole.addAll(secondPrompt);
            List<Integer> reference = greedyAfter(model, whole, two.tokens().size());
            assertEquals(
                    "the second turn answers as the whole sequence fed from position 0 does",
                    reference,
                    two.tokens());
        } finally {
            restore(previous);
        }
    }

    private static void restore(String previous) {
        if (previous == null) {
            System.clearProperty(GPU_PROPERTY);
        } else {
            System.setProperty(GPU_PROPERTY, previous);
        }
    }

    private static void assertSecondTurnMatches(
            Fixture fixture, boolean cut, boolean conversationFirst) throws Exception {
        Path path = GoldenFixture.locate(fixture);
        assumeTrue("environment absent: " + GoldenFixture.absentMessage(fixture), path != null);
        String previous = System.getProperty(GPU_PROPERTY);
        System.setProperty(GPU_PROPERTY, "false");
        try {
            String first = cut ? OPEN_ENDED : ONE_WORD;
            Turn one;
            Turn two;
            // The conversation form renders the whole template, a default system message
            // included, so its first prompt comes from the session's own encoder.
            List<Integer> conversationPrompt = null;
            try (LocalModel model =
                            LocalModels.load(
                                    path, ModelOptions.builder().contextLength(CONTEXT).build());
                    GenerationSession session = ((TextGenerationModel) model).newSession()) {
                if (conversationFirst) {
                    conversationPrompt =
                            ((DelegatingSession) session)
                                    .encoder()
                                    .encode(
                                            List.of(ChatMessage.of(ChatRole.USER, first)),
                                            List.of());
                    one = conversationTurn(session, first, cut ? CUT_NEW : COMPLETE_NEW);
                } else {
                    one = promptTurn(session, first, cut ? CUT_NEW : COMPLETE_NEW);
                }
                two = promptTurn(session, SECOND, SECOND_NEW);
            }
            assertEquals(
                    "the first turn must end the way this case is about",
                    cut ? FinishReason.MAX_TOKENS : FinishReason.STOP_TOKEN,
                    one.result().finishReason());

            Model model = ModelLoader.loadModel(path, CONTEXT, true, false);
            ChatFormat format = model.chatFormat();
            List<Integer> firstPrompt = new ArrayList<>();
            if (conversationPrompt != null) {
                firstPrompt.addAll(conversationPrompt);
            } else {
                if (model.shouldAddBeginOfText()) {
                    firstPrompt.addAll(format.beginOfTextTokens());
                }
                firstPrompt.addAll(userTurn(format, first));
            }
            List<Integer> secondPrompt = new ArrayList<>(assistantTerminator(format));
            secondPrompt.addAll(userTurn(format, SECOND));

            // The reference must be the history the session holds, or the comparison means
            // nothing.
            assertEquals("first prompt length", one.result().promptTokens(), firstPrompt.size());
            assertEquals("first turn tokens", one.result().generatedTokens(), one.tokens().size());
            // After a cut turn the session feeds that turn's unconsumed last token again, ahead of
            // the second prompt; the reference already holds it, among the first turn's tokens.
            assertEquals(
                    "second prompt length",
                    two.result().promptTokens(),
                    secondPrompt.size() + (cut ? 1 : 0));

            List<Integer> whole = new ArrayList<>(firstPrompt);
            whole.addAll(one.tokens());
            whole.addAll(secondPrompt);
            List<Integer> reference = greedyAfter(model, whole, two.tokens().size());

            System.out.printf(
                    "[PROMPT-FORM] %s %s%s: first turn %s (%d generated), whole sequence %d"
                            + " tokens; second turn %s%n",
                    fixture,
                    cut ? "budget-cut" : "complete",
                    conversationFirst ? " conversation" : "",
                    one.result().finishReason(),
                    one.tokens().size(),
                    whole.size(),
                    reference.equals(two.tokens())
                            ? "matches"
                            : "differs from token " + firstDifference(reference, two.tokens()));
            assertEquals(
                    "the second turn answers as the whole sequence fed from position 0 does",
                    reference,
                    two.tokens());
        } finally {
            if (previous == null) {
                System.clearProperty(GPU_PROPERTY);
            } else {
                System.setProperty(GPU_PROPERTY, previous);
            }
        }
    }

    /** A user message and the assistant header after it, as {@code encodePrompt} writes them. */
    private static List<Integer> userTurn(ChatFormat format, String prompt) {
        List<Integer> tokens = new ArrayList<>();
        tokens.addAll(format.encodeMessage(new ChatFormat.Message(ChatFormat.Role.USER, prompt)));
        tokens.addAll(format.encodeHeader(new ChatFormat.Message(ChatFormat.Role.ASSISTANT, "")));
        tokens.addAll(format.defaultGenerationPrimer());
        return tokens;
    }

    /** What closes an assistant message: its encoding past the header. */
    private static List<Integer> assistantTerminator(ChatFormat format) {
        List<Integer> header =
                format.encodeHeader(new ChatFormat.Message(ChatFormat.Role.ASSISTANT, ""));
        List<Integer> message =
                format.encodeMessage(new ChatFormat.Message(ChatFormat.Role.ASSISTANT, ""));
        return message.subList(header.size(), message.size());
    }

    /** The first {@code count} greedy tokens after {@code prompt}, fed whole to a fresh state. */
    private static List<Integer> greedyAfter(Model model, List<Integer> prompt, int count) {
        State state = model.createNewState();
        state.resolveExecutionPolicy(ExecutionPolicy.builder().build());
        int stop = model.configuration().vocabularySize() - 1;
        List<Integer> out = new ArrayList<>();
        Sampler sampler =
                logits -> {
                    if (out.size() < count) {
                        int token = logits.argmax();
                        out.add(token);
                        return token;
                    }
                    return stop;
                };
        model.generateTokens(
                state,
                0,
                new ArrayList<>(prompt),
                Set.of(stop),
                prompt.size() + count + 2,
                sampler,
                false,
                t -> {});
        return out;
    }

    private static int firstDifference(List<Integer> a, List<Integer> b) {
        int i = 0;
        while (i < a.size() && i < b.size() && a.get(i).equals(b.get(i))) {
            i++;
        }
        return i;
    }

    private record Turn(GenerationResult result, List<Integer> tokens) {}

    private static Turn promptTurn(GenerationSession session, String prompt, int maxNew) {
        return turn(session, GenerationRequest.builder().prompt(prompt), maxNew);
    }

    private static Turn conversationTurn(GenerationSession session, String prompt, int maxNew) {
        return turn(
                session,
                GenerationRequest.builder()
                        .messages(List.of(ChatMessage.of(ChatRole.USER, prompt))),
                maxNew);
    }

    private static Turn turn(
            GenerationSession session, GenerationRequest.Builder request, int maxNew) {
        List<Integer> tokens = new ArrayList<>();
        GenerationResult result =
                session.generate(
                        request.maxNewTokens(maxNew)
                                .temperature(0f)
                                .seed(1234L)
                                .onEvent(event -> tokens.add(event.tokenId()))
                                .build());
        return new Turn(result, tokens);
    }
}

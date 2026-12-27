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

import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.function.IntConsumer;
import org.beehive.jitllm.inference.CancellableTokenConsumer;
import org.beehive.jitllm.inference.sampler.Sampler;
import org.beehive.jitllm.inference.sampler.SamplingParams;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.model.format.ChatFormat;
import org.beehive.jitllm.runtime.diagnostics.DiagnosticCode;
import org.beehive.jitllm.runtime.kv.KvLease;
import org.beehive.jitllm.runtime.metrics.MetricKey;
import org.beehive.jitllm.runtime.metrics.MetricsReport;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;

/**
 * One sequence, on today's {@code State} and execution plan.
 *
 * <p>Package-private: reached only as {@link GenerationSession}.
 *
 * <p>Not thread-safe, as the interface says. The session owns its {@code State} and, on the GPU
 * path, its execution plan — which is why {@link #close()} matters and why the model refuses to
 * close underneath it.
 */
final class DelegatingSession implements GenerationSession {

    private final DelegatingModel owner;
    private final Model model;
    private final boolean gpu;
    private final int contextLength;

    /**
     * How this session gets its state and its plan — legacy (owns both) or lowered (borrows both
     * from a binding domain).
     *
     * <p>A typed seam rather than a nullable {@code State} and a mode flag: what {@code close()}
     * releases differs between the two, and putting that difference in the types is what stops a
     * lowered session freeing device memory its siblings are still executing in.
     */
    private final SessionRuntime runtime;

    /** This sequence's claim on KV storage, from the session runtime the model handle owns. */
    private final KvLease lease;

    /** The only thing in the facade that names a chat format. */
    private final ConversationEncoder encoder;

    private int position;
    private boolean started;
    private boolean closed;

    /**
     * The exact tokens this session has fed to the model and got back from it, in order.
     *
     * <p><b>The unit of prefix reuse</b> [A1]. It is compared against the complete encoded model
     * input of the next {@code messages(.)} request — which includes the messages, the tool
     * specifications, the model-owned formatting and control tokens, the system content and every
     * previous assistant, tool-call and tool-result turn. Comparing messages instead would miss the
     * case that matters most: attaching a tool changes the encoded system content, so the input
     * diverges from its first tokens while the message list looks unchanged.
     *
     * <p>It tracks {@link #position} exactly, because position is what the key/value cache holds.
     * Grown only where position is.
     */
    private final EncodedPrefix encodedContext = new EncodedPrefix();

    /**
     * Tokens the next prompt-form turn must feed before its own: a previous answer whose reasoning
     * was dropped from the cache, and — after a family that cannot rewind was reset — everything
     * before it. Empty when the cache already holds the whole history.
     */
    private List<Integer> carriedHistory = List.of();

    /** Prompt tokens the current request found already in the cache; for the timings. */
    private int reusedPromptTokens;

    /**
     * Whether the last turn ended on a stop token. Only then is every retained token in the
     * key/value cache: a turn cut short by {@code maxNewTokens}, a stop sequence or a cancellation
     * ends with a sampled token the model has not consumed, and continuing from it resumes one
     * position off. A conversation request after such a turn keeps only the tokens before it.
     */
    private boolean lastTurnComplete = true;

    /**
     * Where the retained tokens sit in the key/value cache: token {@code i} is at position {@code i
     * + seedSlot}. One when the first turn fed the state's initial seed ahead of a prompt that does
     * not open with it — a loop that feeds seeds, on a family whose seed is a start-header token
     * its prompts do not repeat — and zero otherwise. Fixed by the first turn, because every later
     * turn continues from the next free position.
     */
    private int seedSlot;

    /**
     * How this session executes, resolved once at construction.
     *
     * <p>A value, not a lookup: the choices it carries were {@code static final} fields read from
     * system properties at class initialization, which no session could differ on and no test could
     * set in time. Nothing reads this per token.
     */
    private final ExecutionPolicy executionPolicy;

    /** Resolved once at construction; never re-read per generation. */
    private final ThinkingMode thinkingMode;

    DelegatingSession(
            DelegatingModel owner,
            Model model,
            boolean gpu,
            int contextLength,
            KvLease lease,
            ExecutionPolicy executionPolicy,
            ThinkingMode thinkingMode,
            ReasoningEffort reasoningEffort) {
        this.thinkingMode = thinkingMode;
        this.owner = owner;
        this.model = model;
        this.gpu = gpu;
        this.contextLength = contextLength;
        this.lease = lease;
        this.encoder =
                new ConversationEncoder(
                        model,
                        thinkingMode,
                        reasoningEffort,
                        EmbeddedTemplateEncoder.forSession(model, owner.info().source()));
        this.executionPolicy = executionPolicy;
        // The runtime decides what this session owns: its own state and plan, or a borrowed
        // workspace and a shared program.
        this.runtime = owner.newRuntime(model, lease, executionPolicy);
        // The runtime resolves the policy into whichever state it owns, before any plan is built:
        // a standalone session into its own, a lowered one not at all, because it borrows the
        // domain's workspace and only does so when the policies already agree.
    }

    /** This session's resolved policy. Package-private: it is not facade v1 surface. */
    ExecutionPolicy executionPolicy() {
        return executionPolicy;
    }

    /** The runtime this session executes with; {@link DecisionSession} drives it directly. */
    SessionRuntime runtime() {
        return runtime;
    }

    org.beehive.jitllm.model.Model model() {
        return model;
    }

    boolean onGpu() {
        return gpu;
    }

    int contextLength() {
        return contextLength;
    }

    ConversationEncoder encoder() {
        return encoder;
    }

    /**
     * The plan this session has been generating with, or {@code null} if it has not built one.
     * Package-private: not facade v1 surface, and never builds one, because asking {@link
     * SessionRuntime#plan()} would construct a plan on a session that never executed.
     */
    org.beehive.jitllm.backend.tornado.TornadoVMMasterPlan planIfBuilt() {
        return runtime.hasPlan() ? runtime.plan() : null;
    }

    @Override
    public org.beehive.jitllm.runtime.backend.ExecutionInfo prepare() {
        ensureUsable();
        if (gpu) {
            return runtime.plan().executionInfo();
        }
        return new org.beehive.jitllm.runtime.backend.ExecutionInfo(
                "CPU",
                System.getProperty("os.arch")
                        + " / "
                        + Runtime.getRuntime().availableProcessors()
                        + " logical processors",
                "Java " + System.getProperty("java.version"),
                "single-token",
                1,
                "FP32",
                "CPU kernels (no tensor-core MMA)",
                "CPU kernels",
                false,
                false);
    }

    /** Whether this session has checked its plan for performance cliffs. */
    private boolean cliffsChecked;

    /**
     * Reports the performance cliffs this session's plan falls into, the first time it is about to
     * generate. Only after the early returns: a request that returns without generating must not
     * build, or fail to build, a plan.
     */
    private void checkCliffsOnce() {
        if (cliffsChecked) {
            return;
        }
        cliffsChecked = true;
        org.beehive.jitllm.runtime.diagnostics.PerformanceCliffs.report(
                org.beehive.jitllm.runtime.diagnostics.PerformanceCliffs.detect(
                        org.beehive.jitllm.runtime.diagnostics.PerformanceCliffs.factsOf(
                                prepare(), gpu, owner.storageOptions())));
    }

    @Override
    public GenerationResult generate(GenerationRequest request) {
        ensureUsable();
        org.beehive.jitllm.runtime.diagnostics.JitllmEvents.Generation event =
                new org.beehive.jitllm.runtime.diagnostics.JitllmEvents.Generation();
        event.begin();
        GenerationResult result = null;
        Throwable failure = null;
        try {
            result = generateUnrecorded(request);
            return result;
        } catch (RuntimeException | Error thrown) {
            failure = thrown;
            throw thrown;
        } finally {
            // Committed whether the call returned or threw, so a failed generation still shows
            // on the timeline, with how long it ran before it failed.
            event.end();
            if (event.shouldCommit()) {
                event.architecture = model.getModelType().name();
                event.gpu = gpu;
                if (result != null) {
                    event.promptTokens = result.promptTokens();
                    event.generatedTokens = result.generatedTokens();
                    GenerationTimings t = result.timings();
                    event.prefillNanos = t.prefill().toNanos();
                    event.decodeNanos = t.decode().toNanos();
                    event.decodeTokensPerSecond = t.generatedTokensPerSecond();
                    event.finishReason = result.finishReason().name();
                } else {
                    event.finishReason = org.beehive.jitllm.runtime.diagnostics.JitllmEvents.ERROR;
                    event.failure = String.valueOf(failure);
                }
                event.commit();
            }
        }
    }

    private GenerationResult generateUnrecorded(GenerationRequest request) {

        // Cancelled before it started: return without touching the session's state.
        CancellationToken cancellation = request.cancellation();
        if (cancellation != null && cancellation.isCancelled()) {
            return new GenerationResult(
                    "",
                    0,
                    0,
                    FinishReason.CANCELLED,
                    new GenerationTimings(Duration.ZERO, Duration.ZERO, 0, 0));
        }

        // Checked before the prompt is encoded or any history is consumed, so a refused request
        // leaves the session as it found it.
        SamplingParams sampling =
                new SamplingParams(
                        request.temperature(),
                        request.topP(),
                        request.topK(),
                        request.minP(),
                        request.repeatPenalty(),
                        request.presencePenalty(),
                        request.frequencyPenalty(),
                        request.seed() != null ? request.seed() : System.nanoTime());
        // Device-side argmax returns a token id and never shows the host the scores, so a
        // processor here would be skipped without a word. Refuse instead. The session's policy is
        // the one the generation loops and logits layers read, after DeviceSamplingSupport has
        // sent a family that cannot sample on the device back to the host; the system property
        // is neither.
        if (!sampling.isPlain()
                && executionPolicy.samplingResidency()
                        == org.beehive.jitllm.runtime.policy.ExecutionPolicy.SamplingResidency
                                .DEVICE) {
            throw new IllegalArgumentException(
                    DiagnosticCode.REQUEST_INVALID.prefix()
                            + "topK, minP and the penalties need host sampling, but this session"
                            + " samples on the device (-Djitllm.deviceSample=true or"
                            + " SamplingResidency.DEVICE)");
        }

        boolean promptForm = request.messages() == null;
        boolean feedsSeed = runtime.continuationFeedsSeed(model, gpu, executionPolicy);
        List<Integer> promptTokens =
                promptForm ? encodePrompt(request) : encodeConversation(request, feedsSeed);
        // Where this turn starts writing, and what the loop is handed. The first turn starts at
        // zero with the whole prompt, and the loop decides whether the state's seed leads it. A
        // continuation starts at the next free position. A loop that feeds the seed there is given
        // the turn's first token as its seed and the rest as its prompt; one that does not is given
        // the whole prompt. Either way the turn's tokens land in consecutive positions right after
        // the retained ones, exactly once each, which a family with recurrent state depends on:
        // feeding the last token of the previous turn again would add it to that state twice.
        int start;
        List<Integer> loopPrompt;
        if (position == 0) {
            start = 0;
            loopPrompt = promptTokens;
            seedSlot =
                    feedsSeed
                                    && org.beehive.jitllm.inference.PromptIngestion.of(
                                                            runtime.seedToken(), promptTokens, 0)
                                                    .firstIndex()
                                            == 0
                            ? 1
                            : 0;
        } else {
            start = position + seedSlot;
            if (feedsSeed) {
                runtime.reseed(promptTokens.get(0));
                loopPrompt = promptTokens.subList(1, promptTokens.size());
            } else {
                loopPrompt = promptTokens;
            }
        }
        if (start + promptTokens.size() >= contextLength) {
            return new GenerationResult(
                    "",
                    promptTokens.size(),
                    0,
                    FinishReason.CONTEXT_FULL,
                    new GenerationTimings(Duration.ZERO, Duration.ZERO, promptTokens.size(), 0));
        }

        // The first generation is where a plan gets built; that is when its cliffs are reported.
        checkCliffsOnce();

        // Consumed by this turn's prompt, or superseded by a conversation-form request.
        carriedHistory = List.of();

        Sampler sampler = Sampler.select(model.configuration().vocabularySize(), sampling);

        // Tool-aware stop handling is a consequence of attaching tools, never an independent
        // choice, and the facade never exposes a stop-token set [§6].
        Set<Integer> stopTokens = encoder.stopTokens(!request.tools().isEmpty());

        TokenEventStream events =
                new TokenEventStream(
                        model.tokenizer(),
                        model.chatFormat().displayFilter(model.tokenizer()),
                        stopTokens,
                        request.stopSequences(),
                        request.onEvent(),
                        request.onToken());
        // With a cancellation token or stop sequences, the loops can see either through the
        // consumer
        // they already take, and stop after the token being delivered
        // (TokenGenerationLoop.cancellationRequested). A completed stop sequence ends generation
        // there instead of after maxNewTokens.
        var cancellable =
                cancellation == null && request.stopSequences().isEmpty()
                        ? null
                        : new CancellableTokenConsumer() {
                            private boolean cancelled;

                            @Override
                            public void accept(int token) {
                                events.accept(token);
                            }

                            @Override
                            public boolean cancellationRequested() {
                                if (events.stopSequenceHit()) {
                                    return true;
                                }
                                cancelled = cancellation != null && cancellation.isCancelled();
                                return cancelled;
                            }

                            boolean wasCancelled() {
                                return cancelled;
                            }
                        };
        IntConsumer onToken = cancellable == null ? events::accept : cancellable;

        // The session's logical values become current in whatever state it executes with. For a
        // borrowed workspace that is what keeps two sessions' conversations apart.
        runtime.beginTurn();

        // The loops take a position bound, not a token count: the budget is the positions the
        // prompt occupies plus the tokens asked for, capped by the session's context — exceeding
        // it would write past the key/value cache this session was sized for. A prompt that
        // opens with the token the state is seeded with occupies one position less (it is fed
        // once), so it is counted by what is ingested, not by its length; otherwise that position
        // would become one more generated token than the request asked for. A continuation on a
        // loop that feeds the seed has the same shape — the turn's first token is the seed — so it
        // is counted the same way; counting its whole length generated one token too many. A loop
        // that does not feed the seed (the Qwen-style loops) feeds the whole prompt and charges all
        // of it, at the first turn too, so counting one position less there made a first turn one
        // token short. The device prefill loop of most families feeds the seed once and still
        // charges the whole prompt, so its first turn is counted whole for the same reason.
        boolean chargesWholePrompt =
                start == 0 && runtime.chargesWholePrompt(model, gpu, executionPolicy);
        int ingested =
                !feedsSeed || chargesWholePrompt
                        ? promptTokens.size()
                        : start == 0
                                ? promptTokens.size()
                                        - org.beehive.jitllm.inference.PromptIngestion.of(
                                                        runtime.seedToken(), promptTokens, 0)
                                                .firstIndex()
                                : promptTokens.size() - 1;
        int budget = Math.min(start + ingested + request.maxNewTokens(), contextLength);
        List<Integer> responseTokens;
        if (gpu) {
            // The runtime already decided what this session executes with — its own state and plan,
            // or a binding domain's workspace and shared program. No mode check here.
            responseTokens =
                    runtime.generateOnGpu(
                            model, start, loopPrompt, stopTokens, budget, sampler, onToken);
        } else {
            responseTokens =
                    model.generateTokens(
                            runtime.executionState(),
                            start,
                            loopPrompt,
                            stopTokens,
                            budget,
                            sampler,
                            false,
                            onToken);
        }

        runtime.endTurn();

        boolean hitStopToken =
                !responseTokens.isEmpty() && stopTokens.contains(responseTokens.getLast());
        lastTurnComplete = hitStopToken;
        if (hitStopToken) {
            responseTokens.removeLast();
        }

        int responseStart = position + promptTokens.size();
        position += promptTokens.size() + responseTokens.size();
        // Before carryUnconsumedToken steps the position back over a token it carries: that token
        // still filled the context this turn.
        boolean contextFull = position + seedSlot >= contextLength;
        // Exactly what the key/value cache now holds, so the next conversation can be compared
        // against it. The terminal stop token is not here for the same reason it is not in
        // position: it was removed above.
        encodedContext.append(promptTokens);
        encodedContext.append(responseTokens);
        started = true;
        boolean rewound = promptForm && dropReasoningFromHistory(responseStart, responseTokens);
        // Whatever form this turn had: a prompt-form turn may follow a conversation-form one.
        if (!rewound) {
            carryUnconsumedToken(responseTokens);
        }

        // The stream drops a held terminal stop token and returns everything else, so the text and
        // the events cannot disagree: concatenating the events' non-empty text is this string.
        String completion = events.finish();

        FinishReason reason =
                hitStopToken
                        ? FinishReason.STOP_TOKEN
                        : contextFull ? FinishReason.CONTEXT_FULL : FinishReason.MAX_TOKENS;
        // A stop token still wins: the model had finished. A stop sequence wins too, since the
        // answer had already ended there. Use the loop's observation, not the live flag:
        // events.finish() can cancel from its final callback after decoding has ended.
        if (!hitStopToken && cancellable != null && cancellable.wasCancelled()) {
            reason = FinishReason.CANCELLED;
        }
        // The stream already ended the text where the stop sequence began; nothing past it was
        // published.
        if (events.stopSequenceHit()) {
            reason = FinishReason.STOP_SEQUENCE;
        }

        // Tool calls are extracted only when tools were supplied: a response that happens to
        // contain tool-shaped text was not answering a tool request, and reading it as one would
        // invent a call the caller never offered.
        List<ChatContent.ToolCall> toolCalls =
                request.tools().isEmpty() ? List.of() : encoder.extractToolCalls(completion);
        if (!toolCalls.isEmpty() && hitStopToken) {
            reason = FinishReason.TOOL_CALL;
        }

        return new GenerationResult(
                completion,
                promptTokens.size(),
                responseTokens.size(),
                reason,
                timings(promptTokens.size(), responseTokens.size(), reusedPromptTokens),
                toolCalls);
    }

    /**
     * Timings come from the metrics seam rather than from a stopwatch around the call, so the
     * prefill/decode split is the one the engine actually measured. {@code RunMetrics} is still
     * process-global, so a second session generating concurrently would overwrite these — one more
     * thing the engine tier fixes.
     */
    private GenerationTimings timings(int promptTokens, int generatedTokens, int reused) {
        MetricsReport report = org.beehive.jitllm.auxiliary.RunMetrics.report();
        return new GenerationTimings(
                Duration.ofNanos(report.valueOr(MetricKey.PREFILL_TIME, 0L)),
                Duration.ofNanos(report.valueOr(MetricKey.DECODE_TIME, 0L)),
                promptTokens,
                generatedTokens,
                reused);
    }

    /**
     * The model's own chat template, applied by the model. The first turn opens the conversation;
     * later turns continue it, which is why the beginning-of-text and the system prompt appear once
     * and not per request.
     */
    private List<Integer> encodePrompt(GenerationRequest request) {
        // A turn continues the session: everything it already holds is reused.
        reusedPromptTokens = position;
        ChatFormat chatFormat = model.chatFormat();
        List<Integer> tokens = new ArrayList<>();
        tokens.addAll(carriedHistory);
        if (started) {
            // The previous turn's response is in the cache without its terminator: the stop token
            // that ended it was dropped above, and a response cut by the budget never had one. A
            // new user turn written straight after it would continue an assistant message that
            // was never closed, and the model answers that malformed history by ending its next
            // turn early. Close it the way this format closes any assistant message, which is
            // also what the conversation form encodes, so the two forms keep one history.
            tokens.addAll(assistantTurnTerminator(chatFormat));
        } else {
            if (model.shouldAddBeginOfText()) {
                tokens.addAll(chatFormat.beginOfTextTokens());
            }
            if (model.shouldAddSystemPrompt() && request.systemPrompt() != null) {
                tokens.addAll(
                        chatFormat.encodeMessage(
                                new ChatFormat.Message(
                                        ChatFormat.Role.SYSTEM, request.systemPrompt())));
            } else if (model.shouldAddSystemPrompt()) {
                tokens.addAll(chatFormat.systemTurnWhenAbsent());
            }
        }
        tokens.addAll(
                chatFormat.encodeMessage(
                        new ChatFormat.Message(ChatFormat.Role.USER, request.prompt())));
        tokens.addAll(
                chatFormat.encodeHeader(new ChatFormat.Message(ChatFormat.Role.ASSISTANT, "")));
        // The prompt form gets the same reasoning control as the conversation form: it is session
        // configuration, and which request shape was used does not change it.
        encoder.appendThinkingControl(tokens);
        return tokens;
    }

    /**
     * Carries a cut-short turn's last token into the next turn.
     *
     * <p>A turn that ends without a stop token (the budget, a stop sequence, a cancellation) ends
     * with a sampled token the model never consumed, so it is not in the key/value cache, yet the
     * position counts it. Continuing there would leave its slot unwritten for every later token to
     * attend to. So the position steps back over it and the next turn feeds it first, as the
     * conversation form does through {@code EncodedPrefix.keepFor}. A conversation-form turn steps
     * back too, since the next request may be in the prompt form; a next conversation-form request
     * ignores the carried token and re-encodes it with the history, so for it the step back only
     * does early what {@code keepFor} would do. Not called when {@link #dropReasoningFromHistory}
     * already rewound: the answer it carries is fed whole, its last token included, and stepping
     * back again would drop a token the model did consume.
     */
    private void carryUnconsumedToken(List<Integer> responseTokens) {
        if (lastTurnComplete || responseTokens.isEmpty()) {
            return;
        }
        position--;
        encodedContext.truncate(encodedContext.size() - 1);
        carriedHistory = List.of(responseTokens.getLast());
        lastTurnComplete = true;
    }

    /**
     * Keeps only the answer of a reasoning turn in the history the next prompt-form turn sees.
     *
     * <p>A reasoning template renders earlier assistant turns without their reasoning, and the
     * model is trained on that shape. Left in the cache, the finished {@code <think>} block makes
     * it close its next turn right after reasoning, without an answer. The conversation form never
     * has the problem: it re-encodes the history the caller sends, reasoning and all as plain text.
     *
     * <p>A family whose state is positional drops the block by rewinding to where the response
     * began; the answer is fed again with the next turn. One that also carries recurrent state
     * cannot rewind, because that state has already consumed the reasoning, so it is reset and the
     * whole history, answer included, is fed again.
     *
     * @return whether the position moved back, which it does whenever there was a reasoning block
     *     to drop, even when the answer after it is empty
     */
    private boolean dropReasoningFromHistory(int responseStart, List<Integer> responseTokens) {
        List<Integer> answer = answerOf(responseTokens);
        if (answer == null) {
            return false;
        }
        if (canRewind()) {
            position = responseStart;
            encodedContext.truncate(responseStart);
            carriedHistory = answer;
            return true;
        }
        List<Integer> history = new ArrayList<>(encodedContext.tokens().subList(0, responseStart));
        history.addAll(answer);
        position = 0;
        encodedContext.clear();
        runtime.reset();
        carriedHistory = history;
        return true;
    }

    /**
     * What the next prompt keeps of {@code responseTokens}, or {@code null} to keep it all: the
     * format's own answer when it names one, otherwise everything after the reasoning block.
     */
    private List<Integer> answerOf(List<Integer> responseTokens) {
        java.util.Optional<List<Integer>> kept =
                model.chatFormat().historyOfResponse(responseTokens);
        if (kept.isPresent()) {
            return kept.get().equals(responseTokens) ? null : List.copyOf(kept.get());
        }
        int reasoningEnd = responseTokens.indexOf(model.chatFormat().reasoningEndToken());
        if (model.chatFormat().reasoningEndToken() < 0 || reasoningEnd < 0) {
            return null;
        }
        int answerStart = reasoningEnd + 1;
        // The template strips the whitespace that separates reasoning from the answer.
        while (answerStart < responseTokens.size()
                && model.tokenizer().decode(List.of(responseTokens.get(answerStart))).isBlank()) {
            answerStart++;
        }
        return List.copyOf(responseTokens.subList(answerStart, responseTokens.size()));
    }

    /**
     * The tokens that end an assistant message in this format: an empty assistant message minus its
     * header. Empty when the format does not render a message as its header followed by the
     * content, since no suffix can then be isolated.
     */
    private static List<Integer> assistantTurnTerminator(ChatFormat chatFormat) {
        List<Integer> header =
                chatFormat.encodeHeader(new ChatFormat.Message(ChatFormat.Role.ASSISTANT, ""));
        List<Integer> message =
                chatFormat.encodeMessage(new ChatFormat.Message(ChatFormat.Role.ASSISTANT, ""));
        if (message.size() < header.size() || !message.subList(0, header.size()).equals(header)) {
            return List.of();
        }
        return message.subList(header.size(), message.size());
    }

    /**
     * Encodes the whole conversation, and feeds the model only the part it does not already hold.
     *
     * <p>The session is a <b>cache, not a memory</b> [§2]: what it retains is derived from the
     * request and never added to it. So the encoded input is computed in full, every time, and the
     * only question is how much of it has to be sent again.
     *
     * <p><b>Reuse keeps the longest common encoded-token prefix.</b> When the input extends what
     * the session holds, only the new part is fed. When it diverges — an edited earlier turn, an
     * assistant turn the template renders differently from how it was generated, a different
     * question after the same system prompt — the session rewinds to where the two part and feeds
     * the rest (see {@link #rewindTo}). Correctness does not depend on detecting <i>why</i> it
     * diverged, only on never keeping a token the input does not repeat.
     *
     * <p>A family that carries recurrent state cannot rewind, because that state has already
     * consumed the tokens past the divergence; it starts over instead.
     */
    private List<Integer> encodeConversation(GenerationRequest request, boolean feedsSeed) {
        List<Integer> full = encoder.encode(request.messages(), request.tools());
        reusedPromptTokens = 0;
        if (encodedContext.isEmpty()) {
            // Nothing retained: a fresh session, or one just reset. There is nothing to diverge
            // from and nothing to undo, so the sequence is left exactly as the model set it up.
            return full;
        }
        // A loop that feeds a seed takes the turn's first token as one, so it needs two.
        int keep = encodedContext.keepFor(full, lastTurnComplete, canRewind(), feedsSeed ? 2 : 1);
        if (keep == 0) {
            resetForDivergence();
            return full;
        }
        if (keep < encodedContext.size()) {
            rewindTo(keep);
        }
        reusedPromptTokens = keep;
        return new ArrayList<>(full.subList(keep, full.size()));
    }

    /** Whether this session can return its key/value cache to an earlier position. */
    private boolean canRewind() {
        return model.configuration().recurrentStateBytes() == 0;
    }

    /**
     * Rewinds the sequence so that the first {@code keep} retained tokens are its whole history.
     *
     * <p>Attention reads the cache only up to the current position, and every slot from the new
     * position on is written again before it is read (see {@link #reset()}), so moving the position
     * back is the whole rewind for a family whose only per-sequence memory is the key/value cache.
     * The next turn then continues from there exactly as it would continue a history that had
     * always ended after {@code keep} tokens.
     */
    private void rewindTo(int keep) {
        position -= encodedContext.size() - keep;
        encodedContext.truncate(keep);
        lastTurnComplete = true;
    }

    /**
     * A transparent reset: the conversation diverged, so the retained prefix is worthless.
     *
     * <p>Not an error, and not visible to the caller except in timing. The same reset a caller can
     * ask for explicitly, minus the {@code ensureUsable()} that would be redundant here.
     */
    private void resetForDivergence() {
        carriedHistory = List.of();
        position = 0;
        started = false;
        encodedContext.clear();
        runtime.reset();
    }

    @Override
    public int position() {
        return position;
    }

    @Override
    public void reset() {
        ensureUsable();
        // Reset the sequence in place: position to zero, and the last token forgotten.
        //
        // The key/value contents are deliberately not cleared and the state is not replaced.
        // Attention reads the cache from 0 to the current position, so anything above the
        // position is unreachable — starting the sequence again makes the old contents
        // unreadable rather than merely stale.
        //
        // Keeping the state also keeps the execution plan valid, because the plan is bound to
        // this state's buffers. Replacing either meant tearing the plan down and rebuilding it
        // on the next generate, which TornadoVM refuses once the plan has been warmed up:
        //
        //     TornadoFailureException: reset() was called after warmup() on device
        //
        // so reset() left a GPU session unusable. It also made "start the conversation over"
        // cost a recompilation and a fresh device allocation, which is not what it means.
        position = 0;
        started = false;
        encodedContext.clear();
        // What a cut-short or reasoning turn left to feed with the next prompt belongs to the
        // conversation being dropped; fed after a reset it would open the new one.
        carriedHistory = List.of();
        lastTurnComplete = true;
        // Only this session's logical state. The lowered runtime deliberately does not reach into
        // the shared workspace here — that would be another session's turn.
        runtime.reset();
    }

    @Override
    public void close() {
        if (closed) {
            return; // idempotent
        }
        closed = true;
        runtime.close(); // releases what this session owns, never what it borrows
        owner.sessionClosed(this);
    }

    private void ensureUsable() {
        if (closed) {
            throw new IllegalStateException(
                    DiagnosticCode.USED_AFTER_CLOSE.message("session is closed"));
        }
        if (owner.isClosed()) {
            throw new IllegalStateException(
                    DiagnosticCode.USED_AFTER_CLOSE.message(
                            "the model this session belongs to is closed"));
        }
    }
}

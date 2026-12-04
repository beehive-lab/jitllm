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
import org.beehive.jitllm.inference.ContinuationFeed;
import org.beehive.jitllm.inference.sampler.Sampler;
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

    /**
     * Whether the last token of {@link #encodedContext} was sampled but never fed: the previous
     * turn was cut by its budget or cancelled. A turn that ended on its stop token fed it.
     */
    private boolean lastTokenPending;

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
        this.encoder = new ConversationEncoder(model, thinkingMode, reasoningEffort);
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

    @Override
    public GenerationResult generate(GenerationRequest request) {
        ensureUsable();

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

        boolean promptForm = request.messages() == null;
        // Decided before anything changes, so a request refused below leaves the session as it was.
        TurnPlan plan = promptForm ? planPrompt(request) : planConversation(request);
        int newTokens = plan.full().size() - plan.reused();
        if (plan.full().size() >= contextLength) {
            return new GenerationResult(
                    "",
                    newTokens,
                    0,
                    FinishReason.CONTEXT_FULL,
                    new GenerationTimings(Duration.ZERO, Duration.ZERO, newTokens, 0));
        }

        // Consumed by this turn's prompt, or superseded by a conversation-form request.
        carriedHistory = List.of();

        if (plan.reset()) {
            resetForDivergence();
        } else {
            // Rewound to the plan's start: everything from there on is fed again.
            position = plan.start();
            encodedContext.truncate(plan.start());
        }
        if (plan.seed() != null) {
            runtime.reseed(plan.seed());
        }
        List<Integer> promptTokens =
                new ArrayList<>(
                        plan.full()
                                .subList(
                                        plan.seed() != null ? plan.start() + 1 : plan.start(),
                                        plan.full().size()));

        Sampler sampler =
                Sampler.selectSampler(
                        model.configuration().vocabularySize(),
                        request.temperature(),
                        request.topP(),
                        request.seed() != null ? request.seed() : System.nanoTime());

        // Tool-aware stop handling is a consequence of attaching tools, never an independent
        // choice, and the facade never exposes a stop-token set [§6].
        Set<Integer> stopTokens = encoder.stopTokens(!request.tools().isEmpty());

        TokenEventStream events =
                new TokenEventStream(
                        model.tokenizer(),
                        model.chatFormat().displayFilter(model.tokenizer()),
                        stopTokens,
                        request.onEvent(),
                        request.onToken());
        // With a cancellation token, the loops can see it through the consumer they already take,
        // and stop after the token being delivered (TokenGenerationLoop.cancellationRequested).
        var cancellable =
                cancellation == null
                        ? null
                        : new CancellableTokenConsumer() {
                            private boolean cancelled;

                            @Override
                            public void accept(int token) {
                                events.accept(token);
                            }

                            @Override
                            public boolean cancellationRequested() {
                                cancelled = cancellation.isCancelled();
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
        // would become one more generated token than the request asked for.
        int ingested =
                promptTokens.size()
                        - org.beehive.jitllm.inference.PromptIngestion.of(
                                        runtime.executionState(), promptTokens, position)
                                .firstIndex();
        int budget = Math.min(position + ingested + request.maxNewTokens(), contextLength);
        List<Integer> responseTokens;
        if (gpu) {
            // The runtime already decided what this session executes with — its own state and plan,
            // or a binding domain's workspace and shared program. No mode check here.
            responseTokens =
                    runtime.generateOnGpu(
                            model, position, promptTokens, stopTokens, budget, sampler, onToken);
        } else {
            responseTokens =
                    model.generateTokens(
                            runtime.executionState(),
                            position,
                            promptTokens,
                            stopTokens,
                            budget,
                            sampler,
                            false,
                            onToken);
        }

        runtime.endTurn();

        boolean hitStopToken =
                !responseTokens.isEmpty() && stopTokens.contains(responseTokens.getLast());
        if (hitStopToken) {
            responseTokens.removeLast();
        }

        int responseStart = plan.full().size();
        position = responseStart + responseTokens.size();
        // Exactly what the key/value cache now holds, so the next conversation can be compared
        // against it. The terminal stop token is not here for the same reason it is not in
        // position: it was removed above.
        encodedContext.append(plan.full().subList(plan.start(), plan.full().size()));
        encodedContext.append(responseTokens);
        // A turn that ended on its stop token fed its last kept token before sampling the stop;
        // one cut by the budget or cancelled sampled it and stopped. Only the first is in the
        // cache.
        lastTokenPending = !hitStopToken && !responseTokens.isEmpty();
        started = true;
        if (promptForm) {
            dropReasoningFromHistory(responseStart, responseTokens);
        }

        // The stream drops a held terminal stop token and returns everything else, so the text and
        // the events cannot disagree: concatenating the events' non-empty text is this string.
        String completion = events.finish();

        FinishReason reason =
                hitStopToken
                        ? FinishReason.STOP_TOKEN
                        : position >= contextLength
                                ? FinishReason.CONTEXT_FULL
                                : FinishReason.MAX_TOKENS;
        // A stop token still wins: the model had finished. A stop sequence found below wins too,
        // since the answer had already ended there. Use the loop's observation, not the live
        // flag: events.finish() can cancel from its final callback after decoding has ended.
        if (!hitStopToken && cancellable != null && cancellable.wasCancelled()) {
            reason = FinishReason.CANCELLED;
        }

        String truncated = applyStopSequences(completion, request.stopSequences());
        if (truncated.length() < completion.length()) {
            reason = FinishReason.STOP_SEQUENCE;
            completion = truncated;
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
                newTokens,
                responseTokens.size(),
                reason,
                timings(newTokens, responseTokens.size()),
                toolCalls);
    }

    /**
     * Stop sequences are applied to the produced text rather than used to halt generation. The
     * result is the same text a caller would have got, at the cost of tokens that were generated
     * and then discarded. (The loops can now stop early, through {@link CancellationToken};
     * stopping on a sequence would additionally need the decoded text inside the loop.)
     */
    private static String applyStopSequences(String text, List<String> stopSequences) {
        int cut = -1;
        for (String stop : stopSequences) {
            if (stop == null || stop.isEmpty()) {
                continue;
            }
            int index = text.indexOf(stop);
            if (index >= 0 && (cut < 0 || index < cut)) {
                cut = index;
            }
        }
        return cut < 0 ? text : text.substring(0, cut);
    }

    /**
     * Timings come from the metrics seam rather than from a stopwatch around the call, so the
     * prefill/decode split is the one the engine actually measured. {@code RunMetrics} is still
     * process-global, so a second session generating concurrently would overwrite these — one more
     * thing the engine tier fixes.
     */
    private GenerationTimings timings(int promptTokens, int generatedTokens) {
        MetricsReport report = org.beehive.jitllm.auxiliary.RunMetrics.report();
        return new GenerationTimings(
                Duration.ofNanos(report.valueOr(MetricKey.PREFILL_TIME, 0L)),
                Duration.ofNanos(report.valueOr(MetricKey.DECODE_TIME, 0L)),
                promptTokens,
                generatedTokens);
    }

    /**
     * The model's own chat template, applied by the model. The first turn opens the conversation;
     * later turns continue it, which is why the beginning-of-text and the system prompt appear once
     * and not per request.
     */
    private List<Integer> encodePrompt(GenerationRequest request) {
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
     * <p>The rewind leaves the generation seed alone, and that is only correct because the next
     * turn never trusts it: {@link #planContinuation} always re-feeds the last retained token (here
     * the last prompt token, at {@code responseStart - 1}) and, for a loop that feeds the seed,
     * reseeds with exactly that token. Before it did, a Llama-style loop fed the seed it was left
     * with — the last <i>reasoning</i> token — at {@code responseStart}, one slot ahead of the
     * answer.
     */
    private void dropReasoningFromHistory(int responseStart, List<Integer> responseTokens) {
        List<Integer> answer = answerOf(responseTokens);
        if (answer == null) {
            return;
        }
        lastTokenPending = false; // the last prompt token was fed: it produced the response
        if (canRewind()) {
            position = responseStart;
            encodedContext.truncate(responseStart);
            carriedHistory = answer;
            return;
        }
        List<Integer> history = new ArrayList<>(encodedContext.tokens().subList(0, responseStart));
        history.addAll(answer);
        position = 0;
        encodedContext.clear();
        runtime.reset();
        carriedHistory = history;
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
     * What one turn feeds, decided before anything about the session changes.
     *
     * @param full the complete model input this turn continues from: everything the cache should
     *     hold before the response
     * @param start the position the turn starts at, and how much of {@link #encodedContext} it
     *     keeps; every token of {@code full} from here on is fed
     * @param reused how many tokens of {@code full} were already in the cache — what the result
     *     does not count as prompt tokens
     * @param reset whether the sequence is reset first ({@code start} is then 0)
     * @param seed for a loop that feeds the seed first: the token to reseed with, {@code
     *     full[start]}, which the loop then writes at {@code start}; {@code null} to leave the seed
     *     as the previous turn left it
     */
    private record TurnPlan(
            List<Integer> full, int start, int reused, boolean reset, Integer seed) {}

    /**
     * The model's own chat template, continuing whatever the cache holds: the prompt form always
     * extends the session's history, so the whole retained context is the common prefix.
     */
    private TurnPlan planPrompt(GenerationRequest request) {
        List<Integer> full = new ArrayList<>(encodedContext.tokens());
        full.addAll(encodePrompt(request));
        return planContinuation(full, encodedContext.size());
    }

    /**
     * Encodes the whole conversation, and feeds the model only the part it does not already hold.
     *
     * <p>The session is a <b>cache, not a memory</b> [§2]: what it retains is derived from the
     * request and never added to it. So the encoded input is computed in full, every time, and the
     * only question is how much of it has to be sent again.
     *
     * <p><b>What is reused is the longest common encoded-token prefix</b>, when the family's state
     * is purely positional: an edited last user turn, or a reasoning model's previous answer
     * replayed without its {@code <think>} block, keeps everything up to where the encodings part.
     * A family that also carries recurrent state cannot rewind — that state has consumed every
     * token — so it reuses only an exact prefix of everything retained, and any divergence resets
     * and re-encodes from the start. Correctness does not depend on detecting <i>why</i> it
     * diverged.
     */
    private TurnPlan planConversation(GenerationRequest request) {
        List<Integer> full = encoder.encode(request.messages(), request.tools());
        return planContinuation(full, encodedContext.commonPrefixLength(full));
    }

    /**
     * Where a turn whose input is {@code full} starts, given that the cache holds its first {@code
     * common} tokens.
     *
     * <h2>The slot mapping</h2>
     *
     * <p>Slot {@code i} of the key/value cache holds {@code encodedContext[i]}, for every {@code i}
     * below {@link #position} — except possibly the last, which is <b>pending</b> when the previous
     * turn was cut by the budget or cancelled: the loops sample that token and stop without feeding
     * it. A turn therefore never starts at {@code common}; it starts one earlier, at {@code R =
     * common - 1}, and writes {@code full[R]} into slot {@code R} again. For a slot that was
     * written, that recomputes the same entry from the same token and the same prefix; for a
     * pending one, it is the write that was missing.
     *
     * <p>How {@code full[R]} reaches slot {@code R} depends on the generation loop (see {@link
     * org.beehive.jitllm.inference.ContinuationFeed}):
     *
     * <ul>
     *   <li><b>Seed first</b> (Llama, Mistral, Devstral, Phi3, Granite; every GPU prefill/decode
     *       loop): at {@code startPosition > 0} the loop feeds the seed at the start position and
     *       the prompt after it, so the seed is {@code full[R]} and the prompt {@code full[R+1..]}.
     *       The loops leave the seed as the last token they sampled — already in the cache after a
     *       stop, pending after a budget cut — so continuing at {@code position} with it, as this
     *       session used to, wrote that token a second time at {@code position} (or left {@code
     *       position - 1} unwritten) and shifted the whole new turn one slot to the right.
     *   <li><b>Prompt only</b> (the Qwen 3 loops: Qwen2/3, Gemma 4, DeepSeek2, LFM2, gpt-oss): the
     *       seed is never fed after position 0, so the prompt is {@code full[R..]} and the seed is
     *       left alone.
     * </ul>
     *
     * <p>The seed-is-BOS distinction ({@code PromptIngestion.firstIndex() == 1}) only matters at
     * position 0, where both conventions feed a prompt that opens with its seed once. A rewind to
     * {@code R >= 1} never sees it, which is why a common prefix shorter than two tokens resets
     * instead.
     */
    private TurnPlan planContinuation(List<Integer> full, int common) {
        if (encodedContext.isEmpty()) {
            // Nothing retained: a fresh session, or one just reset. There is nothing to diverge
            // from and nothing to undo, so the sequence is left exactly as the model set it up.
            return new TurnPlan(full, 0, 0, false, null);
        }
        ContinuationFeed feed = continuationFeed();
        if (canRewind()) {
            boolean seedFirst = feed == ContinuationFeed.SEED_THEN_PROMPT;
            // At least one token of full must be left for the prompt itself.
            int start = Math.min(common - 1, full.size() - (seedFirst ? 2 : 1));
            if (start < 1) {
                return new TurnPlan(full, 0, 0, true, null);
            }
            return new TurnPlan(full, start, common, false, seedFirst ? full.get(start) : null);
        }
        // Cannot rewind: reuse only an exact prefix of everything retained.
        if (common < encodedContext.size()) {
            return new TurnPlan(full, 0, 0, true, null);
        }
        int start = encodedContext.size();
        if (feed == ContinuationFeed.PROMPT_ONLY && lastTokenPending) {
            // Never consumed — not by the cache, not by recurrent state — so feeding it now is not
            // a rewind. It is the write the previous turn skipped.
            start--;
        }
        return new TurnPlan(full, start, encodedContext.size(), false, null);
    }

    /** The loop convention this session's state last ran with, or {@code null} if none yet. */
    private ContinuationFeed continuationFeed() {
        org.beehive.jitllm.inference.state.State state = runtime.executionState();
        return state == null ? null : state.continuationFeed();
    }

    /**
     * Whether the cache can be rewound: the family's state is purely positional, and the loop has
     * said where it puts a continuation's tokens.
     */
    private boolean canRewind() {
        return model.configuration().recurrentStateBytes() == 0 && continuationFeed() != null;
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
        lastTokenPending = false;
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
        lastTokenPending = false;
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

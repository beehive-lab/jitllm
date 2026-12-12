/*
 * Copyright 2023-present the original author or authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package org.beehive.jitllm.springai;

import io.micrometer.observation.Observation;
import io.micrometer.observation.ObservationRegistry;
import io.micrometer.observation.contextpropagation.ObservationThreadLocalAccessor;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Path;
import java.util.List;
import java.util.Objects;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.locks.ReentrantLock;
import java.util.function.Consumer;
import org.beehive.jitllm.api.CancellationToken;
import org.beehive.jitllm.api.GenerationEvent;
import org.beehive.jitllm.api.GenerationRequest;
import org.beehive.jitllm.api.GenerationResult;
import org.beehive.jitllm.api.GenerationSession;
import org.beehive.jitllm.api.InsufficientDeviceMemoryException;
import org.beehive.jitllm.api.LocalModel;
import org.beehive.jitllm.api.LocalModels;
import org.beehive.jitllm.api.ModelOptions;
import org.beehive.jitllm.api.TextGenerationModel;
import org.beehive.jitllm.api.ThinkingMode;
import org.beehive.jitllm.runtime.backend.BackendId;
import org.beehive.jitllm.runtime.memory.MemoryPlan;
import org.jspecify.annotations.Nullable;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.part.ReasoningPart;
import org.springframework.ai.chat.metadata.ChatGenerationMetadata;
import org.springframework.ai.chat.metadata.ChatResponseMetadata;
import org.springframework.ai.chat.metadata.DefaultUsage;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.model.Generation;
import org.springframework.ai.chat.model.MessageAggregator;
import org.springframework.ai.chat.observation.ChatModelObservationContext;
import org.springframework.ai.chat.observation.ChatModelObservationConvention;
import org.springframework.ai.chat.observation.ChatModelObservationDocumentation;
import org.springframework.ai.chat.observation.DefaultChatModelObservationConvention;
import org.springframework.ai.chat.prompt.ChatOptions;
import org.springframework.ai.chat.prompt.Prompt;
import org.springframework.ai.model.tool.ToolCallingManager;
import org.springframework.ai.tool.definition.ToolDefinition;
import org.springframework.util.Assert;
import org.springframework.util.CollectionUtils;
import reactor.core.publisher.Flux;
import reactor.core.publisher.FluxSink;
import reactor.core.scheduler.Schedulers;

/**
 * {@link ChatModel} backed by <a href="https://github.com/beehive-lab/jitllm">jitLLM</a>, which
 * runs GGUF models in-process on the CPU or, through TornadoVM, on a GPU.
 *
 * <p>Supports synchronous and streaming chat, tool calling (the model returns tool calls; executing
 * them is the caller's, as with every Spring AI chat model) and separation of {@code <think>}
 * content, which is returned as the assistant message's {@link ReasoningPart}s ({@link
 * AssistantMessage#getReasoning()}): whole from {@code call}, and as reasoning chunks, separate
 * from the answer's, from {@code stream}. The engine runs one request at a time; this class
 * serializes requests.
 *
 * <p>For the GPU, start the JVM through TornadoVM's {@code tornado} launcher with {@code
 * -Duse.tornadovm=true}. The backend (CUDA, OpenCL or Metal) is whichever one the TornadoVM SDK
 * provides.
 *
 * @author Yuheng Zhou
 * @author Michalis Papadimitriou
 * @since 3.1.1
 */
public final class JitLlmChatModel implements ChatModel, AutoCloseable {

    /** The provider name used in observations and response metadata. */
    public static final String PROVIDER = "jitllm";

    private static final Logger logger = LoggerFactory.getLogger(JitLlmChatModel.class);

    private static final ChatModelObservationConvention DEFAULT_OBSERVATION_CONVENTION =
            new DefaultChatModelObservationConvention();

    private static final ToolCallingManager DEFAULT_TOOL_CALLING_MANAGER =
            ToolCallingManager.builder().build();

    private final TextGenerationModel model;

    private final JitLlmChatOptions defaultOptions;

    private final ToolCallingManager toolCallingManager;

    private final ObservationRegistry observationRegistry;

    private final String modelName;

    private final boolean onGpu;

    private final boolean reasoningMayOpenInPrompt;

    private final JitLlmResponseParser responseParser = new JitLlmResponseParser();

    // The engine runs one generation at a time on a session.
    private final ReentrantLock lock = new ReentrantLock();

    private final AtomicBoolean unsupportedOptionsWarned = new AtomicBoolean();

    // Requests running or waiting for the lock, so that close() can stop them rather than wait.
    private final Set<CancellationToken> inFlight = ConcurrentHashMap.newKeySet();

    private volatile boolean closing;

    private @Nullable GenerationSession session;

    private boolean closed;

    private ChatModelObservationConvention observationConvention = DEFAULT_OBSERVATION_CONVENTION;

    JitLlmChatModel(
            TextGenerationModel model,
            String modelName,
            boolean onGpu,
            JitLlmChatOptions defaultOptions,
            ToolCallingManager toolCallingManager,
            ObservationRegistry observationRegistry) {
        this(
                model,
                modelName,
                onGpu,
                false,
                defaultOptions,
                toolCallingManager,
                observationRegistry);
    }

    JitLlmChatModel(
            TextGenerationModel model,
            String modelName,
            boolean onGpu,
            boolean reasoningMayOpenInPrompt,
            JitLlmChatOptions defaultOptions,
            ToolCallingManager toolCallingManager,
            ObservationRegistry observationRegistry) {
        this.model = Objects.requireNonNull(model, "model must not be null");
        this.modelName = modelName;
        this.onGpu = onGpu;
        this.reasoningMayOpenInPrompt = reasoningMayOpenInPrompt;
        this.defaultOptions =
                Objects.requireNonNull(defaultOptions, "defaultOptions must not be null");
        this.toolCallingManager =
                Objects.requireNonNull(toolCallingManager, "toolCallingManager must not be null");
        this.observationRegistry =
                Objects.requireNonNull(observationRegistry, "observationRegistry must not be null");
    }

    public static Builder builder() {
        return new Builder();
    }

    @Override
    public ChatResponse call(Prompt prompt) {
        Prompt requestPrompt = buildRequestPrompt(prompt);
        ChatModelObservationContext observationContext =
                ChatModelObservationContext.builder()
                        .prompt(requestPrompt)
                        .provider(PROVIDER)
                        .build();
        ChatResponse response =
                ChatModelObservationDocumentation.CHAT_MODEL_OPERATION
                        .observation(
                                this.observationConvention,
                                DEFAULT_OBSERVATION_CONVENTION,
                                () -> observationContext,
                                this.observationRegistry)
                        .observe(
                                () -> {
                                    GenerationResult result = generate(requestPrompt, null, null);
                                    ChatResponse chatResponse = toChatResponse(result, false);
                                    observationContext.setResponse(chatResponse);
                                    return chatResponse;
                                });
        return Objects.requireNonNull(response);
    }

    @Override
    public Flux<ChatResponse> stream(Prompt prompt) {
        return Flux.deferContextual(
                contextView -> {
                    Prompt requestPrompt = buildRequestPrompt(prompt);
                    ChatModelObservationContext observationContext =
                            ChatModelObservationContext.builder()
                                    .prompt(requestPrompt)
                                    .provider(PROVIDER)
                                    .streaming(true)
                                    .build();
                    Observation observation =
                            ChatModelObservationDocumentation.CHAT_MODEL_OPERATION.observation(
                                    this.observationConvention,
                                    DEFAULT_OBSERVATION_CONVENTION,
                                    () -> observationContext,
                                    this.observationRegistry);
                    Observation parentObservation =
                            contextView.getOrDefault(ObservationThreadLocalAccessor.KEY, null);
                    observation.parentObservation(parentObservation).start();

                    Flux<ChatResponse> chunks =
                            Flux.<ChatResponse>create(
                                            sink -> streamInto(requestPrompt, sink),
                                            FluxSink.OverflowStrategy.BUFFER)
                                    .subscribeOn(Schedulers.boundedElastic())
                                    .doOnError(observation::error)
                                    .doFinally(signal -> observation.stop())
                                    .contextWrite(
                                            ctx ->
                                                    ctx.put(
                                                            ObservationThreadLocalAccessor.KEY,
                                                            observation));
                    return new MessageAggregator()
                            .aggregate(chunks, observationContext::setResponse);
                });
    }

    @Override
    public JitLlmChatOptions getOptions() {
        return this.defaultOptions;
    }

    /**
     * Whether the loaded model's chat format supports tool calling. A request that offers tools to
     * a model without it (Mistral and Phi-3, for example) fails with an {@link
     * UnsupportedOperationException}.
     *
     * @return whether requests may offer tools
     */
    public boolean supportsToolCalling() {
        return this.model.info().capabilities().toolCalling();
    }

    /**
     * Use the provided convention for reporting observation data.
     *
     * @param observationConvention the provided convention
     */
    public void setObservationConvention(ChatModelObservationConvention observationConvention) {
        Assert.notNull(observationConvention, "observationConvention cannot be null");
        this.observationConvention = observationConvention;
    }

    /**
     * Releases the model and its accelerator resources. Requests still running are cancelled rather
     * than run to {@code maxTokens}.
     */
    @Override
    public void close() {
        this.closing = true;
        this.inFlight.forEach(CancellationToken::cancel);
        this.lock.lock();
        try {
            if (this.closed) {
                return;
            }
            this.closed = true;
            // The engine refuses to close a model with a live session.
            if (this.session != null) {
                this.session.close();
                this.session = null;
            }
            this.model.close();
        } finally {
            this.lock.unlock();
        }
    }

    private void streamInto(Prompt prompt, FluxSink<ChatResponse> sink) {
        AtomicBoolean cancelled = new AtomicBoolean();
        // A subscriber that cancels (a client that disconnected, take(n)) stops the generation
        // itself, rather than leaving the GPU to run to maxTokens for nobody.
        CancellationToken cancellation = new CancellationToken();
        sink.onDispose(
                () -> {
                    cancelled.set(true);
                    cancellation.cancel();
                });
        try {
            if (!resolveTools(prompt).isEmpty()) {
                // Tool calls are only known once generation ends, so a request that offers tools
                // is answered in one chunk.
                GenerationResult result = generate(prompt, cancellation, null);
                if (!cancelled.get()) {
                    sink.next(toChatResponse(result, false));
                    sink.complete();
                }
                return;
            }
            ThinkingFilter filter = new ThinkingFilter(this.reasoningMayOpenInPrompt);
            GenerationResult result =
                    generate(
                            prompt,
                            cancellation,
                            event -> emit(sink, cancelled, filter.accept(event.text())));
            emit(sink, cancelled, filter.finish());
            if (!cancelled.get()) {
                sink.next(toChatResponse(result, true));
                sink.complete();
            }
        } catch (RuntimeException ex) {
            if (!cancelled.get()) {
                sink.error(ex);
            }
        } catch (Error ex) {
            // An Error (a missing TornadoVM class, say) would end the scheduler's task and leave
            // the subscriber waiting forever, and Reactor drops JVM-fatal errors such as
            // LinkageError rather than signalling them, so it is wrapped.
            if (!cancelled.get()) {
                sink.error(new IllegalStateException("jitLLM generation failed: " + ex, ex));
            }
        }
    }

    /** Sends a delta's reasoning, then its answer text, each as a chunk of its own. */
    private static void emit(
            FluxSink<ChatResponse> sink, AtomicBoolean cancelled, ThinkingFilter.Delta delta) {
        if (cancelled.get()) {
            return;
        }
        if (!delta.reasoning().isEmpty()) {
            AssistantMessage reasoning =
                    AssistantMessage.builder()
                            .reasoning(ReasoningPart.of(delta.reasoning()))
                            .build();
            sink.next(new ChatResponse(List.of(new Generation(reasoning))));
        }
        if (!delta.text().isEmpty()) {
            sink.next(
                    new ChatResponse(List.of(new Generation(new AssistantMessage(delta.text())))));
        }
    }

    private GenerationResult generate(
            Prompt prompt,
            @Nullable CancellationToken cancellation,
            @Nullable Consumer<GenerationEvent> onEvent) {
        JitLlmChatOptions options = (JitLlmChatOptions) Objects.requireNonNull(prompt.getOptions());
        warnUnsupportedOptions(options);

        GenerationRequest.Builder request =
                GenerationRequest.builder()
                        .messages(JitLlmConversions.toEngineMessages(prompt.getInstructions()));
        if (options.getMaxTokens() != null) {
            request.maxNewTokens(options.getMaxTokens());
        }
        if (options.getTemperature() != null) {
            request.temperature(options.getTemperature().floatValue());
        }
        if (options.getTopP() != null) {
            request.topP(options.getTopP().floatValue());
        }
        if (options.getSeed() != null) {
            request.seed(options.getSeed());
        }
        if (!CollectionUtils.isEmpty(options.getStopSequences())) {
            request.stopSequences(options.getStopSequences());
        }
        List<ToolDefinition> tools = resolveTools(prompt);
        if (!tools.isEmpty()) {
            request.tools(JitLlmConversions.toEngineTools(tools));
        }
        if (onEvent != null) {
            request.onEvent(onEvent);
        }
        CancellationToken token = (cancellation != null) ? cancellation : new CancellationToken();
        request.cancellation(token);

        this.inFlight.add(token);
        if (this.closing) {
            token.cancel();
        }
        this.lock.lock();
        try {
            Assert.state(!this.closed, "the model is closed");
            if (this.session == null) {
                this.session = this.model.newSession();
            }
            // The caller sends the whole conversation on every request, and the session
            // keeps its own history; without a reset each request would append the
            // conversation again. The engine reuses the encoded prefix when one request
            // extends the last.
            this.session.reset();
            GenerationResult result;
            try {
                result = this.session.generate(request.build());
            } catch (InsufficientDeviceMemoryException ex) {
                // On the GPU the engine builds the execution plan, and allocates most of
                // the device memory, on the first request.
                throw new IllegalStateException(
                        Builder.doesNotFit(this.modelName, ex.plan(), ex.getMessage()), ex);
            }
            switch (result.finishReason()) {
                case MAX_TOKENS ->
                        logger.warn(
                                "Generation stopped after reaching maxTokens ({}), so the response is truncated",
                                options.getMaxTokens());
                case CONTEXT_FULL ->
                        logger.warn(
                                "Generation stopped because the context window is full, so the response is truncated");
                default -> {}
            }
            return result;
        } finally {
            this.lock.unlock();
            this.inFlight.remove(token);
        }
    }

    private List<ToolDefinition> resolveTools(Prompt prompt) {
        return this.toolCallingManager.resolveToolDefinitions(
                (JitLlmChatOptions) Objects.requireNonNull(prompt.getOptions()));
    }

    private ChatResponse toChatResponse(GenerationResult result, boolean finalStreamChunk) {
        List<AssistantMessage.ToolCall> toolCalls =
                JitLlmConversions.toSpringToolCalls(result.toolCalls());
        JitLlmResponseParser.ParsedResponse parsed = this.responseParser.parse(result.text());
        // A final stream chunk carries metadata only: its text and reasoning were already streamed.
        String content = (finalStreamChunk || !toolCalls.isEmpty()) ? "" : parsed.content();
        AssistantMessage.Builder<?> message = AssistantMessage.builder();
        if (!finalStreamChunk && parsed.thinking() != null) {
            message.reasoning(ReasoningPart.of(parsed.thinking()));
        }
        message.content(content).toolCalls(toolCalls);
        ChatGenerationMetadata generationMetadata =
                ChatGenerationMetadata.builder()
                        .finishReason(JitLlmConversions.toSpringFinishReason(result.finishReason()))
                        .build();
        ChatResponseMetadata.Builder metadata =
                ChatResponseMetadata.builder()
                        .model(this.modelName)
                        .usage(new DefaultUsage(result.promptTokens(), result.generatedTokens()))
                        .keyValue("on-gpu", this.onGpu)
                        .keyValue(
                                "prompt-tokens-per-second",
                                result.timings().promptTokensPerSecond())
                        .keyValue(
                                "generated-tokens-per-second",
                                result.timings().generatedTokensPerSecond());
        if (result.timings().speculative()) {
            metadata.keyValue("speculative-drafted-tokens", result.timings().draftedTokens())
                    .keyValue("speculative-accepted-tokens", result.timings().acceptedDraftTokens())
                    .keyValue("speculative-target-passes", result.timings().targetPasses());
        }
        return new ChatResponse(
                List.of(new Generation(message.build(), generationMetadata)), metadata.build());
    }

    /** The request's options: the prompt's merged over this model's defaults. */
    private Prompt buildRequestPrompt(Prompt prompt) {
        Assert.notNull(prompt, "prompt must not be null");
        Assert.notEmpty(prompt.getInstructions(), "prompt must contain at least one message");
        JitLlmChatOptions.Builder options = this.defaultOptions.mutate();
        ChatOptions runtimeOptions = prompt.getOptions();
        if (runtimeOptions != null) {
            options.combineWith(runtimeOptions.mutate());
        }
        return prompt.mutate().chatOptions(options.build()).build();
    }

    private void warnUnsupportedOptions(JitLlmChatOptions options) {
        if ((options.getTopK() != null
                        || options.getFrequencyPenalty() != null
                        || options.getPresencePenalty() != null)
                && this.unsupportedOptionsWarned.compareAndSet(false, true)) {
            logger.warn(
                    "Ignoring topK, frequencyPenalty and presencePenalty: jitLLM's sampler does not support them");
        }
    }

    /**
     * Splits streamed text into the answer and the reasoning inside {@code <think>} blocks, holding
     * back a partial tag until the next token shows whether it is one. Each character is examined a
     * bounded number of times, so splitting stays linear in the length of the output. Leading
     * whitespace of the answer and of each block is dropped, and whitespace before a closing tag
     * too, so the streamed reasoning matches what {@link JitLlmResponseParser} returns.
     *
     * <p>When the prompt may already have opened the block (GLM-4 and LFM2 put {@code <think>} in
     * the generation prompt), the output starts with the reasoning and contains only {@code
     * </think>}. A filter told so holds its output until it sees an opening tag (an ordinary
     * block), a closing tag (everything before it was reasoning), or the end of the output.
     */
    static final class ThinkingFilter {

        private static final String OPEN = "<think>";

        private static final String CLOSE = "</think>";

        /** What a delta made certain: answer text and reasoning text, either possibly empty. */
        record Delta(String text, String reasoning) {}

        private enum State {
            /** The output may start inside a block the prompt opened. */
            MAYBE_PRIMED,
            VISIBLE,
            THINKING
        }

        /** Text received but not yet emitted or discarded. */
        private final StringBuilder pending = new StringBuilder();

        private State state;

        /** In {@link State#MAYBE_PRIMED}, where the search for {@code </think>} resumes. */
        private int primedScan;

        /** Whether any answer text has been emitted. */
        private boolean started;

        /** Whether the current block has emitted reasoning. */
        private boolean blockStarted;

        /** Whether any block has emitted reasoning; later blocks are separated by a blank line. */
        private boolean reasoned;

        ThinkingFilter() {
            this(false);
        }

        ThinkingFilter(boolean mayStartInReasoning) {
            this.state = mayStartInReasoning ? State.MAYBE_PRIMED : State.VISIBLE;
        }

        /** The answer and reasoning text this delta makes certain. */
        Delta accept(String delta) {
            this.pending.append(delta);
            return drain(false);
        }

        /** The answer and reasoning text still held back, once the output is complete. */
        Delta finish() {
            return drain(true);
        }

        private Delta drain(boolean end) {
            StringBuilder text = new StringBuilder();
            StringBuilder reasoning = new StringBuilder();
            boolean progress = true;
            while (progress) {
                progress =
                        switch (this.state) {
                            case MAYBE_PRIMED -> drainPrimed(end);
                            case VISIBLE -> drainVisible(text, end);
                            case THINKING -> drainThinking(reasoning, end);
                        };
            }
            return new Delta(text.toString(), reasoning.toString());
        }

        private boolean drainPrimed(boolean end) {
            int first = firstNonWhitespace(this.pending);
            String head =
                    this.pending.substring(
                            first, Math.min(this.pending.length(), first + OPEN.length()));
            if (head.equals(OPEN)) {
                // An ordinary block: the prompt did not open one.
                this.state = State.VISIBLE;
                return true;
            }
            if (OPEN.startsWith(head) && !end) {
                return false;
            }
            if (this.pending.indexOf(CLOSE, this.primedScan) >= 0) {
                // The prompt opened the block: what came so far is its reasoning.
                enterBlock();
                return true;
            }
            if (end) {
                // No closing tag: the prompt did not open a block after all.
                this.state = State.VISIBLE;
                return true;
            }
            this.primedScan = Math.max(0, this.pending.length() - (CLOSE.length() - 1));
            return false;
        }

        private boolean drainVisible(StringBuilder out, boolean end) {
            int open = this.pending.indexOf(OPEN);
            if (open >= 0) {
                emitText(out, open);
                this.pending.delete(0, OPEN.length());
                enterBlock();
                return true;
            }
            int held = end ? 0 : partialTagLength(this.pending, OPEN);
            emitText(out, this.pending.length() - held);
            return false;
        }

        private boolean drainThinking(StringBuilder out, boolean end) {
            int close = this.pending.indexOf(CLOSE);
            int limit =
                    (close >= 0)
                            ? close
                            : end
                                    ? this.pending.length()
                                    : this.pending.length() - partialTagLength(this.pending, CLOSE);
            // Whitespace is held until more reasoning follows it: before a closing tag it is
            // dropped.
            int certain = limit;
            while (certain > 0 && Character.isWhitespace(this.pending.charAt(certain - 1))) {
                certain--;
            }
            emitReasoning(out, certain);
            if (close >= 0) {
                this.pending.delete(0, close - certain + CLOSE.length());
                this.state = State.VISIBLE;
                return true;
            }
            if (end) {
                this.pending.setLength(0);
            }
            return false;
        }

        private void enterBlock() {
            this.state = State.THINKING;
            this.blockStarted = false;
        }

        /** Moves the first {@code length} pending characters to the answer. */
        private void emitText(StringBuilder out, int length) {
            int from = 0;
            if (!this.started) {
                from = Math.min(firstNonWhitespace(this.pending), length);
                this.started = from < length;
            }
            out.append(this.pending, from, length);
            this.pending.delete(0, length);
        }

        /** Moves the first {@code length} pending characters to the reasoning. */
        private void emitReasoning(StringBuilder out, int length) {
            int from = 0;
            if (!this.blockStarted) {
                from = Math.min(firstNonWhitespace(this.pending), length);
                if (from < length) {
                    this.blockStarted = true;
                    if (this.reasoned) {
                        out.append("\n\n");
                    }
                    this.reasoned = true;
                }
            }
            out.append(this.pending, from, length);
            this.pending.delete(0, length);
        }

        private static int firstNonWhitespace(CharSequence text) {
            int index = 0;
            while (index < text.length() && Character.isWhitespace(text.charAt(index))) {
                index++;
            }
            return index;
        }

        /** How many trailing characters could be the start of {@code tag}. */
        private static int partialTagLength(CharSequence text, String tag) {
            for (int length = Math.min(tag.length() - 1, text.length()); length > 0; length--) {
                int offset = text.length() - length;
                int matched = 0;
                while (matched < length && text.charAt(offset + matched) == tag.charAt(matched)) {
                    matched++;
                }
                if (matched == length) {
                    return length;
                }
            }
            return 0;
        }
    }

    /** Loads a model and builds a {@link JitLlmChatModel}. */
    public static final class Builder {

        /** The default model cache: {@code ~/.cache/jitllm/models}. */
        public static final Path DEFAULT_CACHE_DIRECTORY =
                Path.of(System.getProperty("user.home"), ".cache", "jitllm", "models");

        private @Nullable Path modelPath;

        private @Nullable String modelUrl;

        private Path cacheDirectory = DEFAULT_CACHE_DIRECTORY;

        private @Nullable String huggingFaceToken;

        private ThinkingMode thinking = ThinkingMode.DEFAULT;

        private boolean onGpu;

        private int contextLength;

        private int speculativeTokens;

        private @Nullable String modelName;

        private JitLlmChatOptions defaultOptions = JitLlmChatOptions.builder().build();

        private @Nullable ToolCallingManager toolCallingManager;

        private ObservationRegistry observationRegistry = ObservationRegistry.NOOP;

        private Builder() {}

        /**
         * The GGUF model file to load. Set this or {@link #modelUrl(String)}.
         *
         * @param modelPath the model file
         * @return this builder
         */
        public Builder modelPath(@Nullable Path modelPath) {
            this.modelPath = modelPath;
            return this;
        }

        /**
         * The GGUF model to download, once, into {@link #cacheDirectory(Path)}: an {@code https}
         * URL, or {@code hf://<owner>/<repository>/<file>.gguf} for a file on a Hugging Face
         * repository's {@code main} branch. Set this or {@link #modelPath(Path)}.
         *
         * @param modelUrl the model URL
         * @return this builder
         */
        public Builder modelUrl(@Nullable String modelUrl) {
            this.modelUrl = modelUrl;
            return this;
        }

        /**
         * Where downloaded models are kept. Defaults to {@link #DEFAULT_CACHE_DIRECTORY}.
         *
         * @param cacheDirectory the cache directory
         * @return this builder
         */
        public Builder cacheDirectory(Path cacheDirectory) {
            this.cacheDirectory = cacheDirectory;
            return this;
        }

        /**
         * The Hugging Face access token, for gated or private models.
         *
         * @param huggingFaceToken the token
         * @return this builder
         */
        public Builder huggingFaceToken(@Nullable String huggingFaceToken) {
            this.huggingFaceToken = huggingFaceToken;
            return this;
        }

        /**
         * Whether a model with a reasoning phase, such as Qwen 3, uses it. Defaults to {@link
         * ThinkingMode#DEFAULT}, the model's own behaviour. {@code ENABLED} and {@code DISABLED}
         * are rejected by a model that cannot represent the control.
         *
         * @param thinking the reasoning mode
         * @return this builder
         */
        public Builder thinking(ThinkingMode thinking) {
            this.thinking = thinking;
            return this;
        }

        /**
         * Whether to run on a GPU through TornadoVM. Defaults to {@code false}. Requires the JVM to
         * be started through TornadoVM with {@code -Duse.tornadovm=true}.
         *
         * @param onGpu whether to run on a GPU
         * @return this builder
         */
        public Builder onGpu(boolean onGpu) {
            this.onGpu = onGpu;
            return this;
        }

        /**
         * The context length to allocate, in tokens. Defaults to the model's own.
         *
         * @param contextLength the context length, or {@code 0} for the model's own
         * @return this builder
         */
        public Builder contextLength(int contextLength) {
            this.contextLength = contextLength;
            return this;
        }

        /**
         * Speculative decoding: each greedy step drafts up to this many tokens from text the prompt
         * or answer already holds, and the model checks them in one pass. Pays where the answer
         * repeats its input (code edits, quoting, extraction); the output is the model's own greedy
         * choice either way. GPU only, on the families and weight types that verify speculatively;
         * elsewhere, and for a request with a temperature above 0, each token takes its own pass.
         * Defaults to {@code 0}, off.
         *
         * @param speculativeTokens 1 to 7, or {@code 0} for off
         * @return this builder
         */
        public Builder speculativeTokens(int speculativeTokens) {
            this.speculativeTokens = speculativeTokens;
            return this;
        }

        /**
         * The model name reported in response metadata. Defaults to the model file name.
         *
         * @param modelName the model name
         * @return this builder
         */
        public Builder modelName(@Nullable String modelName) {
            this.modelName = modelName;
            return this;
        }

        public Builder defaultOptions(JitLlmChatOptions defaultOptions) {
            this.defaultOptions = defaultOptions;
            return this;
        }

        public Builder toolCallingManager(ToolCallingManager toolCallingManager) {
            this.toolCallingManager = toolCallingManager;
            return this;
        }

        public Builder observationRegistry(ObservationRegistry observationRegistry) {
            this.observationRegistry = observationRegistry;
            return this;
        }

        /**
         * Loads the model.
         *
         * @return the chat model
         */
        public JitLlmChatModel build() {
            Assert.isTrue(
                    this.modelPath != null ^ this.modelUrl != null,
                    "exactly one of modelPath and modelUrl must be set");
            Assert.isTrue(this.contextLength >= 0, "contextLength must not be negative");
            Assert.isTrue(
                    this.speculativeTokens >= 0 && this.speculativeTokens <= 7,
                    "speculativeTokens must be between 0 and 7");
            Path modelFile =
                    this.modelPath != null
                            ? this.modelPath
                            : new JitLlmModelDownloader(this.cacheDirectory, this.huggingFaceToken)
                                    .resolve(Objects.requireNonNull(this.modelUrl));
            ModelOptions.Builder options =
                    ModelOptions.builder()
                            .contextLength(this.contextLength)
                            .thinkingMode(this.thinking);
            if (this.speculativeTokens > 0) {
                options.speculativeTokens(this.speculativeTokens);
            }
            if (this.onGpu) {
                // Naming a backend (CUDA, say) makes the engine reject an SDK built for
                // another; leaving it unset runs on the one the SDK provides.
                Assert.state(
                        Boolean.getBoolean("use.tornadovm"),
                        "onGpu requires the JVM to be started through TornadoVM with -Duse.tornadovm=true");
            } else {
                options.backend(BackendId.CPU);
            }
            ModelOptions modelOptions = options.build();
            MemoryPlan predicted = this.onGpu ? preflight(modelFile, modelOptions) : null;
            LocalModel loaded;
            try {
                loaded = LocalModels.load(modelFile, modelOptions);
            } catch (IOException ex) {
                throw new UncheckedIOException("Failed to load the model from " + modelFile, ex);
            } catch (InsufficientDeviceMemoryException ex) {
                MemoryPlan plan = (ex.plan() != null) ? ex.plan() : predicted;
                throw new IllegalStateException(
                        doesNotFit(String.valueOf(modelFile.getFileName()), plan, ex.getMessage()),
                        ex);
            }
            if (!(loaded instanceof TextGenerationModel textModel)) {
                loaded.close();
                throw new IllegalArgumentException(modelFile + " is not a text generation model");
            }
            String name =
                    this.modelName != null
                            ? this.modelName
                            : String.valueOf(modelFile.getFileName());
            // GLM-4 and LFM2 open <think> in the prompt, so their output starts with the reasoning.
            boolean reasoningMayOpenInPrompt =
                    this.thinking != ThinkingMode.DISABLED
                            && textModel.info().capabilities().thinkingControl();
            return new JitLlmChatModel(
                    textModel,
                    name,
                    this.onGpu,
                    reasoningMayOpenInPrompt,
                    this.defaultOptions,
                    Objects.requireNonNullElse(
                            this.toolCallingManager, DEFAULT_TOOL_CALLING_MANAGER),
                    this.observationRegistry);
        }

        /**
         * Reports the predicted device memory before loading. The prediction refuses nothing: a
         * configuration that does not fit fails while allocating, with an {@link
         * InsufficientDeviceMemoryException}.
         *
         * @return the prediction, or {@code null} when there is none
         */
        private static @Nullable MemoryPlan preflight(Path modelFile, ModelOptions options) {
            MemoryPlan plan;
            try {
                plan = LocalModels.preflight(modelFile, options);
            } catch (IOException | RuntimeException ex) {
                logger.debug("No device memory prediction for {}", modelFile, ex);
                return null;
            }
            logger.info("{}", plan.describe());
            if (!plan.fitsConfiguredBudget()) {
                logger.warn(
                        "{} may not fit the device memory budget (-Dtornado.device.memory): up to {} MiB "
                                + "predicted, {} MiB configured",
                        modelFile.getFileName(),
                        mib(plan.predictedBudgetBytes()),
                        mib(plan.configuredBudgetBytes()));
            }
            return plan;
        }

        static String doesNotFit(
                String modelName, @Nullable MemoryPlan plan, @Nullable String cause) {
            String prediction =
                    (plan != null)
                            ? ": "
                                    + mib(plan.predictedBudgetBytes())
                                    + " MiB predicted, "
                                    + mib(plan.configuredBudgetBytes())
                                    + " MiB configured"
                            : "";
            return modelName
                    + " does not fit the device memory budget"
                    + prediction
                    + ". Raise -Dtornado.device.memory, lower the context length, or use a smaller"
                    + " or more quantized model."
                    + ((cause != null) ? "\n" + cause : "")
                    + ((plan != null) ? "\n" + plan.describe() : "");
        }

        private static long mib(long bytes) {
            return bytes / (1024 * 1024);
        }
    }
}

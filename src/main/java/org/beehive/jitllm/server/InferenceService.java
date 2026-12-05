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
package org.beehive.jitllm.server;

import java.util.List;
import org.beehive.jitllm.api.ChatContent;
import org.beehive.jitllm.api.ChatMessage;
import org.beehive.jitllm.api.FinishReason;
import org.beehive.jitllm.api.GenerationRequest;
import org.beehive.jitllm.api.GenerationResult;
import org.beehive.jitllm.api.GenerationSession;
import org.beehive.jitllm.api.LocalModel;
import org.beehive.jitllm.api.TextGenerationModel;
import org.beehive.jitllm.api.ToolSpec;

/**
 * Reusable, thread-safe inference wrapper over one loaded model.
 *
 * <p>Holds a single {@link GenerationSession} and serializes generation on it — the GPU is a single
 * context, so requests run one at a time. The session owns the KV lease, the execution plan, the
 * chat template and the incremental decode, which is why none of that appears here.
 *
 * <p>Each request is independent: the server's endpoints carry the whole conversation in {@code
 * messages}, so the session is {@link GenerationSession#reset() reset} before every generation
 * rather than accumulating history of its own.
 */
public final class InferenceService {

    private final LocalModel model;
    private final GenerationSession session;
    private final Object lock = new Object();

    public InferenceService(LocalModel model) {
        this.model = model;
        this.session = ((TextGenerationModel) model).newSession();
    }

    public org.beehive.jitllm.runtime.backend.ExecutionInfo prepare() {
        synchronized (lock) {
            return session.prepare();
        }
    }

    public LocalModel model() {
        return model;
    }

    /**
     * A single generation request. {@code messages} are role/content turns (chat); a lone user turn
     * covers the completions endpoint.
     */
    public record Request(
            List<ChatMessage> messages,
            int maxTokens,
            float temperature,
            float topP,
            long seed,
            Options options) {

        public Request {
            options = options == null ? Options.NONE : options;
        }

        public Request(
                List<ChatMessage> messages,
                int maxTokens,
                float temperature,
                float topP,
                long seed) {
            this(messages, maxTokens, temperature, topP, seed, Options.NONE);
        }
    }

    /**
     * What an OpenAI-style request may ask for beyond the basics; the neutral values ask for
     * nothing.
     *
     * @param jsonSchema from {@code response_format}; {@code null} for free text
     * @param grammar a GBNF grammar ({@code grammar}, as llama.cpp's server takes it), or {@code
     *     null}
     */
    public record Options(
            int topK,
            float minP,
            float repeatPenalty,
            float presencePenalty,
            float frequencyPenalty,
            List<String> stop,
            List<ToolSpec> tools,
            String jsonSchema,
            String grammar) {

        public static final Options NONE =
                new Options(0, 0f, 1f, 0f, 0f, List.of(), List.of(), null, null);

        public Options {
            stop = stop == null ? List.of() : List.copyOf(stop);
            tools = tools == null ? List.of() : List.copyOf(tools);
        }

        /** Nothing beyond temperature, top-p, seed and the token cap. */
        public boolean isPlain() {
            return equals(NONE);
        }
    }

    /**
     * Result of a generation: the text, the token counts (for {@code usage}), why it ended, and the
     * tool calls the model asked for.
     */
    public record Result(
            String text,
            int promptTokens,
            int completionTokens,
            FinishReason finishReason,
            List<ChatContent.ToolCall> toolCalls) {

        public Result {
            toolCalls = toolCalls == null ? List.of() : List.copyOf(toolCalls);
        }

        /** The shape the continuous-batching engine reports: stopped on a stop token, or not. */
        public Result(String text, int promptTokens, int completionTokens, boolean stopped) {
            this(
                    text,
                    promptTokens,
                    completionTokens,
                    stopped ? FinishReason.STOP_TOKEN : FinishReason.MAX_TOKENS,
                    List.of());
        }

        /** The model ended the answer itself: a stop token, a stop sequence or a tool call. */
        public boolean stopped() {
            return finishReason == FinishReason.STOP_TOKEN
                    || finishReason == FinishReason.STOP_SEQUENCE
                    || finishReason == FinishReason.TOOL_CALL;
        }
    }

    /**
     * The facade request for {@code req}. Building it validates every option, so the server calls
     * this before it answers, to turn a bad value into a 400 rather than a failed generation.
     *
     * @throws IllegalArgumentException for a value the facade refuses
     */
    public static GenerationRequest toGenerationRequest(
            Request req, java.util.function.Consumer<String> onToken) {
        Options o = req.options();
        GenerationRequest.Builder builder =
                GenerationRequest.builder()
                        .messages(req.messages())
                        .maxNewTokens(req.maxTokens() > 0 ? req.maxTokens() : 256)
                        .temperature(req.temperature())
                        .topP(req.topP())
                        .seed(req.seed())
                        .topK(o.topK())
                        .minP(o.minP())
                        .repeatPenalty(o.repeatPenalty())
                        .presencePenalty(o.presencePenalty())
                        .frequencyPenalty(o.frequencyPenalty())
                        .stopSequences(o.stop())
                        .tools(o.tools());
        if (o.jsonSchema() != null) {
            builder.jsonSchema(o.jsonSchema());
        }
        if (o.grammar() != null) {
            builder.grammar(o.grammar());
        }
        if (onToken != null) {
            builder.onEvent(
                    event -> {
                        if (!event.text().isEmpty()) {
                            onToken.accept(event.text());
                        }
                    });
        }
        return builder.build();
    }

    /**
     * Generate a completion. If {@code onToken} is non-null each decoded token's text is streamed
     * to it as it is produced; the full text is always returned. Thread-safe (serialized).
     */
    public Result generate(Request req, java.util.function.Consumer<String> onToken) {
        GenerationRequest request = toGenerationRequest(req, onToken);
        synchronized (lock) {
            session.reset();
            GenerationResult result = session.generate(request);
            return new Result(
                    result.text(),
                    result.promptTokens(),
                    result.generatedTokens(),
                    result.finishReason(),
                    result.toolCalls());
        }
    }

    /** Close the session; the model outlives it and is closed by the caller that loaded it. */
    public void close() {
        synchronized (lock) {
            session.close();
        }
    }
}

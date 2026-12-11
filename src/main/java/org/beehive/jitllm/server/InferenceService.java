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
 * <p>Each request carries the whole conversation in {@code messages}, and the session keeps the
 * key/value cache of the last one. A request that continues it (the next turn of a chat, which
 * repeats the conversation so far) feeds only the new tokens; any other request starts over.
 * Correctness does not depend on the previous request: what the session holds is reused only when
 * it is a token-for-token prefix of the new input. {@code -Djitllm.server.promptCache=false} resets
 * the session before every request instead.
 */
public final class InferenceService {

    private final LocalModel model;
    private final GenerationSession session;
    private final Object lock = new Object();
    private final boolean promptCache =
            !"false".equalsIgnoreCase(System.getProperty("jitllm.server.promptCache"));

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
     *
     * @param tools the tools the model may call, rendered by the family's chat format; empty for
     *     none
     */
    public record Request(
            List<ChatMessage> messages,
            int maxTokens,
            float temperature,
            float topP,
            long seed,
            List<ToolSpec> tools) {

        public Request {
            tools = tools == null ? List.of() : List.copyOf(tools);
        }

        /** A request without tools. */
        public Request(
                List<ChatMessage> messages,
                int maxTokens,
                float temperature,
                float topP,
                long seed) {
            this(messages, maxTokens, temperature, topP, seed, List.of());
        }
    }

    /**
     * Result of a generation: the text and the token counts (for {@code usage}).
     *
     * @param promptTokens the whole prompt, cached part included
     * @param cachedPromptTokens how much of the prompt the session already held
     */
    public record Result(
            String text,
            int promptTokens,
            int completionTokens,
            boolean stopped,
            int cachedPromptTokens) {

        public Result(String text, int promptTokens, int completionTokens, boolean stopped) {
            this(text, promptTokens, completionTokens, stopped, 0);
        }
    }

    /**
     * Generate a completion. If {@code onToken} is non-null each decoded token's text is streamed
     * to it as it is produced; the full text is always returned. Thread-safe (serialized).
     */
    public Result generate(Request req, java.util.function.Consumer<String> onToken) {
        synchronized (lock) {
            if (!promptCache) {
                session.reset();
            }
            GenerationRequest.Builder builder =
                    GenerationRequest.builder()
                            .messages(req.messages())
                            .maxNewTokens(req.maxTokens() > 0 ? req.maxTokens() : 256)
                            .temperature(req.temperature())
                            .topP(req.topP())
                            .seed(req.seed())
                            .tools(req.tools());
            if (onToken != null) {
                builder.onEvent(
                        event -> {
                            if (!event.text().isEmpty()) {
                                onToken.accept(event.text());
                            }
                        });
            }
            GenerationResult result = session.generate(builder.build());
            int cached = result.timings().reusedPromptTokens();
            return new Result(
                    result.text(),
                    result.promptTokens() + cached,
                    result.generatedTokens(),
                    // A tool call ends on a stop token too; the library reports it as TOOL_CALL.
                    result.finishReason() == FinishReason.STOP_TOKEN
                            || result.finishReason() == FinishReason.TOOL_CALL,
                    cached);
        }
    }

    /** Close the session; the model outlives it and is closed by the caller that loaded it. */
    public void close() {
        synchronized (lock) {
            session.close();
        }
    }
}

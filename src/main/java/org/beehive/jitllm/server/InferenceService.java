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
import java.util.concurrent.atomic.AtomicInteger;
import org.beehive.jitllm.api.ChatMessage;
import org.beehive.jitllm.api.FinishReason;
import org.beehive.jitllm.api.GenerationRequest;
import org.beehive.jitllm.api.GenerationResult;
import org.beehive.jitllm.api.GenerationSession;
import org.beehive.jitllm.api.LocalModel;
import org.beehive.jitllm.api.TextGenerationModel;
import org.beehive.jitllm.auxiliary.metrics.PrometheusMetricsSink;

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

    /** Serving metrics, or {@code null} when {@code /metrics} is off. */
    private final PrometheusMetricsSink metrics;

    /** Requests blocked on {@link #lock}, and the one holding it: the scrape's request gauges. */
    private final AtomicInteger waiting = new AtomicInteger();

    private final AtomicInteger running = new AtomicInteger();

    public InferenceService(LocalModel model) {
        this(model, null);
    }

    /**
     * @param metrics where request metrics go, or {@code null} for none. This path has no engine
     *     recording queue wait and time to first token, so this service records both itself
     */
    public InferenceService(LocalModel model, PrometheusMetricsSink metrics) {
        this.model = model;
        this.session = ((TextGenerationModel) model).newSession();
        this.metrics = metrics;
        if (metrics != null) {
            metrics.requestGauges(running::get, waiting::get);
        }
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
     * covers the completions endpoint. {@code priority} is the OpenAI-compatible extension vLLM
     * accepts: lower runs sooner when the engine is scheduling by priority, ignored otherwise.
     */
    public record Request(
            List<ChatMessage> messages,
            int maxTokens,
            float temperature,
            float topP,
            long seed,
            int priority) {

        public Request(
                List<ChatMessage> messages,
                int maxTokens,
                float temperature,
                float topP,
                long seed) {
            this(messages, maxTokens, temperature, topP, seed, 0);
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
        if (metrics == null) {
            return generate(req, onToken, null);
        }
        RequestTimer timer = new RequestTimer(metrics, true);
        waiting.incrementAndGet();
        try {
            return generate(req, onToken, timer);
        } catch (RuntimeException | Error failure) {
            timer.failed(failure);
            throw failure;
        } finally {
            if (timer.wasAdmitted()) {
                running.decrementAndGet();
            } else {
                waiting.decrementAndGet();
            }
        }
    }

    private Result generate(
            Request req, java.util.function.Consumer<String> onToken, RequestTimer timer) {
        synchronized (lock) {
            if (timer != null) {
                waiting.decrementAndGet();
                running.incrementAndGet();
                timer.admitted();
            }
            if (!promptCache) {
                session.reset();
            }
            GenerationRequest.Builder builder =
                    GenerationRequest.builder()
                            .messages(req.messages())
                            .maxNewTokens(req.maxTokens() > 0 ? req.maxTokens() : 256)
                            .temperature(req.temperature())
                            .topP(req.topP())
                            .seed(req.seed());
            if (onToken != null || timer != null) {
                builder.onEvent(
                        event -> {
                            if (timer != null) {
                                timer.token();
                            }
                            if (onToken != null && !event.text().isEmpty()) {
                                onToken.accept(event.text());
                            }
                        });
            }
            GenerationResult result = session.generate(builder.build());
            int cached = result.timings().reusedPromptTokens();
            Result r =
                    new Result(
                            result.text(),
                            result.promptTokens() + cached,
                            result.generatedTokens(),
                            result.finishReason() == FinishReason.STOP_TOKEN,
                            cached);
            if (timer != null) {
                timer.finished(
                        finishedReason(result.finishReason()),
                        r.promptTokens(),
                        cached,
                        r.completionTokens());
            }
            return r;
        }
    }

    /** The facade's reason as the {@code finished_reason} label. */
    static PrometheusMetricsSink.FinishedReason finishedReason(FinishReason reason) {
        if (reason == null) {
            return PrometheusMetricsSink.FinishedReason.STOP;
        }
        return switch (reason) {
            case MAX_TOKENS, CONTEXT_FULL -> PrometheusMetricsSink.FinishedReason.LENGTH;
            case CANCELLED -> PrometheusMetricsSink.FinishedReason.ABORT;
            case STOP_TOKEN, STOP_SEQUENCE, TOOL_CALL -> PrometheusMetricsSink.FinishedReason.STOP;
        };
    }

    /** Close the session; the model outlives it and is closed by the caller that loaded it. */
    public void close() {
        synchronized (lock) {
            session.close();
        }
    }
}

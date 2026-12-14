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
import java.util.Map;
import org.beehive.jitllm.api.ChatMessage;

/**
 * What every text-generating endpoint ({@code /v1/chat/completions}, {@code /v1/completions})
 * parses out of its body: the conversation to continue and the sampling knobs.
 *
 * <p>Every implementation also keeps the {@link #raw() raw} JSON object. A field this interface
 * does not model yet ({@code stop}, {@code logprobs}, {@code n}, {@code tools}, {@code
 * response_format}, ...) is still in there, so support for one can be added by reading it in the
 * parser and growing a record, without changing how requests reach the handlers.
 */
sealed interface GenerationRequest permits ChatCompletionRequest, CompletionRequest {

    /** Default output cap when the request names none. */
    int DEFAULT_MAX_TOKENS = 256;

    double DEFAULT_TEMPERATURE = 0.0;
    double DEFAULT_TOP_P = 0.95;
    long DEFAULT_SEED = 1234;

    /** The turns handed to the model, in order. */
    List<ChatMessage> messages();

    /** The request's {@code model} field, or {@code null} when absent. */
    String model();

    int maxTokens();

    float temperature();

    float topP();

    long seed();

    /** vLLM-compatible ordering hint; lower values run sooner under PRIORITY scheduling. */
    default int priority() {
        return Json.intVal(raw(), "priority", 0);
    }

    boolean stream();

    /** {@code stream_options.include_usage} on a streamed request; always false otherwise. */
    boolean includeUsage();

    /** The whole request body as parsed, unknown fields included. Read-only. */
    Map<String, Object> raw();

    /** The generator's view of this request. */
    default InferenceService.Request toInferenceRequest() {
        return new InferenceService.Request(
                messages(), maxTokens(), temperature(), topP(), seed(), priority());
    }
}

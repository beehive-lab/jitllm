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

import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.ai.test.chat.client.advisor.AbstractToolCallingAdvisorIT;

/**
 * Spring AI's shared tool-calling suite, run against a real GGUF model: multiple tool invocations,
 * with internal and external memory, {@code returnDirect} and tool-call limits, through {@code
 * call} and {@code stream}. Set {@code MODEL} to the model file and {@code TOOL_SUITE=true}.
 *
 * <p>It is opt-in because it measures the model as much as the integration: its weather tool
 * requires a latitude and a longitude, which small models ask the user for instead of supplying
 * (Qwen 3 up to 4B, Gemma 4 E2B), and Llama 3.2 3B sends arguments the schema rejects. Qwen3.8-27B
 * passes all of it.
 *
 * @author Michalis Papadimitriou
 */
@EnabledIfEnvironmentVariable(named = "MODEL", matches = ".+")
@EnabledIfEnvironmentVariable(named = "TOOL_SUITE", matches = "true")
class JitLlmToolCallingAdvisorIT extends AbstractToolCallingAdvisorIT {

    @BeforeAll
    static void requireToolCalling() {
        Assumptions.assumeTrue(
                RealModel.get().supportsToolCalling(),
                "the model's chat format has no tool calling");
    }

    @Override
    protected ChatModel getChatModel() {
        return RealModel.get();
    }
}

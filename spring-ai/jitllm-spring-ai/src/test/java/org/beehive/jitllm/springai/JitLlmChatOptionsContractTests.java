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

import java.util.List;
import org.springframework.ai.test.options.AbstractChatOptionsTests;

/**
 * Spring AI's shared {@code ChatOptions} contract: builders and {@code mutate()} return new, equal
 * instances of the right type.
 *
 * @author Michalis Papadimitriou
 */
class JitLlmChatOptionsContractTests
        extends AbstractChatOptionsTests<JitLlmChatOptions, JitLlmChatOptions.Builder> {

    @Override
    protected Class<JitLlmChatOptions> getConcreteOptionsClass() {
        return JitLlmChatOptions.class;
    }

    @Override
    protected JitLlmChatOptions.Builder readyToBuildBuilder() {
        return JitLlmChatOptions.builder()
                .temperature(0.2)
                .topP(0.9)
                .maxTokens(128)
                .seed(7L)
                .stopSequences(List.of("END"));
    }
}

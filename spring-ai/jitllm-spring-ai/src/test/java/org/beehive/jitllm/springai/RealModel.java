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

import java.nio.file.Path;
import java.util.Objects;

/**
 * The real model the ITs share. It is loaded once per JVM and closed at exit: closing a GPU model
 * resets TornadoVM state, so the IT classes do not each load and close their own.
 *
 * @author Michalis Papadimitriou
 */
final class RealModel {

    private static JitLlmChatModel chatModel;

    private RealModel() {}

    /** The model {@code MODEL} names, on the GPU when the JVM runs through TornadoVM. */
    static synchronized JitLlmChatModel get() {
        if (chatModel == null) {
            chatModel =
                    JitLlmChatModel.builder()
                            .modelPath(Path.of(Objects.requireNonNull(System.getenv("MODEL"))))
                            .onGpu(Boolean.getBoolean("use.tornadovm"))
                            .contextLength(4096)
                            .defaultOptions(
                                    JitLlmChatOptions.builder()
                                            .temperature(0.0)
                                            .maxTokens(512)
                                            .seed(42L)
                                            .build())
                            .build();
            JitLlmChatModel loaded = chatModel;
            Runtime.getRuntime().addShutdownHook(new Thread(loaded::close));
        }
        return chatModel;
    }
}

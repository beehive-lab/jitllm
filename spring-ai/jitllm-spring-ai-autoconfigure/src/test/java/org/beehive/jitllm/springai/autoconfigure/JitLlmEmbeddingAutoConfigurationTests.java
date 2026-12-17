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
package org.beehive.jitllm.springai.autoconfigure;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.Mockito.mock;

import java.nio.file.Path;
import java.util.Map;
import org.beehive.jitllm.springai.JitLlmChatModel;
import org.beehive.jitllm.springai.JitLlmEmbeddingModel;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.DisabledIfSystemProperty;
import org.junit.jupiter.api.io.TempDir;
import org.springframework.ai.embedding.EmbeddingModel;
import org.springframework.boot.autoconfigure.AutoConfigurations;
import org.springframework.boot.context.properties.bind.Binder;
import org.springframework.boot.context.properties.source.MapConfigurationPropertySource;
import org.springframework.boot.test.context.runner.ApplicationContextRunner;

class JitLlmEmbeddingAutoConfigurationTests {

    private final ApplicationContextRunner contextRunner =
            new ApplicationContextRunner()
                    .withConfiguration(
                            AutoConfigurations.of(JitLlmEmbeddingAutoConfiguration.class));

    @Test
    void noModelIsCreatedWithoutAModelPath() {
        this.contextRunner.run(
                context -> {
                    assertThat(context).doesNotHaveBean(EmbeddingModel.class);
                    assertThat(context).doesNotHaveBean(JitLlmEmbeddingProperties.class);
                });
    }

    @Test
    void noModelIsCreatedWhenAnotherEmbeddingModelIsSelected() {
        this.contextRunner
                .withPropertyValues(
                        "spring.ai.model.embedding=none",
                        "spring.ai.jitllm.embedding.model-path=/models/embedding.gguf")
                .run(context -> assertThat(context).doesNotHaveBean(EmbeddingModel.class));
    }

    @Test
    void theChatModelPropertiesDoNotActivateTheEmbeddingModel() {
        this.contextRunner
                .withPropertyValues("spring.ai.jitllm.chat.model-path=/models/chat.gguf")
                .run(
                        context -> {
                            assertThat(context).hasNotFailed();
                            assertThat(context).doesNotHaveBean(EmbeddingModel.class);
                            assertThat(context).doesNotHaveBean(JitLlmChatModel.class);
                        });
    }

    @Test
    @DisabledIfSystemProperty(named = "use.tornadovm", matches = "true")
    void aModelPathActivatesTheModelWhichNeedsTheGpu() {
        // Without -Duse.tornadovm=true building the model fails at startup: proof that the
        // model-path activated the auto-configuration and reached the builder.
        this.contextRunner
                .withPropertyValues("spring.ai.jitllm.embedding.model-path=/models/embedding.gguf")
                .run(
                        context ->
                                assertThat(context)
                                        .getFailure()
                                        .hasRootCauseMessage(
                                                "jitLLM computes embeddings on the GPU only: start the JVM"
                                                        + " through TornadoVM with -Duse.tornadovm=true"));
    }

    @Test
    @DisabledIfSystemProperty(named = "use.tornadovm", matches = "true")
    void aModelUrlAlsoActivatesTheModel() {
        this.contextRunner
                .withPropertyValues("spring.ai.jitllm.embedding.model-url=hf://o/r/embedding.gguf")
                .run(
                        context ->
                                assertThat(context)
                                        .getFailure()
                                        .rootCause()
                                        .hasMessageContaining("-Duse.tornadovm=true"));
    }

    @Test
    void anApplicationEmbeddingModelBeanWins() {
        this.contextRunner
                .withPropertyValues("spring.ai.jitllm.embedding.model-path=/models/embedding.gguf")
                .withBean(
                        JitLlmEmbeddingModel.class,
                        () -> mock(JitLlmEmbeddingModel.class))
                .run(context -> assertThat(context).hasSingleBean(JitLlmEmbeddingModel.class));
    }

    @Test
    void propertiesBind() {
        Map<String, String> source =
                Map.of(
                        "spring.ai.jitllm.embedding.model-url",
                        "hf://Qwen/Qwen3-Embedding-0.6B-GGUF/Qwen3-Embedding-0.6B-Q8_0.gguf",
                        "spring.ai.jitllm.embedding.cache-directory",
                        "/var/cache/models",
                        "spring.ai.jitllm.embedding.hugging-face-token",
                        "secret",
                        "spring.ai.jitllm.embedding.model-name",
                        "qwen3-embedding",
                        "spring.ai.jitllm.embedding.context-length",
                        "512");

        JitLlmEmbeddingProperties properties =
                new Binder(new MapConfigurationPropertySource(source))
                        .bind(JitLlmEmbeddingProperties.CONFIG_PREFIX, JitLlmEmbeddingProperties.class)
                        .get();

        assertThat(properties.getModelUrl())
                .isEqualTo("hf://Qwen/Qwen3-Embedding-0.6B-GGUF/Qwen3-Embedding-0.6B-Q8_0.gguf");
        assertThat(properties.getCacheDirectory()).isEqualTo(Path.of("/var/cache/models"));
        assertThat(properties.getHuggingFaceToken()).isEqualTo("secret");
        assertThat(properties.getModelName()).isEqualTo("qwen3-embedding");
        assertThat(properties.getContextLength()).isEqualTo(512);
    }

    @Test
    void theDefaultContextLengthFitsADocumentChunk() {
        assertThat(new JitLlmEmbeddingProperties().getContextLength())
                .isEqualTo(JitLlmEmbeddingModel.Builder.DEFAULT_CONTEXT_LENGTH);
    }
}

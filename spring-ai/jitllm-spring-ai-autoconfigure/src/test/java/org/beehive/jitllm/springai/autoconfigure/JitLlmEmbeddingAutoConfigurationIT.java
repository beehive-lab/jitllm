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
import static org.assertj.core.api.Assertions.within;

import java.util.List;
import org.beehive.jitllm.springai.JitLlmEmbeddingModel;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.ai.document.Document;
import org.springframework.ai.embedding.EmbeddingModel;
import org.springframework.ai.model.tool.autoconfigure.ToolCallingAutoConfiguration;
import org.springframework.ai.vectorstore.SearchRequest;
import org.springframework.ai.vectorstore.SimpleVectorStore;
import org.springframework.boot.autoconfigure.AutoConfigurations;
import org.springframework.boot.test.context.runner.ApplicationContextRunner;

/** Runs an embedding model, such as Qwen3-Embedding, that EMBEDDING_MODEL names, on the GPU. */
@EnabledIfEnvironmentVariable(named = "EMBEDDING_MODEL", matches = ".+")
@EnabledIfSystemProperty(named = "use.tornadovm", matches = "true")
class JitLlmEmbeddingAutoConfigurationIT {

    private final ApplicationContextRunner contextRunner =
            new ApplicationContextRunner()
                    .withConfiguration(
                            AutoConfigurations.of(JitLlmEmbeddingAutoConfiguration.class))
                    .withPropertyValues(
                            "spring.ai.jitllm.embedding.model-path="
                                    + System.getenv("EMBEDDING_MODEL"));

    @Test
    void theConfiguredModelEmbedsTextsByMeaning() {
        this.contextRunner.run(
                context -> {
                    assertThat(context).hasSingleBean(JitLlmEmbeddingModel.class);
                    EmbeddingModel embeddingModel = context.getBean(EmbeddingModel.class);

                    List<float[]> vectors =
                            embeddingModel.embed(List.of("a dog", "a puppy", "a tax return"));

                    assertThat(vectors)
                            .allSatisfy(v -> assertThat(v).hasSize(embeddingModel.dimensions()));
                    assertThat(dot(vectors.get(0), vectors.get(0))).isCloseTo(1.0, within(1e-3));
                    assertThat(dot(vectors.get(0), vectors.get(1)))
                            .isGreaterThan(dot(vectors.get(0), vectors.get(2)));

                    SimpleVectorStore store = SimpleVectorStore.builder(embeddingModel).build();
                    store.add(
                            List.of(
                                    new Document(
                                            "Dr. Ortega treats cats and dogs' teeth: dentistry."),
                                    new Document("Dr. Leary specialises in radiology and X-rays."),
                                    new Document(
                                            "Dr. Douglas performs surgery on large animals.")));
                    List<Document> found =
                            store.similaritySearch(
                                    SearchRequest.builder()
                                            .query("Which vet can clean my dog's teeth?")
                                            .topK(1)
                                            .build());
                    assertThat(found)
                            .extracting(Document::getText)
                            .singleElement()
                            .asString()
                            .contains("dentistry");
                });
    }

    @Test
    @EnabledIfEnvironmentVariable(named = "MODEL", matches = ".+")
    void aChatModelAndAnEmbeddingModelShareTheGpu() {
        this.contextRunner
                .withConfiguration(
                        AutoConfigurations.of(
                                ToolCallingAutoConfiguration.class,
                                JitLlmChatAutoConfiguration.class))
                .withPropertyValues(
                        "spring.ai.jitllm.chat.model-path=" + System.getenv("MODEL"),
                        "spring.ai.jitllm.chat.on-gpu=true",
                        "spring.ai.jitllm.chat.context-length=4096",
                        "spring.ai.jitllm.chat.temperature=0.0",
                        "spring.ai.jitllm.chat.max-tokens=512")
                .run(
                        context -> {
                            assertThat(
                                            ChatClient.create(context.getBean(ChatModel.class))
                                                    .prompt()
                                                    .user(
                                                            "What is the capital of France? Answer in one word.")
                                                    .call()
                                                    .content())
                                    .containsIgnoringCase("Paris");
                            assertThat(context.getBean(EmbeddingModel.class).embed("Paris"))
                                    .hasSize(context.getBean(EmbeddingModel.class).dimensions());
                        });
    }

    private static double dot(float[] a, float[] b) {
        double sum = 0;
        for (int i = 0; i < a.length; i++) {
            sum += (double) a[i] * b[i];
        }
        return sum;
    }
}

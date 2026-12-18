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

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatIllegalArgumentException;
import static org.assertj.core.api.Assertions.assertThatIllegalStateException;

import io.micrometer.observation.tck.TestObservationRegistry;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.DisabledIfSystemProperty;
import org.springframework.ai.document.Document;
import org.springframework.ai.embedding.EmbeddingOptions;
import org.springframework.ai.embedding.EmbeddingRequest;
import org.springframework.ai.embedding.EmbeddingResponse;
import org.springframework.ai.vectorstore.SearchRequest;
import org.springframework.ai.vectorstore.SimpleVectorStore;

class JitLlmEmbeddingModelTests {

    private final TestObservationRegistry observationRegistry = TestObservationRegistry.create();

    private final FakeEmbedder embedder = new FakeEmbedder();

    private final JitLlmEmbeddingModel embeddingModel =
            new JitLlmEmbeddingModel(this.embedder, "test-embedding", this.observationRegistry);

    @Test
    void callEmbedsEachTextInOrderWithItsIndexAndUsage() {
        EmbeddingResponse response =
                this.embeddingModel.call(new EmbeddingRequest(List.of("dog", "cat"), null));

        assertThat(response.getResults()).hasSize(2);
        assertThat(response.getResults().get(0).getIndex()).isZero();
        assertThat(response.getResults().get(0).getOutput()).containsExactly(1f, 0f, 0f);
        assertThat(response.getResults().get(1).getIndex()).isEqualTo(1);
        assertThat(response.getResults().get(1).getOutput()).containsExactly(0f, 1f, 0f);
        assertThat(response.getMetadata().getModel()).isEqualTo("test-embedding");
        assertThat(response.getMetadata().getUsage().getPromptTokens()).isEqualTo(6);
        assertThat(this.embedder.embedded).containsExactly("dog", "cat");
        assertThat(this.observationRegistry)
                .hasObservationWithNameEqualTo("gen_ai.client.operation")
                .that()
                .hasLowCardinalityKeyValue("gen_ai.operation.name", "embedding")
                .hasLowCardinalityKeyValue("gen_ai.system", "jitllm")
                .hasLowCardinalityKeyValue("gen_ai.request.model", "test-embedding");
    }

    @Test
    void dimensionsComeFromTheModelWithoutEmbeddingAProbe() {
        assertThat(this.embeddingModel.dimensions()).isEqualTo(3);
        assertThat(this.embedder.embedded).isEmpty();
    }

    @Test
    void aDocumentIsEmbeddedByItsText() {
        assertThat(this.embeddingModel.embed(new Document("dog"))).containsExactly(1f, 0f, 0f);
        assertThat(this.embeddingModel.embed("bird")).containsExactly(0f, 0f, 1f);
    }

    @Test
    void requestedDimensionsDoNotChangeTheVectors() {
        EmbeddingResponse response =
                this.embeddingModel.call(
                        new EmbeddingRequest(
                                List.of("dog"), EmbeddingOptions.builder().dimensions(2).build()));

        assertThat(response.getResult().getOutput()).hasSize(3);
    }

    @Test
    void aSimpleVectorStoreFindsTheClosestDocument() {
        SimpleVectorStore store = SimpleVectorStore.builder(this.embeddingModel).build();
        store.add(List.of(new Document("dog"), new Document("cat")));

        List<Document> found =
                store.similaritySearch(SearchRequest.builder().query("cat").topK(1).build());

        assertThat(found).extracting(Document::getText).containsExactly("cat");
    }

    @Test
    void closeReleasesTheModelOnceAndLaterCallsFail() {
        this.embeddingModel.close();
        this.embeddingModel.close();

        assertThat(this.embedder.closed).isEqualTo(1);
        assertThatIllegalStateException()
                .isThrownBy(() -> this.embeddingModel.embed("dog"))
                .withMessageContaining("closed");
    }

    @Test
    void theBuilderNeedsExactlyOneModelSource() {
        assertThatIllegalArgumentException()
                .isThrownBy(() -> JitLlmEmbeddingModel.builder().build())
                .withMessageContaining("exactly one of modelPath and modelUrl");
        assertThatIllegalArgumentException()
                .isThrownBy(
                        () ->
                                JitLlmEmbeddingModel.builder()
                                        .modelPath(Path.of("a.gguf"))
                                        .modelUrl("hf://o/r/a.gguf")
                                        .build())
                .withMessageContaining("exactly one of modelPath and modelUrl");
    }

    @Test
    @DisabledIfSystemProperty(named = "use.tornadovm", matches = "true")
    void theBuilderRefusesToLoadWithoutTornadoVm() {
        assertThatIllegalStateException()
                .isThrownBy(
                        () ->
                                JitLlmEmbeddingModel.builder()
                                        .modelPath(Path.of("/models/missing.gguf"))
                                        .build())
                .withMessageContaining("-Duse.tornadovm=true");
    }

    /** Embeds "dog", "cat" and anything else as the three unit vectors; three tokens a text. */
    private static final class FakeEmbedder implements JitLlmEmbeddingModel.Embedder {

        private final List<String> embedded = new ArrayList<>();

        private int closed;

        @Override
        public int dimension() {
            return 3;
        }

        @Override
        public int tokenCount(String text) {
            return 3;
        }

        @Override
        public float[] embed(String text) {
            this.embedded.add(text);
            return switch (text) {
                case "dog" -> new float[] {1f, 0f, 0f};
                case "cat" -> new float[] {0f, 1f, 0f};
                default -> new float[] {0f, 0f, 1f};
            };
        }

        @Override
        public void close() {
            this.closed++;
        }
    }
}

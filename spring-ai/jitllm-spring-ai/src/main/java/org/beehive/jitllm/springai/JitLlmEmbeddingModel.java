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

import io.micrometer.observation.ObservationRegistry;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.locks.ReentrantLock;
import org.beehive.jitllm.api.EmbeddingSession;
import org.beehive.jitllm.api.InsufficientDeviceMemoryException;
import org.beehive.jitllm.api.LocalModel;
import org.beehive.jitllm.api.LocalModels;
import org.beehive.jitllm.api.ModelOptions;
import org.beehive.jitllm.api.SessionOptions;
import org.beehive.jitllm.api.TextGenerationModel;
import org.jspecify.annotations.Nullable;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.ai.chat.metadata.DefaultUsage;
import org.springframework.ai.document.Document;
import org.springframework.ai.embedding.Embedding;
import org.springframework.ai.embedding.EmbeddingModel;
import org.springframework.ai.embedding.EmbeddingOptions;
import org.springframework.ai.embedding.EmbeddingRequest;
import org.springframework.ai.embedding.EmbeddingResponse;
import org.springframework.ai.embedding.EmbeddingResponseMetadata;
import org.springframework.ai.embedding.observation.DefaultEmbeddingModelObservationConvention;
import org.springframework.ai.embedding.observation.EmbeddingModelObservationContext;
import org.springframework.ai.embedding.observation.EmbeddingModelObservationConvention;
import org.springframework.ai.embedding.observation.EmbeddingModelObservationDocumentation;
import org.springframework.util.Assert;

/**
 * A Spring AI {@link EmbeddingModel} backed by a GGUF model that jitLLM runs in the JVM, on a GPU
 * through TornadoVM. A text's vector is the model's final hidden state at its last token,
 * L2-normalised (last-token pooling), as embedding models such as Qwen3-Embedding are trained.
 *
 * <p>Embeddings run on the GPU only: the JVM must be started with {@code -Duse.tornadovm=true}.
 * Texts are embedded one after another; a text longer than the context length is truncated from
 * the end.
 *
 * <pre>{@code
 * try (JitLlmEmbeddingModel embeddingModel =
 *         JitLlmEmbeddingModel.builder().modelPath(Path.of("Qwen3-Embedding-0.6B-Q8_0.gguf")).build()) {
 *     float[] vector = embeddingModel.embed("Hello");
 * }
 * }</pre>
 *
 * @author Thanos Stratikopoulos
 * @since 3.2.1
 */
public final class JitLlmEmbeddingModel implements EmbeddingModel, AutoCloseable {

    private static final Logger logger = LoggerFactory.getLogger(JitLlmEmbeddingModel.class);

    private static final EmbeddingModelObservationConvention DEFAULT_OBSERVATION_CONVENTION =
            new DefaultEmbeddingModelObservationConvention();

    private final Embedder embedder;

    private final String modelName;

    private final ObservationRegistry observationRegistry;

    // An embedding session runs one text at a time.
    private final ReentrantLock lock = new ReentrantLock();

    private final AtomicBoolean dimensionsWarned = new AtomicBoolean();

    private boolean closed;

    private EmbeddingModelObservationConvention observationConvention =
            DEFAULT_OBSERVATION_CONVENTION;

    JitLlmEmbeddingModel(
            Embedder embedder, String modelName, ObservationRegistry observationRegistry) {
        this.embedder = Objects.requireNonNull(embedder, "embedder must not be null");
        this.modelName = Objects.requireNonNull(modelName, "modelName must not be null");
        this.observationRegistry =
                Objects.requireNonNull(observationRegistry, "observationRegistry must not be null");
    }

    public static Builder builder() {
        return new Builder();
    }

    @Override
    public EmbeddingResponse call(EmbeddingRequest request) {
        Assert.notNull(request, "request cannot be null");
        EmbeddingRequest requestWithModel = withModelName(request);
        EmbeddingModelObservationContext observationContext =
                EmbeddingModelObservationContext.builder()
                        .embeddingRequest(requestWithModel)
                        .provider(JitLlmChatModel.PROVIDER)
                        .build();
        EmbeddingResponse response =
                EmbeddingModelObservationDocumentation.EMBEDDING_MODEL_OPERATION
                        .observation(
                                this.observationConvention,
                                DEFAULT_OBSERVATION_CONVENTION,
                                () -> observationContext,
                                this.observationRegistry)
                        .observe(
                                () -> {
                                    EmbeddingResponse embeddingResponse =
                                            embedAll(requestWithModel.getInstructions());
                                    observationContext.setResponse(embeddingResponse);
                                    return embeddingResponse;
                                });
        return Objects.requireNonNull(response);
    }

    @Override
    public float[] embed(Document document) {
        return embed(getEmbeddingContent(document));
    }

    @Override
    public float[] embed(String text) {
        return call(new EmbeddingRequest(List.of(text), null)).getResult().getOutput();
    }

    /**
     * The width of the vectors this model returns, read from the model rather than found by
     * embedding a probe text.
     */
    @Override
    public int dimensions() {
        return this.embedder.dimension();
    }

    /**
     * Use the provided convention for reporting observation data.
     *
     * @param observationConvention the provided convention
     */
    public void setObservationConvention(
            EmbeddingModelObservationConvention observationConvention) {
        Assert.notNull(observationConvention, "observationConvention cannot be null");
        this.observationConvention = observationConvention;
    }

    /** Releases the model and its accelerator resources. */
    @Override
    public void close() {
        this.lock.lock();
        try {
            if (this.closed) {
                return;
            }
            this.closed = true;
            this.embedder.close();
        } finally {
            this.lock.unlock();
        }
    }

    private EmbeddingResponse embedAll(List<String> texts) {
        List<Embedding> embeddings = new ArrayList<>(texts.size());
        int promptTokens = 0;
        this.lock.lock();
        try {
            Assert.state(!this.closed, "the embedding model is closed");
            for (String text : texts) {
                promptTokens += this.embedder.tokenCount(text);
                embeddings.add(new Embedding(this.embedder.embed(text), embeddings.size()));
            }
        } finally {
            this.lock.unlock();
        }
        return new EmbeddingResponse(
                embeddings,
                new EmbeddingResponseMetadata(this.modelName, new DefaultUsage(promptTokens, 0)));
    }

    /** The request with its options naming this model, for observations. */
    private EmbeddingRequest withModelName(EmbeddingRequest request) {
        EmbeddingOptions options = request.getOptions();
        Integer dimensions = (options != null) ? options.getDimensions() : null;
        if (dimensions != null
                && dimensions != dimensions()
                && this.dimensionsWarned.compareAndSet(false, true)) {
            logger.warn(
                    "jitLLM returns the model's own {}-dimension vectors; the requested {} dimensions are ignored",
                    dimensions(),
                    dimensions);
        }
        return new EmbeddingRequest(
                request.getInstructions(),
                EmbeddingOptions.builder().model(this.modelName).dimensions(dimensions).build());
    }

    /** The engine side of the model: one text at a time, on one session. */
    interface Embedder extends AutoCloseable {

        int dimension();

        int tokenCount(String text);

        float[] embed(String text);

        @Override
        void close();
    }

    /** An {@link Embedder} over a jitLLM {@link EmbeddingSession}. */
    private record SessionEmbedder(LocalModel model, EmbeddingSession session)
            implements Embedder {

        @Override
        public int dimension() {
            return this.session.dimension();
        }

        @Override
        public int tokenCount(String text) {
            return this.session.tokens(text).size();
        }

        @Override
        public float[] embed(String text) {
            return this.session.embed(text);
        }

        @Override
        public void close() {
            // The engine refuses to close a model with a live session.
            this.session.close();
            this.model.close();
        }
    }

    public static final class Builder {

        /** The default context length, in tokens: enough for a chunk of a document. */
        public static final int DEFAULT_CONTEXT_LENGTH = 2048;

        private @Nullable Path modelPath;

        private @Nullable String modelUrl;

        private Path cacheDirectory = JitLlmChatModel.Builder.DEFAULT_CACHE_DIRECTORY;

        private @Nullable String huggingFaceToken;

        private int contextLength = DEFAULT_CONTEXT_LENGTH;

        private @Nullable String modelName;

        private ObservationRegistry observationRegistry = ObservationRegistry.NOOP;

        private Builder() {}

        /**
         * The GGUF embedding model file to load, such as Qwen3-Embedding. Set this or {@link
         * #modelUrl(String)}.
         *
         * @param modelPath the model file
         * @return this builder
         */
        public Builder modelPath(@Nullable Path modelPath) {
            this.modelPath = modelPath;
            return this;
        }

        /**
         * The GGUF model to download, once, into {@link #cacheDirectory(Path)}: an {@code https}
         * URL, or {@code hf://<owner>/<repository>/<file>.gguf} for a file on a Hugging Face
         * repository's {@code main} branch. Set this or {@link #modelPath(Path)}.
         *
         * @param modelUrl the model URL
         * @return this builder
         */
        public Builder modelUrl(@Nullable String modelUrl) {
            this.modelUrl = modelUrl;
            return this;
        }

        /**
         * Where downloaded models are kept. Defaults to {@link
         * JitLlmChatModel.Builder#DEFAULT_CACHE_DIRECTORY}.
         *
         * @param cacheDirectory the cache directory
         * @return this builder
         */
        public Builder cacheDirectory(Path cacheDirectory) {
            this.cacheDirectory = cacheDirectory;
            return this;
        }

        /**
         * The Hugging Face access token, for gated or private models.
         *
         * @param huggingFaceToken the token
         * @return this builder
         */
        public Builder huggingFaceToken(@Nullable String huggingFaceToken) {
            this.huggingFaceToken = huggingFaceToken;
            return this;
        }

        /**
         * The context length to allocate, in tokens: the longest text embedded whole. Defaults to
         * {@link #DEFAULT_CONTEXT_LENGTH}; {@code 0} uses the model's own, which for embedding
         * models is often 32K tokens and costs device memory to match.
         *
         * @param contextLength the context length, or {@code 0} for the model's own
         * @return this builder
         */
        public Builder contextLength(int contextLength) {
            this.contextLength = contextLength;
            return this;
        }

        /**
         * The model name reported in response metadata and observations. Defaults to the model
         * file name.
         *
         * @param modelName the model name
         * @return this builder
         */
        public Builder modelName(@Nullable String modelName) {
            this.modelName = modelName;
            return this;
        }

        public Builder observationRegistry(ObservationRegistry observationRegistry) {
            this.observationRegistry = observationRegistry;
            return this;
        }

        /**
         * Loads the model onto the GPU.
         *
         * @return the embedding model
         */
        public JitLlmEmbeddingModel build() {
            Assert.isTrue(
                    this.modelPath != null ^ this.modelUrl != null,
                    "exactly one of modelPath and modelUrl must be set");
            Assert.isTrue(this.contextLength >= 0, "contextLength must not be negative");
            Assert.state(
                    Boolean.getBoolean("use.tornadovm"),
                    "jitLLM computes embeddings on the GPU only: start the JVM through TornadoVM"
                            + " with -Duse.tornadovm=true");
            Path modelFile =
                    this.modelPath != null
                            ? this.modelPath
                            : new JitLlmModelDownloader(this.cacheDirectory, this.huggingFaceToken)
                                    .resolve(Objects.requireNonNull(this.modelUrl));
            // Leaving the backend unset runs on the GPU backend TornadoVM provides.
            ModelOptions modelOptions =
                    ModelOptions.builder().contextLength(this.contextLength).build();
            LocalModel loaded;
            try {
                loaded = LocalModels.load(modelFile, modelOptions);
            } catch (IOException ex) {
                throw new UncheckedIOException("Failed to load the model from " + modelFile, ex);
            } catch (InsufficientDeviceMemoryException ex) {
                throw new IllegalStateException(
                        JitLlmChatModel.Builder.doesNotFit(
                                String.valueOf(modelFile.getFileName()),
                                ex.plan(),
                                ex.getMessage()),
                        ex);
            }
            if (!(loaded instanceof TextGenerationModel textModel)) {
                loaded.close();
                throw new IllegalArgumentException(
                        modelFile + " is not a model jitLLM can embed with");
            }
            EmbeddingSession session;
            try {
                SessionOptions.Builder sessionOptions = SessionOptions.builder();
                if (this.contextLength > 0) {
                    sessionOptions.contextLength(this.contextLength);
                }
                session = EmbeddingSession.open(textModel, sessionOptions.build());
            } catch (RuntimeException ex) {
                loaded.close();
                throw ex;
            }
            String name =
                    this.modelName != null
                            ? this.modelName
                            : String.valueOf(modelFile.getFileName());
            return new JitLlmEmbeddingModel(
                    new SessionEmbedder(loaded, session), name, this.observationRegistry);
        }
    }
}

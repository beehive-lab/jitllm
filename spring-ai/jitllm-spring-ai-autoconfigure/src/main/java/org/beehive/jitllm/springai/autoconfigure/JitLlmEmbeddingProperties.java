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

import java.nio.file.Path;
import org.beehive.jitllm.springai.JitLlmEmbeddingModel;
import org.jspecify.annotations.Nullable;
import org.springframework.boot.context.properties.ConfigurationProperties;

/**
 * Configuration properties for the jitLLM embedding model.
 *
 * @author Thanos Stratikopoulos
 * @since 3.2.1
 */
@ConfigurationProperties(JitLlmEmbeddingProperties.CONFIG_PREFIX)
public class JitLlmEmbeddingProperties {

    public static final String CONFIG_PREFIX = "spring.ai.jitllm.embedding";

    /**
     * The value of {@code spring.ai.model.embedding} that selects jitLLM as the embedding model.
     */
    public static final String MODEL_ID = "jitllm";

    /** The GGUF embedding model file to load, such as Qwen3-Embedding. Set this or model-url. */
    private @Nullable Path modelPath;

    /**
     * The GGUF model to download, once, into the cache directory: an https URL, or
     * hf://owner/repository/file.gguf for a file on a Hugging Face repository's main branch. Set
     * this or model-path.
     */
    private @Nullable String modelUrl;

    /** Where downloaded models are kept. Defaults to ~/.cache/jitllm/models. */
    private @Nullable Path cacheDirectory;

    /** The Hugging Face access token, for gated or private models. */
    private @Nullable String huggingFaceToken;

    /** The model name reported in response metadata. Defaults to the model file name. */
    private @Nullable String modelName;

    /**
     * The context length to allocate, in tokens: the longest text embedded whole. Longer texts are
     * truncated. 0 uses the model's own, which costs device memory to match.
     */
    private int contextLength = JitLlmEmbeddingModel.Builder.DEFAULT_CONTEXT_LENGTH;

    public @Nullable Path getModelPath() {
        return this.modelPath;
    }

    public void setModelPath(@Nullable Path modelPath) {
        this.modelPath = modelPath;
    }

    public @Nullable String getModelUrl() {
        return this.modelUrl;
    }

    public void setModelUrl(@Nullable String modelUrl) {
        this.modelUrl = modelUrl;
    }

    public @Nullable Path getCacheDirectory() {
        return this.cacheDirectory;
    }

    public void setCacheDirectory(@Nullable Path cacheDirectory) {
        this.cacheDirectory = cacheDirectory;
    }

    public @Nullable String getHuggingFaceToken() {
        return this.huggingFaceToken;
    }

    public void setHuggingFaceToken(@Nullable String huggingFaceToken) {
        this.huggingFaceToken = huggingFaceToken;
    }

    public @Nullable String getModelName() {
        return this.modelName;
    }

    public void setModelName(@Nullable String modelName) {
        this.modelName = modelName;
    }

    public int getContextLength() {
        return this.contextLength;
    }

    public void setContextLength(int contextLength) {
        this.contextLength = contextLength;
    }
}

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

import io.micrometer.observation.ObservationRegistry;
import org.beehive.jitllm.springai.JitLlmEmbeddingModel;
import org.springframework.ai.embedding.observation.EmbeddingModelObservationConvention;
import org.springframework.ai.model.SpringAIModelProperties;
import org.springframework.beans.factory.ObjectProvider;
import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnClass;
import org.springframework.boot.autoconfigure.condition.ConditionalOnExpression;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.boot.context.properties.EnableConfigurationProperties;
import org.springframework.context.annotation.Bean;

/**
 * {@link AutoConfiguration Auto-configuration} for the jitLLM embedding model. Active when {@code
 * spring.ai.jitllm.embedding.model-path} or {@code spring.ai.jitllm.embedding.model-url} is set,
 * independently of the chat model.
 *
 * @author Thanos Stratikopoulos
 * @since 3.2.1
 */
@AutoConfiguration
@ConditionalOnClass(JitLlmEmbeddingModel.class)
@ConditionalOnProperty(
        name = SpringAIModelProperties.EMBEDDING_MODEL,
        havingValue = JitLlmEmbeddingProperties.MODEL_ID,
        matchIfMissing = true)
@ConditionalOnExpression(
        "'${spring.ai.jitllm.embedding.model-path:}' != '' or '${spring.ai.jitllm.embedding.model-url:}' != ''")
@EnableConfigurationProperties(JitLlmEmbeddingProperties.class)
public class JitLlmEmbeddingAutoConfiguration {

    @Bean(destroyMethod = "close")
    @ConditionalOnMissingBean
    public JitLlmEmbeddingModel jitLlmEmbeddingModel(
            JitLlmEmbeddingProperties properties,
            ObjectProvider<ObservationRegistry> observationRegistry,
            ObjectProvider<EmbeddingModelObservationConvention> observationConvention) {
        JitLlmEmbeddingModel.Builder builder =
                JitLlmEmbeddingModel.builder()
                        .modelPath(properties.getModelPath())
                        .modelUrl(properties.getModelUrl())
                        .huggingFaceToken(properties.getHuggingFaceToken())
                        .modelName(properties.getModelName())
                        .contextLength(properties.getContextLength())
                        .observationRegistry(
                                observationRegistry.getIfUnique(() -> ObservationRegistry.NOOP));
        if (properties.getCacheDirectory() != null) {
            builder.cacheDirectory(properties.getCacheDirectory());
        }
        JitLlmEmbeddingModel embeddingModel = builder.build();
        observationConvention.ifAvailable(embeddingModel::setObservationConvention);
        return embeddingModel;
    }
}

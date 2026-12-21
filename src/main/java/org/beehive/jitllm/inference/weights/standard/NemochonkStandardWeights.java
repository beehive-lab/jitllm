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
package org.beehive.jitllm.inference.weights.standard;

import org.beehive.jitllm.inference.weights.Weights;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.beehive.jitllm.tensor.standard.FloatTensor;

// @formatter:off
/**
 * A {@code nemochonk} model's weights on the host, block by block.
 *
 * <p>Blocks differ in what they carry, so each holds a record per part and {@code null} for a part
 * it does not have: a recurrent block has no {@link Attention}, a block without a feed-forward has
 * neither a {@link Dense} nor {@link Experts} nor a feed-forward {@link StreamConnection}.
 *
 * <p>The stream weights arrive already transformed by the converter: a read weight is {@code
 * sigmoid(logit)}, a write weight {@code 2·sigmoid(logit)} and the mix a diagonal matrix of
 * retentions. {@code ssm_a} is {@code -exp(A_log)}. They are used as stored.
 */
// @formatter:on
public final class NemochonkStandardWeights implements Weights {

    /**
     * How one sub-layer reads and writes the residual streams.
     *
     * @param read one weight per stream, summed into the sub-layer's input
     * @param write one weight per stream, how much of the sub-layer's output each receives
     * @param mix {@code streams × streams}, row-major by destination: what each stream retains
     */
    public record StreamConnection(FloatTensor read, FloatTensor write, FloatTensor mix) {}

    /**
     * A gated delta-product mixer.
     *
     * @param query {@code dim → heads·keyDim}
     * @param key {@code dim → steps·heads·keyDim}, step-major
     * @param value {@code dim → steps·heads·valueDim}, step-major
     * @param gate {@code dim → heads·valueDim}, the output gate
     * @param output {@code heads·valueDim → dim}
     * @param conv the causal convolution's taps over the concatenated query, keys and values
     * @param alpha {@code dim → heads}, the decay's input
     * @param beta {@code dim → steps·heads}, step-major
     * @param a per head, {@code -exp(A_log)}
     * @param dtBias per head, added before the softplus
     * @param norm {@code heads·valueDim}, the output normalization's per-channel weight
     */
    public record DeltaProduct(
            FloatTensor query,
            FloatTensor key,
            FloatTensor value,
            FloatTensor gate,
            FloatTensor output,
            FloatTensor conv,
            FloatTensor alpha,
            FloatTensor beta,
            FloatTensor a,
            FloatTensor dtBias,
            FloatTensor norm) {}

    /** A multi-query attention mixer without position encoding. */
    public record Attention(
            FloatTensor query, FloatTensor key, FloatTensor value, FloatTensor output) {}

    /** A dense squared-ReLU feed-forward. */
    public record Dense(FloatTensor up, FloatTensor down) {}

    /**
     * A latent mixture of experts with one shared expert.
     *
     * @param shortcutRead the stream weights the router's input is read with, before the mixer
     * @param shortcutNorm the router input's normalization
     * @param router {@code dim → experts}
     * @param selectionBias per expert, added to the scores for selection only
     * @param latentDown {@code dim → latent}
     * @param latentUp {@code latent → dim}
     * @param routedNorm {@code latent}, the normalization of the experts' weighted sum
     * @param up every expert's {@code latent → hidden}, stacked
     * @param down every expert's {@code hidden → latent}, stacked
     * @param sharedUp the shared expert's {@code dim → hidden}
     * @param sharedDown the shared expert's {@code hidden → dim}
     */
    public record Experts(
            FloatTensor shortcutRead,
            FloatTensor shortcutNorm,
            FloatTensor router,
            FloatTensor selectionBias,
            FloatTensor latentDown,
            FloatTensor latentUp,
            FloatTensor routedNorm,
            FloatTensor up,
            FloatTensor down,
            FloatTensor sharedUp,
            FloatTensor sharedDown) {}

    /**
     * One block: a mixer and an optional feed-forward, each with its norm and stream connection.
     *
     * <p>Exactly one of {@code deltaProduct} and {@code attention} is set; at most one of {@code
     * dense} and {@code experts}, and {@code feedForwardNorm} and {@code feedForwardConnection} are
     * set exactly when one of them is.
     */
    public record Block(
            FloatTensor mixerNorm,
            StreamConnection mixerConnection,
            DeltaProduct deltaProduct,
            Attention attention,
            FloatTensor feedForwardNorm,
            StreamConnection feedForwardConnection,
            Dense dense,
            Experts experts) {}

    public final FloatTensor tokenEmbeddings;
    public final Block[] blocks;
    public final FloatTensor headRead;
    public final FloatTensor outputNorm;
    public final FloatTensor output;
    private final DataType weightType;

    public NemochonkStandardWeights(
            FloatTensor tokenEmbeddings,
            Block[] blocks,
            FloatTensor headRead,
            FloatTensor outputNorm,
            FloatTensor output,
            DataType weightType) {
        this.tokenEmbeddings = tokenEmbeddings;
        this.blocks = blocks;
        this.headRead = headRead;
        this.outputNorm = outputNorm;
        this.output = output;
        this.weightType = weightType;
    }

    @Override
    public DataType dataType() {
        return weightType;
    }
}

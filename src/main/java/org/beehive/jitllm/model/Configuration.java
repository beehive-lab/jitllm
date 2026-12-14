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
package org.beehive.jitllm.model;

import org.beehive.jitllm.runtime.tensor.DataType;

public interface Configuration {

    /**
     * @deprecated Use {@link #activationType()}. This string comes from GGUF's {@code
     *     general.file_type} and describes the <i>file</i>, which is the least reliable of the
     *     three notions of "the model's type" the code carries: a K-quant file reports {@code
     *     "Q8_0"} because that is what its activations end up as, not because that is what is in
     *     it. The per-tensor {@code DataType} on a descriptor is the truth.
     */
    @Deprecated
    String quantization();

    /**
     * The representation activations are held in.
     *
     * <p>Not the weights' type: an FP16 model keeps FP16 activations, and everything quantized
     * quantizes its activations to Q8_0 to match the kernels that consume them.
     */
    default DataType activationType() {
        return "FP16".equals(quantization()) ? DataType.F16 : DataType.Q8_0;
    }

    /** Transformer embedding dimension */
    int dim();

    /** Hidden dimension size for feed-forward network layers */
    int hiddenDim();

    /** Number of transformer layers in the model */
    int numberOfLayers();

    /** Number of attention heads for queries */
    int numberOfHeads();

    /** Number of key/value heads (can be fewer than query heads in multi-query attention) */
    int numberOfKeyValueHeads();

    int numberOfHeadsKey();

    /**
     * The key/value width per layer to size the cache's addressing by: {@link #kvDim()} for a model
     * whose layers all share one width, and the widest layer for one whose layers differ (Gemma 4),
     * which errs towards a shorter context rather than an array that overflows.
     */
    default int keyValueAddressingWidth() {
        return kvDim();
    }

    // @formatter:off
    /**
     * How many layers hold key/value entries.
     *
     * <p>Every layer, for a stack that is attention throughout — which is every family but one.
     * {@code qwen35} attends in one layer of four and mixes the rest with a recurrence that retains
     * nothing per position, so its key/value store is sized by this rather than by the layer count,
     * and a memory prediction built from {@link #numberOfLayers()} over-predicts it fourfold.
     */
    // @formatter:on
    default int keyValueLayerCount() {
        return numberOfLayers();
    }

    // The four sizes below describe buffers for a memory prediction. Each default is the
    // expression the prediction used before it asked the configuration, so a family whose layers
    // share one shape predicts exactly what it did; a family whose layers differ (Gemma 4, whose
    // kvDim(), hiddenDim() and headSize() refuse to answer) states its own.

    /**
     * Key (or value) elements one token adds across every layer that keeps its own cache: {@link
     * #keyValueLayerCount()} × {@link #kvDim()} where the layers share one width.
     */
    default long keyValueElementsPerPosition() {
        return (long) keyValueLayerCount() * kvDim();
    }

    /** The widest feed-forward of any layer, which a buffer every layer shares must hold. */
    default int widestFeedForwardLength() {
        return hiddenDim();
    }

    /** The widest attention head of any layer, which a buffer every layer shares must hold. */
    default int widestHeadSize() {
        return headSize();
    }

    /** The width of the widest layer's query projection. */
    default int queryWidth() {
        return kvDim() * numberOfHeads() / numberOfKeyValueHeads();
    }

    // @formatter:off
    /**
     * How many of a layout's graph families actually <b>bind</b> the per-layer weights.
     *
     * <p>The layout says how many families of per-layer graphs a mode builds; the Tornado runtime
     * allocates a device buffer per graph that binds an array, so that count is the multiplier on
     * per-layer weight memory — <i>unless</i> a family consumes the copy another uploaded. A family
     * that consumes costs graphs, not gigabytes.
     *
     * <p>Defaults to the layout's own count, which is what a family whose graphs each upload their
     * own weights should report. Over-predicting here is not the safe direction it usually is: this
     * prediction can <b>refuse</b> a load, so a model claiming twice the weights it holds is
     * refused on a device it fits.
     */
    // @formatter:on
    default int weightBindingFamilies(int layerGraphFamilies) {
        return layerGraphFamilies;
    }

    /**
     * The projection weights of every layer: query, key and value, output, gate and up, and down.
     * What a resident FP16 copy of the projections holds. A family whose layers differ in shape
     * counts its own.
     */
    default long projectionWeights() {
        long dim = dim();
        long qDim = queryDim();
        long kvDim = kvDim();
        long hidden = hiddenDim();
        long perLayer = dim * (qDim + 2 * kvDim) + qDim * dim + 3 * dim * hidden;
        return perLayer * numberOfLayers();
    }

    // @formatter:off
    /**
     * Bytes of contiguous staging a native fused attention needs for one prefill chunk.
     *
     * <p>Zero unless a family bridges its own layout to a library's. Sized from the batch width and
     * allocated once for the execution plan, not once per layer graph.
     */
    // @formatter:on
    default long nativeAttentionStagingBytes(int batchSize) {
        return 0L;
    }

    // @formatter:off
    /**
     * Bytes of chunk-wide scratch a family allocates beyond what the generic batch staging covers.
     *
     * <p>Zero unless a family's batched graphs need buffers the generic ones cannot describe — a
     * projection twice a query's width, a convolved {@code q ‖ k ‖ v} of unequal parts. Sized from
     * the batch width, and zero when there is no batch.
     */
    // @formatter:on
    default long additionalBatchWorkspaceBytes(int batchSize) {
        return 0L;
    }

    // @formatter:off
    /**
     * Bytes of per-session state that is neither key/value cache nor scratch.
     *
     * <p>Zero for a stack that is attention throughout. A recurrent layer keeps its history in a
     * fixed-size state instead of in a growing cache — a convolution window and a delta-net matrix
     * per head — which persists across tokens, is updated in place, and is sized from the
     * configuration rather than from the context length. It is not scratch, so a workspace figure
     * derived from the transformer's dimensions does not include it.
     */
    // @formatter:on
    default long recurrentStateBytes() {
        return 0L;
    }

    /**
     * Whether this family may lease <b>shared</b> KV storage, as opposed to merely addressing its
     * own through a block table.
     *
     * <p>Asked of the family rather than kept as a list of families elsewhere [Rule 15], and of its
     * configuration rather than its model so the memory preflight can answer it from the file's
     * metadata, before any model exists.
     */
    default boolean supportsSharedKvStorage() {
        return false;
    }

    /** Size of the vocabulary (token set) */
    int vocabularySize();

    /** Maximum sequence length the model can process */
    int contextLength();

    /** Max sequence length in model */
    int contextLengthModel();

    /** Epsilon value for RMSNorm layers (stabilizes normalization) */
    float rmsNormEps();

    /** Base value for RoPE (Rotary Position Embedding) calculations */
    float ropeTheta();

    int headSize();

    int kvDim();

    /**
     * Query width per token: the query heads times the head width. The query projection's output
     * and the output projection's input. Example: Qwen3-0.6B, 16 x 128 = 2048, not dim 1024; equal
     * to dim in the Llama family, whose head width is dim / heads.
     */
    default int queryDim() {
        return numberOfHeads() * headSize();
    }

    int kvMul();
}

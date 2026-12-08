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

import org.beehive.jitllm.runtime.tensor.LongIndexedTensor;
import org.beehive.jitllm.tensor.standard.FloatTensor;

// @formatter:off
/**
 * Host weights of {@code qwen4exp}: the {@code qwen35moe} trunk and experts, without its RMSNorm
 * weights (the file has none), plus the tensors of the three mechanisms that family lacks.
 *
 * <p>Layouts, in GGML order ({@code ne0} first, i.e. the contiguous axis first):
 *
 * <ul>
 *   <li>{@code hc_*_norm} {@code [dim, hc]}: one RMSNorm gamma per stream, stream-major. The
 *       converter has already folded {@code 1 + w}.
 *   <li>{@code hc_*_down} {@code [hc*dim, lowRank]}, {@code hc_*_up} {@code [lowRank, hc*dim]},
 *       {@code hc_*_inject} {@code [hc*dim, hc]}: ordinary projections over the flattened streams.
 *   <li>{@code ple_conv1d} {@code [kernel, hc*dim]}: one depthwise kernel per channel, taps
 *       contiguous.
 *   <li>{@code per_layer_token_embd} {@code [pleHeadDim, rows]}: the shared n-gram table every head
 *       gathers from at its own offset.
 * </ul>
 */
// @formatter:on
public final class Qwen4ExpStandardWeights extends Qwen35MoeStandardWeights {

    /** One hyper-connection mixer: the grouped norm, the low-rank gate and the injection. */
    public record HyperConnection(
            FloatTensor norm, FloatTensor down, FloatTensor up, FloatTensor inject) {}

    /** The block-sparse attention indexer of one full-attention layer; all null when dense. */
    public record Indexer(
            FloatTensor queryProjection,
            FloatTensor keyProjection,
            FloatTensor queryNorm,
            FloatTensor keyNorm) {}

    /**
     * The PLE module of its single layer. The table is long-indexed: its rows are every head's
     * hashed vocabulary laid end to end, which can exceed the int-indexed tensor API.
     */
    public record Ple(
            LongIndexedTensor table,
            FloatTensor key,
            FloatTensor value,
            FloatTensor normKey,
            FloatTensor normQuery,
            FloatTensor normConv,
            FloatTensor conv1d,
            float tableScale) {}

    public final HyperConnection[] hcAttn;
    public final HyperConnection[] hcFfn;

    /** The final mixer, which is the output norm. Its {@code inject} is null. */
    public final HyperConnection hcHead;

    public final Indexer[] indexer;

    /** Null when the file carries no PLE module. */
    public final Ple ple;

    public Qwen4ExpStandardWeights(
            Qwen35MoeStandardWeights trunk,
            HyperConnection[] hcAttn,
            HyperConnection[] hcFfn,
            HyperConnection hcHead,
            Indexer[] indexer,
            Ple ple) {
        super(trunk, trunk.experts());
        this.hcAttn = hcAttn;
        this.hcFfn = hcFfn;
        this.hcHead = hcHead;
        this.indexer = indexer;
        this.ple = ple;
    }
}

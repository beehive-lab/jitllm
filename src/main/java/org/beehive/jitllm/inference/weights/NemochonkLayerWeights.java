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
package org.beehive.jitllm.inference.weights;

// @formatter:off
/**
 * Every block's tensors for {@code nemochonk}, one array per kind indexed by block; a slot a block
 * does not carry is null.
 *
 * <p>The projections {@code q}, {@code k}, {@code v} and {@code output} are the mixer's whichever
 * mixer the block has: the delta product's when it is recurrent, the attention's otherwise. The
 * same names hold both in the file.
 *
 * @param attnNorm the mixer's input norm
 * @param attnConnection how the mixer reads from and writes to the residual streams
 * @param q the query projection
 * @param k the key projection, every update step's keys for a delta product
 * @param v the value projection, every update step's values for a delta product
 * @param output the mixer's output projection
 * @param deltaProduct the delta product's other tensors
 * @param ffnNorm the feed-forward's input norm, null where there is no feed-forward
 * @param ffnConnection the feed-forward's streams, null where there is no feed-forward
 * @param up the dense feed-forward's up projection
 * @param down the dense feed-forward's down projection
 * @param experts the latent mixture of experts
 */
public record NemochonkLayerWeights<T>(
        T[] attnNorm,
        Connection<T> attnConnection,
        T[] q,
        T[] k,
        T[] v,
        T[] output,
        DeltaProduct<T> deltaProduct,
        T[] ffnNorm,
        Connection<T> ffnConnection,
        T[] up,
        T[] down,
        Experts<T> experts) {

    /** The stream weights of one sub-layer: what it reads, what it writes, how streams mix. */
    public record Connection<T>(T[] read, T[] write, T[] mix) {}

    /** The gated delta product's tensors beyond its projections. */
    public record DeltaProduct<T>(
            T[] gate, T[] conv, T[] alpha, T[] beta, T[] a, T[] dtBias, T[] norm) {}

    /** The router, the latent projections, the stacked experts and the shared expert. */
    public record Experts<T>(
            T[] read,
            T[] preNorm,
            T[] router,
            T[] selectionBias,
            T[] latentDown,
            T[] latentUp,
            T[] routedNorm,
            T[] up,
            T[] down,
            T[] sharedUp,
            T[] sharedDown) {}
}
// @formatter:on

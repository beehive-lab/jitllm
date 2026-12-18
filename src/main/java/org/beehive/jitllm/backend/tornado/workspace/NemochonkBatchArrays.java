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
package org.beehive.jitllm.backend.tornado.workspace;

import org.beehive.jitllm.backend.tornado.kernels.Qwen35BatchKernels;
import org.beehive.jitllm.backend.tornado.kernels.Qwen35MoeBatchKernels;
import org.beehive.jitllm.model.nemochonk.NemochonkConfiguration;
import org.beehive.jitllm.runtime.memory.AttentionScoreAddressing;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

// @formatter:off
/**
 * The {@code nemochonk} batched prefill's chunk-wide device arrays, a row per prompt token and the
 * chunk padded to whole 128-row tiles, so the tensor-core projections always launch whole tiles. A
 * row's values are contiguous at the width each array names.
 *
 * <p>The FP16 arrays are the projections' inputs: a sub-layer's normed input, the expert router's
 * input, and one scratch row wide enough for any projection that reads an intermediate (the delta
 * product's gated read-out, the attention's output, a feed-forward's hidden vector, the routed
 * experts' normed sum), which the projections read one at a time.
 */
// @formatter:on
public final class NemochonkBatchArrays {

    /** The chunk's rows, padded to whole 128-row tiles. */
    public final int rows;

    /** The residual streams, {@code rows × streams × dim}, row-major. */
    public final FloatArray streams;

    /** Where a write forms every stream's new value before any stream is overwritten. */
    public final FloatArray streamsNext;

    /** A sub-layer's normed input, {@code rows × dim}, and the same in FP16. */
    public final FloatArray normed;

    public final HalfFloatArray normedHalf;

    /** The expert router's input, read before the mixer writes, and the same in FP16. */
    public final FloatArray shortcut;

    public final HalfFloatArray shortcutHalf;

    /** A sub-layer's output, {@code rows × dim}. */
    public final FloatArray out;

    /** The widest intermediate a projection reads, in FP16. */
    public final HalfFloatArray wideHalf;

    /** The delta product's projected and convolved concatenation, {@code rows × channels}. */
    public final FloatArray qkv;

    public final FloatArray convOut;

    public final FloatArray gate;

    /** Each row's decays, {@code rows × heads}. */
    public final FloatArray decay;

    /** Each row's betas, {@code rows × steps × heads}. */
    public final FloatArray beta;

    /** The delta product's read-out, gated and normalized in place. */
    public final FloatArray recurrentOut;

    public final FloatArray query;
    public final FloatArray key;
    public final FloatArray value;

    /** The attention's output, {@code rows × queryDim}. */
    public final FloatArray attention;

    /** A feed-forward's hidden vector, dense or shared expert, before its activation. */
    public final FloatArray hidden;

    public final FloatArray routerLogits;

    /** Each row's chosen experts, {@code rows × used}: assignment {@code row * used + k}. */
    public final IntArray selectedExperts;

    public final FloatArray routingWeights;

    /** The token of each expert-sorted assignment row, {@code rows × used}. */
    public final IntArray sortedToken;

    /** The expert-sorted row of each assignment {@code row * used + k}. */
    public final IntArray position;

    /** The sorted rows cut into tiles of one expert: a count, then (expert, first, rows) each. */
    public final IntArray tiles;

    /** The routed experts' shared input, {@code latent_down · shortcut}. */
    public final FloatArray latent;

    /** {@link #latent} narrowed to FP16, the experts' up-projection operand. */
    public final HalfFloatArray latentHalf;

    /** Each sorted assignment's hidden vector, {@code rows × used × expertHidden}. */
    public final FloatArray expertHidden;

    /** {@link #expertHidden} after its activation, in FP16, the down-projection operand. */
    public final HalfFloatArray expertHiddenHalf;

    /** Each sorted assignment's latent output, {@code rows × used × latent}. */
    public final FloatArray expertOut;

    /** The tensor-core attention's scores, a region per (32-query tile, head) over the context. */
    public final FloatArray scores;

    /** The tensor-core attention's FP16 probabilities, a tile per (32-query tile, head). */
    public final HalfFloatArray attentionStage;

    /** Each row's weighted sum of its experts' outputs, normalized. */
    public final FloatArray latentSum;

    /** The routed experts' contribution, {@code latent_up · latentSum}. */
    public final FloatArray routedOut;

    // @formatter:off
    /**
     * @param rows the chunk's rows, a multiple of 128
     * @param dim the model width
     * @param streams the residual streams
     * @param channels the delta product's convolved channels
     * @param valueWidth the delta product's value heads, concatenated
     * @param heads the delta product's heads
     * @param steps the delta-rule updates per token
     * @param queryDim the attention's query width
     * @param kvDim the attention's key and value width
     * @param hiddenDim the widest feed-forward hidden vector, dense or shared expert
     * @param experts the routed experts
     * @param used the experts selected per token
     * @param expertHiddenDim a routed expert's hidden width
     * @param latentDim the experts' latent width
     */
    // @formatter:on
    public NemochonkBatchArrays(
            int rows,
            int dim,
            int streams,
            int channels,
            int valueWidth,
            int heads,
            int steps,
            int queryDim,
            int kvDim,
            int hiddenDim,
            int experts,
            int used,
            int expertHiddenDim,
            int latentDim,
            int attentionHeads,
            int contextLength) {
        this.rows = rows;
        int wide = Math.max(Math.max(hiddenDim, queryDim), Math.max(valueWidth, latentDim));
        this.streams = TornadoWorkspaces.floats(rows * streams * dim);
        this.streamsNext = TornadoWorkspaces.floats(rows * streams * dim);
        this.normed = TornadoWorkspaces.floats(rows * dim);
        this.normedHalf = TornadoWorkspaces.halfFloats(rows * dim);
        this.shortcut = TornadoWorkspaces.floats(rows * dim);
        this.shortcutHalf = TornadoWorkspaces.halfFloats(rows * dim);
        this.out = TornadoWorkspaces.floats(rows * dim);
        this.wideHalf = TornadoWorkspaces.halfFloats(rows * wide);
        this.qkv = TornadoWorkspaces.floats(rows * Math.max(1, channels));
        this.convOut = TornadoWorkspaces.floats(rows * Math.max(1, channels));
        this.gate = TornadoWorkspaces.floats(rows * Math.max(1, valueWidth));
        this.decay = TornadoWorkspaces.floats(rows * Math.max(1, heads));
        this.beta = TornadoWorkspaces.floats(rows * Math.max(1, steps * heads));
        this.recurrentOut = TornadoWorkspaces.floats(rows * Math.max(1, valueWidth));
        this.query = TornadoWorkspaces.floats(rows * queryDim);
        this.key = TornadoWorkspaces.floats(rows * kvDim);
        this.value = TornadoWorkspaces.floats(rows * kvDim);
        this.attention = TornadoWorkspaces.floats(rows * queryDim);
        this.hidden = TornadoWorkspaces.floats(rows * Math.max(1, hiddenDim));
        this.routerLogits = TornadoWorkspaces.floats(rows * Math.max(1, experts));
        this.selectedExperts = TornadoWorkspaces.ints(rows * Math.max(1, used));
        this.routingWeights = TornadoWorkspaces.floats(rows * Math.max(1, used));
        this.sortedToken = TornadoWorkspaces.ints(rows * Math.max(1, used));
        this.position = TornadoWorkspaces.ints(rows * Math.max(1, used));
        this.tiles =
                TornadoWorkspaces.ints(
                        1 + 3 * Qwen35MoeBatchKernels.maxTiles(rows * Math.max(1, used), experts));
        this.latent = TornadoWorkspaces.floats(rows * Math.max(1, latentDim));
        this.latentHalf = TornadoWorkspaces.halfFloats(rows * Math.max(1, latentDim));
        this.expertHidden = TornadoWorkspaces.floats(rows * Math.max(1, used * expertHiddenDim));
        this.expertHiddenHalf =
                TornadoWorkspaces.halfFloats(rows * Math.max(1, used * expertHiddenDim));
        this.expertOut = TornadoWorkspaces.floats(rows * Math.max(1, used * latentDim));
        this.latentSum = TornadoWorkspaces.floats(rows * Math.max(1, latentDim));
        this.routedOut = TornadoWorkspaces.floats(rows * dim);
        this.scores =
                TornadoWorkspaces.floats(
                        AttentionScoreAddressing.elements(
                                rows * attentionHeads,
                                NemochonkConfiguration.attentionScoreKeys(contextLength),
                                contextLength));
        this.attentionStage =
                TornadoWorkspaces.halfFloats(
                        rows
                                / Qwen35BatchKernels.TC32_QUERIES
                                * attentionHeads
                                * Qwen35BatchKernels.TC32_STAGE_HALVES);
    }

    /**
     * The arrays a chunk of {@code width} prompt rows needs, padded to whole 128-row tiles as the
     * tensor-core projections launch. {@link NemochonkConfiguration#additionalBatchWorkspaceBytes}
     * predicts their size.
     */
    public static NemochonkBatchArrays forChunk(NemochonkConfiguration c, int width) {
        return new NemochonkBatchArrays(
                (width + 127) & ~127,
                c.dim(),
                c.streams(),
                c.recurrentConvChannels(),
                c.recurrentValueWidth(),
                c.recurrentHeads(),
                c.householderSteps(),
                c.queryDim(),
                c.kvDim(),
                c.hiddenDim(),
                c.numberOfExperts(),
                c.numberOfExpertsUsed(),
                c.expertHiddenDim(),
                c.expertLatentDim(),
                c.numberOfHeads(),
                c.contextLength());
    }

    /** Every array, in the order the prefill graph binds them. */
    public Object[] all() {
        return new Object[] {
            streams,
            streamsNext,
            normed,
            normedHalf,
            shortcut,
            shortcutHalf,
            out,
            wideHalf,
            qkv,
            convOut,
            gate,
            decay,
            beta,
            recurrentOut,
            query,
            key,
            value,
            attention,
            hidden,
            routerLogits,
            selectedExperts,
            routingWeights,
            sortedToken,
            position,
            tiles,
            latent,
            latentHalf,
            expertHidden,
            expertHiddenHalf,
            expertOut,
            latentSum,
            routedOut,
            scores,
            attentionStage
        };
    }
}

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
package org.beehive.jitllm.model.nemochonk;

import java.util.Arrays;
import org.beehive.jitllm.model.Configuration;

// @formatter:off
/**
 * The shape of a {@code nemochonk} model (Mistral 5): which mixer and which feed-forward each block
 * carries, and the widths of each kind.
 *
 * <p>A block is one mixer — a gated delta-product recurrence or a multi-query attention without
 * position encoding — followed by an optional feed-forward: a latent mixture of experts, a dense
 * squared-ReLU layer, or none. The file states the kind per block rather than a pattern: {@code
 * head_count_kv} is zero on a recurrent block, {@code feed_forward_length} is non-zero on a dense
 * one and {@code expert_feed_forward_length} on an expert one.
 *
 * <p>Between blocks the residual is {@link #streams()} streams rather than one; each sub-layer
 * reads a weighted sum of them and writes its output back into each with its own weight.
 *
 * @param quantization the activation representation, as {@code general.file_type} says
 * @param dim the residual width
 * @param mixers the mixer of each block
 * @param feedForwards the feed-forward of each block
 * @param numberOfHeads attention query heads
 * @param headSize the width of an attention head, keys and values alike
 * @param denseHiddenDim the hidden width of a dense feed-forward
 * @param numberOfExperts routed experts per expert block
 * @param numberOfExpertsUsed experts routed to per token
 * @param expertHiddenDim the hidden width of a routed or shared expert
 * @param expertLatentDim the width the routed experts read and write
 * @param expertWeightsScale the factor the routing weights are scaled by after normalization
 * @param expertWeightsNorm whether the selected routing weights are normalized to sum to one
 * @param recurrentHeads delta-product heads, keys and values alike
 * @param recurrentKeyDim the width of a delta-product query or key head
 * @param recurrentValueDim the width of a delta-product value head
 * @param convKernel the causal convolution's taps, this step included
 * @param householderSteps delta-rule updates per token
 * @param decayMin the lower bound on the log decay, or zero for none
 * @param streams the residual streams
 * @param reluClamp the soft clamp before every squared ReLU
 * @param indexerTopK positions the sparse-attention indexer keeps; attention is dense up to here
 * @param vocabularySize the vocabulary
 * @param contextLengthModel the context the file states
 * @param contextLength the context this load runs with
 * @param rmsNormEps every RMS normalization's epsilon
 */
// @formatter:on
public record NemochonkConfiguration(
        String quantization,
        int dim,
        Mixer[] mixers,
        FeedForward[] feedForwards,
        int numberOfHeads,
        int headSize,
        int denseHiddenDim,
        int numberOfExperts,
        int numberOfExpertsUsed,
        int expertHiddenDim,
        int expertLatentDim,
        float expertWeightsScale,
        boolean expertWeightsNorm,
        int recurrentHeads,
        int recurrentKeyDim,
        int recurrentValueDim,
        int convKernel,
        int householderSteps,
        float decayMin,
        int streams,
        float reluClamp,
        int indexerTopK,
        int vocabularySize,
        int contextLengthModel,
        int contextLength,
        float rmsNormEps)
        implements Configuration {

    /** What mixes positions in a block. */
    public enum Mixer {
        /** The gated delta-product recurrence: fixed-size state, no key/value cache. */
        DELTA_PRODUCT,
        /** Multi-query attention without position encoding, over a key/value cache. */
        ATTENTION
    }

    /** What follows the mixer in a block. */
    public enum FeedForward {
        NONE,
        /** {@code down(relu²(up(x)))}, ungated. */
        DENSE,
        /** The latent mixture of experts plus one shared expert. */
        EXPERTS
    }

    /** The key/value heads of an attention block: one, shared by every query head. */
    public static final int KEY_VALUE_HEADS = 1;

    /**
     * Key/value splits of decode attention on a device: each query head's positions are cut into
     * this many contiguous slices, each scanned by its own workgroup, then merged. Sizes the split
     * scratch.
     */
    public static final int DECODE_ATTENTION_SPLITS = 32;

    /** Rows of a tile of one expert's assignments in a batched prefill. */
    private static final int EXPERT_TILE_ROWS = 64;

    /** Queries a workgroup of the batched prefill's tensor-core attention takes. */
    private static final int ATTENTION_TILE_ROWS = 32;

    /** Keys that attention stages at a time; its score regions are padded to whole tiles. */
    private static final int ATTENTION_TILE_KEYS = 32;

    /**
     * The keys of one score region of the batched prefill's attention: the context rounded up to
     * whole key tiles.
     */
    public static int attentionScoreKeys(int contextLength) {
        return (contextLength + ATTENTION_TILE_KEYS - 1)
                / ATTENTION_TILE_KEYS
                * ATTENTION_TILE_KEYS;
    }

    public NemochonkConfiguration {
        if (mixers.length != feedForwards.length) {
            throw new IllegalArgumentException(
                    mixers.length + " mixers for " + feedForwards.length + " feed-forwards");
        }
        mixers = mixers.clone();
        feedForwards = feedForwards.clone();
    }

    @Override
    public Mixer[] mixers() {
        return mixers.clone();
    }

    @Override
    public FeedForward[] feedForwards() {
        return feedForwards.clone();
    }

    public Mixer mixer(int block) {
        return mixers[block];
    }

    public FeedForward feedForward(int block) {
        return feedForwards[block];
    }

    public boolean isRecurrent(int block) {
        return mixers[block] == Mixer.DELTA_PRODUCT;
    }

    /** The index of an attention block among the attention blocks, or -1 for a recurrent one. */
    public int attentionIndex(int block) {
        if (isRecurrent(block)) {
            return -1;
        }
        int index = 0;
        for (int b = 0; b < block; b++) {
            if (!isRecurrent(b)) {
                index++;
            }
        }
        return index;
    }

    /**
     * A recurrent block's position among the recurrent blocks, the index its slice of the shared
     * recurrent-state arrays is addressed by; {@code -1} for an attention block.
     */
    public int recurrentIndex(int block) {
        if (!isRecurrent(block)) {
            return -1;
        }
        int index = 0;
        for (int b = 0; b < block; b++) {
            if (isRecurrent(b)) {
                index++;
            }
        }
        return index;
    }

    public int attentionBlockCount() {
        return (int) Arrays.stream(mixers).filter(m -> m == Mixer.ATTENTION).count();
    }

    public int recurrentBlockCount() {
        return mixers.length - attentionBlockCount();
    }

    /** The query projection's width, {@code heads × headSize}: wider than {@link #dim()} here. */
    @Override
    public int queryDim() {
        return numberOfHeads * headSize;
    }

    /** Every query and key channel a delta-product layer projects across one head group. */
    public int recurrentKeyWidth() {
        return recurrentHeads * recurrentKeyDim;
    }

    /** Every value channel a delta-product layer projects, per update step. */
    public int recurrentValueWidth() {
        return recurrentHeads * recurrentValueDim;
    }

    /**
     * The channels the delta-product convolution runs over: one query, then {@link
     * #householderSteps()} keys, then as many values, each step's heads contiguous.
     */
    public int recurrentConvChannels() {
        return recurrentKeyWidth()
                + householderSteps * (recurrentKeyWidth() + recurrentValueWidth());
    }

    /** One recurrent block's convolution window: the last {@code convKernel - 1} inputs. */
    public int convStateSize() {
        return recurrentConvChannels() * (convKernel - 1);
    }

    /** One recurrent block's delta-rule matrices, {@code keyDim × valueDim} per head. */
    public int deltaStateSize() {
        return recurrentHeads * recurrentKeyDim * recurrentValueDim;
    }

    @Override
    public int numberOfLayers() {
        return mixers.length;
    }

    @Override
    public int hiddenDim() {
        return Math.max(denseHiddenDim, expertHiddenDim);
    }

    @Override
    public int numberOfKeyValueHeads() {
        return KEY_VALUE_HEADS;
    }

    @Override
    public int numberOfHeadsKey() {
        return KEY_VALUE_HEADS;
    }

    @Override
    public int kvDim() {
        return KEY_VALUE_HEADS * headSize;
    }

    @Override
    public int kvMul() {
        return numberOfHeads / KEY_VALUE_HEADS;
    }

    /** Only the attention blocks keep keys and values. */
    @Override
    public int keyValueLayerCount() {
        return attentionBlockCount();
    }

    /** The convolution windows and delta-rule matrices, which persist across tokens. */
    @Override
    public long recurrentStateBytes() {
        return (long) recurrentBlockCount()
                * ((long) convStateSize() + deltaStateSize())
                * Float.BYTES;
    }

    /**
     * One: the batched prefill graph binds the weights and the decode layers take them from it by
     * name, so a plan holds the model once. Counted twice, its 60 GB would be refused on an 80 GB
     * device it runs on, and the default would fall back to one prompt token at a time.
     */
    @Override
    public int weightBindingFamilies(int layerGraphFamilies) {
        return 1;
    }

    /**
     * The chunk-wide scratch the batched prefill layers allocate, every per-row array padded to a
     * whole 128-row tensor-core tile: the residual streams, the projections' inputs and results,
     * the delta-product and attention intermediates with the attention's scores over the context,
     * and the routing with its expert rows.
     */
    @Override
    public long additionalBatchWorkspaceBytes(int batchSize) {
        if (batchSize <= 1) {
            return 0L;
        }
        long rows = (batchSize + 127L) & ~127L;
        long channels = recurrentConvChannels();
        long valueWidth = recurrentValueWidth();
        long heads = recurrentHeads;
        long latent = expertLatentDim;
        long wide = Math.max(Math.max(hiddenDim(), queryDim()), Math.max(valueWidth, latent));
        long floats =
                2L * streams * dim // the streams and their next values
                        + 3L * dim // the normed input, the shortcut, the sub-layer output
                        + 2L * channels // the delta-product projections and their convolution
                        + 2L * valueWidth // the output gate and the read-out
                        + heads // the decay
                        + (long) householderSteps * heads // the step strengths
                        + 2L * queryDim() // the queries and the attention output
                        + 2L * kvDim() // the keys and values
                        + hiddenDim() // the dense feed-forward's hidden row
                        + numberOfExperts // the router logits
                        + numberOfExpertsUsed // the routing weights
                        + 2L * latent // the latent row and the routed sum
                        + (long) numberOfExpertsUsed * (expertHiddenDim + latent) // expert rows
                        + dim; // the routed output
        long halves =
                2L * dim // the FP16 normed input and shortcut
                        + wide // the widest operand
                        + latent // the latent row
                        + (long) numberOfExpertsUsed * expertHiddenDim; // expert hidden rows
        // The chosen experts, the token of each sorted assignment, each assignment's sorted row.
        long ints = 3L * numberOfExpertsUsed;
        // The tile table: a count, then three ints a tile; each expert's last tile may be partial.
        long assignments = rows * numberOfExpertsUsed;
        long tiles = numberOfExperts + (assignments + EXPERT_TILE_ROWS - 1) / EXPERT_TILE_ROWS;
        // The attention's scores, a span of the padded context per (row, head), and its FP16
        // probabilities, a tile of 32 queries by 32 keys per (32-query tile, head).
        long scores = (long) numberOfHeads() * attentionScoreKeys(contextLength());
        long probabilities =
                rows
                        / ATTENTION_TILE_ROWS
                        * numberOfHeads()
                        * ATTENTION_TILE_ROWS
                        * ATTENTION_TILE_KEYS;
        return rows * (floats * Float.BYTES + halves * Short.BYTES + ints * Integer.BYTES)
                + (1 + 3 * tiles) * Integer.BYTES
                + rows * scores * Float.BYTES
                + probabilities * Short.BYTES;
    }

    /** No position encoding: the attention blocks rotate nothing. */
    @Override
    public float ropeTheta() {
        return 0f;
    }

    @Override
    public boolean equals(Object other) {
        return other instanceof NemochonkConfiguration that
                && dim == that.dim
                && Arrays.equals(mixers, that.mixers)
                && Arrays.equals(feedForwards, that.feedForwards)
                && numberOfHeads == that.numberOfHeads
                && headSize == that.headSize
                && denseHiddenDim == that.denseHiddenDim
                && numberOfExperts == that.numberOfExperts
                && numberOfExpertsUsed == that.numberOfExpertsUsed
                && expertHiddenDim == that.expertHiddenDim
                && expertLatentDim == that.expertLatentDim
                && Float.compare(expertWeightsScale, that.expertWeightsScale) == 0
                && expertWeightsNorm == that.expertWeightsNorm
                && recurrentHeads == that.recurrentHeads
                && recurrentKeyDim == that.recurrentKeyDim
                && recurrentValueDim == that.recurrentValueDim
                && convKernel == that.convKernel
                && householderSteps == that.householderSteps
                && Float.compare(decayMin, that.decayMin) == 0
                && streams == that.streams
                && Float.compare(reluClamp, that.reluClamp) == 0
                && indexerTopK == that.indexerTopK
                && vocabularySize == that.vocabularySize
                && contextLengthModel == that.contextLengthModel
                && contextLength == that.contextLength
                && Float.compare(rmsNormEps, that.rmsNormEps) == 0
                && quantization.equals(that.quantization);
    }

    @Override
    public int hashCode() {
        return 31 * Arrays.hashCode(mixers) + Arrays.hashCode(feedForwards) + dim;
    }

    @Override
    public String toString() {
        return "NemochonkConfiguration[dim="
                + dim
                + ", blocks="
                + mixers.length
                + ", attention="
                + attentionBlockCount()
                + ", experts="
                + numberOfExperts
                + "x"
                + numberOfExpertsUsed
                + ", context="
                + contextLength
                + "]";
    }
}

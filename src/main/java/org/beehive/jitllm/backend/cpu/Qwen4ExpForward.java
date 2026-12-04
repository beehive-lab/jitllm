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
package org.beehive.jitllm.backend.cpu;

import org.beehive.jitllm.inference.op.CpuOperations;
import org.beehive.jitllm.inference.state.Qwen4ExpState;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.inference.weights.standard.Qwen4ExpStandardWeights;
import org.beehive.jitllm.inference.weights.standard.Qwen4ExpStandardWeights.HyperConnection;
import org.beehive.jitllm.inference.weights.standard.Qwen4ExpStandardWeights.Indexer;
import org.beehive.jitllm.inference.weights.standard.Qwen4ExpStandardWeights.Ple;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.model.qwen35.Qwen35Configuration;
import org.beehive.jitllm.model.qwen4exp.Qwen4Exp;
import org.beehive.jitllm.model.qwen4exp.Qwen4ExpHyperparameters;
import org.beehive.jitllm.tensor.standard.FloatTensor;

// @formatter:off
/**
 * The host forward pass of {@code qwen4exp}.
 *
 * <p>The layer mixers and the feed-forward are {@code qwen35moe}'s, with one numerical difference
 * in the delta-net (its output gate is a logistic, not a SiLU). Around them:
 *
 * <ul>
 *   <li><b>Hyper-connections.</b> The residual is {@code hc} streams. Before each mixer and each
 *       feed-forward, {@link #hcMix} normalizes every stream with its own gamma, gates the
 *       flattened result through a low-rank projection, and averages the streams into the block's
 *       input; it also emits one injection logit per stream. {@link #hcCombine} then adds the
 *       block's output into every stream, scaled by {@code 2 * sigmoid(inject / hc)}. The final
 *       mixer is the output norm.
 *   <li><b>PLE.</b> At its one layer, before the mixer, the residual gains a gated, causally
 *       convolved embedding gathered from a hashed n-gram table ({@link #ple}).
 *   <li><b>Block-sparse attention.</b> Full-attention layers with a compress ratio attend to the
 *       top-scoring blocks of keys plus the incomplete tail block ({@link #selectPositions}).
 * </ul>
 *
 * <p>Follows llama.cpp's {@code llama_model_qwen4exp::graph}. A prototype: decode one token at a
 * time, single sequence.
 */
// @formatter:on
public final class Qwen4ExpForward {

    private Qwen4ExpForward() {}

    public static FloatTensor forward(Model model, State state, int token, int position) {
        Qwen4Exp m = (Qwen4Exp) model;
        return forward(
                m,
                (Qwen35Configuration) m.configuration(),
                m.hyperparameters(),
                (Qwen4ExpStandardWeights) m.weights(),
                (Qwen4ExpState) state,
                token,
                position);
    }

    private static FloatTensor forward(
            Qwen4Exp model,
            Qwen35Configuration config,
            Qwen4ExpHyperparameters hp,
            Qwen4ExpStandardWeights weights,
            Qwen4ExpState state,
            int token,
            int position) {

        final int dim = config.dim();
        final int hc = hp.hcCount();

        state.tokenHistory[position] = token;
        if (position == 0) {
            // A new sequence: the PLE convolution has no history yet.
            java.util.Arrays.fill(state.pleConvState, 0f);
        }

        // The wide residual starts as hc identical copies of the embedding.
        CpuOperations.embeddingLookup(weights.tokenEmbeddingTable, token, state.x, dim);
        for (int c = 0; c < hc; c++) {
            state.x.copyTo(0, state.hcResidual, c * dim, dim);
        }

        if (hp.hasPle()) {
            pleEmbedding(hp, weights.ple, state, token, position);
        }

        for (int l = 0; l < config.numberOfLayers(); l++) {
            if (l == hp.pleLayer()) {
                ple(config, hp, weights.ple, state);
            }

            hcMix(config, hp, weights.hcAttn[l], state, true);
            if (config.isRecurrentLayer(l)) {
                deltaNetBranch(config, weights, state, l);
            } else {
                attentionBranch(config, hp, weights, state, l, position);
            }
            hcCombine(dim, hc, state, state.xb2);

            hcMix(config, hp, weights.hcFfn[l], state, true);
            Qwen35MoeForward.mixtureOfExperts(model.experts(), dim, weights, state, l);
            hcCombine(dim, hc, state, state.xb2);
        }

        hcMix(config, hp, weights.hcHead, state, false);
        state.xb.copyTo(0, state.hNextn, 0, dim);
        CpuOperations.vocabProjection(
                weights.output, state.xb, state.logits, config.vocabularySize(), dim);
        return state.logits;
    }

    // ---- hyper-connections ---------------------------------------------------------------------

    /**
     * Collapses the {@code hc} residual streams into {@code xb}, and, when {@code inject}, writes
     * the per-stream injection logits into {@code hcInject}.
     */
    static void hcMix(
            Qwen35Configuration config,
            Qwen4ExpHyperparameters hp,
            HyperConnection w,
            Qwen4ExpState state,
            boolean inject) {
        final int dim = config.dim();
        final int hc = hp.hcCount();
        final int hcDim = hc * dim;
        final int lowRank = hp.hcLowRank();
        final float invHc = 1f / hc;

        groupedRmsNorm(state.hcNormed, state.hcResidual, w.norm(), hc, dim, config.rmsNormEps());

        CpuOperations.matVec(w.down(), state.hcNormed, state.hcLow, lowRank, hcDim);
        for (int i = 0; i < lowRank; i++) {
            float v = state.hcLow.getFloat(i) * invHc;
            state.hcLow.setFloat(i, v * CpuOperations.logistic(v));
        }
        CpuOperations.matVec(w.up(), state.hcLow, state.hcGate, hcDim, lowRank);

        for (int i = 0; i < dim; i++) {
            float sum = 0f;
            for (int c = 0; c < hc; c++) {
                int k = c * dim + i;
                sum +=
                        state.hcNormed.getFloat(k)
                                * CpuOperations.logistic(state.hcGate.getFloat(k));
            }
            state.xb.setFloat(i, sum * invHc);
        }

        if (inject) {
            CpuOperations.matVec(w.inject(), state.hcNormed, state.hcInject, hc, hcDim);
        }
    }

    /**
     * Adds {@code out} into every stream, scaled by that stream's {@code 2 * sigmoid(inject/hc)}.
     */
    static void hcCombine(int dim, int hc, Qwen4ExpState state, FloatTensor out) {
        for (int c = 0; c < hc; c++) {
            float w = 2f * CpuOperations.logistic(state.hcInject.getFloat(c) / hc);
            int base = c * dim;
            for (int i = 0; i < dim; i++) {
                state.hcResidual.setFloat(
                        base + i, state.hcResidual.getFloat(base + i) + w * out.getFloat(i));
            }
        }
    }

    /**
     * RMSNorm of each of {@code groups} slices of {@code size}, each scaled by its own slice of the
     * {@code [size, groups]} gamma. {@code out} may be {@code in}.
     */
    static void groupedRmsNorm(
            FloatTensor out, FloatTensor in, FloatTensor gamma, int groups, int size, float eps) {
        for (int g = 0; g < groups; g++) {
            final int base = g * size;
            float ss = in.reduce(base, size, 0f, (acc, xi) -> acc + xi * xi);
            float inv = (float) (1.0 / Math.sqrt(ss / size + eps));
            for (int i = 0; i < size; i++) {
                out.setFloat(base + i, gamma.getFloat(base + i) * inv * in.getFloat(base + i));
            }
        }
    }

    // ---- PLE -----------------------------------------------------------------------------------

    /**
     * Gathers this token's n-gram embedding into {@code pleEmbedding}.
     *
     * <p>For each n-gram length {@code n} in {@code [2, ngram]}, the token and its {@code n - 1}
     * predecessors are mixed as {@code (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1])} in unsigned 64-bit
     * arithmetic, and each of that length's heads reads row {@code mixed % vocab[h] + offset[h]}.
     * An EOS among the predecessors, or a position before the sequence start, reads as EOS from
     * there back; the token's own EOS does not cut its context.
     */
    static void pleEmbedding(
            Qwen4ExpHyperparameters hp, Ple ple, Qwen4ExpState state, int token, int position) {
        final int ngram = hp.pleNgramSize();
        final int perGram = hp.pleHeadsPerNgram();
        final int heads = hp.pleHeads();
        final int eos = hp.pleEosTokenId();
        final long[] mult = hp.pleLayerMultipliers();

        long[] context = new long[ngram];
        context[0] = token;
        boolean cut = false;
        for (int s = 1; s < ngram; s++) {
            int p = position - s;
            int t = (cut || p < 0) ? -1 : state.tokenHistory[p];
            cut = cut || t < 0 || t == eos;
            context[s] = cut ? eos : t;
        }

        for (int n = 2; n <= ngram; n++) {
            long mixed = context[0] * mult[0];
            for (int j = 1; j < n; j++) {
                mixed ^= context[j] * mult[j];
            }
            int base = (n - 2) * perGram;
            for (int g = 0; g < perGram; g++) {
                int h = base + g;
                state.pleRows[h] =
                        (int)
                                (Long.remainderUnsigned(mixed, hp.pleHeadVocabSizes()[h])
                                        + hp.pleHeadOffsets()[h]);
            }
        }

        final int headDim = hp.pleHeadDim();
        for (int h = 0; h < heads; h++) {
            CpuOperations.embeddingLookupLongIndexed(
                    ple.table(), state.pleRows[h], headDim, state.pleEmbedding, h * headDim);
        }
        if (ple.tableScale() != 1f) {
            CpuOperations.scale(state.pleEmbedding, ple.tableScale());
        }
    }

    /**
     * The PLE module: a sigmoid-gated value added to every stream, plus a depthwise causal
     * convolution of its normalized form, dilated by the n-gram size, through a SiLU.
     */
    static void ple(
            Qwen35Configuration config, Qwen4ExpHyperparameters hp, Ple ple, Qwen4ExpState state) {
        final int dim = config.dim();
        final int hc = hp.hcCount();
        final int hcDim = hc * dim;
        final int embDim = hp.pleEmbeddingDim();
        final float eps = config.rmsNormEps();

        CpuOperations.matVec(ple.key(), state.pleEmbedding, state.pleKey, hcDim, embDim);
        CpuOperations.matVec(ple.value(), state.pleEmbedding, state.pleValue, dim, embDim);

        groupedRmsNorm(state.pleKey, state.pleKey, ple.normKey(), hc, dim, eps);
        groupedRmsNorm(state.pleQuery, state.hcResidual, ple.normQuery(), hc, dim, eps);

        final float invSqrtDim = (float) (1.0 / Math.sqrt(dim));
        for (int c = 0; c < hc; c++) {
            float s = state.pleKey.dot(c * dim, state.pleQuery, c * dim, dim) * invSqrtDim;
            float mag = (float) Math.sqrt(Math.max(Math.abs(s), 1e-6f));
            float gate = CpuOperations.logistic(Math.signum(s) * mag);
            for (int i = 0; i < dim; i++) {
                state.pleGated.setFloat(c * dim + i, state.pleValue.getFloat(i) * gate);
            }
        }

        groupedRmsNorm(state.pleNormalized, state.pleGated, ple.normConv(), hc, dim, eps);

        // out[ch] = sum_k w[k, ch] * x[ch, t - (K-1-k) * dilation], history oldest first.
        final int kernel = hp.pleConvKernel();
        final int dilation = hp.pleNgramSize();
        final int history = hp.pleConvHistory();
        final float[] past = state.pleConvState;
        for (int ch = 0; ch < hcDim; ch++) {
            float acc = 0f;
            for (int k = 0; k < kernel; k++) {
                int idx = history - (kernel - 1 - k) * dilation;
                float x =
                        idx == history ? state.pleNormalized.getFloat(ch) : past[idx * hcDim + ch];
                acc += ple.conv1d().getFloat(ch * kernel + k) * x;
            }
            float conv = acc * CpuOperations.logistic(acc);
            state.hcResidual.setFloat(
                    ch, state.hcResidual.getFloat(ch) + state.pleGated.getFloat(ch) + conv);
        }

        if (history > 0) {
            System.arraycopy(past, hcDim, past, 0, (history - 1) * hcDim);
            for (int ch = 0; ch < hcDim; ch++) {
                past[(history - 1) * hcDim + ch] = state.pleNormalized.getFloat(ch);
            }
        }
    }

    // ---- attention -----------------------------------------------------------------------------

    /**
     * A full-attention layer, from {@code xb} into {@code xb2}: {@code qwen35}'s gated attention,
     * over every position or over the subset the indexer selects.
     */
    private static void attentionBranch(
            Qwen35Configuration config,
            Qwen4ExpHyperparameters hp,
            Qwen4ExpStandardWeights weights,
            Qwen4ExpState state,
            int l,
            int position) {

        final int dim = config.dim();
        final int headDim = config.numberOfHeadsKey();
        final int heads = config.numberOfHeads();
        final int kvHeads = config.numberOfKeyValueHeads();
        final int kvDim = config.kvDim();
        final int kvMul = config.kvMul();
        final int attnDim = config.attentionOutputInputDim();
        final int context = config.contextLength();
        final float eps = config.rmsNormEps();

        // The indexer reads the same block input as q/k/v.
        boolean sparse = hp.isSparseAttention(l) && weights.indexer[l] != null;
        if (sparse) {
            selectPositions(config, hp, weights, weights.indexer[l], state, l, position);
        }

        CpuOperations.matVec(weights.wq[l], state.xb, state.q, config.queryGateDim(), dim);
        CpuOperations.matVec(weights.wk[l], state.xb, state.k, kvDim, dim);
        CpuOperations.matVec(weights.wv[l], state.xb, state.v, kvDim, dim);

        for (int h = 0; h < heads; h++) {
            int fused = h * 2 * headDim;
            state.q.copyTo(fused, state.attnQ, h * headDim, headDim);
            state.q.copyTo(fused + headDim, state.attnGate, h * headDim, headDim);
        }
        for (int h = 0; h < heads; h++) {
            CpuOperations.rmsNorm(
                    state.attnQ, state.attnQ, weights.attnQNorm[l], h * headDim, headDim, eps);
        }
        for (int h = 0; h < kvHeads; h++) {
            CpuOperations.rmsNorm(
                    state.k, state.k, weights.attnKNorm[l], h * headDim, headDim, eps);
        }

        CpuOperations.ropeNeoxPartial(
                state.attnQ,
                heads,
                headDim,
                config.ropeDimensionCount(),
                position,
                weights.freqCisReal,
                weights.freqCisImag);
        CpuOperations.ropeNeoxPartial(
                state.k,
                kvHeads,
                headDim,
                config.ropeDimensionCount(),
                position,
                weights.freqCisReal,
                weights.freqCisImag);

        CpuOperations.appendKeyValue(
                state.k, state.v, state.keyCache[l], state.valueCache[l], position, kvDim);

        final float scale = (float) (1.0 / Math.sqrt(headDim));
        final FloatTensor keys = state.keyCache[l];
        final FloatTensor values = state.valueCache[l];
        for (int h = 0; h < heads; h++) {
            int qOffset = h * headDim;
            int att = h * context;
            int kvHead = (h / kvMul) * headDim;
            float max = Float.NEGATIVE_INFINITY;
            for (int t = 0; t <= position; t++) {
                if (sparse && !state.attendable[t]) {
                    continue;
                }
                float score = state.attnQ.dot(qOffset, keys, t * kvDim + kvHead, headDim) * scale;
                state.att.setFloat(att + t, score);
                max = Math.max(max, score);
            }
            float sum = 0f;
            for (int t = 0; t <= position; t++) {
                if (sparse && !state.attendable[t]) {
                    continue;
                }
                float e = (float) Math.exp(state.att.getFloat(att + t) - max);
                state.att.setFloat(att + t, e);
                sum += e;
            }
            state.xb.fillInPlace(qOffset, headDim, 0f);
            for (int t = 0; t <= position; t++) {
                if (sparse && !state.attendable[t]) {
                    continue;
                }
                state.xb.saxpyInPlace(
                        qOffset,
                        values,
                        t * kvDim + kvHead,
                        headDim,
                        state.att.getFloat(att + t) / sum);
            }
        }

        for (int i = 0; i < attnDim; i++) {
            state.xb.setFloat(
                    i, state.xb.getFloat(i) * CpuOperations.logistic(state.attnGate.getFloat(i)));
        }

        CpuOperations.matVec(weights.wo[l], state.xb, state.xb2, dim, attnDim);
    }

    // @formatter:off
    /**
     * Marks in {@code attendable} the positions the query at {@code position} may attend to.
     *
     * <p>Keys are scored per block of {@code r} positions: one indexer key per block, the mean of
     * its members' raw keys, then normalized and rotated at the block's first position. A query
     * block's score is the sum over indexer heads of the rectified dot product. The incomplete tail
     * block, {@code [(position + 1) / r * r, position]}, is always visible, plus the {@code
     * indexerTopK / r} complete blocks of highest score; when every complete block fits, attention
     * is dense.
     *
     * <p>Mirrors {@code build_qsa_top_k} and {@code llama_memory_hybrid_idx::set_input_qsa} for a
     * single sequence.
     */
    // @formatter:on
    private static void selectPositions(
            Qwen35Configuration config,
            Qwen4ExpHyperparameters hp,
            Qwen4ExpStandardWeights weights,
            Indexer indexer,
            Qwen4ExpState state,
            int l,
            int position) {
        final int dim = config.dim();
        final int idxDim = hp.indexerHeadDim();
        final int idxHeads = hp.indexerHeads();
        final int r = hp.compressRatio(l);
        final int rope = config.ropeDimensionCount();
        final float eps = config.rmsNormEps();
        final float[] raw = state.indexerKeys[l];
        final float[] pooledKeys = state.indexerBlockKeys[l];

        // This position's raw key; pooling precedes norm and rotation.
        CpuOperations.matVec(indexer.keyProjection(), state.xb, state.indexerPooled, idxDim, dim);
        for (int i = 0; i < idxDim; i++) {
            raw[position * idxDim + i] = state.indexerPooled.getFloat(i);
        }

        // The step that completes a block pools it.
        if ((position + 1) % r == 0) {
            int b = (position + 1) / r - 1;
            for (int i = 0; i < idxDim; i++) {
                float sum = 0f;
                for (int j = 0; j < r; j++) {
                    sum += raw[(b * r + j) * idxDim + i];
                }
                state.indexerPooled.setFloat(i, sum / r);
            }
            CpuOperations.rmsNorm(
                    state.indexerPooled, state.indexerPooled, indexer.keyNorm(), 0, idxDim, eps);
            CpuOperations.ropeNeoxPartial(
                    state.indexerPooled,
                    1,
                    idxDim,
                    rope,
                    b * r,
                    weights.freqCisReal,
                    weights.freqCisImag);
            for (int i = 0; i < idxDim; i++) {
                pooledKeys[b * idxDim + i] = state.indexerPooled.getFloat(i);
            }
        }

        // The complete blocks, then the incomplete tail, which is always kept. When every complete
        // block fits the budget, the selection is everything visible: dense attention.
        final int visible = position + 1;
        final int tailStart = visible / r * r;
        final int blocks = tailStart / r;
        final int topBlocks = hp.indexerTopK() / r;
        if (blocks <= topBlocks) {
            java.util.Arrays.fill(state.attendable, 0, visible, true);
            return;
        }
        java.util.Arrays.fill(state.attendable, 0, visible, false);
        for (int t = tailStart; t < visible; t++) {
            state.attendable[t] = true;
        }

        CpuOperations.matVec(
                indexer.queryProjection(), state.xb, state.indexerQuery, idxHeads * idxDim, dim);
        for (int h = 0; h < idxHeads; h++) {
            CpuOperations.rmsNorm(
                    state.indexerQuery,
                    state.indexerQuery,
                    indexer.queryNorm(),
                    h * idxDim,
                    idxDim,
                    eps);
        }
        CpuOperations.ropeNeoxPartial(
                state.indexerQuery,
                idxHeads,
                idxDim,
                rope,
                position,
                weights.freqCisReal,
                weights.freqCisImag);

        final float scoreScale = (float) (1.0 / Math.sqrt(idxDim));
        final float[] scores = state.indexerBlockScores;
        for (int b = 0; b < blocks; b++) {
            float score = 0f;
            for (int h = 0; h < idxHeads; h++) {
                float d = 0f;
                for (int i = 0; i < idxDim; i++) {
                    d += state.indexerQuery.getFloat(h * idxDim + i) * pooledKeys[b * idxDim + i];
                }
                score += Math.max(d, 0f);
            }
            // The lightning indexer with every head weighted 1/sqrt(head_dim), as llama.cpp
            // scores it; uniform, so it orders blocks exactly as the unscaled sum would.
            scores[b] = score * scoreScale;
        }

        // The top blocks in descending score; a tie keeps the earlier block.
        for (int picked = 0; picked < topBlocks; picked++) {
            int best = -1;
            for (int b = 0; b < blocks; b++) {
                if (scores[b] != Float.NEGATIVE_INFINITY
                        && (best < 0 || scores[b] > scores[best])) {
                    best = b;
                }
            }
            if (best < 0) {
                break;
            }
            scores[best] = Float.NEGATIVE_INFINITY;
            for (int j = 0; j < r; j++) {
                state.attendable[best * r + j] = true;
            }
        }
    }

    // ---- gated delta-net -----------------------------------------------------------------------

    /**
     * {@code qwen35}'s gated delta-net, from {@code xb} into {@code xb2}, with a logistic rather
     * than a SiLU output gate on the normalized result.
     */
    private static void deltaNetBranch(
            Qwen35Configuration config,
            Qwen4ExpStandardWeights weights,
            Qwen4ExpState state,
            int l) {

        final int dim = config.dim();
        final int convDim = config.deltaNetConvDim();
        final int keyDim = config.deltaNetKeyDim();
        final int valueDim = config.deltaNetValueDim();
        final int keyHeads = config.numberOfKeyHeads();
        final int valueHeads = config.numberOfValueHeads();
        final int headK = config.headKeyDim();
        final int headV = config.headValueDim();
        final float eps = config.rmsNormEps();

        CpuOperations.matVec(weights.ssmQkv[l], state.xb, state.ssmQkv, convDim, dim);
        CpuOperations.matVec(weights.ssmGate[l], state.xb, state.ssmZ, valueDim, dim);
        CpuOperations.matVec(weights.ssmBeta[l], state.xb, state.ssmBeta, valueHeads, dim);
        CpuOperations.matVec(weights.ssmAlpha[l], state.xb, state.ssmAlpha, valueHeads, dim);

        for (int h = 0; h < valueHeads; h++) {
            state.ssmBeta.setFloat(h, CpuOperations.logistic(state.ssmBeta.getFloat(h)));
            float a =
                    CpuOperations.softplus(
                            state.ssmAlpha.getFloat(h) + weights.ssmDtBias[l].getFloat(h));
            state.ssmAlpha.setFloat(h, (float) Math.exp(weights.ssmA[l].getFloat(h) * a));
        }

        CpuOperations.causalConv1d(
                state.ssmQkv,
                weights.ssmConv1d[l],
                state.convState[l],
                state.ssmConvOut,
                convDim,
                config.ssmConvKernel());
        state.ssmConvOut.mapInPlace(v -> v / (float) (1.0 + Math.exp(-v)));

        state.ssmConvOut.copyTo(0, state.ssmQ, 0, keyDim);
        state.ssmConvOut.copyTo(keyDim, state.ssmK, 0, keyDim);
        state.ssmConvOut.copyTo(2 * keyDim, state.ssmV, 0, valueDim);

        for (int h = 0; h < keyHeads; h++) {
            CpuOperations.l2Norm(state.ssmQ, h * headK, headK, eps);
            CpuOperations.l2Norm(state.ssmK, h * headK, headK, eps);
        }
        CpuOperations.scale(state.ssmQ, (float) (1.0 / Math.sqrt(headK)));

        CpuOperations.deltaRuleUpdate(
                state.ssmQ,
                state.ssmK,
                state.ssmV,
                state.ssmAlpha,
                state.ssmBeta,
                state.deltaState[l],
                state.ssmOut,
                valueHeads,
                keyHeads,
                headV);

        // RMSNorm per value head against the shared weight, then the logistic of z.
        for (int h = 0; h < valueHeads; h++) {
            CpuOperations.rmsNorm(
                    state.ssmOut, state.ssmOut, weights.ssmNorm[l], h * headV, headV, eps);
        }
        for (int i = 0; i < valueDim; i++) {
            state.ssmOut.setFloat(
                    i, state.ssmOut.getFloat(i) * CpuOperations.logistic(state.ssmZ.getFloat(i)));
        }
        CpuOperations.matVec(weights.ssmOut[l], state.ssmOut, state.xb2, dim, valueDim);
    }
}

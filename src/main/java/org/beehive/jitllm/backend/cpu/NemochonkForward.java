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

import org.beehive.jitllm.inference.op.AttentionShape;
import org.beehive.jitllm.inference.op.CpuOperations;
import org.beehive.jitllm.inference.op.CpuOperations.MatVec;
import org.beehive.jitllm.inference.state.NemochonkState;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.inference.weights.standard.NemochonkStandardWeights;
import org.beehive.jitllm.inference.weights.standard.NemochonkStandardWeights.Attention;
import org.beehive.jitllm.inference.weights.standard.NemochonkStandardWeights.Block;
import org.beehive.jitllm.inference.weights.standard.NemochonkStandardWeights.DeltaProduct;
import org.beehive.jitllm.inference.weights.standard.NemochonkStandardWeights.Dense;
import org.beehive.jitllm.inference.weights.standard.NemochonkStandardWeights.Experts;
import org.beehive.jitllm.inference.weights.standard.NemochonkStandardWeights.StreamConnection;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.model.nemochonk.NemochonkConfiguration;
import org.beehive.jitllm.model.nemochonk.NemochonkConfiguration.FeedForward;
import org.beehive.jitllm.tensor.standard.FloatTensor;

// @formatter:off
/**
 * The host forward pass for {@code nemochonk} (Mistral 5), following llama.cpp's {@code
 * llama_model_nemochonk}.
 *
 * <pre>
 *   S[0..n) = embed(token)                                   the residual streams
 *   read(w, norm) = rms_norm(Σ w[s]·S[s]) · norm
 *   per block:
 *     x  = read(attn_read, attn_norm)
 *     sc = read(moe_read, pre_exp_norm)                      expert blocks only, before the write
 *     y  = deltaProduct(x) | attention(x)
 *     S[m] = Σ mix[m][s]·S[s] + write[m]·y
 *     if a feed-forward:
 *       x = read(ffn_read, ffn_norm); y = experts(x, sc) | dense(x); write as above
 *   logits = output · read(head_read, output_norm)
 * </pre>
 *
 * <p>The attention blocks attend densely. That is exact, not an approximation, up to {@link
 * NemochonkConfiguration#indexerTopK()} positions: the sparse-attention indexer only masks once the
 * cache holds more than that, and the loader refuses a longer context.
 */
// @formatter:on
public final class NemochonkForward {

    /** What llama.cpp adds under the root of a delta-product query or key head's norm. */
    static final float L2_NORM_EPS = 1e-6f;

    private NemochonkForward() {}

    public static FloatTensor forward(Model model, State state, int token, int position) {
        return forward(
                (NemochonkConfiguration) model.configuration(),
                (NemochonkStandardWeights) model.weights(),
                (NemochonkState) state,
                token,
                position);
    }

    public static FloatTensor forward(
            NemochonkConfiguration c,
            NemochonkStandardWeights w,
            NemochonkState s,
            int token,
            int position) {
        final int dim = c.dim();
        CpuOperations.embeddingLookup(w.tokenEmbeddings, token, s.xb2, dim);
        for (int stream = 0; stream < c.streams(); stream++) {
            s.xb2.copyTo(0, s.streams, stream * dim, dim);
        }

        for (int b = 0; b < c.numberOfLayers(); b++) {
            Block block = w.blocks[b];
            read(c, s, block.mixerConnection().read(), block.mixerNorm(), s.x);
            if (block.experts() != null) {
                Experts e = block.experts();
                read(c, s, e.shortcutRead(), e.shortcutNorm(), s.shortcut);
            }
            if (c.isRecurrent(b)) {
                deltaProduct(c, block.deltaProduct(), s, b);
            } else {
                attention(c, block.attention(), s, b, position);
            }
            write(c, s, block.mixerConnection(), s.xb2);

            if (c.feedForward(b) != FeedForward.NONE) {
                read(c, s, block.feedForwardConnection().read(), block.feedForwardNorm(), s.x);
                if (c.feedForward(b) == FeedForward.EXPERTS) {
                    experts(c, block.experts(), s);
                } else {
                    dense(c, block.dense(), s);
                }
                write(c, s, block.feedForwardConnection(), s.xb2);
            }
        }

        read(c, s, w.headRead, w.outputNorm, s.x);
        CpuOperations.vocabProjection(w.output, s.x, s.logits, c.vocabularySize(), dim);
        return s.logits;
    }

    /** A sub-layer's input: the streams' weighted sum, RMS-normalized. */
    static void read(
            NemochonkConfiguration c,
            NemochonkState s,
            FloatTensor weights,
            FloatTensor norm,
            FloatTensor out) {
        final int dim = c.dim();
        out.fillInPlace(0, dim, 0f);
        for (int stream = 0; stream < c.streams(); stream++) {
            out.saxpyInPlace(0, s.streams, stream * dim, dim, weights.getFloat(stream));
        }
        CpuOperations.rmsNorm(out, out, norm, 0, dim, c.rmsNormEps());
    }

    /**
     * A sub-layer's output into the streams: each keeps the mix of the streams it is given and adds
     * its own share of {@code update}. Formed as llama.cpp forms it, the mix first and the update
     * added to the sum.
     */
    static void write(
            NemochonkConfiguration c, NemochonkState s, StreamConnection w, FloatTensor update) {
        final int dim = c.dim();
        final int n = c.streams();
        for (int m = 0; m < n; m++) {
            int base = m * dim;
            s.streamsNext.fillInPlace(base, dim, 0f);
            for (int k = 0; k < n; k++) {
                float retained = w.mix().getFloat(m * n + k);
                s.streamsNext.saxpyInPlace(base, s.streams, k * dim, dim, retained);
            }
            s.streamsNext.saxpyInPlace(base, update, 0, dim, w.write().getFloat(m));
        }
        s.streamsNext.copyTo(0, s.streams, 0, n * dim);
    }

    // @formatter:off
    /**
     * The gated delta-product mixer, from {@code x} into {@code xb2}.
     *
     * <p>The query, the keys and the values of every update step are projected, concatenated and
     * convolved together, then split. Each token then runs {@link
     * NemochonkConfiguration#householderSteps()} delta-rule updates on the same state, which is how
     * llama.cpp runs it: the decay applies on the first step only (the others decay by one), and
     * the state is read out against the query on the last step only (the others read a zero query,
     * whose output the next step overwrites).
     *
     * <p>The output is gated and then normalized per head — the Mamba2 order — before the output
     * projection.
     */
    // @formatter:on
    static void deltaProduct(
            NemochonkConfiguration c, DeltaProduct d, NemochonkState s, int block) {
        final int dim = c.dim();
        final int heads = c.recurrentHeads();
        final int keyDim = c.recurrentKeyDim();
        final int valueDim = c.recurrentValueDim();
        final int keyWidth = c.recurrentKeyWidth();
        final int valueWidth = c.recurrentValueWidth();
        final int steps = c.householderSteps();
        final int channels = c.recurrentConvChannels();

        // Every projection reads x, so they run as one group; q, k and v land straight in the
        // concatenation the convolution reads.
        CpuOperations.matVecs(
                new MatVec(d.query(), 0, s.x, 0, s.recurrentQkv, 0, keyWidth, dim),
                new MatVec(d.key(), 0, s.x, 0, s.recurrentQkv, keyWidth, steps * keyWidth, dim),
                new MatVec(
                        d.value(),
                        0,
                        s.x,
                        0,
                        s.recurrentQkv,
                        keyWidth * (1 + steps),
                        steps * valueWidth,
                        dim),
                MatVec.of(d.gate(), s.x, s.recurrentGate, valueWidth, dim),
                MatVec.of(d.beta(), s.x, s.recurrentBeta, steps * heads, dim),
                MatVec.of(d.alpha(), s.x, s.recurrentAlpha, heads, dim));
        for (int i = 0; i < steps * heads; i++) {
            s.recurrentBeta.setFloat(i, CpuOperations.logistic(s.recurrentBeta.getFloat(i)));
        }
        // ssm_a is already -exp(A_log), so g is a log decay at or below zero.
        for (int h = 0; h < heads; h++) {
            float g =
                    CpuOperations.softplus(s.recurrentAlpha.getFloat(h) + d.dtBias().getFloat(h))
                            * d.a().getFloat(h);
            if (c.decayMin() < 0f) {
                g = Math.min(Math.max(g, c.decayMin()), 0f);
            }
            s.recurrentAlpha.setFloat(h, (float) Math.exp(g));
        }

        CpuOperations.causalConv1d(
                s.recurrentQkv,
                d.conv(),
                s.convState[block],
                s.recurrentConvOut,
                channels,
                c.convKernel());
        s.recurrentConvOut.mapInPlace(v -> v / (float) (1.0 + Math.exp(-v)));

        s.recurrentConvOut.copyTo(0, s.recurrentQuery, 0, keyWidth);
        s.recurrentConvOut.copyTo(keyWidth, s.recurrentKeys, 0, steps * keyWidth);
        s.recurrentConvOut.copyTo(keyWidth * (1 + steps), s.recurrentValues, 0, steps * valueWidth);
        for (int h = 0; h < heads; h++) {
            CpuOperations.l2NormEpsilonUnderRoot(s.recurrentQuery, h * keyDim, keyDim, L2_NORM_EPS);
        }
        for (int h = 0; h < steps * heads; h++) {
            CpuOperations.l2NormEpsilonUnderRoot(s.recurrentKeys, h * keyDim, keyDim, L2_NORM_EPS);
        }
        // ggml scales the read-out by 1/√128, the value width after its padding to the key width;
        // the read-out is linear in the query, so scaling the query is the same.
        CpuOperations.scale(s.recurrentQuery, (float) (1.0 / Math.sqrt(keyDim)));

        for (int step = 0; step < steps; step++) {
            s.recurrentKeys.copyTo(step * keyWidth, s.stepKey, 0, keyWidth);
            s.recurrentValues.copyTo(step * valueWidth, s.stepValue, 0, valueWidth);
            s.recurrentBeta.copyTo(step * heads, s.stepBeta, 0, heads);
            CpuOperations.deltaRuleUpdate(
                    step == steps - 1 ? s.recurrentQuery : s.zeroQuery,
                    s.stepKey,
                    s.stepValue,
                    step == 0 ? s.recurrentAlpha : s.unitDecay,
                    s.stepBeta,
                    s.deltaState[block],
                    s.recurrentOut,
                    heads,
                    heads,
                    keyDim,
                    valueDim);
        }

        CpuOperations.gateThenRmsNorm(
                s.recurrentOut, s.recurrentGate, d.norm(), heads, valueDim, c.rmsNormEps());
        CpuOperations.matVec(d.output(), s.recurrentOut, s.xb2, dim, valueWidth);
    }

    /** Multi-query attention without position encoding, from {@code x} into {@code xb2}. */
    static void attention(
            NemochonkConfiguration c, Attention a, NemochonkState s, int block, int position) {
        final int dim = c.dim();
        final int queryDim = c.queryDim();
        final int kvDim = c.kvDim();
        AttentionShape shape =
                AttentionShape.uniform(
                        c.numberOfHeads(),
                        c.kvMul(),
                        c.headSize(),
                        kvDim,
                        c.contextLength(),
                        (float) Math.sqrt(c.headSize()));

        CpuOperations.matVecs(
                MatVec.of(a.query(), s.x, s.q, queryDim, dim),
                MatVec.of(a.key(), s.x, s.k, kvDim, dim),
                MatVec.of(a.value(), s.x, s.v, kvDim, dim));
        CpuOperations.appendKeyValue(
                s.k, s.v, s.keyCache[block], s.valueCache[block], position, kvDim);
        CpuOperations.attention(
                s.q, s.keyCache[block], s.valueCache[block], s.att, s.xb, position, shape);
        CpuOperations.matVec(a.output(), s.xb, s.xb2, dim, queryDim);
    }

    // @formatter:off
    /**
     * The latent mixture of experts, from {@code x} into {@code xb2}.
     *
     * <pre>
     *   ids, w = top-k(sigmoid(router · sc) + bias), normalized, × scale
     *   latent = latent_down · sc
     *   routed = latent_up · rms_norm(Σ w[i]·expert[ids[i]](latent)) · routed_norm
     *   out    = shared(x) + routed
     * </pre>
     *
     * <p>The router and the experts read the <b>shortcut</b> {@code sc}, which was read from the
     * streams before the mixer wrote to them; only the shared expert reads this sub-layer's own
     * input {@code x}.
     */
    // @formatter:on
    static void experts(NemochonkConfiguration c, Experts e, NemochonkState s) {
        final int dim = c.dim();
        final int latentDim = c.expertLatentDim();
        final int hidden = c.expertHiddenDim();
        final int used = c.numberOfExpertsUsed();

        // The router, the latent projection and the shared expert's up projection are
        // independent, and so are the experts' up projections, then their down projections with
        // the shared expert's: four parallel groups instead of one product at a time.
        CpuOperations.matVecs(
                MatVec.of(e.router(), s.shortcut, s.routerScores, c.numberOfExperts(), dim),
                MatVec.of(e.latentDown(), s.shortcut, s.latent, latentDim, dim),
                MatVec.of(e.sharedUp(), s.x, s.hb, hidden, dim));
        CpuOperations.moeSelectSigmoid(
                s.routerScores,
                e.selectionBias(),
                s.selectedExperts,
                s.selectedExpertWeights,
                c.numberOfExperts(),
                used);
        CpuOperations.squaredRelu(s.hb, 0, hidden, c.reluClamp());

        MatVec[] ups = new MatVec[used];
        for (int i = 0; i < used; i++) {
            int expert = s.selectedExperts[i];
            ups[i] =
                    new MatVec(
                            e.up(),
                            expert * hidden * latentDim,
                            s.latent,
                            0,
                            s.expertHidden,
                            i * hidden,
                            hidden,
                            latentDim);
        }
        CpuOperations.matVecs(ups);
        CpuOperations.squaredRelu(s.expertHidden, 0, used * hidden, c.reluClamp());

        MatVec[] downs = new MatVec[used + 1];
        for (int i = 0; i < used; i++) {
            int expert = s.selectedExperts[i];
            downs[i] =
                    new MatVec(
                            e.down(),
                            expert * latentDim * hidden,
                            s.expertHidden,
                            i * hidden,
                            s.expertOut,
                            i * latentDim,
                            latentDim,
                            hidden);
        }
        downs[used] = MatVec.of(e.sharedDown(), s.hb, s.xb2, dim, hidden);
        CpuOperations.matVecs(downs);

        // Accumulated in selection order, as one expert at a time would.
        s.latentSum.fillInPlace(0, latentDim, 0f);
        for (int i = 0; i < used; i++) {
            s.latentSum.saxpyInPlace(
                    0,
                    s.expertOut,
                    i * latentDim,
                    latentDim,
                    s.selectedExpertWeights[i] * c.expertWeightsScale());
        }
        CpuOperations.rmsNorm(
                s.latentSum, s.latentSum, e.routedNorm(), 0, latentDim, c.rmsNormEps());

        CpuOperations.matVec(e.latentUp(), s.latentSum, s.sharedOut, dim, latentDim);
        CpuOperations.residualAdd(s.xb2, s.sharedOut);
    }

    /** The dense squared-ReLU feed-forward, from {@code x} into {@code xb2}. */
    static void dense(NemochonkConfiguration c, Dense d, NemochonkState s) {
        final int dim = c.dim();
        final int hidden = c.denseHiddenDim();
        CpuOperations.matVec(d.up(), s.x, s.hb, hidden, dim);
        CpuOperations.squaredRelu(s.hb, 0, hidden, c.reluClamp());
        CpuOperations.matVec(d.down(), s.hb, s.xb2, dim, hidden);
    }
}

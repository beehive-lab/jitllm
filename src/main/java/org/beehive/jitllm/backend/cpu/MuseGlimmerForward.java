package org.beehive.jitllm.backend.cpu;

import org.beehive.jitllm.inference.op.AttentionShape;
import org.beehive.jitllm.inference.op.CpuOperations;
import org.beehive.jitllm.inference.state.MuseGlimmerState;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.inference.weights.MuseGlimmerLayerWeights;
import org.beehive.jitllm.inference.weights.standard.MuseGlimmerStandardWeights;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.model.museglimmer.MuseGlimmerConfiguration;
import org.beehive.jitllm.tensor.standard.FloatTensor;

// @formatter:off
/**
 * Muse Glimmer's host forward pass: the reference every device path is judged against.
 *
 * <pre>
 *   EmbeddingLookup, RmsNorm (no weight)
 *   per layer:
 *     RmsNorm(attn_norm)
 *     MatVec q, k, v and the output gate
 *     RmsNorm per head on q and k
 *     RoPE, on the sliding-window layers only
 *     AppendKeyValue, Attention over the window or the whole context
 *     multiply by sigmoid(output gate)
 *     MatVec(attn_output), RmsNorm(post_attention_norm), residual add
 *     RmsNorm(ffn_norm), SwiGLU, RmsNorm(post_ffw_norm), residual add
 *   RmsNorm(output_norm), vocabulary projection, scale, soft cap
 * </pre>
 */
// @formatter:on
public final class MuseGlimmerForward {

    private MuseGlimmerForward() {}

    public static FloatTensor forward(Model model, State state, int token, int position) {
        return forward(
                (MuseGlimmerConfiguration) model.configuration(),
                (MuseGlimmerStandardWeights) model.weights(),
                (MuseGlimmerState) state,
                token,
                position);
    }

    static FloatTensor forward(
            MuseGlimmerConfiguration config,
            MuseGlimmerStandardWeights weights,
            MuseGlimmerState s,
            int token,
            int position) {
        MuseGlimmerLayerWeights<FloatTensor> layers = weights.layers();
        int dim = config.dim();
        int qDim = config.queryDim();
        int kvDim = config.kvDim();
        int headSize = config.headSize();
        int hidden = config.hiddenDim();
        float eps = config.rmsNormEps();
        float postEps = MuseGlimmerConfiguration.POST_NORM_EPS;

        CpuOperations.embeddingLookup(weights.token_embedding_table, token, s.x, dim);
        CpuOperations.rmsNormUnweighted(s.x, s.x, 0, dim, eps);

        for (int l = 0; l < config.numberOfLayers(); l++) {
            CpuOperations.rmsNorm(s.xb, s.x, weights.rms_att_weight[l], 0, dim, eps);
            CpuOperations.matVec(weights.wq[l], s.xb, s.q, qDim, dim);
            CpuOperations.matVec(weights.wk[l], s.xb, s.k, kvDim, dim);
            CpuOperations.matVec(weights.wv[l], s.xb, s.v, kvDim, dim);
            CpuOperations.matVec(layers.outputGate()[l], s.xb, s.outputGate, qDim, dim);

            normPerHead(s.q, layers.queryNorm()[l], config.numberOfHeads(), headSize, eps);
            normPerHead(s.k, layers.keyNorm()[l], config.numberOfKeyValueHeads(), headSize, eps);
            if (config.isSlidingWindowLayer(l)) {
                CpuOperations.rope(
                        s.q,
                        s.k,
                        weights.freq_cis_real,
                        weights.freq_cis_imag,
                        position,
                        qDim,
                        kvDim,
                        headSize);
            }

            CpuOperations.appendKeyValue(s.k, s.v, s.keyCache[l], s.valueCache[l], position, kvDim);
            CpuOperations.attention(
                    s.q,
                    s.keyCache[l],
                    s.valueCache[l],
                    s.att,
                    s.attentionOut,
                    position,
                    attentionShape(config, l));
            applyOutputGate(s.attentionOut, s.outputGate);

            CpuOperations.matVec(weights.wo[l], s.attentionOut, s.xb2, dim, qDim);
            CpuOperations.rmsNorm(s.xb2, s.xb2, layers.postAttentionNorm()[l], 0, dim, postEps);
            CpuOperations.residualAdd(s.x, s.xb2);

            CpuOperations.rmsNorm(s.xb, s.x, weights.rms_ffn_weight[l], 0, dim, eps);
            CpuOperations.matVec(weights.w1[l], s.xb, s.hb, hidden, dim);
            CpuOperations.matVec(weights.w3[l], s.xb, s.hb2, hidden, dim);
            CpuOperations.swiGLU(s.hb, s.hb2);
            CpuOperations.matVec(weights.w2[l], s.hb, s.xb2, dim, hidden);
            CpuOperations.rmsNorm(s.xb2, s.xb2, layers.postFeedForwardNorm()[l], 0, dim, postEps);
            CpuOperations.residualAdd(s.x, s.xb2);
        }

        CpuOperations.rmsNorm(s.x, s.x, weights.rms_final_weight, 0, dim, eps);
        CpuOperations.vocabProjection(weights.wcls, s.x, s.logits, config.vocabularySize(), dim);
        CpuOperations.scale(s.logits, config.logitScale());
        if (config.finalLogitSoftcapping() != 0f) {
            CpuOperations.logitSoftCap(s.logits, config.finalLogitSoftcapping());
        }
        return s.logits;
    }

    /** The head geometry of {@code layer}: the window is the only part that differs by layer. */
    static AttentionShape attentionShape(MuseGlimmerConfiguration config, int layer) {
        int headSize = config.headSize();
        return new AttentionShape(
                config.numberOfHeads(),
                config.kvMul(),
                headSize,
                headSize,
                headSize,
                headSize,
                config.kvDim(),
                config.contextLength(),
                AttentionShape.ScoreScaling.DIVIDE,
                (float) Math.sqrt(headSize),
                config.window(layer));
    }

    /** Each head's {@code headSize} values normed on their own, all by the same weight. */
    static void normPerHead(
            FloatTensor values, FloatTensor weight, int heads, int headSize, float eps) {
        for (int h = 0; h < heads; h++) {
            CpuOperations.rmsNorm(values, values, weight, h * headSize, headSize, eps);
        }
    }

    /** {@code values *= sigmoid(gate)}, elementwise. */
    static void applyOutputGate(FloatTensor values, FloatTensor gate) {
        gate.mapInPlace(g -> (float) (1.0 / (1.0 + Math.exp(-g))));
        values.multiplyInPlace(gate);
    }
}

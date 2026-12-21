package org.beehive.jitllm.model.museglimmer;

import org.beehive.jitllm.model.Configuration;

/**
 * Muse Glimmer's text model: a dense stack whose layers attend over a sliding window with RoPE,
 * except every {@link #slidingWindowPattern}-th, which attends over the whole context with no
 * positional encoding. The head width is stated by the file and is not {@code dim / heads}.
 *
 * @param slidingWindowPattern the period of the layer pattern: 4 for three sliding layers and one
 *     global one
 * @param logitScale what the vocabulary projection is multiplied by before the soft cap
 * @param finalLogitSoftcapping {@code cap} in {@code cap * tanh(logit / cap)}, or 0 for none
 */
public record MuseGlimmerConfiguration(
        String quantization,
        int dim,
        int hiddenDim,
        int numberOfLayers,
        int numberOfHeads,
        int numberOfKeyValueHeads,
        int headSize,
        int vocabularySize,
        int contextLengthModel,
        int contextLength,
        float rmsNormEps,
        float ropeTheta,
        int slidingWindow,
        int slidingWindowPattern,
        float logitScale,
        float finalLogitSoftcapping)
        implements Configuration {

    /** The epsilon of the norms after attention and after the feed-forward; not in the file. */
    public static final float POST_NORM_EPS = 1e-8f;

    /**
     * Whether {@code layer} attends over the sliding window. Those layers rotate queries and keys;
     * the global ones do not.
     */
    public boolean isSlidingWindowLayer(int layer) {
        return layer % slidingWindowPattern < slidingWindowPattern - 1;
    }

    /** The window of {@code layer} in positions, or 0 where it attends over the whole context. */
    public int window(int layer) {
        return isSlidingWindowLayer(layer) ? slidingWindow : 0;
    }

    /** One: the decode graphs consume the weights the prefill graphs uploaded. */
    @Override
    public int weightBindingFamilies(int layerGraphFamilies) {
        return 1;
    }

    /** The batched prefill's output gates and normalized attention inputs, in FP32. */
    @Override
    public long additionalBatchWorkspaceBytes(int batchSize) {
        long rows = (batchSize + 127L) & ~127L;
        return batchSize > 1 ? rows * (queryDim() + (long) dim) * Float.BYTES : 0;
    }

    @Override
    public int numberOfHeadsKey() {
        return numberOfKeyValueHeads;
    }

    @Override
    public int kvDim() {
        return numberOfKeyValueHeads * headSize;
    }

    @Override
    public int kvMul() {
        return numberOfHeads / numberOfKeyValueHeads;
    }

    @Override
    public int queryWidth() {
        return queryDim();
    }

    /** The shared projections and the attention output gate. */
    @Override
    public long projectionWeights() {
        long d = dim;
        long q = queryDim();
        return (d * (q + 2L * kvDim()) + 2 * q * d + 3 * d * hiddenDim) * numberOfLayers;
    }
}

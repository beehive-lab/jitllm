package org.beehive.jitllm.inference.weights;

/**
 * The per-layer weights Muse Glimmer has beyond the shared set, in the tensor type of the path that
 * reads them.
 *
 * @param outputGate the projection whose sigmoid multiplies the attention output
 * @param queryNorm the per-head query norm, which carries the model's query scale
 * @param keyNorm the per-head key norm
 * @param postAttentionNorm the norm of the attention branch before it joins the stream
 * @param postFeedForwardNorm the norm of the feed-forward branch before it joins the stream
 */
public record MuseGlimmerLayerWeights<T>(
        T[] outputGate,
        T[] queryNorm,
        T[] keyNorm,
        T[] postAttentionNorm,
        T[] postFeedForwardNorm) {}

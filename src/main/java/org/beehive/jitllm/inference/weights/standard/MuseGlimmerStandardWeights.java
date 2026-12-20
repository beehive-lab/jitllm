package org.beehive.jitllm.inference.weights.standard;

import org.beehive.jitllm.inference.weights.MuseGlimmerLayerWeights;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.beehive.jitllm.tensor.standard.FloatTensor;

/** Muse Glimmer's weights: the shared set and {@link MuseGlimmerLayerWeights}. */
public class MuseGlimmerStandardWeights extends StandardWeights {

    private final MuseGlimmerLayerWeights<FloatTensor> layers;

    public MuseGlimmerStandardWeights(
            FloatTensor tokenEmbeddingTable,
            FloatTensor[] attentionNorm,
            FloatTensor[] wq,
            FloatTensor[] wk,
            FloatTensor[] wv,
            FloatTensor[] wo,
            FloatTensor[] feedForwardNorm,
            FloatTensor[] gate,
            FloatTensor[] down,
            FloatTensor[] up,
            MuseGlimmerLayerWeights<FloatTensor> layers,
            FloatTensor finalNorm,
            FloatTensor freqCisReal,
            FloatTensor freqCisImag,
            FloatTensor wcls,
            DataType weightType) {
        super(
                tokenEmbeddingTable,
                attentionNorm,
                wq,
                wk,
                wv,
                wo,
                feedForwardNorm,
                gate,
                down,
                up,
                finalNorm,
                freqCisReal,
                freqCisImag,
                wcls,
                weightType);
        this.layers = layers;
    }

    public MuseGlimmerLayerWeights<FloatTensor> layers() {
        return layers;
    }

    @Override
    public DataType dataType() {
        return weightType;
    }
}

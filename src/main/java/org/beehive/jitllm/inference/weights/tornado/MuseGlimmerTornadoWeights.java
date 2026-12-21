package org.beehive.jitllm.inference.weights.tornado;

import java.util.ArrayList;
import java.util.List;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.inference.weights.MuseGlimmerLayerWeights;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.beehive.jitllm.runtime.tensor.TensorRole;

/** Muse Glimmer's weights: the shared set and {@link MuseGlimmerLayerWeights}. */
public class MuseGlimmerTornadoWeights extends TornadoWeights {

    private final MuseGlimmerLayerWeights<TornadoTensor> layers;

    public MuseGlimmerTornadoWeights(
            TornadoTensor tokenEmbeddingTable,
            TornadoTensor[] attentionNorm,
            TornadoTensor[] wq,
            TornadoTensor[] wk,
            TornadoTensor[] wv,
            TornadoTensor[] wo,
            TornadoTensor[] feedForwardNorm,
            TornadoTensor[] gate,
            TornadoTensor[] down,
            TornadoTensor[] up,
            MuseGlimmerLayerWeights<TornadoTensor> layers,
            TornadoTensor finalNorm,
            TornadoTensor freqCisReal,
            TornadoTensor freqCisImag,
            TornadoTensor wcls,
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

    public MuseGlimmerLayerWeights<TornadoTensor> layers() {
        return layers;
    }

    /** The shared projections and the attention output gate. */
    @Override
    public List<TornadoTensor[]> projections() {
        List<TornadoTensor[]> all = new ArrayList<>(super.projections());
        all.add(layers.outputGate());
        return all;
    }

    /** The shared weights by role, and the attention output gate as {@link TensorRole#OTHER}. */
    @Override
    public TornadoTensor tensor(TensorRole role, int layer) {
        return role == TensorRole.OTHER ? layers().outputGate()[layer] : super.tensor(role, layer);
    }
}

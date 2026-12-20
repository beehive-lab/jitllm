package org.beehive.jitllm.inference.state;

import java.util.stream.Stream;
import org.beehive.jitllm.backend.tornado.workspace.TornadoWorkspaces;
import org.beehive.jitllm.model.Configuration;
import org.beehive.jitllm.model.museglimmer.MuseGlimmerConfiguration;
import org.beehive.jitllm.runtime.kv.KvLease;
import org.beehive.jitllm.tensor.standard.ArrayFloatTensor;
import org.beehive.jitllm.tensor.standard.FloatTensor;

/**
 * Muse Glimmer's state. The query, the output gate and the attention output are {@code heads *
 * headSize} wide, which is narrower than the residual stream.
 */
public final class MuseGlimmerState extends State {

    /** The attention output, before the output projection ({@code queryDim}). */
    public final FloatTensor attentionOut;

    /** The projection whose sigmoid multiplies the attention output ({@code queryDim}). */
    public final FloatTensor outputGate;

    public MuseGlimmerState(Configuration config, int batchsize) {
        this(config, batchsize, null);
    }

    /**
     * @param lease the KV lease whose shared storage this state addresses, or {@code null} to
     *     allocate its own arrays
     */
    public MuseGlimmerState(Configuration config, int batchsize, KvLease lease) {
        super(config, batchsize, lease);
        // The logits graph's RMS reduction runs one work-group of this many threads.
        this.localSize = 256;
        this.attentionOut = ArrayFloatTensor.allocate(config.queryDim());
        this.outputGate = ArrayFloatTensor.allocate(config.queryDim());
        if (prefillBatchWidth > 1) {
            // Whole 128-row tiles, as the tensor-core GEMMs write them.
            int rows = (prefillBatchWidth + 127) & ~127;
            workspace.wrapAttnGateBatch = TornadoWorkspaces.floats(rows * config.queryDim());
            workspace.wrapNormedBatch = TornadoWorkspaces.floats(rows * config.dim());
        }
    }

    @Override
    protected int batchQDim(Configuration config) {
        return config.queryDim();
    }

    @Override
    protected int batchKvDim(Configuration config) {
        return config.kvDim();
    }

    @Override
    protected StateFields createStateFields(Configuration configuration) {
        MuseGlimmerConfiguration config = (MuseGlimmerConfiguration) configuration;
        StateFields fields = new StateFields();
        int dim = config.dim();
        int qDim = config.queryDim();
        int kvDim = config.kvDim();
        int hidden = config.hiddenDim();

        fields.x = ArrayFloatTensor.allocate(dim);
        fields.xb = ArrayFloatTensor.allocate(dim);
        fields.xb2 = ArrayFloatTensor.allocate(dim);
        fields.hb = ArrayFloatTensor.allocate(hidden);
        fields.hb2 = ArrayFloatTensor.allocate(hidden);
        fields.q = ArrayFloatTensor.allocate(qDim);
        fields.k = ArrayFloatTensor.allocate(kvDim);
        fields.v = ArrayFloatTensor.allocate(kvDim);
        fields.att = ArrayFloatTensor.allocate(config.numberOfHeads(), config.contextLength());
        fields.logits = ArrayFloatTensor.allocate(config.vocabularySize());
        fields.keyCache = keyValues(config);
        fields.valueCache = keyValues(config);

        switch (config.quantization()) {
            case "FP16" -> TornadoWorkspaces.activationFP16(workspace, dim);
            case "Q8_0" -> TornadoWorkspaces.activationQ8_0(workspace, dim);
            default ->
                    throw new UnsupportedOperationException(
                            "Unsupported quantization format: " + config.quantization());
        }
        workspace.wrapX = TornadoWorkspaces.floats(dim);
        workspace.wrapXb = TornadoWorkspaces.floats(dim);
        workspace.wrapXb2 = TornadoWorkspaces.floats(dim);
        workspace.wrapHb = TornadoWorkspaces.floats(hidden);
        workspace.wrapHb2 = TornadoWorkspaces.floats(hidden);
        workspace.wrapXFP16 = TornadoWorkspaces.halfFloats(dim);
        workspace.wrapXbFP16 = TornadoWorkspaces.halfFloats(dim);
        workspace.wrapLogits = TornadoWorkspaces.floats(config.vocabularySize());
        workspace.wrapQ = TornadoWorkspaces.floats(qDim);
        workspace.wrapK = TornadoWorkspaces.floats(kvDim);
        workspace.wrapV = TornadoWorkspaces.floats(kvDim);
        workspace.wrapAttnGate = TornadoWorkspaces.floats(qDim);
        // The packed-integer projections' quantized activation, sized for the widest they read.
        TornadoWorkspaces.packedActivation(workspace, Math.max(Math.max(dim, hidden), qDim));

        fillKvFields(fields, config, kvDim, true);
        workspace.wrapAtt =
                TornadoWorkspaces.floats(config.numberOfHeads() * config.contextLength());
        // Per head and partition: the head's weighted values, its running max and its sum.
        workspace.wrapAttSplit =
                TornadoWorkspaces.floats(
                        config.numberOfHeads() * SPLIT_KV * (config.headSize() + 2));
        // [0] = position, [1] = table-local KV slot.
        workspace.positionHolder = TornadoWorkspaces.ints(2);

        int partials = 1 + (dim + localSize - 1) / localSize;
        workspace.temp = TornadoWorkspaces.floats(partials);
        workspace.tempFFN = TornadoWorkspaces.floats(partials);
        workspace.tempLogits = TornadoWorkspaces.floats(partials);
        return fields;
    }

    private FloatTensor[] keyValues(MuseGlimmerConfiguration config) {
        return Stream.generate(() -> allocateKeyValue(config.contextLength(), config.kvDim()))
                .limit(config.numberOfLayers())
                .toArray(FloatTensor[]::new);
    }
}

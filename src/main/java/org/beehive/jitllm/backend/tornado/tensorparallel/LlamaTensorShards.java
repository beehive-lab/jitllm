package org.beehive.jitllm.backend.tornado.tensorparallel;

import java.util.function.UnaryOperator;
import org.beehive.jitllm.backend.tornado.tensor.TensorSlices;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.inference.weights.tornado.LlamaTornadoWeights;
import org.beehive.jitllm.model.llama.LlamaConfiguration;
import org.beehive.jitllm.runtime.backend.TensorShard;

// @formatter:off
/**
 * One device's shard of a Llama model for a tensor split.
 *
 * <p>Attention is split by heads: the device's query heads are a run of {@code wq}'s rows, its
 * key/value heads a run of {@code wk}'s and {@code wv}'s (grouped-query attention keeps each query
 * head with its key/value head, since both runs are the same fraction), and the output projection
 * takes the matching run of {@code wo}'s columns. The FFN is split by its hidden units: rows of
 * {@code w1} and {@code w3}, columns of {@code w2}. The output projections of both then give a
 * partial sum of the whole residual update, which the devices add together. Norms, the embedding
 * table, the RoPE tables and the vocabulary projection are not split.
 *
 * <p>The device's configuration divides the model width, both head counts and the hidden width by
 * the number of devices: the head size ({@code dim / heads}), the grouping ({@code heads /
 * kvHeads}) and so every attention kernel and its grid stay as they are, now over the device's own
 * heads. What reads the residual stream, which every device holds whole, takes the full width from
 * the model's configuration instead.
 */
// @formatter:on
public final class LlamaTensorShards {

    private LlamaTensorShards() {}

    /** The configuration of one device's shard of {@code model}'s layers. */
    public static LlamaConfiguration configuration(LlamaConfiguration model, int ranks) {
        TensorShard first = new TensorShard(0, ranks);
        first.heads("attention heads", model.numberOfHeads());
        first.heads("key/value heads", model.numberOfKeyValueHeads());
        first.of("FFN hidden units", model.hiddenDim(), TensorSlices.BLOCK);
        return new LlamaConfiguration(
                model.quantization(),
                model.dim() / ranks,
                model.hiddenDim() / ranks,
                model.numberOfLayers(),
                model.numberOfHeads() / ranks,
                model.numberOfKeyValueHeads() / ranks,
                model.vocabularySize(),
                model.contextLength(),
                model.rmsNormEps(),
                model.ropeTheta());
    }

    /** Device {@code shard}'s weights of {@code w}; the weights themselves for one device. */
    public static LlamaTornadoWeights weights(
            LlamaTornadoWeights w, LlamaConfiguration model, TensorShard shard) {
        if (shard.ranks() == 1) {
            return w;
        }
        int headSize = model.headSize();
        TensorShard.Range heads = shard.heads("attention heads", model.numberOfHeads());
        TensorShard.Range kvHeads = shard.heads("key/value heads", model.numberOfKeyValueHeads());
        TensorShard.Range q = scaled(heads, headSize);
        TensorShard.Range kv = scaled(kvHeads, headSize);
        TensorShard.Range hidden =
                shard.of("FFN hidden units", model.hiddenDim(), TensorSlices.BLOCK);
        if (q.start() % TensorSlices.BLOCK != 0 || q.count() % TensorSlices.BLOCK != 0) {
            throw new IllegalArgumentException(
                    "--split-mode tensor cannot cut the attention output projection's "
                            + model.dim()
                            + " inputs on blocks of "
                            + TensorSlices.BLOCK
                            + " at heads of "
                            + headSize);
        }
        return new LlamaTornadoWeights(
                w.tokenEmbeddingTable,
                w.rms_att_weightLayered,
                each(w.wqLayered, t -> TensorSlices.rows(t, q)),
                each(w.wkLayered, t -> TensorSlices.rows(t, kv)),
                each(w.wvLayered, t -> TensorSlices.rows(t, kv)),
                each(w.woLayered, t -> TensorSlices.columns(t, q)),
                w.rms_ffn_weightLayered,
                each(w.w1Layered, t -> TensorSlices.rows(t, hidden)),
                each(w.w2Layered, t -> TensorSlices.columns(t, hidden)),
                each(w.w3Layered, t -> TensorSlices.rows(t, hidden)),
                w.rms_final_weight_as_floatArray,
                w.freq_cis_realFlat,
                w.freq_cis_imagFlat,
                w.wclsByteArray,
                w.dataType());
    }

    private static TensorShard.Range scaled(TensorShard.Range heads, int headSize) {
        return new TensorShard.Range(heads.start() * headSize, heads.end() * headSize);
    }

    private static TornadoTensor[] each(TornadoTensor[] layers, UnaryOperator<TornadoTensor> cut) {
        TornadoTensor[] out = new TornadoTensor[layers.length];
        for (int l = 0; l < layers.length; l++) {
            out[l] = cut.apply(layers[l]);
        }
        return out;
    }
}

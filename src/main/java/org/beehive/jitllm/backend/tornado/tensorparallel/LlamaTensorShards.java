package org.beehive.jitllm.backend.tornado.tensorparallel;

import java.util.stream.IntStream;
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

    // @formatter:off
    /**
     * Every device's shard of {@code w}, indexed by rank; the weights themselves for one device.
     *
     * <p>The cuts go tensor by tensor, every device's part of a tensor one after the other while
     * its pages are in memory, so the model file is read once however many devices share it, and
     * the layers in parallel, so the reads of a model not yet in the page cache overlap.
     */
    // @formatter:on
    public static LlamaTornadoWeights[] weights(
            LlamaTornadoWeights w, LlamaConfiguration model, int ranks) {
        if (ranks == 1) {
            return new LlamaTornadoWeights[] {w};
        }
        int headSize = model.headSize();
        TensorShard.Range[] q = new TensorShard.Range[ranks];
        TensorShard.Range[] kv = new TensorShard.Range[ranks];
        TensorShard.Range[] hidden = new TensorShard.Range[ranks];
        for (int r = 0; r < ranks; r++) {
            TensorShard shard = new TensorShard(r, ranks);
            q[r] = scaled(shard.heads("attention heads", model.numberOfHeads()), headSize);
            kv[r] = scaled(shard.heads("key/value heads", model.numberOfKeyValueHeads()), headSize);
            hidden[r] = shard.of("FFN hidden units", model.hiddenDim(), TensorSlices.BLOCK);
            if (q[r].start() % TensorSlices.BLOCK != 0 || q[r].count() % TensorSlices.BLOCK != 0) {
                throw new IllegalArgumentException(
                        "--split-mode tensor cannot cut the attention output projection's "
                                + model.dim()
                                + " inputs on blocks of "
                                + TensorSlices.BLOCK
                                + " at heads of "
                                + headSize);
            }
        }
        int layers = w.wqLayered.length;
        TornadoTensor[][] wq = new TornadoTensor[ranks][layers];
        TornadoTensor[][] wk = new TornadoTensor[ranks][layers];
        TornadoTensor[][] wv = new TornadoTensor[ranks][layers];
        TornadoTensor[][] wo = new TornadoTensor[ranks][layers];
        TornadoTensor[][] w1 = new TornadoTensor[ranks][layers];
        TornadoTensor[][] w2 = new TornadoTensor[ranks][layers];
        TornadoTensor[][] w3 = new TornadoTensor[ranks][layers];
        IntStream.range(0, layers)
                .parallel()
                .forEach(
                        l -> {
                            for (int r = 0; r < ranks; r++) {
                                wq[r][l] = TensorSlices.rows(w.wqLayered[l], q[r]);
                            }
                            for (int r = 0; r < ranks; r++) {
                                wk[r][l] = TensorSlices.rows(w.wkLayered[l], kv[r]);
                            }
                            for (int r = 0; r < ranks; r++) {
                                wv[r][l] = TensorSlices.rows(w.wvLayered[l], kv[r]);
                            }
                            for (int r = 0; r < ranks; r++) {
                                wo[r][l] = TensorSlices.columns(w.woLayered[l], q[r]);
                            }
                            for (int r = 0; r < ranks; r++) {
                                w1[r][l] = TensorSlices.rows(w.w1Layered[l], hidden[r]);
                            }
                            for (int r = 0; r < ranks; r++) {
                                w2[r][l] = TensorSlices.columns(w.w2Layered[l], hidden[r]);
                            }
                            for (int r = 0; r < ranks; r++) {
                                w3[r][l] = TensorSlices.rows(w.w3Layered[l], hidden[r]);
                            }
                        });
        LlamaTornadoWeights[] out = new LlamaTornadoWeights[ranks];
        for (int r = 0; r < ranks; r++) {
            out[r] =
                    new LlamaTornadoWeights(
                            w.tokenEmbeddingTable,
                            w.rms_att_weightLayered,
                            wq[r],
                            wk[r],
                            wv[r],
                            wo[r],
                            w.rms_ffn_weightLayered,
                            w1[r],
                            w2[r],
                            w3[r],
                            w.rms_final_weight_as_floatArray,
                            w.freq_cis_realFlat,
                            w.freq_cis_imagFlat,
                            w.wclsByteArray,
                            w.dataType());
        }
        return out;
    }

    private static TensorShard.Range scaled(TensorShard.Range heads, int headSize) {
        return new TensorShard.Range(heads.start() * headSize, heads.end() * headSize);
    }
}

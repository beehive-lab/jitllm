package org.beehive.jitllm.backend.tornado.tensorparallel;

import java.util.ArrayList;
import java.util.List;
import java.util.function.UnaryOperator;
import java.util.stream.IntStream;
import org.beehive.jitllm.backend.tornado.tensor.TensorSlices;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.inference.weights.Glm5NextLayerWeights;
import org.beehive.jitllm.inference.weights.KdaWeights;
import org.beehive.jitllm.inference.weights.tornado.Glm5NextTornadoWeights;
import org.beehive.jitllm.model.glm5next.Glm5NextConfiguration;
import org.beehive.jitllm.runtime.backend.TensorShard;

// @formatter:off
/**
 * One device's shard of a GLM-5 Next model for a tensor split.
 *
 * <ul>
 *   <li><b>KDA</b> by heads: rows of {@code q}, {@code k}, {@code v}, of the decay and gate
 *       up-projections and of {@code beta}; the device's channels of the convolution taps and
 *       {@code dt_bias}, its heads of {@code a}; the matching columns of the output projection. The
 *       decay and gate down-projections and the output norm, shared by all heads, stay whole.
 *   <li><b>Sparse attention</b> by heads: rows of {@code q_b}, the heads of {@code k_b} and {@code
 *       v_b}, the matching columns of the output projection. The latent compression, its norms and
 *       the indexer, which every head reads, stay whole.
 *   <li><b>Dense FFN</b> by hidden units: rows of gate and up, columns of down.
 *   <li><b>Routed experts</b> by expert: a run of {@code experts / devices} of them, cut out of the
 *       loaded stacks into one or two stacks of the device's own. The router stays whole.
 *   <li>The shared expert, the mHC weights, the norms, the embedding and the vocabulary projection
 *       stay whole; the shared expert runs on the first device only.
 * </ul>
 *
 * <p>The cuts are copies, made at load. MTP layers, which the device does not run, are not cut.
 */
// @formatter:on
public final class Glm5NextTensorShards {

    private Glm5NextTensorShards() {}

    /** The configuration of device {@code shard}'s part of {@code model}'s layers. */
    public static Glm5NextConfiguration configuration(Glm5NextConfiguration m, TensorShard shard) {
        int ranks = shard.ranks();
        shard.heads("KDA heads", m.kdaHeads());
        shard.heads("attention heads", m.numberOfHeads());
        shard.of("dense FFN hidden units", m.hiddenDim(), TensorSlices.BLOCK);
        shard.experts(m.expertCount());
        return new Glm5NextConfiguration(
                m.quantization(),
                m.dim(),
                m.hiddenDim() / ranks,
                m.numberOfLayers(),
                m.nextnLayers(),
                m.attentionTypes(),
                m.ffnTypes(),
                m.vocabularySize(),
                m.contextLengthModel(),
                m.contextLength(),
                m.rmsNormEps(),
                m.hcCount(),
                m.hcSinkhornIterations(),
                m.hcEps(),
                m.hcPostScale(),
                m.kdaHeads() / ranks,
                m.kdaHeadDim(),
                m.kdaConvKernel(),
                m.kdaGateLowerBound(),
                m.numberOfHeads() / ranks,
                m.qLoraRank(),
                m.kvLoraRank(),
                m.keyHeadDim(),
                m.valueHeadDim(),
                m.indexerHeads(),
                m.indexerHeadDim(),
                m.indexerTopK(),
                m.indexerPoolSize(),
                m.indexerSelectTail(),
                m.expertCount(),
                m.expertsUsed(),
                m.expertHiddenDim(),
                shard.leads() ? m.sharedExperts() : 0,
                m.expertChunkSize(),
                m.expertWeightsScale(),
                m.expertWeightsNorm(),
                m.swigluLimit());
    }

    /**
     * Every device's shard of {@code w}, indexed by rank; the weights themselves for one device.
     */
    public static Glm5NextTornadoWeights[] weights(
            Glm5NextTornadoWeights w, Glm5NextConfiguration model, int ranks) {
        if (ranks == 1) {
            return new Glm5NextTornadoWeights[] {w};
        }
        Glm5NextTornadoWeights[] out = new Glm5NextTornadoWeights[ranks];
        for (int r = 0; r < ranks; r++) {
            out[r] =
                    new Glm5NextTornadoWeights(
                            w.tokenEmbeddingTable,
                            layers(w.layers, model, new TensorShard(r, ranks)),
                            w.rms_final_weight_as_floatArray,
                            w.wclsByteArray,
                            w.dataType());
        }
        return out;
    }

    private static Glm5NextLayerWeights<TornadoTensor> layers(
            Glm5NextLayerWeights<TornadoTensor> w, Glm5NextConfiguration m, TensorShard shard) {
        int trunk = m.numberOfLayers();
        int kdaHd = m.kdaHeadDim();
        TensorShard.Range kdaHeads = shard.heads("KDA heads", m.kdaHeads());
        TensorShard.Range kdaChannels = scaled(kdaHeads, kdaHd);
        // A channel's convolution taps are contiguous, the kernel reading them flat.
        TensorShard.Range kdaTaps = scaled(kdaChannels, m.kdaConvKernel());
        TensorShard.Range heads = shard.heads("attention heads", m.numberOfHeads());
        TensorShard.Range queries = scaled(heads, m.keyHeadDim());
        TensorShard.Range values = scaled(heads, m.valueHeadDim());
        TensorShard.Range hidden =
                shard.of("dense FFN hidden units", m.hiddenDim(), TensorSlices.BLOCK);
        TensorShard.Range experts = shard.experts(m.expertCount());

        KdaWeights<TornadoTensor> k = w.kda();
        KdaWeights<TornadoTensor> kda =
                new KdaWeights<>(
                        cut(k.q(), trunk, t -> TensorSlices.rows(t, kdaChannels)),
                        cut(k.k(), trunk, t -> TensorSlices.rows(t, kdaChannels)),
                        cut(k.v(), trunk, t -> TensorSlices.rows(t, kdaChannels)),
                        cut(k.convQ(), trunk, t -> TensorSlices.elements(t, kdaTaps)),
                        cut(k.convK(), trunk, t -> TensorSlices.elements(t, kdaTaps)),
                        cut(k.convV(), trunk, t -> TensorSlices.elements(t, kdaTaps)),
                        k.decayA(),
                        cut(k.decayB(), trunk, t -> TensorSlices.rows(t, kdaChannels)),
                        cut(k.dtBias(), trunk, t -> TensorSlices.columns(t, kdaChannels)),
                        cut(k.a(), trunk, t -> TensorSlices.columns(t, kdaHeads)),
                        cut(k.beta(), trunk, t -> TensorSlices.rows(t, kdaHeads)),
                        k.gateA(),
                        cut(k.gateB(), trunk, t -> TensorSlices.rows(t, kdaChannels)),
                        k.outNorm(),
                        cut(k.output(), trunk, t -> TensorSlices.columns(t, kdaChannels)));

        var s = w.sparse();
        var sparse =
                new Glm5NextLayerWeights.SparseAttention<>(
                        s.qA(),
                        s.qANorm(),
                        cut(s.qB(), trunk, t -> TensorSlices.rows(t, queries)),
                        s.kvA(),
                        s.kvANorm(),
                        cut(s.kB(), trunk, t -> TensorSlices.experts(t, heads)),
                        cut(s.vB(), trunk, t -> TensorSlices.experts(t, heads)),
                        cut(s.output(), trunk, t -> TensorSlices.columns(t, values)),
                        s.indexQ(),
                        s.indexK(),
                        s.indexKNorm(),
                        s.indexKNormBias(),
                        s.indexWeights(),
                        s.poolApe(),
                        s.poolGate());

        var f = w.ffn();
        var ffn =
                new Glm5NextLayerWeights.FeedForward<>(
                        cut(f.gate(), trunk, t -> TensorSlices.rows(t, hidden)),
                        cut(f.up(), trunk, t -> TensorSlices.rows(t, hidden)),
                        cut(f.down(), trunk, t -> TensorSlices.columns(t, hidden)),
                        f.router(),
                        f.routerBias(),
                        expertStacks(f.gateExperts(), trunk, experts),
                        expertStacks(f.upExperts(), trunk, experts),
                        expertStacks(f.downExperts(), trunk, experts),
                        f.sharedGate(),
                        f.sharedUp(),
                        f.sharedDown());

        return new Glm5NextLayerWeights<>(
                w.mhc(), w.attnNorm(), w.ffnNorm(), kda, sparse, ffn, w.nextn());
    }

    private static TensorShard.Range scaled(TensorShard.Range r, int by) {
        return new TensorShard.Range(r.start() * by, r.end() * by);
    }

    /**
     * {@code layers} with each trunk layer's tensor cut; absent tensors and MTP layers as they are.
     */
    private static TornadoTensor[] cut(
            TornadoTensor[] layers, int trunk, UnaryOperator<TornadoTensor> cut) {
        if (layers == null) {
            return null;
        }
        TornadoTensor[] out = layers.clone();
        IntStream.range(0, Math.min(trunk, layers.length))
                .parallel()
                .filter(l -> layers[l] != null)
                .forEach(l -> out[l] = cut.apply(layers[l]));
        return out;
    }

    // @formatter:off
    /**
     * Each trunk layer's experts {@code own}, out of the layer's loaded stacks: a stack holds the
     * experts {@code [start, start + count)} that follow the previous stack's, so the run falls in
     * one stack or spans two, and the device gets the part of each it holds, in order.
     */
    // @formatter:on
    private static List<List<TornadoTensor>> expertStacks(
            List<List<TornadoTensor>> layers, int trunk, TensorShard.Range own) {
        if (layers == null) {
            return null;
        }
        List<List<TornadoTensor>> out = new ArrayList<>(layers);
        IntStream.range(0, Math.min(trunk, layers.size()))
                .parallel()
                .filter(l -> layers.get(l) != null && !layers.get(l).isEmpty())
                .forEach(
                        l -> {
                            List<TornadoTensor> stacks = layers.get(l);
                            List<TornadoTensor> mine = new ArrayList<>(2);
                            int start = 0;
                            for (TornadoTensor stack : stacks) {
                                int count = (int) stack.shape().dimension(2);
                                int from = Math.max(own.start(), start);
                                int to = Math.min(own.end(), start + count);
                                if (from < to) {
                                    mine.add(
                                            TensorSlices.experts(
                                                    stack,
                                                    new TensorShard.Range(
                                                            from - start, to - start)));
                                }
                                start += count;
                            }
                            synchronized (out) {
                                out.set(l, mine);
                            }
                        });
        return out;
    }
}

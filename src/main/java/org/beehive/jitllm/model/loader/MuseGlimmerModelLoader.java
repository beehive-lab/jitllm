package org.beehive.jitllm.model.loader;

import static org.beehive.jitllm.model.loader.ModelLoader.*;

import java.nio.channels.FileChannel;
import java.util.Map;
import org.beehive.jitllm.auxiliary.Pair;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensorLoader;
import org.beehive.jitllm.format.DataTypeMapping;
import org.beehive.jitllm.format.GGMLTensorEntry;
import org.beehive.jitllm.format.GGUF;
import org.beehive.jitllm.inference.weights.MuseGlimmerLayerWeights;
import org.beehive.jitllm.inference.weights.Weights;
import org.beehive.jitllm.inference.weights.standard.MuseGlimmerStandardWeights;
import org.beehive.jitllm.inference.weights.tornado.MuseGlimmerTornadoWeights;
import org.beehive.jitllm.model.format.MuseGlimmerChatFormat;
import org.beehive.jitllm.model.museglimmer.MuseGlimmer;
import org.beehive.jitllm.model.museglimmer.MuseGlimmerConfiguration;
import org.beehive.jitllm.runtime.diagnostics.DiagnosticCode;
import org.beehive.jitllm.tensor.standard.ArrayFloatTensor;
import org.beehive.jitllm.tensor.standard.FloatTensor;
import org.beehive.jitllm.tokenizer.MuseGlimmerTokenizer;
import org.beehive.jitllm.tokenizer.Tokenizer;
import org.beehive.jitllm.tokenizer.Vocabulary;

/** Loads {@code muse-glimmer} GGUF files, the text model of Meta's Muse Glimmer. */
public class MuseGlimmerModelLoader
        extends AbstractModelLoader<MuseGlimmer, MuseGlimmerConfiguration> {

    private static final String ARCH = "muse-glimmer.";

    public MuseGlimmerModelLoader(
            FileChannel fileChannel, GGUF gguf, int contextLength, boolean useTornadovm) {
        super(fileChannel, gguf, contextLength, useTornadovm);
    }

    @Override
    protected Vocabulary loadVocabulary(Map<String, Object> metadata) {
        return Vocabulary.fromTokens(metadata);
    }

    @Override
    protected Tokenizer createTokenizer(Map<String, Object> metadata, Vocabulary vocabulary) {
        return new MuseGlimmerTokenizer(metadata, vocabulary);
    }

    @Override
    protected MuseGlimmerConfiguration createConfiguration(Map<String, Object> metadata) {
        int modelContextLength = (int) metadata.get(ARCH + "context_length");
        int finalContextLength =
                (contextLength < 0 || modelContextLength < contextLength)
                        ? modelContextLength
                        : contextLength;
        int layers = (int) metadata.get(ARCH + "block_count");
        int keyLength = (int) metadata.get(ARCH + "attention.key_length");
        int valueLength = (int) metadata.getOrDefault(ARCH + "attention.value_length", keyLength);
        if (keyLength != valueLength) {
            throw malformed("key length " + keyLength + " and value length " + valueLength);
        }
        MuseGlimmerConfiguration config =
                new MuseGlimmerConfiguration(
                        getModelQuantization(metadata),
                        (int) metadata.get(ARCH + "embedding_length"),
                        (int) metadata.get(ARCH + "feed_forward_length"),
                        layers,
                        (int) metadata.get(ARCH + "attention.head_count"),
                        (int) metadata.get(ARCH + "attention.head_count_kv"),
                        keyLength,
                        vocabulary.size(),
                        modelContextLength,
                        finalContextLength,
                        (float) metadata.get(ARCH + "attention.layer_norm_rms_epsilon"),
                        (float) metadata.get(ARCH + "rope.freq_base"),
                        (int) metadata.get(ARCH + "attention.sliding_window"),
                        slidingWindowPattern(
                                metadata.get(ARCH + "attention.sliding_window_pattern"), layers),
                        (float) metadata.getOrDefault(ARCH + "logit_scale", 1f),
                        (float) metadata.getOrDefault(ARCH + "final_logit_softcapping", 0f));
        validate(config);
        return config;
    }

    /**
     * The period of the layer pattern. The file states it as one flag per layer, true where the
     * layer's attention slides; a file whose flags are not "every n-th layer is global" is refused.
     */
    static int slidingWindowPattern(Object stated, int layers) {
        if (stated instanceof Integer period) {
            return period;
        }
        if (!(stated instanceof boolean[] sliding) || sliding.length != layers) {
            throw malformed("no sliding-window flag per layer");
        }
        int period = 1;
        while (period <= layers && sliding[period - 1]) {
            period++;
        }
        for (int l = 0; l < layers; l++) {
            if (sliding[l] != (l % period < period - 1)) {
                throw malformed("an irregular sliding-window pattern at layer " + l);
            }
        }
        return period;
    }

    /** Rejects a block this implementation cannot run, before any weight is read. */
    static void validate(MuseGlimmerConfiguration c) {
        if (c.headSize() % 2 != 0) {
            throw malformed("an odd head size " + c.headSize());
        }
        if (c.numberOfHeads() % c.numberOfKeyValueHeads() != 0) {
            throw malformed(c.numberOfHeads() + " query heads over " + c.numberOfKeyValueHeads());
        }
        if (c.slidingWindow() <= 0) {
            throw malformed("a sliding window of " + c.slidingWindow());
        }
    }

    private static ModelLoadException malformed(String problem) {
        return new ModelLoadException(
                DiagnosticCode.MODEL_MALFORMED.prefix() + "muse-glimmer with " + problem);
    }

    @Override
    protected Pair<float[], float[]> precomputeRopeFrequencies(MuseGlimmerConfiguration config) {
        return RopeFrequencies.precomputeFreqsCis(
                config.contextLength(), config.headSize(), config.ropeTheta());
    }

    @Override
    protected MuseGlimmer createModel(
            MuseGlimmerConfiguration config, Tokenizer tokenizer, Weights weights) {
        return new MuseGlimmer(
                config,
                tokenizer,
                weights,
                new MuseGlimmerChatFormat((MuseGlimmerTokenizer) tokenizer));
    }

    @Override
    protected Weights createStandardWeights(
            Map<String, GGMLTensorEntry> tensorEntries,
            MuseGlimmerConfiguration config,
            Pair<float[], float[]> ropeFreqs,
            GGMLTensorEntry tokenEmbeddings,
            GGMLTensorEntry outputWeight) {
        int nl = config.numberOfLayers();
        return new MuseGlimmerStandardWeights(
                loadTensor(tokenEmbeddings),
                cpu(nl, tensorEntries, "attn_norm.weight"),
                cpu(nl, tensorEntries, "attn_q.weight"),
                cpu(nl, tensorEntries, "attn_k.weight"),
                cpu(nl, tensorEntries, "attn_v.weight"),
                cpu(nl, tensorEntries, "attn_output.weight"),
                cpu(nl, tensorEntries, "ffn_norm.weight"),
                cpu(nl, tensorEntries, "ffn_gate.weight"),
                cpu(nl, tensorEntries, "ffn_down.weight"),
                cpu(nl, tensorEntries, "ffn_up.weight"),
                new MuseGlimmerLayerWeights<>(
                        cpu(nl, tensorEntries, "attn_gate.weight"),
                        cpu(nl, tensorEntries, "attn_q_norm.weight"),
                        cpu(nl, tensorEntries, "attn_k_norm.weight"),
                        cpu(nl, tensorEntries, "post_attention_norm.weight"),
                        cpu(nl, tensorEntries, "post_ffw_norm.weight")),
                loadTensor(tensorEntries.get("output_norm.weight")),
                new ArrayFloatTensor(ropeFreqs.first()),
                new ArrayFloatTensor(ropeFreqs.second()),
                loadTensor(outputWeight),
                DataTypeMapping.sourceType(outputWeight.ggmlType()));
    }

    @Override
    protected Weights createTornadoVMWeights(
            Map<String, GGMLTensorEntry> tensorEntries,
            MuseGlimmerConfiguration config,
            Pair<float[], float[]> ropeFreqs,
            GGMLTensorEntry tokenEmbeddings,
            GGMLTensorEntry outputWeight) {
        int nl = config.numberOfLayers();
        TornadoTensor[] wq = gpu(nl, tensorEntries, "attn_q.weight");
        TornadoTensor[] wk = gpu(nl, tensorEntries, "attn_k.weight");
        TornadoTensor[] wv = gpu(nl, tensorEntries, "attn_v.weight");
        TornadoTensor[] wo = gpu(nl, tensorEntries, "attn_output.weight");
        TornadoTensor[] gate = gpu(nl, tensorEntries, "attn_gate.weight");
        TornadoTensor[] w1 = gpu(nl, tensorEntries, "ffn_gate.weight");
        TornadoTensor[] w2 = gpu(nl, tensorEntries, "ffn_down.weight");
        TornadoTensor[] w3 = gpu(nl, tensorEntries, "ffn_up.weight");
        return new MuseGlimmerTornadoWeights(
                loadTornadoTensorNative(tokenEmbeddings),
                gpu(nl, tensorEntries, "attn_norm.weight"),
                wq,
                wk,
                wv,
                wo,
                gpu(nl, tensorEntries, "ffn_norm.weight"),
                w1,
                w2,
                w3,
                new MuseGlimmerLayerWeights<>(
                        gate,
                        gpu(nl, tensorEntries, "attn_q_norm.weight"),
                        gpu(nl, tensorEntries, "attn_k_norm.weight"),
                        gpu(nl, tensorEntries, "post_attention_norm.weight"),
                        gpu(nl, tensorEntries, "post_ffw_norm.weight")),
                loadTornadoTensorNative(tensorEntries.get("output_norm.weight")),
                TornadoTensorLoader.fromFloats(ropeFreqs.first()),
                TornadoTensorLoader.fromFloats(ropeFreqs.second()),
                loadTornadoTensorNative(outputWeight),
                keptType(wq, wk, wv, wo, gate, w1, w2, w3));
    }

    private static FloatTensor[] cpu(
            int layers, Map<String, GGMLTensorEntry> tensorEntries, String role) {
        return loadArrayOfTensors(layers, i -> required(tensorEntries, i, role));
    }

    private static TornadoTensor[] gpu(
            int layers, Map<String, GGMLTensorEntry> tensorEntries, String role) {
        return loadArrayOfTornadoTensorsNative(layers, i -> required(tensorEntries, i, role));
    }

    private static GGMLTensorEntry required(
            Map<String, GGMLTensorEntry> tensorEntries, int layer, String role) {
        String name = "blk." + layer + "." + role;
        GGMLTensorEntry entry = tensorEntries.get(name);
        if (entry == null) {
            throw malformed("no " + name);
        }
        return entry;
    }
}

/*
 * Copyright (c) 2024-2026, APT Group, Department of Computer Science,
 * The University of Manchester.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 */
package org.beehive.jitllm.model.loader;

import static org.beehive.jitllm.model.loader.ModelLoader.loadTensor;

import java.nio.channels.FileChannel;
import java.util.Arrays;
import java.util.Map;
import java.util.function.Function;
import java.util.function.IntFunction;
import org.beehive.jitllm.auxiliary.Pair;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensorLoader;
import org.beehive.jitllm.format.DataTypeMapping;
import org.beehive.jitllm.format.GGMLTensorEntry;
import org.beehive.jitllm.format.GGUF;
import org.beehive.jitllm.inference.weights.NemochonkLayerWeights;
import org.beehive.jitllm.inference.weights.Weights;
import org.beehive.jitllm.inference.weights.standard.NemochonkStandardWeights;
import org.beehive.jitllm.inference.weights.standard.NemochonkStandardWeights.Attention;
import org.beehive.jitllm.inference.weights.standard.NemochonkStandardWeights.Block;
import org.beehive.jitllm.inference.weights.standard.NemochonkStandardWeights.DeltaProduct;
import org.beehive.jitllm.inference.weights.standard.NemochonkStandardWeights.Dense;
import org.beehive.jitllm.inference.weights.standard.NemochonkStandardWeights.Experts;
import org.beehive.jitllm.inference.weights.standard.NemochonkStandardWeights.StreamConnection;
import org.beehive.jitllm.inference.weights.tornado.NemochonkTornadoWeights;
import org.beehive.jitllm.model.format.NemochonkChatFormat;
import org.beehive.jitllm.model.nemochonk.Nemochonk;
import org.beehive.jitllm.model.nemochonk.NemochonkConfiguration;
import org.beehive.jitllm.model.nemochonk.NemochonkConfiguration.FeedForward;
import org.beehive.jitllm.model.nemochonk.NemochonkConfiguration.Mixer;
import org.beehive.jitllm.runtime.diagnostics.DiagnosticCode;
import org.beehive.jitllm.tensor.standard.FloatTensor;
import org.beehive.jitllm.tokenizer.DevstralTokenizer;
import org.beehive.jitllm.tokenizer.Tokenizer;
import org.beehive.jitllm.tokenizer.Vocabulary;

// @formatter:off
/**
 * Loads a {@code nemochonk} GGUF (Mistral 5), as llama.cpp's converter writes it.
 *
 * <p>The block kinds come from per-block arrays: {@code head_count_kv} is zero on a delta-product
 * block, {@code feed_forward_length} is non-zero on a dense block and {@code
 * expert_feed_forward_length} on an expert block. A file that also carries the multi-token
 * prediction block states it in {@code nextn_predict_layers}; that block is not loaded.
 *
 * <p>Two constants are not in the file, because llama.cpp's loader states them rather than reads
 * them: {@link #HOUSEHOLDER_STEPS} and {@link #RELU_CLAMP}.
 *
 * <p>Host weights only. A device load is refused before any tensor is read.
 */
// @formatter:on
public final class NemochonkModelLoader
        extends AbstractModelLoader<Nemochonk, NemochonkConfiguration> {

    static final String ARCH = "nemochonk.";

    /** Delta-rule updates per token: three, in every Mistral 5 file llama.cpp loads. */
    static final int HOUSEHOLDER_STEPS = 3;

    /** The soft clamp before every squared ReLU. */
    static final float RELU_CLAMP = 16f;

    /** {@code LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID}. */
    static final int SIGMOID_GATING = 2;

    public NemochonkModelLoader(
            FileChannel fileChannel, GGUF gguf, int contextLength, boolean useTornadovm) {
        super(fileChannel, gguf, contextLength, useTornadovm);
    }

    @Override
    protected Vocabulary loadVocabulary(Map<String, Object> metadata) {
        return Vocabulary.fromTokens(metadata);
    }

    @Override
    protected Tokenizer createTokenizer(Map<String, Object> metadata, Vocabulary vocabulary) {
        return new DevstralTokenizer(metadata, vocabulary);
    }

    @Override
    protected NemochonkConfiguration createConfiguration(Map<String, Object> metadata) {
        return configuration(metadata, contextLength);
    }

    /** The configuration a file's metadata states, validated, for a requested context. */
    static NemochonkConfiguration configuration(Map<String, Object> metadata, int requested) {
        int stated = integer(metadata, "block_count");
        int nextn =
                metadata.containsKey(ARCH + "nextn_predict_layers")
                        ? integer(metadata, "nextn_predict_layers")
                        : 0;
        int blocks = stated - nextn;
        if (blocks <= 0) {
            throw malformed(stated + " blocks of which " + nextn + " predict ahead");
        }
        int[] kvHeads = perBlock(metadata, "attention.head_count_kv", stated);
        int[] denseLengths = perBlock(metadata, "feed_forward_length", stated);
        int[] expertLengths = perBlock(metadata, "expert_feed_forward_length", stated);

        Mixer[] mixers = new Mixer[blocks];
        FeedForward[] feedForwards = new FeedForward[blocks];
        int denseHidden = 0;
        int expertHidden = 0;
        for (int b = 0; b < blocks; b++) {
            mixers[b] = kvHeads[b] == 0 ? Mixer.DELTA_PRODUCT : Mixer.ATTENTION;
            if (kvHeads[b] != 0 && kvHeads[b] != NemochonkConfiguration.KEY_VALUE_HEADS) {
                throw malformed("block " + b + " with " + kvHeads[b] + " key/value heads");
            }
            if (denseLengths[b] > 0 && expertLengths[b] > 0) {
                throw malformed("block " + b + " with both a dense and an expert feed-forward");
            }
            if (expertLengths[b] > 0) {
                feedForwards[b] = FeedForward.EXPERTS;
                expertHidden = sameWidth(expertHidden, expertLengths[b], "expert", b);
            } else if (denseLengths[b] > 0) {
                feedForwards[b] = FeedForward.DENSE;
                denseHidden = sameWidth(denseHidden, denseLengths[b], "dense", b);
            } else {
                feedForwards[b] = FeedForward.NONE;
            }
        }

        int topK = integer(metadata, "attention.indexer.top_k");
        int modelContext = integer(metadata, "context_length");
        int context = contextFor(requested, modelContext, topK);

        int keyLength = integer(metadata, "attention.key_length");
        int valueLength =
                metadata.containsKey(ARCH + "attention.value_length")
                        ? integer(metadata, "attention.value_length")
                        : keyLength;
        if (keyLength != valueLength) {
            throw malformed("attention keys " + keyLength + " wide and values " + valueLength);
        }

        boolean experts = expertHidden > 0;
        int recurrentHeads = integer(metadata, "ssm.group_count");
        int innerSize = integer(metadata, "ssm.inner_size");
        NemochonkConfiguration config =
                new NemochonkConfiguration(
                        getModelQuantization(metadata),
                        integer(metadata, "embedding_length"),
                        mixers,
                        feedForwards,
                        integer(metadata, "attention.head_count"),
                        keyLength,
                        denseHidden,
                        experts ? integer(metadata, "expert_count") : 0,
                        experts ? integer(metadata, "expert_used_count") : 0,
                        expertHidden,
                        experts ? integer(metadata, "moe_latent_size") : 0,
                        experts ? real(metadata, "expert_weights_scale") : 1f,
                        !experts || bool(metadata, "expert_weights_norm"),
                        recurrentHeads,
                        integer(metadata, "ssm.state_size"),
                        recurrentHeads == 0 ? 0 : innerSize / recurrentHeads,
                        integer(metadata, "ssm.conv_kernel"),
                        HOUSEHOLDER_STEPS,
                        metadata.containsKey(ARCH + "ssm.decay_min")
                                ? real(metadata, "ssm.decay_min")
                                : 0f,
                        integer(metadata, "hyper_connection.count"),
                        RELU_CLAMP,
                        topK,
                        vocabularySize(metadata),
                        modelContext,
                        context,
                        real(metadata, "attention.layer_norm_rms_epsilon"));
        validate(config, metadata, innerSize);
        return config;
    }

    // @formatter:off
    /**
     * The context this load runs with.
     *
     * <p>Attention is dense up to {@code topK} positions and sparse beyond, and only the dense part
     * is implemented. Asking for nothing in particular (a negative request) gets the longest
     * context that is exact; asking for more is refused by name rather than run without the mask.
     */
    // @formatter:on
    static int contextFor(int requested, int modelContext, int topK) {
        int exact = Math.min(modelContext, topK);
        if (requested < 0) {
            return exact;
        }
        if (requested > exact) {
            throw new ModelLoadException(
                    DiagnosticCode.CONTEXT_LENGTH_EXCEEDED.prefix()
                            + "nemochonk runs a context of at most "
                            + exact
                            + " here: beyond "
                            + topK
                            + " positions its attention is sparse, and the sparse-attention"
                            + " indexer is not implemented; requested "
                            + requested);
        }
        return requested;
    }

    /** Rejects a block this implementation cannot run, before any weight is read. */
    static void validate(NemochonkConfiguration c, Map<String, Object> metadata, int innerSize) {
        String problem = null;
        if (c.streams() < 1) {
            problem = c.streams() + " residual streams";
        } else if (c.numberOfHeads() % NemochonkConfiguration.KEY_VALUE_HEADS != 0) {
            problem = c.numberOfHeads() + " query heads";
        } else if (c.recurrentBlockCount() > 0
                && (c.recurrentHeads() <= 0
                        || innerSize % c.recurrentHeads() != 0
                        || c.recurrentKeyDim() <= 0
                        || c.convKernel() < 1)) {
            problem =
                    "a delta-product geometry of "
                            + c.recurrentHeads()
                            + " heads, "
                            + c.recurrentKeyDim()
                            + "-wide keys and "
                            + innerSize
                            + " value channels";
        } else if (c.recurrentBlockCount() > 0
                && integer(metadata, "ssm.time_step_rank") != c.recurrentHeads()) {
            problem = "a decay per " + integer(metadata, "ssm.time_step_rank") + " heads";
        } else if (c.numberOfExperts() > 0) {
            int gating = integer(metadata, "expert_gating_func");
            int shared = integer(metadata, "expert_shared_count");
            String biasSpace = (String) metadata.get(ARCH + "router_bias_space");
            if (gating != SIGMOID_GATING) {
                problem = "expert gating function " + gating + " (only the sigmoid is read)";
            } else if (!c.expertWeightsNorm()) {
                problem = "unnormalized routing weights";
            } else if (shared != 1) {
                problem = shared + " shared experts";
            } else if (!"score".equals(biasSpace)) {
                problem = "a router bias in " + biasSpace + " space (only score space is read)";
            } else if (c.numberOfExpertsUsed() <= 0
                    || c.numberOfExpertsUsed() > c.numberOfExperts()) {
                problem = c.numberOfExpertsUsed() + " of " + c.numberOfExperts() + " experts used";
            } else if (c.expertLatentDim() <= 0) {
                problem = "a latent width of " + c.expertLatentDim();
            } else if ((long) c.numberOfExperts() * c.expertHiddenDim() * c.expertLatentDim()
                    > Integer.MAX_VALUE) {
                problem = "an expert stack too large to index";
            }
        }
        if (problem != null) {
            throw malformed(problem);
        }
    }

    @Override
    protected Pair<float[], float[]> precomputeRopeFrequencies(NemochonkConfiguration config) {
        // No position encoding: nothing to precompute.
        return new Pair<>(new float[0], new float[0]);
    }

    @Override
    protected Nemochonk createModel(
            NemochonkConfiguration config, Tokenizer tokenizer, Weights weights) {
        return new Nemochonk(
                config,
                tokenizer,
                weights,
                new NemochonkChatFormat((DevstralTokenizer) tokenizer, vocabulary));
    }

    @Override
    protected Weights createStandardWeights(
            Map<String, GGMLTensorEntry> tensorEntries,
            NemochonkConfiguration config,
            Pair<float[], float[]> ropeFreqs,
            GGMLTensorEntry tokenEmbeddings,
            GGMLTensorEntry outputWeight) {
        Block[] blocks = new Block[config.numberOfLayers()];
        for (int b = 0; b < blocks.length; b++) {
            blocks[b] = block(tensorEntries, config, b);
        }
        return new NemochonkStandardWeights(
                loadTensor(required(tensorEntries, "token_embd.weight")),
                blocks,
                loadTensor(required(tensorEntries, "hc_head_read.weight")),
                loadTensor(required(tensorEntries, "output_norm.weight")),
                loadTensor(required(tensorEntries, "output.weight")),
                DataTypeMapping.sourceType(required(tensorEntries, "output.weight").ggmlType()));
    }

    private static Block block(
            Map<String, GGMLTensorEntry> entries, NemochonkConfiguration config, int b) {
        String blk = "blk." + b + ".";
        DeltaProduct deltaProduct = null;
        Attention attention = null;
        if (config.isRecurrent(b)) {
            deltaProduct =
                    new DeltaProduct(
                            tensor(entries, blk + "attn_q.weight"),
                            tensor(entries, blk + "attn_k.weight"),
                            tensor(entries, blk + "attn_v.weight"),
                            tensor(entries, blk + "attn_gate.weight"),
                            tensor(entries, blk + "attn_output.weight"),
                            tensor(entries, blk + "ssm_conv1d.weight"),
                            tensor(entries, blk + "ssm_alpha.weight"),
                            tensor(entries, blk + "ssm_beta.weight"),
                            tensor(entries, blk + "ssm_a.weight"),
                            tensor(entries, blk + "ssm_dt.bias"),
                            tensor(entries, blk + "ssm_norm.weight"));
        } else {
            attention =
                    new Attention(
                            tensor(entries, blk + "attn_q.weight"),
                            tensor(entries, blk + "attn_k.weight"),
                            tensor(entries, blk + "attn_v.weight"),
                            tensor(entries, blk + "attn_output.weight"));
        }
        FeedForward kind = config.feedForward(b);
        FloatTensor feedForwardNorm = null;
        StreamConnection feedForwardConnection = null;
        Dense dense = null;
        Experts experts = null;
        if (kind != FeedForward.NONE) {
            feedForwardNorm = tensor(entries, blk + "ffn_norm.weight");
            feedForwardConnection = connection(entries, blk, "hc_ffn_");
        }
        if (kind == FeedForward.DENSE) {
            dense =
                    new Dense(
                            tensor(entries, blk + "ffn_up.weight"),
                            tensor(entries, blk + "ffn_down.weight"));
        } else if (kind == FeedForward.EXPERTS) {
            experts =
                    new Experts(
                            tensor(entries, blk + "hc_moe_read.weight"),
                            tensor(entries, blk + "ffn_pre_exp_norm.weight"),
                            tensor(entries, blk + "ffn_gate_inp.weight"),
                            tensor(entries, blk + "exp_probs_b.bias"),
                            tensor(entries, blk + "ffn_latent_down.weight"),
                            tensor(entries, blk + "ffn_latent_up.weight"),
                            tensor(entries, blk + "ffn_routed_norm.weight"),
                            tensor(entries, blk + "ffn_up_exps.weight"),
                            tensor(entries, blk + "ffn_down_exps.weight"),
                            tensor(entries, blk + "ffn_up_shexp.weight"),
                            tensor(entries, blk + "ffn_down_shexp.weight"));
        }
        return new Block(
                tensor(entries, blk + "attn_norm.weight"),
                connection(entries, blk, "hc_attn_"),
                deltaProduct,
                attention,
                feedForwardNorm,
                feedForwardConnection,
                dense,
                experts);
    }

    private static StreamConnection connection(
            Map<String, GGMLTensorEntry> entries, String blk, String prefix) {
        return new StreamConnection(
                tensor(entries, blk + prefix + "read.weight"),
                tensor(entries, blk + prefix + "write.weight"),
                tensor(entries, blk + prefix + "mix.weight"));
    }

    @Override
    protected Weights createTornadoVMWeights(
            Map<String, GGMLTensorEntry> tensorEntries,
            NemochonkConfiguration config,
            Pair<float[], float[]> ropeFreqs,
            GGMLTensorEntry tokenEmbeddings,
            GGMLTensorEntry outputWeight) {
        return new NemochonkTornadoWeights(
                ModelLoader.loadTornadoTensorNative(required(tensorEntries, "token_embd.weight")),
                layerWeights(
                        config,
                        tensorEntries,
                        new TornadoTensor[0],
                        ModelLoader::loadTornadoTensorNative),
                ModelLoader.loadTornadoTensorNative(required(tensorEntries, "hc_head_read.weight")),
                ModelLoader.loadTornadoTensorNative(required(tensorEntries, "output_norm.weight")),
                ModelLoader.loadTornadoTensorNative(required(tensorEntries, "output.weight")),
                // No position encoding: the base slots for its tables hold a placeholder.
                TornadoTensorLoader.fromFloats(new float[1]));
    }

    // @formatter:off
    /**
     * Every block's tensors, loaded with {@code load}; the slots a block does not carry stay null.
     * The same names and the same presence rules as the host weights.
     */
    // @formatter:on
    static <T> NemochonkLayerWeights<T> layerWeights(
            NemochonkConfiguration config,
            Map<String, GGMLTensorEntry> entries,
            T[] type,
            Function<GGMLTensorEntry, T> load) {
        int n = config.numberOfLayers();
        IntFunction<T[]> array = size -> Arrays.copyOf(type, size);
        T[] attnNorm = array.apply(n);
        T[] attnRead = array.apply(n);
        T[] attnWrite = array.apply(n);
        T[] attnMix = array.apply(n);
        T[] q = array.apply(n);
        T[] k = array.apply(n);
        T[] v = array.apply(n);
        T[] output = array.apply(n);
        T[] gate = array.apply(n);
        T[] conv = array.apply(n);
        T[] alpha = array.apply(n);
        T[] beta = array.apply(n);
        T[] a = array.apply(n);
        T[] dtBias = array.apply(n);
        T[] norm = array.apply(n);
        T[] ffnNorm = array.apply(n);
        T[] ffnRead = array.apply(n);
        T[] ffnWrite = array.apply(n);
        T[] ffnMix = array.apply(n);
        T[] up = array.apply(n);
        T[] down = array.apply(n);
        T[] moeRead = array.apply(n);
        T[] preNorm = array.apply(n);
        T[] router = array.apply(n);
        T[] selectionBias = array.apply(n);
        T[] latentDown = array.apply(n);
        T[] latentUp = array.apply(n);
        T[] routedNorm = array.apply(n);
        T[] upExperts = array.apply(n);
        T[] downExperts = array.apply(n);
        T[] sharedUp = array.apply(n);
        T[] sharedDown = array.apply(n);
        for (int b = 0; b < n; b++) {
            String blk = "blk." + b + ".";
            Function<String, T> t = name -> load.apply(required(entries, blk + name));
            attnNorm[b] = t.apply("attn_norm.weight");
            attnRead[b] = t.apply("hc_attn_read.weight");
            attnWrite[b] = t.apply("hc_attn_write.weight");
            attnMix[b] = t.apply("hc_attn_mix.weight");
            q[b] = t.apply("attn_q.weight");
            k[b] = t.apply("attn_k.weight");
            v[b] = t.apply("attn_v.weight");
            output[b] = t.apply("attn_output.weight");
            if (config.isRecurrent(b)) {
                gate[b] = t.apply("attn_gate.weight");
                conv[b] = t.apply("ssm_conv1d.weight");
                alpha[b] = t.apply("ssm_alpha.weight");
                beta[b] = t.apply("ssm_beta.weight");
                a[b] = t.apply("ssm_a.weight");
                dtBias[b] = t.apply("ssm_dt.bias");
                norm[b] = t.apply("ssm_norm.weight");
            }
            FeedForward kind = config.feedForward(b);
            if (kind != FeedForward.NONE) {
                ffnNorm[b] = t.apply("ffn_norm.weight");
                ffnRead[b] = t.apply("hc_ffn_read.weight");
                ffnWrite[b] = t.apply("hc_ffn_write.weight");
                ffnMix[b] = t.apply("hc_ffn_mix.weight");
            }
            if (kind == FeedForward.DENSE) {
                up[b] = t.apply("ffn_up.weight");
                down[b] = t.apply("ffn_down.weight");
            } else if (kind == FeedForward.EXPERTS) {
                moeRead[b] = t.apply("hc_moe_read.weight");
                preNorm[b] = t.apply("ffn_pre_exp_norm.weight");
                router[b] = t.apply("ffn_gate_inp.weight");
                selectionBias[b] = t.apply("exp_probs_b.bias");
                latentDown[b] = t.apply("ffn_latent_down.weight");
                latentUp[b] = t.apply("ffn_latent_up.weight");
                routedNorm[b] = t.apply("ffn_routed_norm.weight");
                upExperts[b] = t.apply("ffn_up_exps.weight");
                downExperts[b] = t.apply("ffn_down_exps.weight");
                sharedUp[b] = t.apply("ffn_up_shexp.weight");
                sharedDown[b] = t.apply("ffn_down_shexp.weight");
            }
        }
        return new NemochonkLayerWeights<>(
                attnNorm,
                new NemochonkLayerWeights.Connection<>(attnRead, attnWrite, attnMix),
                q,
                k,
                v,
                output,
                new NemochonkLayerWeights.DeltaProduct<>(gate, conv, alpha, beta, a, dtBias, norm),
                ffnNorm,
                new NemochonkLayerWeights.Connection<>(ffnRead, ffnWrite, ffnMix),
                up,
                down,
                new NemochonkLayerWeights.Experts<>(
                        moeRead,
                        preNorm,
                        router,
                        selectionBias,
                        latentDown,
                        latentUp,
                        routedNorm,
                        upExperts,
                        downExperts,
                        sharedUp,
                        sharedDown));
    }

    private static FloatTensor tensor(Map<String, GGMLTensorEntry> entries, String name) {
        return loadTensor(required(entries, name));
    }

    private static GGMLTensorEntry required(Map<String, GGMLTensorEntry> entries, String name) {
        GGMLTensorEntry entry = entries.get(name);
        if (entry == null) {
            throw malformed("a file with no " + name);
        }
        return entry;
    }

    private static int sameWidth(int seen, int width, String kind, int block) {
        if (seen != 0 && seen != width) {
            throw malformed(
                    kind + " feed-forwards of " + seen + " and " + width + ", block " + block);
        }
        return width;
    }

    private static int vocabularySize(Map<String, Object> metadata) {
        if (metadata.containsKey(ARCH + "vocab_size")) {
            return integer(metadata, "vocab_size");
        }
        return ((String[]) metadata.get("tokenizer.ggml.tokens")).length;
    }

    /** A per-block array, or one value for every block; a missing key is zero for every block. */
    static int[] perBlock(Map<String, Object> metadata, String key, int blocks) {
        Object value = metadata.get(ARCH + key);
        int[] result = new int[blocks];
        if (value == null) {
            return result;
        }
        if (value instanceof Number n) {
            java.util.Arrays.fill(result, n.intValue());
            return result;
        }
        if (value instanceof int[] ints && ints.length >= blocks) {
            System.arraycopy(ints, 0, result, 0, blocks);
            return result;
        }
        throw malformed(ARCH + key + " holds " + describe(value) + " for " + blocks + " blocks");
    }

    private static String describe(Object value) {
        return value instanceof int[] ints ? ints.length + " values" : value.getClass().getName();
    }

    private static int integer(Map<String, Object> metadata, String key) {
        Object value = metadata.get(ARCH + key);
        if (!(value instanceof Number n)) {
            throw malformed("a file with no " + ARCH + key);
        }
        return n.intValue();
    }

    private static float real(Map<String, Object> metadata, String key) {
        Object value = metadata.get(ARCH + key);
        if (!(value instanceof Number n)) {
            throw malformed("a file with no " + ARCH + key);
        }
        return n.floatValue();
    }

    private static boolean bool(Map<String, Object> metadata, String key) {
        Object value = metadata.get(ARCH + key);
        if (!(value instanceof Boolean b)) {
            throw malformed("a file with no " + ARCH + key);
        }
        return b;
    }

    private static ModelLoadException malformed(String problem) {
        return new ModelLoadException(
                DiagnosticCode.MODEL_MALFORMED.prefix() + "nemochonk with " + problem);
    }
}

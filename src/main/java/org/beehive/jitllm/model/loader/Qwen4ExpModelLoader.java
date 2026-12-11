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

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.channels.FileChannel;
import java.util.Map;
import org.beehive.jitllm.auxiliary.Pair;
import org.beehive.jitllm.backend.tornado.device.TornadoDevices;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensorLoader;
import org.beehive.jitllm.format.DataTypeMapping;
import org.beehive.jitllm.format.GGMLTensorEntry;
import org.beehive.jitllm.format.GGMLType;
import org.beehive.jitllm.format.GGUF;
import org.beehive.jitllm.inference.weights.Weights;
import org.beehive.jitllm.inference.weights.standard.Qwen35MoeStandardWeights;
import org.beehive.jitllm.inference.weights.standard.Qwen4ExpStandardWeights;
import org.beehive.jitllm.inference.weights.standard.Qwen4ExpStandardWeights.HyperConnection;
import org.beehive.jitllm.inference.weights.standard.Qwen4ExpStandardWeights.Indexer;
import org.beehive.jitllm.inference.weights.standard.Qwen4ExpStandardWeights.Ple;
import org.beehive.jitllm.inference.weights.tornado.Qwen35MoeTornadoWeights;
import org.beehive.jitllm.inference.weights.tornado.Qwen4ExpTornadoWeights;
import org.beehive.jitllm.model.qwen35.Qwen35;
import org.beehive.jitllm.model.qwen35.Qwen35Configuration;
import org.beehive.jitllm.model.qwen35moe.Qwen35Moe;
import org.beehive.jitllm.model.qwen4exp.Qwen4Exp;
import org.beehive.jitllm.model.qwen4exp.Qwen4ExpHyperparameters;
import org.beehive.jitllm.runtime.diagnostics.DiagnosticCode;
import org.beehive.jitllm.runtime.tensor.LongIndexedTensor;
import org.beehive.jitllm.tensor.standard.FloatTensor;
import org.beehive.jitllm.tokenizer.Tokenizer;

// @formatter:off
/**
 * Loads a {@code qwen4exp} model: the {@code qwen35moe} trunk and experts under this architecture's
 * keys, without the trunk's RMSNorm weights, plus the hyper-connection, indexer and PLE tensors.
 *
 * <p>On the accelerator the fused projections are copied into tensors of their own, the PLE table
 * stays on the host, and the indexer is not loaded: the device graphs attend densely, which is
 * exactly the selection while every complete block fits the budget, and the plan refuses a context
 * past that.
 *
 * <p>Mirrors llama.cpp's {@code llama_model_qwen4exp::load_arch_hparams} and {@code
 * load_arch_tensors}, including the checks it makes before any weight is read.
 */
// @formatter:on
public final class Qwen4ExpModelLoader extends Qwen35MoeModelLoader {

    private static final String ARCH = "qwen4exp";

    /** Read with the configuration, before the weights and the model need it. */
    private Qwen4ExpHyperparameters hyperparameters;

    public Qwen4ExpModelLoader(
            FileChannel fileChannel, GGUF gguf, int contextLength, boolean useTornadovm) {
        super(fileChannel, gguf, contextLength, useTornadovm);
    }

    /** Its 19 GiB of weights fit a 24 GiB Mac only as the file's own pages. */
    @Override
    protected boolean mapsWeightsReadOnly() {
        return true;
    }

    @Override
    protected Qwen35Configuration createConfiguration(Map<String, Object> metadata) {
        Qwen35Configuration config = super.createConfiguration(metadata);
        this.hyperparameters = readHyperparameters(metadata, config.numberOfLayers());
        return config;
    }

    // @formatter:off
    private static Qwen4ExpHyperparameters readHyperparameters(
            Map<String, Object> metadata, int layers) {
        String p = ARCH + ".";

        int hcCount = intOf(metadata, p + "hyper_connection.count");
        int hcLowRank = intOf(metadata, p + "hyper_connection.low_rank");
        // A count of one has nothing to mix; every reference implementation refuses it.
        require(hcCount > 1, p + "hyper_connection.count must be greater than one, got " + hcCount);
        require(hcLowRank > 0, p + "hyper_connection.low_rank must be greater than zero");

        int indexerHeads = intOf(metadata, p + "attention.indexer.head_count");
        int indexerHeadDim = intOf(metadata, p + "attention.indexer.key_length");
        int indexerTopK = intOf(metadata, p + "attention.indexer.top_k");
        require(
                indexerHeads > 0 && indexerHeadDim > 0 && indexerTopK > 0,
                p + "attention.indexer.* must all be greater than zero");
        int[] ratios = perLayer(metadata.get(p + "attention.compress_ratios"), layers);
        // One block size for the whole model, above one, dividing the budget into whole blocks.
        int kpool = 0;
        for (int r : ratios) {
            require(r >= 0 && r <= 64, p + "attention.compress_ratios entries must be in [0, 64]");
            if (r != 0) {
                require(
                        kpool == 0 || r == kpool,
                        "QSA layers must share one compress ratio, got " + kpool + " and " + r);
                kpool = r;
            }
        }
        require(
                kpool == 0 || (kpool > 1 && indexerTopK % kpool == 0),
                "QSA needs a compress ratio above 1 that divides the budget, got "
                        + kpool
                        + " and "
                        + indexerTopK);

        int pleLayer = -1;
        int ngram = 0;
        int perGram = 0;
        int convKernel = 0;
        int eos = 0;
        int headDim = 0;
        long[] multipliers = new long[0];
        long[] offsets = new long[0];
        long[] vocabSizes = new long[0];

        int[] pleLayers = intsOf(metadata.get(p + "ple.layers"));
        if (pleLayers != null && pleLayers.length > 0) {
            // One set of hash constants, so one module.
            require(
                    pleLayers.length == 1,
                    p + "ple.layers lists " + pleLayers.length + " layers; only one is supported");
            pleLayer = pleLayers[0];
            require(
                    pleLayer >= 0 && pleLayer < layers,
                    "PLE layer " + pleLayer + " is out of range");
            ngram = intOf(metadata, p + "ple.ngram_size");
            perGram = intOf(metadata, p + "ple.heads_per_ngram");
            convKernel = intOf(metadata, p + "ple.conv_kernel");
            eos = intOf(metadata, p + "ple.eos_token_id");
            headDim = intOf(metadata, p + "embedding_length_per_layer_input");
            require(ngram >= 2 && ngram <= 8, "PLE n-gram size " + ngram + " is out of range");
            require(convKernel > 0, p + "ple.conv_kernel must be greater than zero");
            require(headDim > 0, p + "embedding_length_per_layer_input must be greater than zero");
            int heads = (ngram - 1) * perGram;
            require(heads > 0 && heads <= 64, "PLE head count " + heads + " is out of range");

            multipliers = longsOf(metadata.get(p + "ple.layer_multipliers"));
            offsets = longsOf(metadata.get(p + "ple.head_offsets"));
            vocabSizes = longsOf(metadata.get(p + "ple.head_vocab_sizes"));
            // A short array leaves a zero tail the hash silently drops.
            require(multipliers.length >= ngram, p + "ple.layer_multipliers is too short");
            require(offsets.length >= heads, p + "ple.head_offsets is too short");
            require(vocabSizes.length >= heads, p + "ple.head_vocab_sizes is too short");
            for (int h = 0; h < heads; h++) {
                require(
                        vocabSizes[h] > 0
                                && offsets[h] >= 0
                                && offsets[h] + vocabSizes[h] <= Integer.MAX_VALUE,
                        "PLE head " + h + " range does not fit the int32 row index");
            }
        }

        return new Qwen4ExpHyperparameters(
                hcCount,
                hcLowRank,
                indexerHeads,
                indexerHeadDim,
                indexerTopK,
                ratios,
                pleLayer,
                ngram,
                perGram,
                convKernel,
                eos,
                headDim,
                multipliers,
                offsets,
                vocabSizes);
    }

    // @formatter:on

    /**
     * {@code qwen4exp} may state its layer kinds as {@code attention.recurrent_layers} rather than
     * as an interval. This trunk configuration expresses only the periodic pattern, so an explicit
     * list is accepted when it is one, and refused by name otherwise.
     */
    /**
     * The tensors of a {@code qwen4exp} file the accelerator never holds: the PLE n-gram table,
     * gathered on the host a row per token (10.7 GiB as IQ4_NL), and the multi-token-prediction
     * blocks after the trunk, which nothing runs. Any other file has none.
     */
    static java.util.function.Predicate<String> hostOnlyTensors(Map<String, Object> metadata) {
        if (!"qwen4exp".equals(metadata.get("general.architecture"))) {
            return name -> false;
        }
        Object blocks = metadata.get("qwen4exp.block_count");
        Object nextn = metadata.get("qwen4exp.nextn_predict_layers");
        int trunk =
                blocks instanceof Number b
                        ? b.intValue() - (nextn instanceof Number n ? n.intValue() : 0)
                        : Integer.MAX_VALUE;
        return name -> {
            if (name.startsWith("per_layer_token_embd.")) {
                return true;
            }
            if (!name.startsWith("blk.")) {
                return false;
            }
            int dot = name.indexOf('.', 4);
            return dot > 4 && Integer.parseInt(name.substring(4, dot)) >= trunk;
        };
    }

    @Override
    protected int fullAttentionInterval(Map<String, Object> metadata, String prefix) {
        Object interval = metadata.get(prefix + "full_attention_interval");
        Object listed = metadata.get(prefix + "attention.recurrent_layers");
        if (listed == null) {
            return interval == null ? 4 : ((Number) interval).intValue();
        }
        boolean[] recurrent = booleansOf(listed);
        // The list covers the MTP blocks too, which are full attention by construction; the
        // pattern is a property of the trunk only.
        int trunk = recurrent.length;
        Object blocks = metadata.get(prefix + "block_count");
        Object nextn = metadata.get(prefix + "nextn_predict_layers");
        if (blocks instanceof Number b) {
            trunk = Math.min(trunk, b.intValue() - (nextn instanceof Number n ? n.intValue() : 0));
        }
        int first = 0;
        while (first < recurrent.length && recurrent[first]) {
            first++;
        }
        int period = first + 1;
        for (int i = 0; i < trunk; i++) {
            require(
                    recurrent[i] == ((i + 1) % period != 0),
                    prefix
                            + "attention.recurrent_layers is not periodic; this build runs only an"
                            + " every-n-th-layer attention pattern");
        }
        return period;
    }

    @Override
    protected boolean hasBlockNorms() {
        return false;
    }

    @Override
    protected Qwen35 createModel(Qwen35Configuration config, Tokenizer tokenizer, Weights weights) {
        Qwen35Moe moe = (Qwen35Moe) super.createModel(config, tokenizer, weights);
        return new Qwen4Exp(
                config, moe.experts(), hyperparameters, tokenizer, weights, moe.chatFormat());
    }

    @Override
    protected Weights createStandardWeights(
            Map<String, GGMLTensorEntry> tensorEntries,
            Qwen35Configuration config,
            Pair<float[], float[]> ropeFreqs,
            GGMLTensorEntry tokenEmbeddings,
            GGMLTensorEntry outputWeight) {
        tensorEntries = withMergedProjectionsSplit(tensorEntries, config, 0);
        var trunk =
                (Qwen35MoeStandardWeights)
                        super.createStandardWeights(
                                tensorEntries, config, ropeFreqs, tokenEmbeddings, outputWeight);
        Qwen4ExpHyperparameters hp = hyperparameters;
        int layers = config.numberOfLayers();

        HyperConnection[] hcAttn = new HyperConnection[layers];
        HyperConnection[] hcFfn = new HyperConnection[layers];
        Indexer[] indexer = new Indexer[layers];
        for (int l = 0; l < layers; l++) {
            String blk = "blk." + l + ".";
            hcAttn[l] = hyperConnection(tensorEntries, blk + "hc_attn_", true);
            hcFfn[l] = hyperConnection(tensorEntries, blk + "hc_ffn_", true);
            if (!config.isRecurrentLayer(l) && hp.isSparseAttention(l)) {
                indexer[l] =
                        new Indexer(
                                tensor(tensorEntries, blk + "indexer.q_proj.weight"),
                                tensor(tensorEntries, blk + "indexer.k_proj.weight"),
                                tensor(tensorEntries, blk + "indexer.q_norm.weight"),
                                tensor(tensorEntries, blk + "indexer.k_norm.weight"));
            }
        }
        HyperConnection hcHead = hyperConnection(tensorEntries, "output_hc_", false);

        Ple ple = null;
        if (hp.hasPle()) {
            require(
                    config.isRecurrentLayer(hp.pleLayer()),
                    "PLE layer " + hp.pleLayer() + " is not a linear attention layer");
            String blk = "blk." + hp.pleLayer() + ".";
            GGMLTensorEntry table = entry(tensorEntries, "per_layer_token_embd.weight");
            // An FP8 table keeps its checkpoint bytes and states a per-tensor scale.
            GGMLTensorEntry scale = tensorEntries.get("per_layer_token_embd.scale");
            float tableScale = scale == null ? 1f : ModelLoader.loadTensor(scale).getFloat(0);
            ple =
                    new Ple(
                            new LongIndexedTensor(
                                    table.memorySegment(),
                                    DataTypeMapping.sourceType(table.ggmlType())),
                            tensor(tensorEntries, blk + "ple_key.weight"),
                            tensor(tensorEntries, blk + "ple_value.weight"),
                            tensor(tensorEntries, blk + "ple_norm_key.weight"),
                            tensor(tensorEntries, blk + "ple_norm_query.weight"),
                            tensor(tensorEntries, blk + "ple_norm_conv.weight"),
                            tensor(tensorEntries, blk + "ple_conv1d.weight"),
                            tableScale);
        }

        return new Qwen4ExpStandardWeights(trunk, hcAttn, hcFfn, hcHead, indexer, ple);
    }

    @Override
    protected Weights createTornadoVMWeights(
            Map<String, GGMLTensorEntry> tensorEntries,
            Qwen35Configuration config,
            Pair<float[], float[]> ropeFreqs,
            GGMLTensorEntry tokenEmbeddings,
            GGMLTensorEntry outputWeight) {
        long header = TornadoDevices.current().nativeArrayHeaderBytes();
        tensorEntries = withMergedProjectionsSplit(tensorEntries, config, header);
        var trunk =
                (Qwen35MoeTornadoWeights)
                        super.createTornadoVMWeights(
                                tensorEntries, config, ropeFreqs, tokenEmbeddings, outputWeight);
        Qwen4ExpHyperparameters hp = hyperparameters;
        int layers = config.numberOfLayers();

        Qwen4ExpTornadoWeights.HyperConnection[] hcAttn =
                new Qwen4ExpTornadoWeights.HyperConnection[layers];
        Qwen4ExpTornadoWeights.HyperConnection[] hcFfn =
                new Qwen4ExpTornadoWeights.HyperConnection[layers];
        for (int l = 0; l < layers; l++) {
            String blk = "blk." + l + ".";
            hcAttn[l] = deviceHyperConnection(tensorEntries, blk + "hc_attn_", true);
            hcFfn[l] = deviceHyperConnection(tensorEntries, blk + "hc_ffn_", true);
        }
        Qwen4ExpTornadoWeights.HyperConnection hcHead =
                deviceHyperConnection(tensorEntries, "output_hc_", false);

        Qwen4ExpTornadoWeights.Ple ple = null;
        if (hp.hasPle()) {
            String blk = "blk." + hp.pleLayer() + ".";
            GGMLTensorEntry table = entry(tensorEntries, "per_layer_token_embd.weight");
            GGMLTensorEntry scale = tensorEntries.get("per_layer_token_embd.scale");
            float tableScale = scale == null ? 1f : ModelLoader.rawTensorData(scale).getFloat(0);
            FloatTensor conv =
                    ModelLoader.rawTensorData(entry(tensorEntries, blk + "ple_conv1d.weight"));
            float[] convFloats = new float[conv.size()];
            for (int i = 0; i < convFloats.length; i++) {
                convFloats[i] = conv.getFloat(i);
            }
            ple =
                    new Qwen4ExpTornadoWeights.Ple(
                            device(tensorEntries, blk + "ple_key.weight"),
                            device(tensorEntries, blk + "ple_value.weight"),
                            device(tensorEntries, blk + "ple_norm_key.weight"),
                            device(tensorEntries, blk + "ple_norm_query.weight"),
                            device(tensorEntries, blk + "ple_norm_conv.weight"),
                            TornadoTensorLoader.fromFloats(convFloats),
                            // Gathered on the host: the table's data, past the array header.
                            new LongIndexedTensor(
                                    table.memorySegment().asSlice(header),
                                    DataTypeMapping.sourceType(table.ggmlType())),
                            tableScale);
        }
        return new Qwen4ExpTornadoWeights(
                trunk, hcAttn, hcFfn, hcHead, ple, residentBytes(tensorEntries, layers));
    }

    // @formatter:off
    /**
     * The bytes of the tensors the device reads besides the routed experts: what stays mapped
     * whatever number of layers keeps its experts resident. Leaves out the PLE table (gathered on
     * the host), the multi-token-prediction block (never run) and each merged projection whose
     * halves were split out above.
     */
    // @formatter:on
    private static long residentBytes(Map<String, GGMLTensorEntry> entries, int layers) {
        long bytes = 0;
        for (GGMLTensorEntry e : entries.values()) {
            String name = e.name();
            if (name.contains("_exps.")
                    || name.equals("per_layer_token_embd.weight")
                    || (name.startsWith("blk.") && layerOf(name) >= layers)
                    || isSplitMerged(name, entries)) {
                continue;
            }
            bytes += e.memorySegment().byteSize();
        }
        return bytes;
    }

    private static int layerOf(String name) {
        int end = name.indexOf('.', 4);
        return Integer.parseInt(name.substring(4, end));
    }

    /** Whether {@code name} is a merged projection whose first half is its own entry. */
    private static boolean isSplitMerged(String name, Map<String, GGMLTensorEntry> entries) {
        for (String[] pair :
                new String[][] {
                    {"attn_qkv_gate", "attn_qkv"},
                    {"ssm_beta_alpha", "ssm_beta"},
                    {"hc_attn_down_inject", "hc_attn_down"},
                    {"hc_ffn_down_inject", "hc_ffn_down"}
                }) {
            if (name.endsWith("." + pair[0] + ".weight")
                    && entries.containsKey(name.replace(pair[0], pair[1]))) {
                return true;
            }
        }
        return false;
    }

    private static Qwen4ExpTornadoWeights.HyperConnection deviceHyperConnection(
            Map<String, GGMLTensorEntry> entries, String prefix, boolean inject) {
        return new Qwen4ExpTornadoWeights.HyperConnection(
                device(entries, prefix + "norm.weight"),
                device(entries, prefix + "down.weight"),
                device(entries, prefix + "up.weight"),
                inject ? device(entries, prefix + "inject.weight") : null);
    }

    private static TornadoTensor device(Map<String, GGMLTensorEntry> entries, String name) {
        return ModelLoader.loadTornadoTensorNative(entry(entries, name));
    }

    // @formatter:off
    /**
     * The tensors as the trunk loader names them, with the converter's merged projections split.
     *
     * <p>llama.cpp's converter writes matmuls that read the same input as one tensor, the rows of
     * the first output followed by the rows of the second:
     *
     * <pre>
     *   attn_qkv_gate      = attn_qkv (q|k|v conv channels) ; attn_gate (z)
     *   ssm_beta_alpha     = ssm_beta ; ssm_alpha
     *   hc_attn_down_inject = hc_attn_down ; hc_attn_inject      (and hc_ffn_*)
     * </pre>
     *
     * <p>A row is contiguous in every block layout, so each half is a slice of the same mapped
     * bytes: nothing is copied or decoded. A file that stores the halves separately is used as is.
     */
    // @formatter:on
    private Map<String, GGMLTensorEntry> withMergedProjectionsSplit(
            Map<String, GGMLTensorEntry> entries, Qwen35Configuration config, long header) {
        Map<String, GGMLTensorEntry> out = new java.util.HashMap<>(entries);
        int hc = hyperparameters.hcCount();
        int lowRank = hyperparameters.hcLowRank();
        for (int l = 0; l < config.numberOfBlocks(); l++) {
            String blk = "blk." + l + ".";
            if (config.isRecurrentLayer(l)) {
                splitRows(
                        header,
                        out,
                        blk + "attn_qkv_gate",
                        blk + "attn_qkv",
                        config.deltaNetConvDim(),
                        blk + "attn_gate",
                        config.deltaNetValueDim());
                splitRows(
                        header,
                        out,
                        blk + "ssm_beta_alpha",
                        blk + "ssm_beta",
                        config.numberOfValueHeads(),
                        blk + "ssm_alpha",
                        config.numberOfValueHeads());
            }
            splitRows(
                    header,
                    out,
                    blk + "hc_attn_down_inject",
                    blk + "hc_attn_down",
                    lowRank,
                    blk + "hc_attn_inject",
                    hc);
            splitRows(
                    header,
                    out,
                    blk + "hc_ffn_down_inject",
                    blk + "hc_ffn_down",
                    lowRank,
                    blk + "hc_ffn_inject",
                    hc);
        }
        return out;
    }

    /** Adds {@code first.weight} and {@code second.weight} as row slices of {@code merged}. */
    private static void splitRows(
            long header,
            Map<String, GGMLTensorEntry> entries,
            String merged,
            String first,
            int firstRows,
            String second,
            int secondRows) {
        GGMLTensorEntry whole = entries.get(merged + ".weight");
        if (whole == null || entries.containsKey(first + ".weight")) {
            return;
        }
        int[] shape = whole.shape();
        require(
                shape.length == 2 && shape[1] == firstRows + secondRows,
                merged
                        + " is "
                        + java.util.Arrays.toString(shape)
                        + ", expected [in, "
                        + (firstRows + secondRows)
                        + "]");
        int columns = shape[0];
        GGMLType type = whole.ggmlType();
        require(
                columns % type.getBlockSize() == 0,
                merged + " rows are not a whole number of " + type + " blocks");
        long rowBytes = (long) columns / type.getBlockSize() * type.getTypeSize();
        long splitAt = rowBytes * firstRows;
        if (header > 0) {
            // A device entry starts with the array header its own mapping made room for, and the
            // second half has none in front of it: each half is copied out with one of its own.
            MemorySegment data = whole.memorySegment().asSlice(header);
            entries.put(
                    first + ".weight",
                    new GGMLTensorEntry(
                            whole.mappedFile(),
                            first + ".weight",
                            type,
                            new int[] {columns, firstRows},
                            withHeader(data.asSlice(0, splitAt), header)));
            entries.put(
                    second + ".weight",
                    new GGMLTensorEntry(
                            whole.mappedFile(),
                            second + ".weight",
                            type,
                            new int[] {columns, secondRows},
                            withHeader(data.asSlice(splitAt, rowBytes * secondRows), header)));
            return;
        }
        entries.put(
                first + ".weight",
                new GGMLTensorEntry(
                        whole.mappedFile(),
                        first + ".weight",
                        type,
                        new int[] {columns, firstRows},
                        whole.memorySegment().asSlice(0, splitAt)));
        entries.put(
                second + ".weight",
                new GGMLTensorEntry(
                        whole.mappedFile(),
                        second + ".weight",
                        type,
                        new int[] {columns, secondRows},
                        whole.memorySegment().asSlice(splitAt, rowBytes * secondRows)));
    }

    /** A copy of {@code data} behind {@code header} zeroed bytes, as a device entry carries it. */
    private static MemorySegment withHeader(MemorySegment data, long header) {
        MemorySegment copy = Arena.ofAuto().allocate(header + data.byteSize(), 16);
        copy.asSlice(0, header).fill((byte) 0);
        MemorySegment.copy(data, 0, copy, header, data.byteSize());
        return copy;
    }

    private static HyperConnection hyperConnection(
            Map<String, GGMLTensorEntry> entries, String prefix, boolean inject) {
        return new HyperConnection(
                tensor(entries, prefix + "norm.weight"),
                tensor(entries, prefix + "down.weight"),
                tensor(entries, prefix + "up.weight"),
                inject ? tensor(entries, prefix + "inject.weight") : null);
    }

    private static FloatTensor tensor(Map<String, GGMLTensorEntry> entries, String name) {
        return ModelLoader.loadTensor(entry(entries, name));
    }

    private static GGMLTensorEntry entry(Map<String, GGMLTensorEntry> entries, String name) {
        GGMLTensorEntry entry = entries.get(name);
        if (entry == null) {
            throw new ModelLoadException(
                    DiagnosticCode.MODEL_MALFORMED.prefix()
                            + "qwen4exp expects "
                            + name
                            + ", which this file does not carry");
        }
        return entry;
    }

    private static void require(boolean condition, String message) {
        if (!condition) {
            throw new ModelLoadException(DiagnosticCode.MODEL_MALFORMED.prefix() + message);
        }
    }

    private static int intOf(Map<String, Object> metadata, String key) {
        Object value = metadata.get(key);
        if (!(value instanceof Number number)) {
            throw new ModelLoadException(
                    DiagnosticCode.MODEL_MALFORMED.prefix() + "qwen4exp expects " + key);
        }
        return Math.toIntExact(number.longValue());
    }

    /** A scalar broadcast to every layer, or a per-layer array; absent means zero (dense). */
    private static int[] perLayer(Object value, int layers) {
        int[] out = new int[layers];
        if (value instanceof Number number) {
            java.util.Arrays.fill(out, number.intValue());
        } else if (value != null) {
            int[] given = intsOf(value);
            System.arraycopy(given, 0, out, 0, Math.min(layers, given.length));
        }
        return out;
    }

    private static int[] intsOf(Object value) {
        if (value == null) {
            return null;
        }
        if (value instanceof int[] ints) {
            return ints;
        }
        long[] longs = longsOf(value);
        int[] out = new int[longs.length];
        for (int i = 0; i < longs.length; i++) {
            out[i] = Math.toIntExact(longs[i]);
        }
        return out;
    }

    private static long[] longsOf(Object value) {
        if (value instanceof long[] longs) {
            return longs;
        }
        if (value instanceof int[] ints) {
            long[] out = new long[ints.length];
            for (int i = 0; i < ints.length; i++) {
                out[i] = Integer.toUnsignedLong(ints[i]);
            }
            return out;
        }
        throw new ModelLoadException(
                DiagnosticCode.MODEL_MALFORMED.prefix()
                        + "qwen4exp expects an integer array, got "
                        + (value == null ? "nothing" : value.getClass().getSimpleName()));
    }

    private static boolean[] booleansOf(Object value) {
        if (value instanceof boolean[] booleans) {
            return booleans;
        }
        int[] ints = intsOf(value);
        boolean[] out = new boolean[ints.length];
        for (int i = 0; i < ints.length; i++) {
            out[i] = ints[i] != 0;
        }
        return out;
    }
}

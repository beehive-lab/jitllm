/*
 * Copyright (c) 2024-2026, APT Group, Department of Computer Science,
 * The University of Manchester.
 *
 * Portions of this file are derived from Llama3.java
 * (https://github.com/mukel/llama3.java),
 * Copyright (c) 2024 Alfonso² Peterssen and Copyright (c) 2024 Andrej Karpathy.
 * Used under the MIT License; see the LICENSE file.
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

import static org.beehive.jitllm.model.loader.ModelLoader.*;

import java.nio.channels.FileChannel;
import java.util.Map;
import org.beehive.jitllm.auxiliary.Pair;
import org.beehive.jitllm.backend.tornado.device.TornadoDevices;
import org.beehive.jitllm.backend.tornado.plan.LlamaPlanProvider;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensorLoader;
import org.beehive.jitllm.format.DataTypeMapping;
import org.beehive.jitllm.format.GGMLTensorEntry;
import org.beehive.jitllm.format.GGUF;
import org.beehive.jitllm.inference.weights.Weights;
import org.beehive.jitllm.inference.weights.standard.LlamaStandardWeights;
import org.beehive.jitllm.inference.weights.tornado.LlamaTornadoWeights;
import org.beehive.jitllm.model.format.LlamaChatFormat;
import org.beehive.jitllm.model.llama.Llama;
import org.beehive.jitllm.model.llama.LlamaConfiguration;
import org.beehive.jitllm.runtime.backend.BackendId;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.beehive.jitllm.tensor.standard.ArrayFloatTensor;
import org.beehive.jitllm.tokenizer.LlamaTokenizer;
import org.beehive.jitllm.tokenizer.Tokenizer;
import org.beehive.jitllm.tokenizer.Vocabulary;

public class LlamaModelLoader extends AbstractModelLoader<Llama, LlamaConfiguration> {

    public LlamaModelLoader(
            FileChannel fileChannel, GGUF gguf, int contextLength, boolean useTornadovm) {
        super(fileChannel, gguf, contextLength, useTornadovm);
    }

    @Override
    protected Vocabulary loadVocabulary(Map<String, Object> metadata) {
        return Vocabulary.fromTokens(metadata);
    }

    @Override
    protected Tokenizer createTokenizer(Map<String, Object> metadata, Vocabulary vocabulary) {
        return new LlamaTokenizer(metadata, vocabulary);
    }

    // @formatter:off
    @Override
    protected LlamaConfiguration createConfiguration(Map<String, Object> metadata) {
        int vocabSize =
                metadata.containsKey("llama.vocab_size")
                        ? (int) metadata.get("llama.vocab_size")
                        : (int) metadata.get("tokenizer.ggml.tokens.length");

        return new LlamaConfiguration(
                        getModelQuantization(metadata),
                        (int) metadata.get("llama.embedding_length"),
                        (int) metadata.get("llama.feed_forward_length"),
                        (int) metadata.get("llama.block_count"),
                        (int) metadata.get("llama.attention.head_count"),
                        metadata.containsKey("llama.attention.head_count_kv")
                                ? (int) metadata.get("llama.attention.head_count_kv")
                                : (int) metadata.get("llama.attention.head_count"),
                        vocabSize,
                        (int) metadata.get("llama.context_length"),
                        (float)
                                metadata.getOrDefault(
                                        "llama.attention.layer_norm_rms_epsilon", 1e-5f),
                        (float) metadata.getOrDefault("llama.rope.freq_base", 10000f))
                .withContextLength(contextLength);
    }

    // @formatter:on

    @Override
    protected Pair<float[], float[]> precomputeRopeFrequencies(LlamaConfiguration config) {
        // rope_freqs.weight, when the file has it, carries the checkpoint's long-context scaling
        // (Llama 3.1/3.2's "llama3" rope scaling); llama.cpp divides each pair's frequency by it.
        return RopeFrequencies.precomputeFreqsCis(
                config.contextLength(),
                config.dim() / config.numberOfHeads(),
                config.ropeTheta(),
                ropeFrequencyFactors());
    }

    @Override
    protected Llama createModel(LlamaConfiguration config, Tokenizer tokenizer, Weights weights) {
        return new Llama(
                config,
                tokenizer,
                weights,
                new LlamaChatFormat(
                        (LlamaTokenizer) tokenizer,
                        (String) gguf.getMetadata().get("tokenizer.chat_template")));
    }

    // @formatter:off
    @Override
    protected Weights createStandardWeights(
            Map<String, GGMLTensorEntry> tensorEntries,
            LlamaConfiguration config,
            Pair<float[], float[]> ropeFreqs,
            GGMLTensorEntry tokenEmbeddings,
            GGMLTensorEntry outputWeight) {

        final int nl = config.numberOfLayers();

        return new LlamaStandardWeights(
                loadTensor(tokenEmbeddings),
                loadArrayOfTensors(nl, i -> tensorEntries.get("blk." + i + ".attn_norm.weight")),
                loadArrayOfTensors(nl, i -> tensorEntries.get("blk." + i + ".attn_q.weight")),
                loadArrayOfTensors(nl, i -> tensorEntries.get("blk." + i + ".attn_k.weight")),
                loadArrayOfTensors(nl, i -> tensorEntries.get("blk." + i + ".attn_v.weight")),
                loadArrayOfTensors(nl, i -> tensorEntries.get("blk." + i + ".attn_output.weight")),
                loadArrayOfTensors(nl, i -> tensorEntries.get("blk." + i + ".ffn_norm.weight")),
                loadArrayOfTensors(nl, i -> tensorEntries.get("blk." + i + ".ffn_gate.weight")),
                loadArrayOfTensors(nl, i -> tensorEntries.get("blk." + i + ".ffn_down.weight")),
                loadArrayOfTensors(nl, i -> tensorEntries.get("blk." + i + ".ffn_up.weight")),
                loadTensor(tensorEntries.get("output_norm.weight")),
                new ArrayFloatTensor(ropeFreqs.first()),
                new ArrayFloatTensor(ropeFreqs.second()),
                loadTensor(outputWeight),
                DataTypeMapping.sourceType(outputWeight.ggmlType()));
    }

    // @formatter:on

    // @formatter:off
    @Override
    protected Weights createTornadoVMWeights(
            Map<String, GGMLTensorEntry> tensorEntries,
            LlamaConfiguration config,
            Pair<float[], float[]> ropeFreqs,
            GGMLTensorEntry tokenEmbeddings,
            GGMLTensorEntry outputWeight) {
        final int nl = config.numberOfLayers();
        BackendId backend = TornadoDevices.current().backend();

        // The Q4_0 layers run a file whose per-layer weights are all Q4_0 (ffn_down may be Q4_1),
        // decided by those weights, not by the output projection: a Q4_0 file leaves token_embd -
        // the output projection too, when they are tied - as Q6_K. DataType.Q4_0 selects them.
        boolean q4_0Layers = LlamaPlanProvider.retainsQ4_0(sourceTypes(tensorEntries), nl, backend);
        // Every tensor stays as the file stores it; the layers read each by its own type.
        TornadoTensor[] wq =
                loadArrayOfTornadoTensorsNative(
                        nl, i -> tensorEntries.get("blk." + i + ".attn_q.weight"));
        TornadoTensor[] wk =
                loadArrayOfTornadoTensorsNative(
                        nl, i -> tensorEntries.get("blk." + i + ".attn_k.weight"));
        TornadoTensor[] wv =
                loadArrayOfTornadoTensorsNative(
                        nl, i -> tensorEntries.get("blk." + i + ".attn_v.weight"));
        TornadoTensor[] wo =
                loadArrayOfTornadoTensorsNative(
                        nl, i -> tensorEntries.get("blk." + i + ".attn_output.weight"));
        TornadoTensor[] w1 =
                loadArrayOfTornadoTensorsNative(
                        nl, i -> tensorEntries.get("blk." + i + ".ffn_gate.weight"));
        // ffn_down keeps its own type: llama.cpp's Q4_0 recipe writes some layers' down projection
        // as Q4_1, and the layer graph picks the kernel per layer.
        TornadoTensor[] w2 =
                loadArrayOfTornadoTensorsNative(
                        nl, i -> tensorEntries.get("blk." + i + ".ffn_down.weight"));
        TornadoTensor[] w3 =
                loadArrayOfTornadoTensorsNative(
                        nl, i -> tensorEntries.get("blk." + i + ".ffn_up.weight"));
        DataType weightType =
                q4_0Layers ? DataType.Q4_0 : q8_0LayersType(wq, wk, wv, wo, w1, w2, w3);

        // Load all tensors uniformly as TornadoTensor hierarchy
        LlamaTornadoWeights weights =
                new LlamaTornadoWeights(
                        loadTornadoTensorNative(tokenEmbeddings),
                        loadArrayOfTornadoTensorsNative(
                                nl,
                                i -> tensorEntries.get("blk." + i + ".attn_norm.weight")), // fp32
                        wq,
                        wk,
                        wv,
                        wo,
                        loadArrayOfTornadoTensorsNative(
                                nl,
                                i -> tensorEntries.get("blk." + i + ".ffn_norm.weight")), // fp32
                        w1,
                        w2,
                        w3,
                        loadTornadoTensorNative(tensorEntries.get("output_norm.weight")), // fp32
                        TornadoTensorLoader.fromFloats(ropeFreqs.first()),
                        TornadoTensorLoader.fromFloats(ropeFreqs.second()),
                        loadTornadoTensorNative(outputWeight),
                        weightType);
        return weights;
    }

    // @formatter:on

    /**
     * What a file that does not run the Q4_0 layers reports: F16 or Q8_0 when its projections all
     * are, and otherwise the first projection type that is neither Q8_0, Q4_0 nor F16, so that the
     * Q8_0 layers, which read each tensor by its type, are the ones that run it. F16 beside Q8_0 (a
     * UD-Q8_K_XL file) reports Q8_0, as {@link ModelLoader#keptType} does.
     *
     * @throws ModelLoadException for a file mixing only Q4_0 and Q8_0 projections, which no
     *     llama.cpp recipe writes and no Llama plan reads
     */
    private static DataType q8_0LayersType(TornadoTensor[]... projections) {
        boolean q4_0 = false;
        boolean allF16 = true;
        for (TornadoTensor[] layers : projections) {
            for (TornadoTensor w : layers) {
                DataType type = w.dataType();
                allF16 &= type == DataType.F16;
                if (type == DataType.Q4_0) {
                    q4_0 = true;
                } else if (type != DataType.Q8_0 && type != DataType.F16) {
                    return type;
                }
            }
        }
        if (allF16) {
            return DataType.F16;
        }
        if (q4_0) {
            throw new ModelLoadException(
                    "this Llama file mixes Q4_0 and Q8_0 projections without the layout the Q4_0"
                            + " layers read; no Llama plan reads that mix");
        }
        return DataType.Q8_0;
    }
}

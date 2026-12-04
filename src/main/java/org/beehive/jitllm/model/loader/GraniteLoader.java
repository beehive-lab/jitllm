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

import static org.beehive.jitllm.model.loader.ModelLoader.*;
import static org.beehive.jitllm.model.loader.ModelLoader.loadArrayOfTensors;
import static org.beehive.jitllm.model.loader.ModelLoader.loadTensor;

import java.nio.channels.FileChannel;
import java.util.Map;
import org.beehive.jitllm.auxiliary.Pair;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensorLoader;
import org.beehive.jitllm.format.DataTypeMapping;
import org.beehive.jitllm.format.GGMLTensorEntry;
import org.beehive.jitllm.format.GGUF;
import org.beehive.jitllm.inference.weights.Weights;
import org.beehive.jitllm.inference.weights.standard.GraniteStandardWeights;
import org.beehive.jitllm.inference.weights.tornado.GraniteTornadoWeights;
import org.beehive.jitllm.model.format.GraniteChatFormat;
import org.beehive.jitllm.model.granite.Granite;
import org.beehive.jitllm.model.granite.GraniteConfiguration;
import org.beehive.jitllm.runtime.diagnostics.DiagnosticCode;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.beehive.jitllm.tensor.standard.ArrayFloatTensor;
import org.beehive.jitllm.tokenizer.GraniteTokenizer;
import org.beehive.jitllm.tokenizer.Tokenizer;
import org.beehive.jitllm.tokenizer.Vocabulary;

public class GraniteLoader extends AbstractModelLoader<Granite, GraniteConfiguration> {

    public GraniteLoader(
            FileChannel fileChannel, GGUF gguf, int contextLength, boolean useTornadovm) {
        super(fileChannel, gguf, contextLength, useTornadovm);
    }

    @Override
    protected Vocabulary loadVocabulary(Map<String, Object> metadata) {
        // Granite uses the same token format as Llama
        return Vocabulary.fromTokens(metadata);
    }

    @Override
    protected Tokenizer createTokenizer(Map<String, Object> metadata, Vocabulary vocabulary) {
        return new GraniteTokenizer(metadata, vocabulary);
    }

    // @formatter:off
    @Override
    protected GraniteConfiguration createConfiguration(Map<String, Object> metadata) {
        int vocabSize =
                metadata.containsKey("granite.vocab_size")
                        ? (int) metadata.get("granite.vocab_size")
                        : (int) metadata.get("tokenizer.ggml.tokens.length");

        // Extract Granite-specific metadata keys
        float embeddingScale = (float) metadata.getOrDefault("granite.embedding_scale", 12.0f);
        float residualScale = (float) metadata.getOrDefault("granite.residual_scale", 0.22f);
        float attentionScale = (float) metadata.getOrDefault("granite.attention.scale", 0.0078125f);
        float logitScale = (float) metadata.getOrDefault("granite.logit_scale", 16.0f);

        int kvHeads;
        Object kvHeadsObj = metadata.get("granite.attention.head_count_kv");
        if (kvHeadsObj instanceof int[] kvHeadsArray) {
            // Granite 4.0: per-layer array - take first value (assuming uniform for now)
            kvHeads = kvHeadsArray[0];
        } else if (kvHeadsObj instanceof Integer) {
            // Granite 3.3: scalar value
            kvHeads = (Integer) kvHeadsObj;
        } else {
            // Fallback to head count (no GQA)
            kvHeads = (int) metadata.get("granite.attention.head_count");
        }

        return new GraniteConfiguration(
                        getModelQuantization(metadata),
                        (int) metadata.get("granite.embedding_length"),
                        (int) metadata.get("granite.feed_forward_length"),
                        (int) metadata.get("granite.block_count"),
                        (int) metadata.get("granite.attention.head_count"),
                        kvHeads,
                        vocabSize,
                        (int) metadata.get("granite.context_length"),
                        (float)
                                metadata.getOrDefault(
                                        "granite.attention.layer_norm_rms_epsilon", 1e-5f),
                        (float) metadata.getOrDefault("granite.rope.freq_base", 10000f),
                        embeddingScale,
                        residualScale,
                        attentionScale,
                        logitScale,
                        true // Granite ties word embeddings
                        )
                .withContextLength(contextLength);
    }

    @Override
    protected Pair<float[], float[]> precomputeRopeFrequencies(GraniteConfiguration config) {
        // No Granite checkpoint ships rope_freqs.weight, and the Granite device kernels compute
        // their angles from rope_theta rather than reading this table, so a file that did carry
        // per-pair factors would rotate differently on the CPU and the GPU. Refuse it instead.
        if (ropeFrequencyFactors() != null) {
            throw new ModelLoadException(
                    DiagnosticCode.MODEL_MALFORMED.prefix()
                            + "this Granite file carries rope_freqs.weight (per-pair RoPE"
                            + " frequency factors), which jitLLM's Granite kernels do not apply");
        }
        return RopeFrequencies.precomputeFreqsCis(
                config.contextLength(), config.dim() / config.numberOfHeads(), config.ropeTheta());
    }

    // @formatter:on

    @Override
    protected Granite createModel(
            GraniteConfiguration config, Tokenizer tokenizer, Weights weights) {
        return new Granite(
                config,
                tokenizer,
                weights,
                new GraniteChatFormat(
                        (GraniteTokenizer) tokenizer,
                        (String) gguf.getMetadata().get("tokenizer.chat_template")));
    }

    // @formatter:off
    @Override
    protected Weights createStandardWeights(
            Map<String, GGMLTensorEntry> tensorEntries,
            GraniteConfiguration config,
            Pair<float[], float[]> ropeFreqs,
            GGMLTensorEntry tokenEmbeddings,
            GGMLTensorEntry outputWeight) {
        final int nl = config.numberOfLayers();

        return new GraniteStandardWeights(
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
            GraniteConfiguration config,
            Pair<float[], float[]> ropeFreqs,
            GGMLTensorEntry tokenEmbeddings,
            GGMLTensorEntry outputWeight) {
        final int nl = config.numberOfLayers();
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
        TornadoTensor[] w2 =
                loadArrayOfTornadoTensorsNative(
                        nl, i -> tensorEntries.get("blk." + i + ".ffn_down.weight"));
        TornadoTensor[] w3 =
                loadArrayOfTornadoTensorsNative(
                        nl, i -> tensorEntries.get("blk." + i + ".ffn_up.weight"));
        DataType weightType = keptType(wq, wk, wv, wo, w1, w2, w3);
        return new GraniteTornadoWeights(
                loadTornadoTensorNative(tokenEmbeddings),
                loadArrayOfTornadoTensorsNative(
                        nl, i -> tensorEntries.get("blk." + i + ".attn_norm.weight")),
                wq,
                wk,
                wv,
                wo,
                loadArrayOfTornadoTensorsNative(
                        nl, i -> tensorEntries.get("blk." + i + ".ffn_norm.weight")),
                w1,
                w2,
                w3,
                loadTornadoTensorNative(tensorEntries.get("output_norm.weight")),
                TornadoTensorLoader.fromFloats(ropeFreqs.first()),
                TornadoTensorLoader.fromFloats(ropeFreqs.second()),
                loadTornadoTensorNative(outputWeight),
                weightType);
    }

    // @formatter:on
}

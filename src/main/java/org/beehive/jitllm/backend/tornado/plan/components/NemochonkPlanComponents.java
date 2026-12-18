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
package org.beehive.jitllm.backend.tornado.plan.components;

import org.beehive.jitllm.backend.tornado.layers.AbstractLogitsTaskGraph;
import org.beehive.jitllm.backend.tornado.layers.Activation;
import org.beehive.jitllm.backend.tornado.layers.ActivationTaskGraph;
import org.beehive.jitllm.backend.tornado.layers.BatchPrefillTransformerLayerTaskGraphs;
import org.beehive.jitllm.backend.tornado.layers.GraphNames;
import org.beehive.jitllm.backend.tornado.layers.NemochonkBatchPrefillLayers;
import org.beehive.jitllm.backend.tornado.layers.NemochonkLayers;
import org.beehive.jitllm.backend.tornado.layers.TransformerLayerTaskGraphs;
import org.beehive.jitllm.backend.tornado.layers.type.fp16.LogitsFP16Layer;
import org.beehive.jitllm.backend.tornado.plan.components.activation.BatchPrefillActivation;
import org.beehive.jitllm.backend.tornado.scheduling.SchedulerDetectionService;
import org.beehive.jitllm.backend.tornado.scheduling.SchedulerType;
import org.beehive.jitllm.inference.state.NemochonkState;
import org.beehive.jitllm.inference.weights.tornado.NemochonkTornadoWeights;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.model.nemochonk.NemochonkConfiguration;
import org.beehive.jitllm.runtime.tensor.DataType;

/**
 * The {@code nemochonk} plan components (Mistral 5 Nano): the embedding, the delta-product,
 * attention and feed-forward blocks over the residual streams, and the FP16 logits, one token at a
 * time; and for a batched prefill, the prompt in chunks through {@link
 * NemochonkBatchPrefillLayers}, whose caches, recurrent state and weights the decode layers then
 * take.
 */
public class NemochonkPlanComponents implements BatchPrefillDecodeForwardPlanComponents {

    private final NemochonkState state;
    private final NemochonkTornadoWeights weights;
    private final NemochonkConfiguration config;
    private final SchedulerType schedulerType;

    /** The batched prefill layers, once built; the batched decode layers bind from them. */
    private NemochonkBatchPrefillLayers prefill;

    public NemochonkPlanComponents(NemochonkState state, Model model) {
        this.state = state;
        this.weights = (NemochonkTornadoWeights) model.weights();
        this.config = (NemochonkConfiguration) model.configuration();
        this.schedulerType = SchedulerDetectionService.determineSchedulerType(model);
    }

    @Override
    public ActivationTaskGraph singleTokenActivation() {
        return new Activation(GraphNames.ACTIVATION_UPDATE, state, weights, config);
    }

    @Override
    public TransformerLayerTaskGraphs singleTokenTransformerLayers() {
        return new NemochonkLayers(
                state, weights, config, schedulerType, GraphNames.ACTIVATION_UPDATE);
    }

    /** {@code output_norm} over the head's read of the streams, then the vocabulary. */
    @Override
    public AbstractLogitsTaskGraph singleTokenLogits(String previousGraphId) {
        return new LogitsFP16Layer(state, weights, config, previousGraphId, schedulerType);
    }

    // ── prefill and decode as separate phases ────────────────────────────────

    @Override
    public ActivationTaskGraph prefillDecodeActivation() {
        return new Activation(GraphNames.DECODE_ACTIVATION, state, weights, config);
    }

    @Override
    public TransformerLayerTaskGraphs prefillDecodeTransformerLayers() {
        return new NemochonkLayers(
                state, weights, config, schedulerType, GraphNames.DECODE_ACTIVATION);
    }

    @Override
    public AbstractLogitsTaskGraph decodeLogits(String previousGraphId) {
        return singleTokenLogits(previousGraphId);
    }

    // ── batched prefill, then decode ─────────────────────────────────────────

    /**
     * The chunk's embeddings: an F16 file's F16 table copied raw and converted on the device, any
     * other decoded by the host into the FP32 carrier, as {@code TornadoBatchPrefillPass} stages
     * them.
     */
    @Override
    public ActivationTaskGraph batchPrefillActivation(int batchSize) {
        boolean f16Staged =
                weights.getTokenEmbeddingTable().dataType() == DataType.F16
                        && "FP16".equals(config.quantization());
        return new BatchPrefillActivation(state, config, batchSize, !f16Staged);
    }

    @Override
    public BatchPrefillTransformerLayerTaskGraphs batchPrefillTransformerLayers(int batchSize) {
        prefill = new NemochonkBatchPrefillLayers(state, weights, config, batchSize);
        return prefill;
    }

    @Override
    public ActivationTaskGraph batchDecodeActivation(String lastBatchLayerId) {
        return new Activation(GraphNames.DECODE_ACTIVATION, state, weights, config);
    }

    @Override
    public TransformerLayerTaskGraphs batchDecodeTransformerLayers() {
        if (prefill == null) {
            throw new IllegalStateException(
                    "the nemochonk batched decode layers are built after the prefill layers");
        }
        return new NemochonkLayers(
                state, weights, config, schedulerType, GraphNames.DECODE_ACTIVATION, prefill);
    }
}

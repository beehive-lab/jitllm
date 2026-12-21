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
package org.beehive.jitllm.backend.tornado.plan.components.museglimmer;

import org.beehive.jitllm.backend.tornado.TensorCoreSupport;
import org.beehive.jitllm.backend.tornado.layers.AbstractLogitsTaskGraph;
import org.beehive.jitllm.backend.tornado.layers.ActivationTaskGraph;
import org.beehive.jitllm.backend.tornado.layers.BatchPrefillTransformerLayerTaskGraphs;
import org.beehive.jitllm.backend.tornado.layers.TransformerLayerTaskGraphs;
import org.beehive.jitllm.backend.tornado.layers.museglimmer.MuseGlimmerActivation;
import org.beehive.jitllm.backend.tornado.layers.museglimmer.MuseGlimmerLayers;
import org.beehive.jitllm.backend.tornado.layers.museglimmer.MuseGlimmerLayersBatchPrefill;
import org.beehive.jitllm.backend.tornado.layers.museglimmer.MuseGlimmerLayersBatchPrefillMMA;
import org.beehive.jitllm.backend.tornado.layers.museglimmer.MuseGlimmerLayersDecode;
import org.beehive.jitllm.backend.tornado.layers.museglimmer.MuseGlimmerLogits;
import org.beehive.jitllm.backend.tornado.plan.components.BatchPrefillDecodeForwardPlanComponents;
import org.beehive.jitllm.backend.tornado.plan.components.activation.BatchPrefillActivation;
import org.beehive.jitllm.backend.tornado.scheduling.SchedulerDetectionService;
import org.beehive.jitllm.backend.tornado.scheduling.SchedulerType;
import org.beehive.jitllm.inference.state.MuseGlimmerState;
import org.beehive.jitllm.inference.weights.tornado.MuseGlimmerTornadoWeights;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.model.museglimmer.MuseGlimmerConfiguration;

/** Muse Glimmer's single-token plan, and its batched prefill with the decode that follows it. */
public final class MuseGlimmerPlanComponents implements BatchPrefillDecodeForwardPlanComponents {

    private final MuseGlimmerState state;
    private final MuseGlimmerTornadoWeights weights;
    private final MuseGlimmerConfiguration config;
    private final SchedulerType schedulerType;

    public MuseGlimmerPlanComponents(MuseGlimmerState state, Model model) {
        this.state = state;
        this.config = (MuseGlimmerConfiguration) model.configuration();
        this.weights = (MuseGlimmerTornadoWeights) model.weights();
        this.schedulerType = SchedulerDetectionService.determineSchedulerType(model);
    }

    @Override
    public ActivationTaskGraph singleTokenActivation() {
        return MuseGlimmerActivation.single(state, weights, config);
    }

    @Override
    public TransformerLayerTaskGraphs singleTokenTransformerLayers() {
        return new MuseGlimmerLayers(state, weights, config, schedulerType);
    }

    @Override
    public AbstractLogitsTaskGraph singleTokenLogits(String previousGraphId) {
        return new MuseGlimmerLogits.Single(state, weights, config, previousGraphId, schedulerType);
    }

    @Override
    public ActivationTaskGraph prefillDecodeActivation() {
        throw new UnsupportedOperationException(
                "muse-glimmer has no sequential prefill/decode plan");
    }

    @Override
    public TransformerLayerTaskGraphs prefillDecodeTransformerLayers() {
        throw new UnsupportedOperationException(
                "muse-glimmer has no sequential prefill/decode plan");
    }

    @Override
    public AbstractLogitsTaskGraph decodeLogits(String previousGraphId) {
        return new MuseGlimmerLogits.Decode(state, weights, config, previousGraphId, schedulerType);
    }

    /** The host decodes the embedding rows into the FP32 batch; layer 0 normalizes them. */
    @Override
    public ActivationTaskGraph batchPrefillActivation(int batchSize) {
        return new BatchPrefillActivation(state, config, batchSize, true);
    }

    @Override
    public ActivationTaskGraph batchDecodeActivation(String lastBatchLayerId) {
        return MuseGlimmerActivation.afterPrefill(state, weights, config, lastBatchLayerId);
    }

    @Override
    public TransformerLayerTaskGraphs batchDecodeTransformerLayers() {
        return new MuseGlimmerLayersDecode(state, weights, config, schedulerType);
    }

    @Override
    public BatchPrefillTransformerLayerTaskGraphs batchPrefillTransformerLayers(int batchSize) {
        return TensorCoreSupport.isTensorCoreCapableBackend()
                ? new MuseGlimmerLayersBatchPrefillMMA(state, weights, config, batchSize)
                : new MuseGlimmerLayersBatchPrefill(state, weights, config, batchSize);
    }
}

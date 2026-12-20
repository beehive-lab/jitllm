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
package org.beehive.jitllm.backend.tornado.layers.museglimmer;

import org.beehive.jitllm.backend.tornado.layers.GraphNames;
import org.beehive.jitllm.backend.tornado.scheduling.SchedulerType;
import org.beehive.jitllm.inference.state.MuseGlimmerState;
import org.beehive.jitllm.inference.weights.tornado.MuseGlimmerTornadoWeights;
import org.beehive.jitllm.model.museglimmer.MuseGlimmerConfiguration;
import uk.ac.manchester.tornado.api.TaskGraph;

/**
 * {@link MuseGlimmerLayers} after a batched prefill: the key/value cache and block table come
 * through the decode activation, and each layer's weights from the prefill graph that uploaded
 * them.
 */
public final class MuseGlimmerLayersDecode extends MuseGlimmerLayers {

    public MuseGlimmerLayersDecode(
            MuseGlimmerState state,
            MuseGlimmerTornadoWeights weights,
            MuseGlimmerConfiguration config,
            SchedulerType schedulerType) {
        super(state, weights, config, schedulerType);
    }

    @Override
    protected String activationGraph() {
        return GraphNames.DECODE_ACTIVATION;
    }

    @Override
    protected void bindWeights(TaskGraph graph, int l) {
        bindLayerWeights(graph, GraphNames.batchPrefillLayer(l), l, layerWeights(weights, l));
    }

    @Override
    protected void bindCache(TaskGraph graph) {
        var ws = state.workspace;
        graph.consumeFromDevice(
                GraphNames.DECODE_ACTIVATION,
                ws.wrapKeyCacheFP16,
                ws.wrapValueCacheFP16,
                ws.wrapBlockTable);
    }
}

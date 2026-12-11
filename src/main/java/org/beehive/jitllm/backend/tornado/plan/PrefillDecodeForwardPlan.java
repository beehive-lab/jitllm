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
package org.beehive.jitllm.backend.tornado.plan;

import java.util.ArrayList;
import java.util.List;
import org.beehive.jitllm.backend.tornado.layers.AbstractLogitsTaskGraph;
import org.beehive.jitllm.backend.tornado.layers.ActivationTaskGraph;
import org.beehive.jitllm.backend.tornado.layers.TransformerLayerTaskGraphs;
import org.beehive.jitllm.backend.tornado.plan.components.PrefillDecodeForwardPlanComponents;
import org.beehive.jitllm.backend.tornado.plan.layout.PrefillDecodeForwardTaskGraphLayout;
import org.beehive.jitllm.backend.tornado.plan.prepacking.WeightPrepacker;
import org.beehive.jitllm.model.Model;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.ImmutableTaskGraph;

// @formatter:off
/**
 * Topology plan for the N+2 prefill/decode forward pass.
 *
 * <p>Graph layout:
 *
 * <pre>
 *   [0 .. P-1]     prepacking   ← the session's prepacker, only with weight prepacking
 *   [P]            activation   ← prefillDecodeActivation()
 *   [P+1 .. P+N]   layers       ← prefillDecodeTransformerLayers()
 *   [P+N+1]        logits       ← decodeLogits(String)
 * </pre>
 *
 * <p>The prepacking graphs initialize the plan, once. During prefill, the master plan executes the
 * activation and the layers (skipping logits); during decode, all N+2 inference graphs. The indices
 * come from {@link PrefillDecodeForwardTaskGraphLayout}.
 */
// @formatter:on
public class PrefillDecodeForwardPlan extends ForwardPlan {

    private final PrefillDecodeForwardTaskGraphLayout taskGraphLayout;

    public PrefillDecodeForwardPlan(
            Model model, PrefillDecodeForwardPlanComponents components, WeightPrepacker prepacker) {
        super(prepacker);
        // N is the number of layer graphs, as in SingleTokenForwardPlan: a family may put several
        // adjacent layers in one graph. Example: LFM2's 40 layers in 5 graphs.
        TransformerLayerTaskGraphs layers = components.prefillDecodeTransformerLayers();
        List<ImmutableTaskGraph> layerGraphs = layers.getFFNLayerImmutableTaskGraphs();
        layers(layers);
        int N = layerGraphs.size();
        List<ImmutableTaskGraph> inference = new ArrayList<>(N + 2);
        GridScheduler scheduler = new GridScheduler();

        ActivationTaskGraph act = components.prefillDecodeActivation();
        inference.add(act.getImmutableTaskGraph());
        act.updateGridScheduler(scheduler);

        inference.addAll(layerGraphs);
        layers.updateGridScheduler(scheduler);

        AbstractLogitsTaskGraph logits =
                components.decodeLogits(layers.getLastFFNLayerTaskGraphID());
        inference.add(logits.getImmutableTaskGraph());
        logits.updateGridScheduler(scheduler);

        // The prepacking graphs, when the plan uses weight prepacking, come first: built from the
        // weights the layer graphs above registered. The layout puts every inference index after.
        int prepackingGraphs = assembleGraphs(inference, scheduler);
        this.taskGraphLayout = new PrefillDecodeForwardTaskGraphLayout(N, prepackingGraphs);
    }

    public PrefillDecodeForwardTaskGraphLayout getTaskGraphLayout() {
        return taskGraphLayout;
    }
}

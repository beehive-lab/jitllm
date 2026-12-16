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
import org.beehive.jitllm.backend.tornado.layers.Qwen35BatchFeedForward;
import org.beehive.jitllm.backend.tornado.layers.Qwen35FeedForward;
import org.beehive.jitllm.backend.tornado.layers.Qwen35MoeBatchFeedForward;
import org.beehive.jitllm.backend.tornado.layers.Qwen4ExpBatchFeedForward;
import org.beehive.jitllm.backend.tornado.layers.Qwen4ExpExpertStaging;
import org.beehive.jitllm.backend.tornado.layers.Qwen4ExpFeedForward;
import org.beehive.jitllm.backend.tornado.layers.Qwen4ExpFrame;
import org.beehive.jitllm.backend.tornado.layers.Qwen4ExpLogitsLayer;
import org.beehive.jitllm.backend.tornado.layers.Qwen4ExpPrefillStaging;
import org.beehive.jitllm.backend.tornado.scheduling.SchedulerDetectionService;
import org.beehive.jitllm.inference.state.Qwen4ExpState;
import org.beehive.jitllm.inference.weights.tornado.Qwen4ExpTornadoWeights;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.model.qwen35.Qwen35Configuration;
import org.beehive.jitllm.model.qwen4exp.Qwen4Exp;

/**
 * The {@code qwen4exp} plan components: {@code qwen35moe}'s layer graphs with the hyper-connection
 * frame around every block, and the output mixer ahead of the vocabulary projection.
 */
public final class Qwen4ExpPlanComponents extends Qwen35MoePlanComponents {

    private final Qwen4ExpState state;
    private final Qwen4ExpTornadoWeights weights;
    private final Qwen4Exp model;

    public Qwen4ExpPlanComponents(Qwen4ExpState state, Model model) {
        super(state, model);
        this.state = state;
        this.weights = (Qwen4ExpTornadoWeights) model.weights();
        this.model = (Qwen4Exp) model;
    }

    private Qwen35Configuration config() {
        return (Qwen35Configuration) model.configuration();
    }

    /**
     * On a device that shares memory with the host, stages the routed experts of the layers that do
     * not fit its memory ({@link Qwen4ExpExpertStaging}); the others stay mapped whole.
     */
    @Override
    protected Qwen35FeedForward feedForward() {
        return feedForward(Qwen4ExpExpertStaging.applies());
    }

    private Qwen35FeedForward feedForward(boolean stage) {
        int layers = config().numberOfLayers();
        return new Qwen4ExpFeedForward(
                state.workspace,
                model.experts(),
                weights.experts(),
                config().dim(),
                layers,
                Qwen4ExpFrame.token(state.workspace, weights, config(), model.hyperparameters()),
                stage ? staging(layers) : null);
    }

    /**
     * The staging of the layers whose experts do not fit, or {@code null} when every layer fits.
     */
    private Qwen4ExpExpertStaging staging(int layers) {
        boolean[] staged =
                Qwen4ExpExpertStaging.stagedLayers(
                        weights.experts(),
                        layers,
                        weights.residentBytes,
                        model.experts().count(),
                        model.experts().used());
        return staged == null
                ? null
                : new Qwen4ExpExpertStaging(weights.experts(), model.experts(), staged);
    }

    private Qwen4ExpPrefillStaging prefillStaging;
    private boolean prefillStagingChosen;

    /**
     * The prefill copy of the staged layers' experts, one for every prefill family, or {@code null}
     * when no layer is staged.
     */
    private Qwen4ExpPrefillStaging prefillStaging() {
        if (!prefillStagingChosen) {
            prefillStagingChosen = true;
            if (Qwen4ExpExpertStaging.applies()) {
                boolean[] staged =
                        Qwen4ExpExpertStaging.stagedLayers(
                                weights.experts(),
                                config().numberOfLayers(),
                                weights.residentBytes,
                                model.experts().count(),
                                model.experts().used());
                if (staged != null) {
                    prefillStaging = new Qwen4ExpPrefillStaging(weights.experts(), staged);
                }
            }
        }
        return prefillStaging;
    }

    @Override
    protected Qwen35BatchFeedForward batchFeedForward(int batchSize) {
        int topK = model.hyperparameters().indexerTopK();
        if (state.workspace.wrapIndexTable != null) {
            throw new UnsupportedOperationException(
                    "qwen4exp's batched prefill attends densely, which is exact only up to its"
                            + " top-k of "
                            + topK
                            + " keys; use --no-batch-prefill, or a context of at most "
                            + topK
                            + " (-c "
                            + topK
                            + ")");
        }
        return new Qwen4ExpBatchFeedForward(
                new Qwen35MoeBatchFeedForward(
                        state.workspace,
                        model.experts(),
                        weights.experts(),
                        config().dim(),
                        batchSize),
                Qwen4ExpFrame.chunk(
                        state.workspace, weights, config(), model.hyperparameters(), batchSize),
                prefillStaging());
    }

    @Override
    public AbstractLogitsTaskGraph singleTokenLogits(String previousGraphId) {
        return new Qwen4ExpLogitsLayer(
                state,
                weights,
                config(),
                previousGraphId,
                SchedulerDetectionService.determineSchedulerType(model));
    }

    @Override
    public AbstractLogitsTaskGraph decodeLogits(String previousGraphId) {
        return singleTokenLogits(previousGraphId);
    }
}

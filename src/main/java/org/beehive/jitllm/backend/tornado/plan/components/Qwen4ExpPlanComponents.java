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
import org.beehive.jitllm.backend.tornado.layers.Qwen4ExpFeedForward;
import org.beehive.jitllm.backend.tornado.layers.Qwen4ExpFrame;
import org.beehive.jitllm.backend.tornado.layers.Qwen4ExpLogitsLayer;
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

    @Override
    protected Qwen35FeedForward feedForward() {
        return new Qwen4ExpFeedForward(
                state.workspace,
                model.experts(),
                weights.experts(),
                config().dim(),
                config().numberOfLayers(),
                Qwen4ExpFrame.token(state.workspace, weights, config(), model.hyperparameters()));
    }

    @Override
    protected Qwen35BatchFeedForward batchFeedForward(int batchSize) {
        return new Qwen4ExpBatchFeedForward(
                new Qwen35MoeBatchFeedForward(
                        state.workspace,
                        model.experts(),
                        weights.experts(),
                        config().dim(),
                        batchSize),
                Qwen4ExpFrame.chunk(
                        state.workspace, weights, config(), model.hyperparameters(), batchSize));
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

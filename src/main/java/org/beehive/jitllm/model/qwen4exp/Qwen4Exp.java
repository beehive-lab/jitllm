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
package org.beehive.jitllm.model.qwen4exp;

import org.beehive.jitllm.backend.tornado.Qwen4ExpDeviceStaging;
import org.beehive.jitllm.inference.state.Qwen35State;
import org.beehive.jitllm.inference.state.Qwen4ExpState;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.inference.weights.Weights;
import org.beehive.jitllm.inference.weights.tornado.Qwen4ExpTornadoWeights;
import org.beehive.jitllm.model.format.ChatFormat;
import org.beehive.jitllm.model.qwen35.Qwen35Configuration;
import org.beehive.jitllm.model.qwen35moe.Qwen35Experts;
import org.beehive.jitllm.model.qwen35moe.Qwen35Moe;
import org.beehive.jitllm.runtime.model.ArchitectureId;
import org.beehive.jitllm.tokenizer.Tokenizer;

// @formatter:off
/**
 * A {@code qwen4exp} model (Qwen4): the {@code qwen35moe} hybrid stack of gated delta-net and gated
 * attention layers with a mixture-of-experts feed-forward, plus hyper-connections in place of every
 * RMSNorm, block-sparse attention over an indexer, and one PLE n-gram embedding layer.
 *
 * <p>Its own identity: it reuses the {@code qwen35moe} trunk configuration, experts and tokenizer,
 * but its forward pass is not that family's, so it must not share that family's cache entries or
 * providers. {@link #hyperparameters()} carries what the trunk configuration does not.
 */
// @formatter:on
public final class Qwen4Exp extends Qwen35Moe {

    private static final ArchitectureId ARCHITECTURE = ArchitectureId.of("qwen4exp");

    private final Qwen4ExpHyperparameters hyperparameters;

    public Qwen4Exp(
            Qwen35Configuration configuration,
            Qwen35Experts experts,
            Qwen4ExpHyperparameters hyperparameters,
            Tokenizer tokenizer,
            Weights weights,
            ChatFormat chatFormat) {
        super(configuration, experts, tokenizer, weights, chatFormat);
        this.hyperparameters = hyperparameters;
    }

    public Qwen4ExpHyperparameters hyperparameters() {
        return hyperparameters;
    }

    @Override
    protected Qwen35State constructState(int batchsize) {
        return new Qwen4ExpState(configuration(), experts(), hyperparameters, batchsize);
    }

    /** The token's position and n-gram embedding, for the accelerator's graphs. */
    @Override
    public void stagePerTokenDeviceInputs(State state, int token, int position) {
        Qwen4ExpDeviceStaging.token(
                (Qwen4ExpState) state,
                (Qwen4ExpTornadoWeights) weights(),
                hyperparameters,
                token,
                position);
    }

    /** The chunk's n-gram embeddings, one row per token. */
    @Override
    public void stageBatchDeviceInputs(State state, int[] tokens, int startPos, int chunkSize) {
        Qwen4ExpDeviceStaging.chunk(
                (Qwen4ExpState) state,
                (Qwen4ExpTornadoWeights) weights(),
                hyperparameters,
                tokens,
                startPos,
                chunkSize);
    }

    @Override
    public ArchitectureId architectureId() {
        return ARCHITECTURE;
    }
}

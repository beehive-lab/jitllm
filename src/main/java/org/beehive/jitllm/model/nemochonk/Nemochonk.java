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
package org.beehive.jitllm.model.nemochonk;

import java.util.List;
import java.util.Set;
import java.util.function.IntConsumer;
import org.beehive.jitllm.backend.tornado.TornadoVMMasterPlan;
import org.beehive.jitllm.inference.TokenGenerationLoop;
import org.beehive.jitllm.inference.sampler.Sampler;
import org.beehive.jitllm.inference.state.NemochonkState;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.inference.weights.Weights;
import org.beehive.jitllm.inference.weights.tornado.TornadoWeights;
import org.beehive.jitllm.model.AbstractModel;
import org.beehive.jitllm.model.ModelType;
import org.beehive.jitllm.model.format.ChatFormat;
import org.beehive.jitllm.runtime.model.ArchitectureId;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.beehive.jitllm.tokenizer.Tokenizer;

/**
 * Mistral 5 ({@code nemochonk}): a hybrid of gated delta-product recurrences and multi-query
 * attention without position encoding, with latent mixture-of-experts feed-forwards and a residual
 * of several streams.
 *
 * <p>Runs on the CPU and, one token at a time, on CUDA.
 */
public final class Nemochonk extends AbstractModel {

    private static final ArchitectureId ARCHITECTURE = ArchitectureId.of("nemochonk");

    private final NemochonkConfiguration configuration;

    public Nemochonk(
            NemochonkConfiguration configuration,
            Tokenizer tokenizer,
            Weights weights,
            ChatFormat chatFormat) {
        super(tokenizer, weights, chatFormat);
        this.configuration = configuration;
    }

    @Override
    public NemochonkConfiguration configuration() {
        return configuration;
    }

    @Override
    public Tokenizer tokenizer() {
        return tokenizer;
    }

    @Override
    public ModelType getModelType() {
        return ModelType.NEMOCHONK;
    }

    @Override
    public ArchitectureId architectureId() {
        return ARCHITECTURE;
    }

    /** One key/value head of the stated head size, not a fraction of {@code dim}. */
    @Override
    public int kvCacheDim() {
        return configuration.kvDim();
    }

    @Override
    public State createNewState() {
        return createNewState(-1);
    }

    /** The device arrays only where the weights are on the device. */
    @Override
    public State createNewState(int batchsize) {
        boolean device = weights instanceof TornadoWeights;
        return seeded(
                NemochonkState.withDeviceArrays(
                        device, () -> new NemochonkState(configuration, batchsize)));
    }

    private State seeded(State state) {
        state.latestToken = chatFormat.getBeginOfText();
        return state;
    }

    @Override
    public List<Integer> generateTokens(
            State state,
            int startPosition,
            List<Integer> promptTokens,
            Set<Integer> stopTokens,
            int maxTokens,
            Sampler sampler,
            boolean echo,
            IntConsumer onTokenGenerated) {
        return TokenGenerationLoop.generateTokensQwen3(
                this,
                state,
                startPosition,
                promptTokens,
                stopTokens,
                maxTokens,
                sampler,
                echo,
                onTokenGenerated);
    }

    /**
     * One token at a time, the accelerator runs the same loop the host does, so both feed the same
     * sequence: the state's seed, then the prompt. With a prefill phase, the shared prefill loop
     * ingests the prompt in chunks of the policy's batch width, then decodes.
     */
    @Override
    public List<Integer> generateTokensGPU(
            State state,
            int startPosition,
            List<Integer> promptTokens,
            Set<Integer> stopTokens,
            int maxTokens,
            Sampler sampler,
            boolean echo,
            IntConsumer onTokenGenerated,
            TornadoVMMasterPlan tornadoVMPlan) {
        ExecutionPolicy policy = state.executionPolicy();
        if (policy.phaseStrategy() == ExecutionPolicy.PhaseStrategy.PREFILL_DECODE) {
            return TokenGenerationLoop.generateTokensGPUPrefillDecode(
                    this,
                    state,
                    startPosition,
                    promptTokens,
                    stopTokens,
                    maxTokens,
                    sampler,
                    echo,
                    onTokenGenerated,
                    tornadoVMPlan);
        }
        return TokenGenerationLoop.generateTokensGPUQwen3(
                this,
                state,
                startPosition,
                promptTokens,
                stopTokens,
                maxTokens,
                sampler,
                echo,
                onTokenGenerated,
                tornadoVMPlan);
    }

    /** Its own loop feeds the prompt from the start position. */
    @Override
    public boolean continuationFeedsSeed(boolean gpu, ExecutionPolicy policy) {
        return TokenGenerationLoop.qwen3StyleLoopFeedsSeed(this, gpu, policy);
    }

    /** The device prefill loop is the shared one that charges the whole prompt. */
    @Override
    public boolean prefillChargesWholePrompt() {
        return true;
    }
}

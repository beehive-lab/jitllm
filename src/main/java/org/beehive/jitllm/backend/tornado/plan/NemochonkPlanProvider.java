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

import java.util.Optional;
import java.util.Set;
import org.beehive.jitllm.backend.tornado.Fp16KeyValueSupport.Combination;
import org.beehive.jitllm.backend.tornado.plan.components.NemochonkPlanComponents;
import org.beehive.jitllm.backend.tornado.plan.components.SingleTokenForwardPlanComponents;
import org.beehive.jitllm.inference.state.NemochonkState;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.runtime.backend.BackendId;
import org.beehive.jitllm.runtime.model.ArchitectureId;
import org.beehive.jitllm.runtime.tensor.DataType;

/**
 * The {@code nemochonk} plan (Mistral 5 Nano): F16 projections narrowed from the file's BF16, the
 * routed experts in MXFP4, on CUDA, one token at a time.
 */
public final class NemochonkPlanProvider implements TornadoPlanProvider {

    private static final ArchitectureId ID = ArchitectureId.of("nemochonk");

    @Override
    public ArchitectureId architecture() {
        return ID;
    }

    @Override
    public Set<DataType> supportedDataTypes() {
        return Set.of(DataType.F16);
    }

    @Override
    public Set<ExecutionMode> supportedModes() {
        return Set.of(ExecutionMode.STANDARD, ExecutionMode.BATCH_PREFILL_DECODE);
    }

    @Override
    public SingleTokenForwardPlanComponents components(DataType weights, State state, Model model) {
        NemochonkState typed = PlanStates.expect(NemochonkState.class, state, ID);
        return new NemochonkPlanComponents(typed, model);
    }

    /** The batched prefill runs its projections on CUDA tensor cores. */
    @Override
    public Optional<String> batchPrefillUnsupported(Combination c) {
        return BackendId.CUDA.equals(c.backend()) && c.tensorCores()
                ? Optional.empty()
                : Optional.of(
                        "the nemochonk batched prefill runs its projections on CUDA tensor cores,"
                                + " which this device does not have");
    }

    /** The reductions use warp shuffles, which are CUDA's here. */
    @Override
    public Optional<String> deviceUnsupported(BackendId backend) {
        return BackendId.CUDA.equals(backend)
                ? Optional.empty()
                : Optional.of("the nemochonk layers are written for the CUDA backend");
    }

    /** The attention blocks append to and read either cache. */
    @Override
    public Optional<String> fp16KeyValueUnsupported(Combination c) {
        return Optional.empty();
    }

    /** The layers bind their weights directly, on CUDA only ({@link #deviceUnsupported}). */
    @Override
    public boolean unifiedMemoryWeights() {
        return false;
    }
}

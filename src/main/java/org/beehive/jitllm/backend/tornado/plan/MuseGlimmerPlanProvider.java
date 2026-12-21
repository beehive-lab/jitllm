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

import java.util.EnumSet;
import java.util.Optional;
import java.util.Set;
import org.beehive.jitllm.backend.tornado.Fp16KeyValueSupport.Combination;
import org.beehive.jitllm.backend.tornado.TensorCoreSupport;
import org.beehive.jitllm.backend.tornado.layers.museglimmer.MuseGlimmerLayersBatchPrefillMMA;
import org.beehive.jitllm.backend.tornado.lowering.TornadoSupportSets;
import org.beehive.jitllm.backend.tornado.memory.BatchPrefillWorkspace;
import org.beehive.jitllm.backend.tornado.plan.components.SingleTokenForwardPlanComponents;
import org.beehive.jitllm.backend.tornado.plan.components.museglimmer.MuseGlimmerPlanComponents;
import org.beehive.jitllm.inference.state.MuseGlimmerState;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.model.Configuration;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.model.museglimmer.MuseGlimmerConfiguration;
import org.beehive.jitllm.runtime.backend.BackendId;
import org.beehive.jitllm.runtime.model.ArchitectureId;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.beehive.jitllm.runtime.tensor.DataType;

/** Muse Glimmer's plans: single-token, and batched prefill with single-token decode. */
public final class MuseGlimmerPlanProvider implements TornadoPlanProvider {

    private static final ArchitectureId ID = ArchitectureId.of("muse-glimmer");

    @Override
    public ArchitectureId architecture() {
        return ID;
    }

    @Override
    public Set<DataType> supportedDataTypes() {
        return TornadoSupportSets.NATIVE_QUANTIZED;
    }

    @Override
    public Set<ExecutionMode> supportedModes() {
        return EnumSet.of(ExecutionMode.STANDARD, ExecutionMode.BATCH_PREFILL_DECODE);
    }

    @Override
    public SingleTokenForwardPlanComponents components(DataType weights, State state, Model model) {
        return new MuseGlimmerPlanComponents(
                PlanStates.expect(MuseGlimmerState.class, state, ID), model);
    }

    /** SIMD-group matrices on Metal, tensor cores on CUDA, matrix fragments on HIP. */
    @Override
    public boolean metalBatchedPrefillDefault(DataType weights) {
        return true;
    }

    @Override
    public Optional<String> batchPrefillUnsupported(Combination c) {
        return c.tensorCores() || BackendId.METAL.equals(c.backend())
                ? Optional.empty()
                : Optional.of(
                        "the muse-glimmer batched prefill needs CUDA tensor cores, HIP matrix"
                                + " fragments or Metal SIMD-group matrices");
    }

    @Override
    public Optional<BatchPrefillWorkspace> batchPrefillWorkspace(
            DataType weights,
            Configuration config,
            int batchSize,
            ExecutionPolicy policy,
            boolean fp16Cache) {
        return TensorCoreSupport.isTensorCoreCapableBackend()
                ? Optional.of(
                        MuseGlimmerLayersBatchPrefillMMA.workspace(
                                (MuseGlimmerConfiguration) config, weights, batchSize, policy))
                : Optional.empty();
    }

    /** The attention kernels read the FP16 cache only. */
    @Override
    public Optional<String> fp16KeyValueUnsupported(Combination c) {
        return Optional.empty();
    }

    @Override
    public Optional<String> metalFp16KeyValueUnsupported(Combination c) {
        return Optional.empty();
    }
}

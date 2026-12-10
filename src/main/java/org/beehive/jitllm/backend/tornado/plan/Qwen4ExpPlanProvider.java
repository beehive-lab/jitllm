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
import org.beehive.jitllm.backend.tornado.TensorCoreSupport;
import org.beehive.jitllm.backend.tornado.plan.components.Qwen4ExpPlanComponents;
import org.beehive.jitllm.backend.tornado.plan.components.SingleTokenForwardPlanComponents;
import org.beehive.jitllm.backend.tornado.scheduling.BatchPrefillGemmPolicy;
import org.beehive.jitllm.inference.state.Qwen4ExpState;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.runtime.model.ArchitectureId;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.beehive.jitllm.runtime.tensor.DataType;

/**
 * The {@code qwen4exp} plan components: {@code qwen35moe}'s layers inside hyper-connections. The
 * trunk projections are Q8_0 or Q5_K/Q6_K, the experts IQ4_XS or a K-quant, the hyper-connection
 * projections Q8_0/Q6_K/F16; the quantized self-attention runs dense, which it is exactly up to its
 * top-k, so the context is held to that.
 */
public final class Qwen4ExpPlanProvider implements TornadoPlanProvider {

    private static final ArchitectureId ID = ArchitectureId.of("qwen4exp");

    @Override
    public ArchitectureId architecture() {
        return ID;
    }

    /**
     * At most 128 registers a thread: the grouped K-quant expert GEMMs otherwise take 152 to 168,
     * which leaves one 256-thread workgroup per SM; capped, they fit two. Measured on an A100,
     * prefill and decode are each about 2.5% faster; caps of 96 and 80 slow prefill.
     */
    @Override
    public String cudaCompilerFlags() {
        return "--maxrregcount=128";
    }

    @Override
    public Set<DataType> supportedDataTypes() {
        return Set.of(DataType.Q8_0, DataType.Q4_K, DataType.Q5_K, DataType.Q6_K, DataType.IQ4_XS);
    }

    @Override
    public Set<DataType> prepackableTypes(ExecutionPolicy policy) {
        return Set.of(DataType.Q8_0, DataType.Q4_0);
    }

    @Override
    public Set<ExecutionMode> supportedModes() {
        return Set.of(ExecutionMode.values());
    }

    @Override
    public SingleTokenForwardPlanComponents components(DataType weights, State state, Model model) {
        Qwen4ExpState typed = PlanStates.expect(Qwen4ExpState.class, state, ID);
        var hp = typed.hyperparameters;
        int topK = hp.indexerTopK();
        boolean sparse = false;
        for (int l = 0; l < model.configuration().numberOfLayers(); l++) {
            sparse |= hp.isSparseAttention(l);
        }
        if (sparse && model.configuration().contextLength() > topK) {
            throw new UnsupportedOperationException(
                    "qwen4exp on the accelerator runs its quantized self-attention dense, which is"
                            + " exact only up to its top-k of "
                            + topK
                            + " keys; use a context of at most "
                            + topK
                            + " (-c "
                            + topK
                            + ")");
        }
        return new Qwen4ExpPlanComponents(typed, model);
    }

    @Override
    public boolean stageCacheHoldsOnlyItsLayers() {
        return false;
    }

    @Override
    public Optional<String> splitUnsupported(DataType weights, ExecutionPolicy policy, int stages) {
        return stages > 1
                ? Optional.of("qwen4exp's hyper-connection residual is not handed between stages")
                : Optional.empty();
    }

    @Override
    public Optional<String> batchPrefillUnsupported(Combination c) {
        if (!TensorCoreSupport.isInt8MmaCapable() && !BatchPrefillGemmPolicy.simdgroup()) {
            return Optional.of(
                    "qwen4exp's batched feed-forward runs on int8 tensor-core GEMMs or Metal's"
                            + " SIMD-group matrices, neither of which this device has");
        }
        return Qwen35PlanProvider.batchPrefillOn(c);
    }

    @Override
    public Optional<String> fp16KeyValueUnsupported(Combination c) {
        return Optional.empty();
    }

    /** The qwen35 attention kernels it runs read and write the FP16 cache on Metal too. */
    @Override
    public Optional<String> metalFp16KeyValueUnsupported(Combination c) {
        return Optional.empty();
    }
}

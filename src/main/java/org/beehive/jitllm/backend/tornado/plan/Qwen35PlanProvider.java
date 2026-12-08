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
import org.beehive.jitllm.backend.tornado.layers.FP16Projections;
import org.beehive.jitllm.backend.tornado.layers.PrefillFragments;
import org.beehive.jitllm.backend.tornado.lowering.TornadoSupportSets;
import org.beehive.jitllm.backend.tornado.memory.BatchPrefillWorkspace;
import org.beehive.jitllm.backend.tornado.plan.components.Qwen35PlanComponents;
import org.beehive.jitllm.backend.tornado.plan.components.SingleTokenForwardPlanComponents;
import org.beehive.jitllm.inference.state.Qwen35State;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.model.Configuration;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.runtime.backend.BackendId;
import org.beehive.jitllm.runtime.model.ArchitectureId;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.beehive.jitllm.runtime.tensor.DataType;

// @formatter:off
/**
 * The {@code qwen35} plan components — single-token decode, and a mixed model underneath.
 *
 * <p>{@link #supportedDataTypes()} is admission: the representation the model <b>reports</b> for
 * its trunk projections. The layer, activation and logits graphs read each tensor <b>by its own
 * type</b>, as the file stores it, so a K-quant mix (Q4_K_M) runs as a uniform file does.
 *
 * <p>All three modes. Sequential prefill is the same layer computation with the logits graph
 * skipped; batched prefill has its own layer graphs, because a chunk of prompt tokens is not a
 * token and this family's recurrence has to be scanned in order inside the kernel.
 */
// @formatter:on
public final class Qwen35PlanProvider implements TornadoPlanProvider {

    private static final ArchitectureId ID = ArchitectureId.of("qwen35");

    @Override
    public ArchitectureId architecture() {
        return ID;
    }

    @Override
    public Set<DataType> supportedDataTypes() {
        return TornadoSupportSets.F16_AND_NATIVE_QUANTIZED;
    }

    /** Every qwen35 path reads its Q8_0 and Q4_0 projections prepacked. */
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
        Qwen35State typed = PlanStates.expect(Qwen35State.class, state, ID);
        return new Qwen35PlanComponents(typed, model);
    }

    /** The layers index the caches and recurrent state by absolute layer. */
    @Override
    public boolean stageCacheHoldsOnlyItsLayers() {
        return false;
    }

    /** Every stage's layers are built from a range, single-token and batched alike. */
    @Override
    public Optional<String> splitUnsupported(DataType weights, ExecutionPolicy policy, int stages) {
        return Optional.empty();
    }

    // @formatter:off
    /**
     * Refused on OpenCL: the scalar batched projections ({@code matrixVectorTiledBatchQ4_0} and its
     * Q4_1/Q5_K siblings) do not compile on TornadoVM's OpenCL backend. A guard the compiler can
     * prove true after the kernel's early return becomes a {@code LogicConstantNode} once a
     * constant-trip loop is unrolled, and the OpenCL LIR builder has no rule for it ({@code
     * OCLNodeLIRBuilder.emitLogicNode}). That is a compiler defect, reproduced by a ten-line
     * kernel, and it is refused here until TornadoVM fixes it rather than worked around in kernels
     * CUDA shares.
     */
    // @formatter:on
    @Override
    public Optional<String> batchPrefillUnsupported(Combination c) {
        return batchPrefillOn(c);
    }

    static Optional<String> batchPrefillOn(Combination c) {
        return BackendId.OPENCL.equals(c.backend())
                ? Optional.of(
                        "the qwen35 batched prefill projections do not compile on the"
                                + " OpenCL backend (TornadoVM OpenCL code generation"
                                + " fails with 'logic node (LogicConstantNode)')")
                : Optional.empty();
    }

    /**
     * FP16 writers and readers in every mode, including batched prefill. On CUDA the split-KV and
     * tensor-core attention read it; on OpenCL (an NVIDIA-class device) the single-workgroup FP16
     * kernel does.
     */
    @Override
    public Optional<String> fp16KeyValueUnsupported(Combination c) {
        return Optional.empty();
    }

    @Override
    public Optional<String> metalFp16KeyValueUnsupported(Combination c) {
        return Optional.empty();
    }

    @Override
    public boolean metalBatchedPrefillDefault(DataType weights) {
        return true;
    }

    /**
     * On HIP with matrix fragments, the Q8_0 projections decode to FP16 for the fragment GEMM: a
     * resident copy of every one, decoded on the first chunk, or the shared scratch decoded again
     * each chunk, as the residency resolves.
     */
    @Override
    public Optional<BatchPrefillWorkspace> batchPrefillWorkspace(
            DataType weights,
            Configuration config,
            int batchSize,
            ExecutionPolicy policy,
            boolean fp16Cache) {
        if (weights != DataType.Q8_0 || !PrefillFragments.enabled() || batchSize % 128 != 0) {
            return Optional.empty();
        }
        long projections = config.projectionWeights();
        return Optional.of(
                new BatchPrefillWorkspace(
                        projections, FP16Projections.residentBytes(projections), 0));
    }

    /**
     * On HIP with matrix fragments, chunks of 2048 for the weights the fragment GEMMs decode again
     * for every chunk (K-quants and IQ4_XS): the decode is a fixed cost per chunk, and a wider
     * chunk spreads it. R9700, Qwen3.8-27B UD-Q4_K_M: pp2048 924 to 1231 tok/s, pp512 932 to 919.
     */
    @Override
    public int defaultPrefillBatch(DataType weights, BackendId backend, int fallback) {
        boolean decodedPerChunk =
                weights == DataType.Q4_K
                        || weights == DataType.Q5_K
                        || weights == DataType.Q6_K
                        || weights == DataType.IQ4_XS;
        return BackendId.of("hip").equals(backend) && PrefillFragments.enabled() && decodedPerChunk
                ? 2048
                : fallback;
    }

    @Override
    public Set<DataType> nativeLibraryWeights(BackendId backend) {
        return BackendId.CUDA.equals(backend) ? Set.of(DataType.Q8_0, DataType.F16) : Set.of();
    }
}

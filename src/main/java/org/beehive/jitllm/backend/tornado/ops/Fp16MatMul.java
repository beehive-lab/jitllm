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
package org.beehive.jitllm.backend.tornado.ops;

import java.util.List;
import org.beehive.jitllm.backend.tornado.kernels.FragmentGemmKernels;
import org.beehive.jitllm.backend.tornado.kernels.TransformerBatchPrefillKernels;
import org.beehive.jitllm.backend.tornado.layers.FP16Projections;
import org.beehive.jitllm.backend.tornado.layers.PrefillFragments;
import org.beehive.jitllm.backend.tornado.layers.SplitKGemm;
import org.beehive.jitllm.backend.tornado.memory.BatchPrefillWorkspace;
import org.beehive.jitllm.backend.tornado.plan.WeightBindings;
import org.beehive.jitllm.backend.tornado.plan.prepacking.WeightPrepacking;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.program.op.MatMul;
import org.beehive.jitllm.runtime.backend.DeviceCapability;
import org.beehive.jitllm.runtime.tensor.DataType;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;

/**
 * The batched prefill on a tensor-core GPU over F16 weights, which need no decode. The JIT GEMMs
 * read them where they are: q, k and v in one launch ({@code gemmMMAQKV}), gate and up likewise
 * ({@code gemmMMAGateUp}), every other projection through {@link SplitKGemm}. On HIP's matrix
 * fragments q|k|v and gate|up run one fragment GEMM per weight into the packed rows instead. cuBLAS multiplies one
 * matrix per call, so under it q|k|v and gate|up are first copied into one contiguous buffer each
 * ({@link FP16Projections}), and the rest go to cuBLAS as they are. The subclass picks the GEMM.
 *
 * <p>The JIT GEMMs compute whole 128-row tiles, so they take the padded rows; cuBLAS multiplies
 * only the chunk's tokens.
 *
 * <p>Example: Llama-3.2-1B F16 on the JIT GEMMs uploads its weights once and copies none; on cuBLAS
 * it keeps a contiguous copy of q|k|v and of gate|up. At a chunk of 16, the JIT GEMMs run 128 rows
 * and cuBLAS 16.
 */
public abstract class Fp16MatMul implements Implementation {

    /** Whether the GEMMs are cuBLAS's ({@code true}) or the JIT ones ({@code false}). */
    protected abstract boolean nativeGemm();

    @Override
    public List<Fusion> fusions() {
        return TensorCoreSteps.FUSIONS;
    }

    /** Whether every projection of {@code step} is F16, so that it needs no decode. */
    protected static boolean f16(Step step) {
        for (MatMul m : step.matMuls()) {
            if (m.dataType() != DataType.F16) {
                return false;
            }
        }
        return true;
    }

    /** Whether {@code target} has tensor cores and every projection of {@code step} is F16. */
    protected static boolean tensorCoresOverF16(Step step, Target target) {
        return target.supports(DeviceCapability.TENSOR_CORE_MMA) && f16(step);
    }

    @Override
    public BatchPrefillWorkspace needs(List<Step> steps, Target target) {
        Sizes s = Sizes.of(steps);
        long splitKBytes = SplitKGemm.bytes(s.rows, s.widestSplit, nativeGemm());
        if (!nativeGemm()) {
            return BatchPrefillWorkspace.withoutResidencyChoice(splitKBytes);
        }
        // As the copies have always been charged: every projection's weights, although
        // only q|k|v and gate|up are copied.
        return new BatchPrefillWorkspace(
                s.weights,
                splitKBytes
                        + FP16Projections.residentBytes(s.weights)
                        + FP16Projections.workspaceBytes(
                                true,
                                s.nativeLibScratchContiguousSize,
                                s.rows,
                                s.widestSplit,
                                s.nativeLibContiguousProjectionCalls,
                                true),
                splitKBytes
                        + FP16Projections.workspaceBytes(
                                false,
                                s.nativeLibScratchContiguousSize,
                                s.rows,
                                s.widestSplit,
                                s.nativeLibContiguousProjectionCalls,
                                true));
    }

    @Override
    public Instance create(
            List<Step> steps, Target target, KernelContext context, WeightPrepacking prepacking) {
        Sizes s = Sizes.of(steps);
        SplitKGemm splitK = new SplitKGemm(context, s.rows, s.widestSplit, nativeGemm());
        FP16Projections nativeLibContiguousProjections =
                nativeGemm()
                        ? new FP16Projections(
                                context,
                                prepacking,
                                s.nativeLibScratchContiguousSize,
                                s.rows,
                                s.widestSplit,
                                FP16Projections.resident(target.policy(), s.weights),
                                s.nativeLibContiguousProjectionCalls,
                                true)
                        : null;
        return new Tasks(context, splitK, nativeLibContiguousProjections);
    }

    /** The primary's partial products and contiguous copies, split as the primary splits. */
    @Override
    public Instance narrowed(
            Instance primary,
            List<Step> steps,
            Target target,
            KernelContext context,
            WeightPrepacking prepacking) {
        Sizes s = Sizes.of(steps);
        Tasks wider = (Tasks) primary;
        return new Tasks(
                context,
                wider.splitK.narrowed(s.rows, s.widestSplit),
                wider.nativeLibContiguousProjections == null
                        ? null
                        : wider.nativeLibContiguousProjections.narrowed(s.rows, s.widestSplit));
    }

    /** The projections: in place on the JIT GEMMs, q|k|v and gate|up contiguous for cuBLAS. */
    private static final class Tasks extends TensorCoreSteps {

        private final SplitKGemm splitK;
        private final FP16Projections nativeLibContiguousProjections;

        Tasks(
                KernelContext context,
                SplitKGemm splitK,
                FP16Projections nativeLibContiguousProjections) {
            super(context);
            this.splitK = splitK;
            this.nativeLibContiguousProjections = nativeLibContiguousProjections;
        }

        @Override
        public Object[] buffers() {
            if (nativeLibContiguousProjections == null) {
                return new Object[] {splitK.partial()};
            }
            Object[] projectionBuffers = nativeLibContiguousProjections.buffers();
            Object[] all = new Object[projectionBuffers.length + 1];
            all[0] = splitK.partial();
            System.arraycopy(projectionBuffers, 0, all, 1, projectionBuffers.length);
            return all;
        }

        @Override
        protected MatMul project(
                TaskGraph graph,
                String task,
                Step step,
                Operands operands,
                WeightBindings bindings) {
            List<MatMul> matMuls = step.matMuls();
            MatMul first = matMuls.get(0);
            HalfFloatArray a = (HalfFloatArray) operands.activation(first.input());
            FloatArray c = (FloatArray) operands.activation(first.output());
            TornadoTensor[] w = weights(step, operands);
            if (matMuls.size() == 1) {
                // The JIT GEMMs choose their depth split from the padded rows.
                splitK.gemm(
                        graph,
                        task,
                        a,
                        w[0].asHalfFloatArray(),
                        c,
                        splitK.nativeGemm() ? step.tokens() : first.batchSize(),
                        first.rows(),
                        first.columns());
            } else if (nativeLibContiguousProjections != null) {
                nativeLibContiguousProjections.project(
                        graph, task, a, c, step.tokens(), first.columns(), w);
            } else if (fragments(matMuls)) {
                // One fragment GEMM per weight, each into its columns of the packed rows.
                int width = step.outputWidth();
                int offset = 0;
                for (int i = 0; i < matMuls.size(); i++) {
                    int n = matMuls.get(i).rows();
                    String part = i == 0 ? task : task + "Part" + i;
                    graph.task(
                            part,
                            FragmentGemmKernels::gemm,
                            context,
                            a,
                            w[i].asHalfFloatArray(),
                            c,
                            first.batchSize(),
                            n,
                            first.columns(),
                            1,
                            width,
                            offset);
                    grid(graph, part, mmaGrid(first.batchSize(), n));
                    offset += n;
                }
            } else if (matMuls.size() == 3) {
                graph.task(
                        task,
                        TransformerBatchPrefillKernels::gemmMMAQKV,
                        context,
                        a,
                        w[0].asHalfFloatArray(),
                        w[1].asHalfFloatArray(),
                        w[2].asHalfFloatArray(),
                        c,
                        first.batchSize(),
                        first.rows(),
                        matMuls.get(1).rows(),
                        first.columns());
            } else {
                graph.task(
                        task,
                        TransformerBatchPrefillKernels::gemmMMAGateUp,
                        context,
                        a,
                        w[0].asHalfFloatArray(),
                        w[1].asHalfFloatArray(),
                        c,
                        first.batchSize(),
                        first.rows(),
                        first.columns());
            }
            return first;
        }

        /**
         * Whether q|k|v or gate|up run as one fragment GEMM per weight: on HIP's matrix fragments
         * ({@link PrefillFragments}), when every output is whole 128-column tiles and the depth
         * whole 32-wide steps.
         */
        private static boolean fragments(List<MatMul> matMuls) {
            if (!PrefillFragments.enabled() || matMuls.get(0).columns() % 32 != 0) {
                return false;
            }
            for (MatMul m : matMuls) {
                if (m.rows() % 128 != 0) {
                    return false;
                }
            }
            return true;
        }

        @Override
        protected void addProjectionGrids(GridScheduler scheduler) {
            splitK.addGrids(scheduler);
            if (nativeLibContiguousProjections != null) {
                nativeLibContiguousProjections.addGrids(scheduler);
            }
        }
    }

    /**
     * The sizes the GEMMs need: every projection's weights, the rows, the widest output a
     * one-matrix GEMM writes (sizing the split GEMM's partial products), and of the q|k|v and
     * gate|up projections, which cuBLAS reads contiguous, the largest and how many there are.
     */
    private record Sizes(
            long weights,
            int rows,
            int widestSplit,
            long nativeLibScratchContiguousSize,
            int nativeLibContiguousProjectionCalls) {

        static Sizes of(List<Step> steps) {
            long weights = 0;
            int rows = 0;
            int widestSplit = 0;
            long nativeLibScratchContiguousSize = 0;
            int nativeLibContiguousProjectionCalls = 0;
            for (Step step : steps) {
                List<MatMul> matMuls = step.matMuls();
                if (matMuls.isEmpty()) {
                    continue;
                }
                weights += step.weights();
                rows = matMuls.get(0).batchSize();
                if (TensorCoreSteps.startsNativeLibContiguousProjection(matMuls.get(0))) {
                    nativeLibScratchContiguousSize =
                            Math.max(nativeLibScratchContiguousSize, step.weights());
                    nativeLibContiguousProjectionCalls++;
                } else {
                    widestSplit = Math.max(widestSplit, step.outputWidth());
                }
            }
            return new Sizes(
                    weights,
                    rows,
                    widestSplit,
                    nativeLibScratchContiguousSize,
                    nativeLibContiguousProjectionCalls);
        }
    }
}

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
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsQ8_0Packed;
import org.beehive.jitllm.backend.tornado.kernels.TransformerSkinnyKernels;
import org.beehive.jitllm.backend.tornado.layers.PackedActivationTasks;
import org.beehive.jitllm.backend.tornado.layers.PrefillFamily;
import org.beehive.jitllm.backend.tornado.plan.WeightBindings;
import org.beehive.jitllm.backend.tornado.plan.prepacking.WeightPrepacking;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.program.op.MatMul;
import org.beehive.jitllm.runtime.backend.DeviceCapability;
import org.beehive.jitllm.runtime.tensor.DataType;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.WorkerGrid;
import uk.ac.manchester.tornado.api.WorkerGrid1D;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

// @formatter:off
/**
 * The projections of a prefill family at most {@link TransformerSkinnyKernels#MAX_ROWS} rows wide,
 * read once per pass instead of padded to a 128-row tensor-core tile.
 *
 * <p>Such a family is the speculative verifier's: the last token and the drafted ones, a few
 * positions of one sequence. The other steps of a layer (the RMS norms, the residual adds, SwiGLU)
 * are {@link TensorCoreSteps}'s, so a layer differs from the tensor-core build only in which kernel
 * runs each projection. A wider family never selects this implementation, so the prefill of a
 * prompt is unchanged.
 *
 * <p>Weights: FP16, or Q8_0 in either the file's layout or prepacked. A step with any other type is
 * left to the next candidate.
 */
// @formatter:on
public final class SkinnyMatMul implements Implementation {

    /**
     * {@code false} runs Q8_0 projections in floating point over the FP16 activation rather than as
     * decode does, quantized and in {@code dp4a}. For comparison; not a user option.
     */
    public static final String INTEGER_DOT_PROPERTY = "jitllm.speculative.integerDot";

    @Override
    public String library() {
        return "none";
    }

    @Override
    public List<Fusion> fusions() {
        return TensorCoreSteps.FUSIONS;
    }

    @Override
    public boolean accepts(Step step, Target target) {
        if (step.tokens() > TransformerSkinnyKernels.MAX_ROWS
                || !target.supports(DeviceCapability.TENSOR_CORE_MMA)) {
            return false;
        }
        for (MatMul m : step.matMuls()) {
            if (m.dataType() != DataType.F16 && m.dataType() != DataType.Q8_0) {
                return false;
            }
        }
        return true;
    }

    @Override
    public Instance create(
            List<Step> steps, Target target, KernelContext context, WeightPrepacking prepacking) {
        return new Tasks(context, prepacking);
    }

    private static final class Tasks extends TensorCoreSteps {

        private final WeightPrepacking prepacking;
        private final java.util.Map<String, WorkerGrid> projectionGrids =
                new java.util.LinkedHashMap<>();

        Tasks(KernelContext context, WeightPrepacking prepacking) {
            super(context);
            this.prepacking = prepacking;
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
            FloatArray out = (FloatArray) operands.activation(first.output());
            TornadoTensor[] w = weights(step, operands);
            int rows = step.tokens();
            int stride = step.outputWidth();
            int offset = 0;
            // Q8_0 in the file's layout reads the activation quantized as decode's does, once for
            // the step's projections.
            IntArray quants = null;
            FloatArray scales = null;
            if (integerDot(matMuls, w)) {
                int n = first.columns();
                quants = PrefillFamily.own(graph, new IntArray(rows * n / 4));
                scales = PrefillFamily.own(graph, new FloatArray(rows * n / 32));
                graph.transferToDevice(DataTransferMode.FIRST_EXECUTION, quants, scales);
                String quantize = task + "_quantize";
                graph.task(
                        quantize,
                        TransformerSkinnyKernels::skinnyQuantizeQ8Blocks,
                        context,
                        a,
                        quants,
                        scales,
                        n);
                WorkerGrid1D grid = new WorkerGrid1D(rows * n);
                grid.setLocalWork(32, 1, 1);
                projectionGrids.put(graph.getTaskGraphName() + "." + quantize, grid);
            }
            for (int i = 0; i < matMuls.size(); i++) {
                MatMul m = matMuls.get(i);
                String name = i == 0 ? task : task + "_" + i;
                int n = m.columns();
                int d = m.rows();
                WorkerGrid1D grid;
                if (m.dataType() == DataType.F16) {
                    graph.task(
                            name,
                            TransformerSkinnyKernels::skinnyMatMulF16,
                            context,
                            a,
                            w[i].asHalfFloatArray(),
                            out,
                            n,
                            d,
                            rows,
                            stride,
                            offset);
                    grid = warpPerRow(d);
                } else if (prepacking != null && prepacking.prepacked(w[i])) {
                    graph.task(
                            name,
                            TransformerSkinnyKernels::skinnyMatMulQ8_0Packed,
                            context,
                            a,
                            w[i].asByteArray(),
                            out,
                            n,
                            d,
                            rows,
                            stride,
                            offset);
                    int tokenGroups =
                            (rows + TransformerSkinnyKernels.PACKED_TOKENS - 1)
                                    / TransformerSkinnyKernels.PACKED_TOKENS;
                    grid =
                            new WorkerGrid1D(
                                    d
                                            / 8
                                            * tokenGroups
                                            * TransformerComputeKernelsQ8_0Packed.LOCAL);
                    grid.setLocalWork(TransformerComputeKernelsQ8_0Packed.LOCAL, 1, 1);
                } else if (quants != null) {
                    graph.task(
                            name,
                            TransformerSkinnyKernels::skinnyMatMulQ8_0DP4A,
                            context,
                            quants,
                            scales,
                            w[i].asByteArray(),
                            out,
                            n,
                            d,
                            rows,
                            stride,
                            offset);
                    grid = warpPerRow(d);
                } else {
                    graph.task(
                            name,
                            TransformerSkinnyKernels::skinnyMatMulQ8_0,
                            context,
                            a,
                            w[i].asByteArray(),
                            out,
                            n,
                            d,
                            rows,
                            stride,
                            offset);
                    grid = warpPerRow(d);
                }
                projectionGrids.put(graph.getTaskGraphName() + "." + name, grid);
                offset += d;
            }
            return first;
        }

        /**
         * Whether every projection of the step is Q8_0 in the file's layout and the device lowers
         * {@code dp4a}: decode's integer dot product. {@link #INTEGER_DOT_PROPERTY} {@code false}
         * keeps the floating-point kernel.
         */
        private boolean integerDot(List<MatMul> matMuls, TornadoTensor[] w) {
            if ("false".equalsIgnoreCase(System.getProperty(INTEGER_DOT_PROPERTY))
                    || !PackedActivationTasks.supported()) {
                return false;
            }
            for (int i = 0; i < matMuls.size(); i++) {
                if (matMuls.get(i).dataType() != DataType.Q8_0
                        || (prepacking != null && prepacking.prepacked(w[i]))
                        || matMuls.get(i).columns() % 32 != 0) {
                    return false;
                }
            }
            return true;
        }

        private static WorkerGrid1D warpPerRow(int d) {
            WorkerGrid1D grid = new WorkerGrid1D(d * 32);
            grid.setLocalWork(32, 1, 1);
            return grid;
        }

        @Override
        protected WorkerGrid projectionGrid(MatMul first, Step step) {
            return null;
        }

        @Override
        protected void addProjectionGrids(GridScheduler scheduler) {
            projectionGrids.forEach(scheduler::addWorkerGrid);
        }
    }
}

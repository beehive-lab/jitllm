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
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;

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

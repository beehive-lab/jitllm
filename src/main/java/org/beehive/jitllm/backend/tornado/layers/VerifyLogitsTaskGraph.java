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
package org.beehive.jitllm.backend.tornado.layers;

import org.beehive.jitllm.backend.tornado.kernels.TransformerBatchPrefillKernels;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsQ8_0Packed;
import org.beehive.jitllm.backend.tornado.kernels.TransformerSkinnyKernels;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.backend.tornado.workspace.TornadoWorkspace;
import org.beehive.jitllm.inference.weights.tornado.TornadoWeights;
import org.beehive.jitllm.model.Configuration;
import org.beehive.jitllm.runtime.tensor.DataType;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.ImmutableTaskGraph;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.WorkerGrid1D;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

// @formatter:off
/**
 * The speculative verifier's logits: for each of the verify family's rows, the final RMS norm, the
 * vocabulary projection and the argmax, so only {@code rows} token ids come back to the host.
 *
 * <p>Row {@code r} holds the hidden state after position {@code start + r}, so its argmax is the
 * target's next token there: the token that position {@code start + r + 1} must hold for a draft to
 * be accepted. The projection reads each vocabulary weight once for every row ({@link
 * TransformerSkinnyKernels}); the norm and its FP16 cast are the prefill layers' own kernels.
 *
 * <p>The graph comes after the decode logits graph and takes the vocabulary weights from it, so the
 * plan holds one copy. Its own buffers are sized to its rows: the normed rows, the logits and the
 * tokens.
 */
// @formatter:on
public final class VerifyLogitsTaskGraph {

    /** Lanes of the RMS reduction and of the argmax, per row. */
    private static final int LOCAL = 256;

    private final ImmutableTaskGraph graph;
    private final java.util.Map<String, WorkerGrid1D> grids = new java.util.LinkedHashMap<>();
    private final IntArray tokens;

    /**
     * @param lastVerifyLayer the verify family's last layer graph, which leaves the rows' hidden
     *     states in {@code wrapXBatch}
     * @param rows the verify family's rows
     */
    public VerifyLogitsTaskGraph(
            TornadoWorkspace workspace,
            TornadoWeights weights,
            Configuration config,
            String lastVerifyLayer,
            int rows) {
        int dim = config.dim();
        int vocabulary = config.vocabularySize();
        TornadoTensor wcls = weights.wclsByteArray;
        FloatArray rmsWeight = weights.rms_final_weight_as_floatArray.asFloatArray();
        KernelContext context = new KernelContext();
        FloatArray scale = new FloatArray(rows);
        HalfFloatArray normed = new HalfFloatArray(rows * dim);
        FloatArray logits = new FloatArray(rows * vocabulary);
        this.tokens = new IntArray(rows);

        String name = GraphNames.VERIFY_LOGITS;
        TaskGraph g = new TaskGraph(name);
        g.consumeFromDevice(lastVerifyLayer, workspace.wrapXBatch);
        g.consumeFromDevice(GraphNames.LOGITS, wcls.deviceArray());
        g.transferToDevice(
                DataTransferMode.FIRST_EXECUTION,
                context,
                rmsWeight,
                scale,
                normed,
                logits,
                tokens);
        g.task(
                "verify_rms",
                TransformerBatchPrefillKernels::batchedRmsReduceParallel,
                context,
                workspace.wrapXBatch,
                scale,
                dim,
                config.rmsNormEps(),
                LOCAL);
        g.task(
                "verify_rms_apply",
                TransformerBatchPrefillKernels::batchedRmsApplyFP16,
                context,
                normed,
                workspace.wrapXBatch,
                rmsWeight,
                scale,
                dim);
        WorkerGrid1D projection;
        if (wcls.dataType() == DataType.F16) {
            g.task(
                    "verify_vocab",
                    TransformerSkinnyKernels::skinnyMatMulF16,
                    context,
                    normed,
                    wcls.asHalfFloatArray(),
                    logits,
                    dim,
                    vocabulary,
                    rows,
                    vocabulary,
                    0);
            projection = warpPerRow(vocabulary);
        } else if (wcls.dataType() == DataType.Q8_0
                && workspace.prepacking != null
                && workspace.prepacking.prepacked(wcls)) {
            g.task(
                    "verify_vocab",
                    TransformerSkinnyKernels::skinnyMatMulQ8_0Packed,
                    context,
                    normed,
                    wcls.asByteArray(),
                    logits,
                    dim,
                    vocabulary,
                    rows,
                    vocabulary,
                    0);
            int tokenGroups =
                    (rows + TransformerSkinnyKernels.PACKED_TOKENS - 1)
                            / TransformerSkinnyKernels.PACKED_TOKENS;
            projection =
                    new WorkerGrid1D(
                            vocabulary
                                    / 8
                                    * tokenGroups
                                    * TransformerComputeKernelsQ8_0Packed.LOCAL);
            projection.setLocalWork(TransformerComputeKernelsQ8_0Packed.LOCAL, 1, 1);
        } else if (wcls.dataType() == DataType.Q8_0) {
            g.task(
                    "verify_vocab",
                    TransformerSkinnyKernels::skinnyMatMulQ8_0,
                    context,
                    normed,
                    wcls.asByteArray(),
                    logits,
                    dim,
                    vocabulary,
                    rows,
                    vocabulary,
                    0);
            projection = warpPerRow(vocabulary);
        } else {
            throw new IllegalStateException(
                    "speculative verification projects F16 or Q8_0 vocabulary weights, not "
                            + wcls.dataType());
        }
        g.task(
                "verify_argmax",
                TransformerSkinnyKernels::rowArgmax,
                context,
                logits,
                tokens,
                vocabulary,
                LOCAL);
        g.transferToHost(DataTransferMode.EVERY_EXECUTION, tokens);
        this.graph = g.snapshot();

        String p = name + ".";
        grids.put(p + "verify_rms", grid(rows * LOCAL, LOCAL));
        grids.put(p + "verify_rms_apply", grid(rows * dim, LOCAL));
        grids.put(p + "verify_vocab", projection);
        grids.put(p + "verify_argmax", grid(rows * LOCAL, LOCAL));
    }

    private static WorkerGrid1D warpPerRow(int d) {
        return grid(d * 32, 32);
    }

    private static WorkerGrid1D grid(int global, int local) {
        WorkerGrid1D g = new WorkerGrid1D(global);
        g.setLocalWork(local, 1, 1);
        return g;
    }

    public ImmutableTaskGraph getImmutableTaskGraph() {
        return graph;
    }

    /** Adds this graph's workers to {@code scheduler}. */
    public void updateGridScheduler(GridScheduler scheduler) {
        grids.forEach(scheduler::addWorkerGrid);
    }

    /** The rows' argmax tokens, on the host after each execution. */
    public IntArray tokens() {
        return tokens;
    }
}

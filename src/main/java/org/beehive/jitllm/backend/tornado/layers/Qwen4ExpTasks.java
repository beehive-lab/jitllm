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

import org.beehive.jitllm.backend.tornado.kernels.Gemma4Kernels;
import org.beehive.jitllm.backend.tornado.kernels.Qwen4ExpKernels;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsQ6_K;
import org.beehive.jitllm.backend.tornado.scheduling.WorkerGridFactory;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.runtime.tensor.DataType;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.WorkerGrid;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

/**
 * The {@code qwen4exp} projections the {@code qwen35} layers do not run, dispatched on the weight's
 * own representation, and the grids of the frame's tasks.
 */
final class Qwen4ExpTasks {

    /** Lanes of a reduction workgroup. */
    static final int LOCAL = 256;

    /**
     * Lanes of a single-token {@code groupedRmsNorm} workgroup. A group is one {@code dim}-wide
     * stream and a token has only {@code hc} of them, so a decode step's norm is {@code hc}
     * workgroups, and at {@link #LOCAL} lanes each lane walked eight elements of each pass. A
     * chunk's norm has thousands of groups and keeps {@link #LOCAL}: 1024 lanes measured twice as
     * slow there.
     */
    static final int NORM_LOCAL = 1024;

    /** The {@code groupedRmsNorm} workgroup width of a frame one token or a chunk wide. */
    static int normLocal(boolean batch) {
        return batch ? LOCAL : NORM_LOCAL;
    }

    /** Lanes of an elementwise workgroup. */
    static final int ELEMENTWISE = 128;

    private Qwen4ExpTasks() {}

    /**
     * Rows at most this long take a warp each; longer ones a workgroup. The hyper-connection up
     * projection's rows are one Q6_K super-block (256), where a workgroup leaves all but a handful
     * of lanes idle; the down and inject projections' rows are 8192 long and few (256 and 4), where
     * a warp each leaves the device nearly empty.
     */
    static final int WARP_ROW_MAX = 1024;

    /** {@code out = w . x}, one token: {@code d} rows of {@code n}; grid {@link #matVecGrid}. */
    static void matVec(
            TaskGraph graph,
            String name,
            KernelContext context,
            TornadoTensor w,
            FloatArray x,
            FloatArray out,
            int n,
            int d) {
        boolean warp = n <= WARP_ROW_MAX;
        switch (w.dataType()) {
            case Q8_0 -> {
                if (warp) {
                    graph.task(
                            name,
                            Qwen4ExpKernels::matVecQ8_0WarpQuarter,
                            context,
                            x,
                            out,
                            w.asByteArray(),
                            n,
                            d);
                } else {
                    graph.task(
                            name,
                            Qwen4ExpKernels::matVecQ8_0,
                            context,
                            x,
                            out,
                            w.asByteArray(),
                            n,
                            d,
                            LOCAL);
                }
            }
            case Q6_K -> {
                if (shortRows(w, n)) {
                    graph.task(
                            name,
                            TransformerComputeKernelsQ6_K::matrixVectorQ6_KWarpShortRows,
                            context,
                            x,
                            out,
                            w.asByteArray(),
                            n,
                            d);
                } else if (warp) {
                    graph.task(
                            name,
                            TransformerComputeKernelsQ6_K::matrixVectorQ6_KWarp,
                            context,
                            x,
                            out,
                            w.asByteArray(),
                            n,
                            d);
                } else {
                    graph.task(
                            name,
                            Qwen4ExpKernels::matVecQ6_K,
                            context,
                            x,
                            out,
                            w.asByteArray(),
                            n,
                            d,
                            LOCAL);
                }
            }
            case F16 -> {
                if (warp) {
                    graph.task(
                            name,
                            Qwen4ExpKernels::matVecF16Warp,
                            context,
                            x,
                            out,
                            w.asHalfFloatArray(),
                            n,
                            d);
                } else {
                    graph.task(
                            name,
                            Qwen4ExpKernels::matVecF16,
                            context,
                            x,
                            out,
                            w.asHalfFloatArray(),
                            n,
                            d,
                            LOCAL);
                }
            }
            default -> throw unsupported(name, w);
        }
    }

    /** {@code outB[b] = w . xB[b]} for the chunk's active rows. */
    static void matVecBatch(
            TaskGraph graph,
            String name,
            KernelContext context,
            TornadoTensor w,
            FloatArray xB,
            FloatArray outB,
            int n,
            int d,
            IntArray batchInfo) {
        switch (w.dataType()) {
            case Q8_0 ->
                    graph.task(
                            name,
                            Qwen4ExpKernels::matVecBatchQ8_0,
                            context,
                            xB,
                            outB,
                            w.asByteArray(),
                            n,
                            d,
                            batchInfo,
                            LOCAL);
            case Q6_K ->
                    graph.task(
                            name,
                            Qwen4ExpKernels::matVecBatchQ6_K,
                            context,
                            xB,
                            outB,
                            w.asByteArray(),
                            n,
                            d,
                            batchInfo,
                            LOCAL);
            case F16 ->
                    graph.task(
                            name,
                            Qwen4ExpKernels::matVecBatchF16,
                            context,
                            xB,
                            outB,
                            w.asHalfFloatArray(),
                            n,
                            d,
                            batchInfo,
                            LOCAL);
            default -> throw unsupported(name, w);
        }
    }

    private static UnsupportedOperationException unsupported(String task, TornadoTensor w) {
        return new UnsupportedOperationException(
                "qwen4exp task '"
                        + task
                        + "' has no device kernel for "
                        + w.dataType()
                        + "; it is not converted to get one");
    }

    /** Rows per workgroup of the single-token {@link #matVec} kernels, a warp each. */
    static final int WARP_ROWS = Gemma4Kernels.WARP_ROWS_PER_GROUP;

    /**
     * Whether {@link #matVec} runs {@code w} through {@code matrixVectorQ6_KWarpShortRows}: Q6_K
     * rows of fewer than 32 warp units (a power of two), which several rows share a warp.
     */
    static boolean shortRows(TornadoTensor w, int n) {
        int units = n / 32;
        return w.dataType() == DataType.Q6_K && units < 32 && Integer.bitCount(units) == 1;
    }

    /** The grid of a single-token {@link #matVec} of {@code w}: {@code d} rows of {@code n}. */
    static WorkerGrid matVecGrid(TornadoTensor w, int n, int d) {
        if (shortRows(w, n)) {
            int rowsPerGroup = WARP_ROWS * (32 / (n / 32));
            return groups((d + rowsPerGroup - 1) / rowsPerGroup);
        }
        return n <= WARP_ROW_MAX
                ? WorkerGridFactory.genericWorker((d + WARP_ROWS - 1) / WARP_ROWS * LOCAL, LOCAL)
                : groups(d);
    }

    /** {@code groups} workgroups of {@link #LOCAL} lanes. */
    static WorkerGrid groups(int groups) {
        return WorkerGridFactory.genericWorker(groups * LOCAL, LOCAL);
    }

    /** {@code groups} workgroups of {@code local} lanes, for {@code groupedRmsNorm}. */
    static WorkerGrid normGroups(int groups, int local) {
        return WorkerGridFactory.genericWorker(groups * local, local);
    }

    /** The grid of {@link #matVecBatch} over {@code rows} padded rows. */
    static WorkerGrid batchRows(int d, int rows) {
        int tiles = (rows + Qwen4ExpKernels.ROWS - 1) / Qwen4ExpKernels.ROWS;
        return groups(d * tiles);
    }

    /** At least {@code n} lanes, in whole {@link #ELEMENTWISE} workgroups. */
    static WorkerGrid elementwise(int n) {
        return WorkerGridFactory.genericWorker(
                (n + ELEMENTWISE - 1) / ELEMENTWISE * ELEMENTWISE, ELEMENTWISE);
    }
}

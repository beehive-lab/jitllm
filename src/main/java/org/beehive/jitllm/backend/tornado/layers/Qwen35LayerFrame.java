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

import java.util.List;
import java.util.function.UnaryOperator;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;

// @formatter:off
/**
 * What a family built on {@code qwen35} puts around each block in place of {@code qwen35}'s
 * pre-norms and residual adds, in the single-token or the batched layers alike.
 *
 * <p>The contract it keeps with the layers: {@link #appendBlockInput} writes the block's normalized
 * input where the norm would have ({@code wrapXb}, or the chunk's {@code wrapNormedBatch}) and
 * zeroes the residual stream ({@code wrapX}, {@code wrapXBatch}). The block's projections fold
 * their output into that stream as they always do, so after the block it holds the block's output
 * alone, which {@link #appendBlockOutput} takes from there. The layers quantize the block input
 * exactly as they quantize a norm's output.
 *
 * <p>A family supplies one through its feed-forward ({@code Qwen35FeedForward.frame()}), the one
 * object every variant of these layer graphs already receives.
 */
// @formatter:on
public interface Qwen35LayerFrame {

    /**
     * A chunk-wide projection {@code out[b] = w . x[b]} of {@code outputs} over {@code inputs}, by
     * whatever kernel the layer graph picks for its own projections (the int8 or FP16 tensor-core
     * GEMMs where the shape tiles), which also schedules it.
     */
    @FunctionalInterface
    interface BatchProjector {
        void project(
                TaskGraph graph,
                String task,
                org.beehive.jitllm.backend.tornado.tensor.TornadoTensor w,
                uk.ac.manchester.tornado.api.types.arrays.FloatArray x,
                uk.ac.manchester.tornado.api.types.arrays.FloatArray out,
                int inputs,
                int outputs);
    }

    /**
     * The batched-prefill layer graph's projector, for the layer about to be appended; a frame that
     * projects through it registers no grids of its own for those tasks. Default: unused.
     */
    default void batchProjector(BatchProjector projector) {}

    /**
     * A paged key/value sequence as the attention kernels address one: which positions, through
     * which block table, in which layer and with which block geometry.
     */
    record KeyValuePages(
            uk.ac.manchester.tornado.api.types.arrays.IntArray positionHolder,
            uk.ac.manchester.tornado.api.types.arrays.IntArray blockTable,
            int layer,
            int blockCfg,
            int blockStride) {}

    /**
     * What layer {@code layerIndex}'s decode attention reads, given the {@code cache} it appended
     * to: the cache itself, or, for a family whose attention is sparse, the positions chosen by
     * tasks appended here, which read the block input.
     */
    default KeyValuePages appendSelection(
            TaskGraph layer,
            KernelContext context,
            int layerIndex,
            KeyValuePages cache,
            UnaryOperator<String> tn) {
        return cache;
    }

    /**
     * What a chunk's dense attention covers in layer {@code layerIndex}: the chunk's own holder,
     * {@code [first position, rows, slot]}, or one with fewer rows, for a family that attends
     * sparsely past a limit and appends the attention of the others in {@link
     * #appendSparseAttention}.
     */
    default uk.ac.manchester.tornado.api.types.arrays.IntArray denseRows(
            int layerIndex, uk.ac.manchester.tornado.api.types.arrays.IntArray chunk) {
        return chunk;
    }

    /** After a chunk's dense attention, the attention of the rows it left out. */
    default void appendSparseAttention(
            TaskGraph layer, KernelContext context, int layerIndex, KeyValuePages cache) {}

    /** Before layer {@code layerIndex}'s mixer ({@code feedForward} false) or feed-forward. */
    void appendBlockInput(
            TaskGraph layer,
            KernelContext context,
            int layerIndex,
            boolean feedForward,
            UnaryOperator<String> tn);

    /** After layer {@code layerIndex}'s mixer or feed-forward. */
    void appendBlockOutput(
            TaskGraph layer,
            KernelContext context,
            int layerIndex,
            boolean feedForward,
            UnaryOperator<String> tn);

    /** Layer {@code layerIndex}'s tensors, uploaded with the layer's own. */
    List<Object> layerWeights(int layerIndex);

    /** Device buffers allocated by the first layer graph and passed along by every later one. */
    Object[] scratch();

    /** Buffers the host stages before every execution, uploaded by the first layer graph. */
    Object[] perExecution();

    /**
     * The subset of {@link #scratch} a sequence carries from one token to the next, like the
     * delta-net state: the decode graphs take it from the last batch-prefill graph, through the
     * decode activation, rather than allocating their own.
     */
    default Object[] recurrent() {
        return new Object[0];
    }

    /** The subset of {@link #scratch} later graphs read, persisted by each layer graph. */
    Object[] persisted();

    /** Whether the delta-net readout is gated by a logistic rather than a SiLU. */
    boolean logisticDeltaNetGate();

    /** Grids of layer {@code layerIndex}'s frame tasks, whose qualified names start with prefix. */
    void addWorkerGrids(GridScheduler scheduler, String prefix, int layerIndex);
}

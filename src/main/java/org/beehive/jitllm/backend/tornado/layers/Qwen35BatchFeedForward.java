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
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;

// @formatter:off
/**
 * A feed-forward that replaces the dense SwiGLU in the batched-prefill {@code qwen35} layers, for a
 * family built on {@code qwen35}.
 *
 * <p>It reads the normalized chunk and its int8 quantization for the tensor cores, and adds its
 * result into the chunk's residual stream {@code wrapXBatch}. The layer graphs own the graph
 * structure; this adds the tasks, names the weights and scratch they bind, and registers their
 * grids.
 */
// @formatter:on
public interface Qwen35BatchFeedForward {

    /** Adds layer {@code layerIndex}'s feed-forward tasks. */
    void appendTasks(TaskGraph layer, KernelContext context, int layerIndex);

    /** Layer {@code layerIndex}'s tensors, in place of the dense gate, up and down. */
    List<Object> layerWeights(int layerIndex);

    /** The chunk's scratch, bound by every layer graph in turn. */
    Object[] scratch();

    /** Grids of one layer's feed-forward tasks, whose qualified names start with {@code prefix}. */
    void addWorkerGrids(GridScheduler scheduler, String prefix);

    /** {@link #addWorkerGrids(GridScheduler, String)} for layer {@code layerIndex}'s tensors. */
    default void addWorkerGrids(GridScheduler scheduler, String prefix, int layerIndex) {
        addWorkerGrids(scheduler, prefix);
    }

    /**
     * Whether its tasks read the chunk's int8 quantization, which only a device with int8 tensor
     * cores writes. On Metal {@code qwen4exp}'s experts read the FP32 chunk.
     */
    default boolean readsInt8Activation() {
        return true;
    }

    /**
     * What the family puts around each block in place of the {@code qwen35} norms and residual
     * adds, or {@code null} for those.
     */
    default Qwen35LayerFrame frame() {
        return null;
    }

    /** Runs on the host before layer {@code layerIndex}'s graph executes. */
    default void beforeLayerGraph(int layerIndex) {}
}

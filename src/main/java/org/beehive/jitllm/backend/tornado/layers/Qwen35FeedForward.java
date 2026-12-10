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
 * A feed-forward that replaces the dense SwiGLU in the single-token {@code qwen35} layers, for a
 * family built on {@code qwen35}.
 *
 * <p>It reads the normalized activation {@code wrapXb} and its quantization per 32-block, and adds
 * its result into the residual stream {@code wrapX}. The layer graphs own the graph structure; this
 * adds the tasks, names the weights and scratch they bind, and registers their grids.
 */
// @formatter:on
public interface Qwen35FeedForward {

    /** Adds layer {@code layerIndex}'s feed-forward tasks, each named through {@code tn}. */
    void appendTasks(
            TaskGraph layer, KernelContext context, int layerIndex, UnaryOperator<String> tn);

    /** Layer {@code layerIndex}'s tensors, in place of the dense gate, up and down. */
    List<Object> layerWeights(int layerIndex);

    /** The scratch every layer graph binds in turn. */
    Object[] scratch();

    /** Grids of one layer's feed-forward tasks, whose qualified names start with {@code prefix}. */
    void addWorkerGrids(GridScheduler scheduler, String prefix);

    /**
     * Grids of layer {@code layerIndex}'s feed-forward tasks: for a family whose kernels, and so
     * whose grids, follow each layer's tensor types.
     */
    default void addWorkerGrids(GridScheduler scheduler, String prefix, int layerIndex) {
        addWorkerGrids(scheduler, prefix);
    }

    /**
     * What the family puts around each block in place of the {@code qwen35} norms and residual
     * adds, or {@code null} for those.
     */
    default Qwen35LayerFrame frame() {
        return null;
    }

    /**
     * Whether its tasks read the 32-block quantization of {@code wrapXb}, which only a device with
     * packed integer dot products writes. {@code qwen35moe}'s experts do; {@code qwen4exp}'s read
     * {@code wrapXb} itself.
     */
    default boolean readsQuantizedActivation() {
        return true;
    }

    // ── staged experts: a layer split after routing ───────────────────────────

    /**
     * Whether each layer runs as two graphs with a host step between: the first ends with the
     * routing, the host copies the chosen experts' weights where the second reads them ({@link
     * Qwen4ExpExpertStaging}). The other methods below are asked only when it does.
     */
    default boolean stagesExperts() {
        return false;
    }

    /** Whether layer {@code layerIndex} is one of the staged layers ({@link #stagesExperts()}). */
    default boolean stagesExperts(int layerIndex) {
        return stagesExperts();
    }

    /** The routing tasks, which end the layer's first graph. */
    default void appendRoutingTasks(
            TaskGraph layer, KernelContext context, int layerIndex, UnaryOperator<String> tn) {
        throw new UnsupportedOperationException(getClass().getSimpleName() + " stages no experts");
    }

    /** What the first graph copies to the host for the host step. */
    default Object[] routingResult() {
        return new Object[0];
    }

    /** The host step between layer {@code layerIndex}'s two graphs. */
    default void stageExperts(int layerIndex) {}

    /** The expert tasks, which open the layer's second graph. */
    default void appendExpertTasks(
            TaskGraph layer, KernelContext context, int layerIndex, UnaryOperator<String> tn) {
        throw new UnsupportedOperationException(getClass().getSimpleName() + " stages no experts");
    }

    /** Layer {@code layerIndex}'s weights the second graph reads. */
    default List<Object> expertGraphWeights(int layerIndex) {
        return List.of();
    }

    /** What the host step writes and the second graph reads in place. */
    default Object[] stagedArrays() {
        return new Object[0];
    }

    /** What the second graph reads and nothing writes, uploaded once. */
    default Object[] expertGraphConstants() {
        return new Object[0];
    }

    /**
     * Grids of the tasks of layer {@code layerIndex}'s second graph, whose qualified names start
     * with {@code prefix}.
     */
    default void addExpertWorkerGrids(GridScheduler scheduler, String prefix, int layerIndex) {}
}

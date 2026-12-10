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

/**
 * The {@code qwen4exp} batched-prefill feed-forward: {@code qwen35moe}'s grouped expert GEMMs,
 * unchanged, with the {@link Qwen4ExpFrame} around the block.
 */
public final class Qwen4ExpBatchFeedForward implements Qwen35BatchFeedForward {

    private final Qwen35MoeBatchFeedForward experts;
    private final Qwen4ExpFrame frame;

    public Qwen4ExpBatchFeedForward(Qwen35MoeBatchFeedForward experts, Qwen4ExpFrame frame) {
        this.experts = experts;
        this.frame = frame;
    }

    @Override
    public Qwen35LayerFrame frame() {
        return frame;
    }

    @Override
    public void appendTasks(TaskGraph layer, KernelContext context, int layerIndex) {
        experts.appendTasks(layer, context, layerIndex);
    }

    @Override
    public List<Object> layerWeights(int layerIndex) {
        return experts.layerWeights(layerIndex);
    }

    @Override
    public Object[] scratch() {
        return experts.scratch();
    }

    @Override
    public void addWorkerGrids(GridScheduler scheduler, String prefix) {
        experts.addWorkerGrids(scheduler, prefix);
    }

    @Override
    public void addWorkerGrids(GridScheduler scheduler, String prefix, int layerIndex) {
        experts.addWorkerGrids(scheduler, prefix, layerIndex);
    }

    @Override
    public boolean readsInt8Activation() {
        return experts.readsInt8Activation();
    }
}

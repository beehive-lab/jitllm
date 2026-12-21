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
package org.beehive.jitllm.backend.tornado.layers.museglimmer;

import org.beehive.jitllm.backend.tornado.kernels.MuseGlimmerKernels;
import org.beehive.jitllm.backend.tornado.layers.Activation;
import org.beehive.jitllm.backend.tornado.layers.ActivationTaskGraph;
import org.beehive.jitllm.backend.tornado.layers.GraphNames;
import org.beehive.jitllm.backend.tornado.scheduling.WorkerGridFactory;
import org.beehive.jitllm.backend.tornado.workspace.TornadoWorkspaces;
import org.beehive.jitllm.inference.state.MuseGlimmerState;
import org.beehive.jitllm.inference.weights.tornado.MuseGlimmerTornadoWeights;
import org.beehive.jitllm.model.museglimmer.MuseGlimmerConfiguration;
import org.beehive.jitllm.runtime.tensor.DataType;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.ImmutableTaskGraph;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;

/**
 * One token's embedding row decoded on the device and divided by its root mean square, which is
 * what the first layer reads. After a batched prefill the graph also passes the key/value cache
 * along, as {@code BatchDecodeActivation} does.
 */
public final class MuseGlimmerActivation implements ActivationTaskGraph {

    private final String name;
    private final int dim;
    private final ImmutableTaskGraph graph;

    private MuseGlimmerActivation(
            String name,
            MuseGlimmerState state,
            MuseGlimmerTornadoWeights weights,
            MuseGlimmerConfiguration config,
            String lastPrefillGraph) {
        this.name = name;
        this.dim = config.dim();
        var ws = state.workspace;
        DataType embedding = weights.getTokenEmbeddingTable().dataType();
        TornadoWorkspaces.stagingHolds(ws, embedding, dim);
        KernelContext context = new KernelContext();
        TaskGraph g = new TaskGraph(name);
        if (lastPrefillGraph != null) {
            g.consumeFromDevice(
                    lastPrefillGraph,
                    ws.wrapKeyCacheFP16,
                    ws.wrapValueCacheFP16,
                    ws.wrapBlockTable);
        }
        g.transferToDevice(DataTransferMode.EVERY_EXECUTION, ws.embeddingX);
        decode(g, context, embedding, ws.embeddingX, ws.wrapX);
        g.task(
                "normalizeX",
                MuseGlimmerKernels::normalizeEmbedding,
                context,
                ws.wrapX,
                1,
                dim,
                config.rmsNormEps());
        g.persistOnDevice(ws.wrapX);
        if (lastPrefillGraph != null) {
            g.persistOnDevice(ws.wrapKeyCacheFP16, ws.wrapValueCacheFP16, ws.wrapBlockTable);
        }
        this.graph = g.snapshot();
    }

    /** The single-token plan's activation. */
    public static MuseGlimmerActivation single(
            MuseGlimmerState state,
            MuseGlimmerTornadoWeights weights,
            MuseGlimmerConfiguration config) {
        return new MuseGlimmerActivation(
                GraphNames.ACTIVATION_UPDATE, state, weights, config, null);
    }

    /** The decode activation after a batched prefill whose last graph is {@code lastGraph}. */
    public static MuseGlimmerActivation afterPrefill(
            MuseGlimmerState state,
            MuseGlimmerTornadoWeights weights,
            MuseGlimmerConfiguration config,
            String lastGraph) {
        return new MuseGlimmerActivation(
                GraphNames.DECODE_ACTIVATION, state, weights, config, lastGraph);
    }

    private static void decode(
            TaskGraph g, KernelContext context, DataType embedding, Object staged, FloatArray x) {
        if (Activation.stagedAsBytes(embedding, staged)) {
            g.task(
                    "updateX",
                    Activation.embeddingRowDecode(embedding),
                    context,
                    (ByteArray) staged,
                    x);
        } else if (embedding == DataType.Q8_0) {
            g.task(
                    "updateX",
                    org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernels
                            ::convertQ8_0toFP32,
                    context,
                    (ByteArray) staged,
                    x);
        } else {
            g.task(
                    "updateX",
                    org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernels
                            ::convertFP16toFP32,
                    context,
                    (HalfFloatArray) staged,
                    x);
        }
    }

    @Override
    public ImmutableTaskGraph getImmutableTaskGraph() {
        return graph;
    }

    @Override
    public GridScheduler updateGridScheduler(GridScheduler scheduler) {
        int norm = MuseGlimmerKernels.NORM_LOCAL;
        scheduler.addWorkerGrid(name + ".updateX", WorkerGridFactory.genericWorker(dim, 128));
        scheduler.addWorkerGrid(name + ".normalizeX", WorkerGridFactory.genericWorker(norm, norm));
        return scheduler;
    }
}

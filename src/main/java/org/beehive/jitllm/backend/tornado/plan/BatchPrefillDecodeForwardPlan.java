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
package org.beehive.jitllm.backend.tornado.plan;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import org.beehive.jitllm.backend.tornado.kernels.RecurrentStateKernels;
import org.beehive.jitllm.backend.tornado.layers.AbstractLogitsTaskGraph;
import org.beehive.jitllm.backend.tornado.layers.ActivationTaskGraph;
import org.beehive.jitllm.backend.tornado.layers.BatchPrefillTransformerLayerTaskGraphs;
import org.beehive.jitllm.backend.tornado.layers.PrefillFamily;
import org.beehive.jitllm.backend.tornado.layers.TransformerLayerTaskGraphs;
import org.beehive.jitllm.backend.tornado.plan.components.BatchPrefillDecodeForwardPlanComponents;
import org.beehive.jitllm.backend.tornado.plan.layout.BatchPrefillDecodeForwardTaskGraphLayout;
import org.beehive.jitllm.backend.tornado.workspace.TornadoWorkspace;
import org.beehive.jitllm.model.Model;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.ImmutableTaskGraph;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.WorkerGrid1D;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;

// @formatter:off
/**
 * Topology plan for the 2N+3 batch-prefill/decode forward pass.
 *
 * <p>Graph layout:
 *
 * <pre>
 *   [0 .. P-1]           prepacking          ← the session's prepacker, only with weight prepacking
 *   [P]                  batch activation    ← batchPrefillActivation(int)
 *   [P+1 .. P+N]         batch layers        ← batchPrefillTransformerLayers(int)
 *   then                 fallback, narrow    ← the same layers again, when built
 *   [P+N+1]              decode activation   ← batchDecodeActivation(String)
 *   [P+N+2 .. P+2N+1]    decode layers       ← batchDecodeTransformerLayers()
 *   [P+2N+2]             logits              ← decodeLogits(String)
 * </pre>
 *
 * <p>The prepacking graphs initialize the plan, once. During batch prefill, the master plan
 * executes the batch activation and layers; during decode, the decode activation, layers and
 * logits. The indices, including those of a fallback family, come from {@link
 * BatchPrefillDecodeForwardTaskGraphLayout}.
 */
// @formatter:on
public class BatchPrefillDecodeForwardPlan extends ForwardPlan {

    private final BatchPrefillDecodeForwardTaskGraphLayout taskGraphLayout;

    /** The batched prefill layers the plan was built from, for diagnostics of what they chose. */
    private final BatchPrefillTransformerLayerTaskGraphs batchPrefillLayers;

    /** The narrow family's rows, or 0 when the plan has none. */
    private final int narrowPrefillRows;

    /** What the narrow family's build bound and allocated, or why there is none. */
    private final String narrowPrefillDescription;

    /** The per-chunk arrays the narrow family reads, by the primary layer graph that holds them. */
    private final Map<Integer, Object[]> narrowRefreshes;

    /** The graph that zeroes the recurrent state on the device, or -1 if the family keeps none. */
    private final int recurrentResetGraph;

    /** The task graph name of {@link #recurrentResetGraph}. */
    static final String RECURRENT_RESET_GRAPH = "recurrentStateReset";

    /** Threads per workgroup of the zeroing kernel. */
    private static final int RESET_LOCAL_SIZE = 256;

    public BatchPrefillDecodeForwardPlan(
            Model model,
            BatchPrefillDecodeForwardPlanComponents components,
            int batchSize,
            TornadoWorkspace workspace) {
        super(workspace.prepacker);
        int N = model.configuration().numberOfLayers();

        List<ImmutableTaskGraph> inference = new ArrayList<>(2 * N + 3);
        GridScheduler scheduler = new GridScheduler();

        ActivationTaskGraph batchAct = components.batchPrefillActivation(batchSize);
        inference.add(batchAct.getImmutableTaskGraph());
        batchAct.updateGridScheduler(scheduler);

        BatchPrefillTransformerLayerTaskGraphs batchLayers;
        List<ImmutableTaskGraph> batchLayerGraphs;
        List<ImmutableTaskGraph> fallbackLayerGraphs;
        List<ImmutableTaskGraph> narrowLayerGraphs = List.of();
        Map<Integer, Object[]> refreshes = Map.of();
        String off =
                System.getProperty(BatchPrefillTransformerLayerTaskGraphs.NARROW_CHUNKS_PROPERTY);
        String narrowDescription =
                "false".equalsIgnoreCase(off)
                        ? "none, turned off"
                        : "none, the plan is one tile wide";
        int narrowRows =
                BatchPrefillTransformerLayerTaskGraphs.narrowRows((batchSize + 127) & ~127);
        PrefillFamily primary = PrefillFamily.primary();
        batchLayers =
                primary.build(workspace, () -> components.batchPrefillTransformerLayers(batchSize));
        batchLayerGraphs = batchLayers.getLayerImmutableTaskGraphs();
        inference.addAll(batchLayerGraphs);
        batchLayers.updateGridScheduler(scheduler);

        // The fallback family, when the primary builds one: the same layers with an attention
        // implementation that handles a chunk starting past position 0. Its graphs bind their
        // buffers from the primary's, so they cost graphs and no memory. Placed immediately after
        // the primary so the decode side's producer names are unaffected.
        fallbackLayerGraphs = batchLayers.getFallbackLayerImmutableTaskGraphs();
        inference.addAll(fallbackLayerGraphs);
        batchLayers.updateFallbackGridScheduler(scheduler);

        // The narrow family: the same layers built again at fewer rows, for a chunk with no more
        // tokens than that. Its graphs bind the arrays of the primary's.
        if (narrowRows > 0) {
            long start = System.nanoTime();
            PrefillFamily family = primary.narrow(narrowRows, batchLayers);
            try {
                BatchPrefillTransformerLayerTaskGraphs narrow =
                        family.build(
                                workspace,
                                () -> components.batchPrefillTransformerLayers(narrowRows));
                narrow.updateGridScheduler(scheduler);
                narrowLayerGraphs = narrow.getLayerImmutableTaskGraphs();
                inference.addAll(narrowLayerGraphs);
                // Its twins are the primary's graphs, or the fallback's under cuDNN, which follow.
                List<ImmutableTaskGraph> twins = new ArrayList<>(batchLayerGraphs);
                twins.addAll(fallbackLayerGraphs);
                refreshes = family.refreshes(twins);
                narrowDescription =
                        String.format(
                                Locale.ROOT,
                                "%d graphs, %d rows, %d arrays bound from the primary, %d of its"
                                        + " own (%d KiB), built in %.2f s",
                                narrowLayerGraphs.size(),
                                narrowRows,
                                family.boundArrays(),
                                family.ownArrays(),
                                family.ownBytes() / 1024,
                                (System.nanoTime() - start) / 1e9);
            } catch (PrefillFamily.Declined e) {
                narrowDescription = "none, " + e.getMessage();
            }
        }
        this.batchPrefillLayers = batchLayers;
        this.narrowPrefillRows = narrowLayerGraphs.isEmpty() ? 0 : narrowRows;
        this.narrowPrefillDescription = narrowDescription;
        this.narrowRefreshes = refreshes;

        ActivationTaskGraph decodeAct =
                components.batchDecodeActivation(batchLayers.getLastLayerTaskGraphID());
        inference.add(decodeAct.getImmutableTaskGraph());
        decodeAct.updateGridScheduler(scheduler);

        TransformerLayerTaskGraphs decodeLayers = components.batchDecodeTransformerLayers();
        List<ImmutableTaskGraph> decodeLayerGraphs = decodeLayers.getFFNLayerImmutableTaskGraphs();
        layers(decodeLayers);
        inference.addAll(decodeLayerGraphs);
        decodeLayers.updateGridScheduler(scheduler);
        AbstractLogitsTaskGraph logits =
                components.decodeLogits(decodeLayers.getLastFFNLayerTaskGraphID());
        inference.add(logits.getImmutableTaskGraph());
        logits.updateGridScheduler(scheduler);

        // Last, so every index above is unchanged: it runs only when a session resets.
        FloatArray[] recurrent = recurrentState(workspace);
        if (recurrent.length > 0) {
            inference.add(
                    recurrentReset(recurrent, batchLayers.getLastLayerTaskGraphID(), scheduler));
        }

        // The prepacking graphs, when the plan uses weight prepacking, come first: built from the
        // weights the layer graphs above registered. The layout puts every inference index after.
        int prepackingGraphs = assembleGraphs(inference, scheduler);
        this.recurrentResetGraph =
                recurrent.length > 0 ? prepackingGraphs + inference.size() - 1 : -1;
        // Read from the graphs each family actually built rather than assumed to be one per
        // layer: either side may hold several layers in one graph, and every index after them
        // depends on how many there are.
        this.taskGraphLayout =
                new BatchPrefillDecodeForwardTaskGraphLayout(
                        N,
                        batchLayerGraphs.size(),
                        fallbackLayerGraphs.size(),
                        decodeLayerGraphs.size(),
                        prepackingGraphs,
                        narrowLayerGraphs.size());
    }

    /**
     * The index of the graph that zeroes the recurrent state on the device, or -1 when the family
     * keeps no recurrent state.
     *
     * <p>A reset used to upload the zeroed host copy instead, through {@code transferToDevice}.
     * That uploads once for every graph of the plan that takes the buffers, and the batched plan's
     * layer, fallback, narrow and decode graphs all take them: on Qwen3.5-27B that was 66 uploads
     * of the same 150 MiB, about 10 GB and half a second before every generation. The graphs share
     * one device buffer, so clearing it once on the device is the same reset.
     */
    public int recurrentResetGraph() {
        return recurrentResetGraph;
    }

    /** The recurrent state the family keeps on the device, in the order the reset clears it. */
    private static FloatArray[] recurrentState(TornadoWorkspace workspace) {
        List<FloatArray> buffers = new ArrayList<>(2);
        if (workspace.wrapConvState != null) {
            buffers.add(workspace.wrapConvState);
        }
        if (workspace.wrapDeltaState != null) {
            buffers.add(workspace.wrapDeltaState);
        }
        return buffers.toArray(new FloatArray[0]);
    }

    /**
     * A graph that zeroes {@code recurrent} in the device buffers {@code producer} holds, which
     * every other graph of the plan binds as well.
     */
    private static ImmutableTaskGraph recurrentReset(
            FloatArray[] recurrent, String producer, GridScheduler scheduler) {
        TaskGraph graph = new TaskGraph(RECURRENT_RESET_GRAPH);
        graph.consumeFromDevice(producer, (Object[]) recurrent);
        for (int i = 0; i < recurrent.length; i++) {
            String task = "zero" + i;
            int size = recurrent[i].getSize();
            graph.task(task, RecurrentStateKernels::zero, new KernelContext(), recurrent[i], size);
            int global = (size + RESET_LOCAL_SIZE - 1) / RESET_LOCAL_SIZE * RESET_LOCAL_SIZE;
            WorkerGrid1D grid = new WorkerGrid1D(global);
            grid.setLocalWork(RESET_LOCAL_SIZE, 1, 1);
            scheduler.addWorkerGrid(RECURRENT_RESET_GRAPH + "." + task, grid);
        }
        graph.persistOnDevice((Object[]) recurrent);
        return graph.snapshot();
    }

    public BatchPrefillDecodeForwardTaskGraphLayout getTaskGraphLayout() {
        return taskGraphLayout;
    }

    public BatchPrefillTransformerLayerTaskGraphs getBatchPrefillLayers() {
        return batchPrefillLayers;
    }

    /** The narrow family's rows, or 0 when the plan has none. */
    public int narrowPrefillRows() {
        return narrowPrefillRows;
    }

    /**
     * The per-chunk arrays the narrow family reads from the primary's buffers, by the index of the
     * graph holding them among the primary's layer graphs and the fallback's after them: a narrow
     * chunk uploads them there before it runs.
     */
    public Map<Integer, Object[]> narrowRefreshes() {
        return narrowRefreshes;
    }

    /**
     * What the narrow family's build bound and allocated, or why there is none.
     *
     * <p>Example: {@code 16 graphs, 128 rows, 157 arrays bound from the primary, 2 of its own (0
     * KiB), built in 0.02 s}.
     */
    public String describeNarrowPrefill() {
        return narrowPrefillDescription;
    }
}

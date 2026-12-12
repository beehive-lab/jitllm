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
package org.beehive.jitllm.backend.tornado;

import org.beehive.jitllm.auxiliary.RunMetrics;
import org.beehive.jitllm.backend.tornado.device.TornadoDevices;
import org.beehive.jitllm.backend.tornado.layers.Qwen35BatchPrefillLayers;
import org.beehive.jitllm.backend.tornado.plan.BatchPrefillDecodeForwardPlan;
import org.beehive.jitllm.backend.tornado.plan.ForwardPlanFactory;
import org.beehive.jitllm.backend.tornado.plan.layout.BatchPrefillDecodeForwardTaskGraphLayout;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.runtime.backend.ExecutionInfo;
import org.beehive.jitllm.runtime.metrics.MetricsSink;
import org.beehive.jitllm.runtime.tensor.DataType;
import uk.ac.manchester.tornado.api.DataRange;
import uk.ac.manchester.tornado.api.ImmutableTaskGraph;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.TornadoExecutionResult;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

// @formatter:off
/**
 * GPU execution plan for batched prefill + single-token decode.
 *
 * <p>A single {@link TornadoExecutionPlan} holds all TaskGraphs for batched prefill and
 * single-token decode phases:
 *
 * <p>TaskGraph layout (2N+3 TaskGraphs total):
 *
 * <pre>
 *   [0]         batchPrefillActivation  B×dim embeddings → FP32 wrapXBatch
 *   [1.N]      batch-prefill layers    B tokens, all transformer ops
 *   [N+1]       decodeActivation        single-token embedding → FP32 + KV-cache pass-through
 *   [N+2.2N+1] decode layers           single-token, standard kernels
 *   [2N+2]      logits
 * </pre>
 */
// @formatter:on
public class TornadoVMMasterPlanBatchPrefillDecode implements BatchPrefillDecodePlan {

    /**
     * Rule 16: library code routes its output through the platform logger, so an embedder can
     * silence or redirect it. Reached only under {@code jitllm.EnableTimingForTornadoVMInit}.
     */
    private static final System.Logger LOGGER =
            System.getLogger(TornadoVMMasterPlanBatchPrefillDecode.class.getName());

    @Override
    public ExecutionInfo executionInfo() {
        var layers = batchPrefillDecodeForwardPlan.getBatchPrefillLayers();
        return PlanDiagnostics.describe(
                state,
                "batch-prefill-decode",
                state.executionPolicy().prefillBatchSize(),
                layers.describeProjections(),
                layers.describeAttention(),
                layers.describeNativeLibraries());
    }

    private final State state;
    private final Model model;

    BatchPrefillDecodeForwardPlan batchPrefillDecodeForwardPlan;
    BatchPrefillDecodeForwardTaskGraphLayout taskGraphLayout;
    public TornadoExecutionPlan executionPlan;

    /**
     * Rule 17 seam. Costs one boolean test per execution while the sink is the disabled default.
     */
    private final TornadoMetricsReporter metrics;

    /** The last prefill layer graph's result, read back through by {@link #awaitBatchPrefill}. */
    private TornadoExecutionResult lastBatchPrefill;

    // ── Construction ─────────────────────────────────────────────────────────
    TornadoVMMasterPlanBatchPrefillDecode(State initialState, Model model, MetricsSink sink) {
        if (ENABLE_TORNADOVM_INIT_TIME) {
            LOGGER.log(System.Logger.Level.INFO, "Starting TornadoVM initialization...");
        }

        this.state = initialState;
        this.model = model;
        this.metrics = new TornadoMetricsReporter(sink);

        long startTime = System.nanoTime();
        this.executionPlan = createExecutionPlan();
        try {
            // Before compilation and the weight upload, so a plan that fails either still prints.
            TaskGraphChainPrinter.printIfRequested(taskGraphChain(), model);
            metrics.enableOn(executionPlan);
            long planCreationTime = System.nanoTime();
            if (ENABLE_TORNADOVM_INIT_TIME) {
                // The device the plan was built for and the kernel families it was granted, then
                // the batched-prefill path the layer builder actually chose from them; the same
                // facts the tests read off the plan, reported where a user can see them.
                var device = TornadoDevices.current();
                LOGGER.log(
                        System.Logger.Level.INFO,
                        "TornadoVM device: {0} ({1}) capabilities {2}",
                        device.displayName(),
                        device.id().backend(),
                        device.capabilities());
                LOGGER.log(
                        System.Logger.Level.INFO,
                        "prefill narrow family: {0}",
                        batchPrefillDecodeForwardPlan.describeNarrowPrefill());
                LOGGER.log(
                        System.Logger.Level.INFO,
                        "speculative verify family: {0}",
                        batchPrefillDecodeForwardPlan.describeVerify());
                var layers = batchPrefillDecodeForwardPlan.getBatchPrefillLayers();
                if (layers instanceof Qwen35BatchPrefillLayers q) {
                    LOGGER.log(
                            System.Logger.Level.INFO,
                            "qwen35 batched prefill: {0}",
                            q.describeDispatch());
                }
            }

            if (CUDA_GRAPHS) {
                executionPlan.withAllGraphs().withCUDAGraph();
            }
            // Large one-shot uploads (the weights, below) chunked through pinned staging buffers
            // instead of pinning each whole segment: measured 2.6 s off a 14.3 s cold start of the
            // 27B model on CUDA, steady-state throughput unchanged; a no-op on the other backends.
            executionPlan.withStagedTransfers();
            executionPlan.withPreCompilation();
            long warmupTime = System.nanoTime();

            batchPrefillDecodeForwardPlan.runWeightPrepacking(executionPlan);
            forceCopyInReadOnlyData();
            long copyTime = System.nanoTime();

            RunMetrics.setTornadoMetrics(
                    planCreationTime - startTime,
                    warmupTime - planCreationTime,
                    copyTime - warmupTime);
            metrics.reportSetUp(
                    planCreationTime - startTime,
                    warmupTime - planCreationTime,
                    copyTime - warmupTime);
        } catch (RuntimeException | Error failure) {
            // Nobody else holds this plan yet, so nobody else can free its device memory.
            ExecutionPlanRelease.closeAfter(failure, executionPlan);
            throw failure;
        }
    }

    // ── Plan construction ─────────────────────────────────────────────────────

    /** The graphs, when they run, and what each is, for {@code --print-taskgraph-chain}. */
    TaskGraphChainPrinter.Chain taskGraphChain() {
        var layout = taskGraphLayout;
        int batch = state.executionPolicy().prefillBatchSize();
        var roles = new java.util.HashMap<Integer, String>();
        roles.put(layout.batchActivationIdx(), "prefill activation");
        TaskGraphChainPrinter.label(
                roles, layout.batchLayerIdx(0), layout.batchLayerGraphs(), "prefill layers");
        if (layout.fallbackLayerGraphs() > 0) {
            TaskGraphChainPrinter.label(
                    roles,
                    layout.fallbackLayerIdx(0),
                    layout.fallbackLayerGraphs(),
                    "prefill fallback layers");
        }
        if (layout.narrowLayerGraphs() > 0) {
            TaskGraphChainPrinter.label(
                    roles,
                    layout.narrowLayerIdx(0),
                    layout.narrowLayerGraphs(),
                    "prefill narrow layers");
        }
        roles.put(layout.decodeActivationIdx(), "decode activation");
        TaskGraphChainPrinter.label(
                roles, layout.decodeLayerGraphIdx(0), layout.decodeLayerGraphs(), "decode layers");
        roles.put(layout.logitsIdx(), "logits");
        var activation = java.util.List.of(layout.batchActivationIdx());
        var primary =
                TaskGraphChainPrinter.concat(
                        activation,
                        TaskGraphChainPrinter.span(
                                layout.batchLayerIdx(0),
                                layout.batchLayerIdx(layout.batchLayerGraphs() - 1)));
        var decode =
                TaskGraphChainPrinter.concat(
                        java.util.List.of(layout.decodeActivationIdx()),
                        TaskGraphChainPrinter.span(
                                layout.decodeLayerGraphIdx(0),
                                layout.decodeLayerGraphIdx(layout.decodeLayerGraphs() - 1)),
                        java.util.List.of(layout.logitsIdx()));
        var phases = new java.util.ArrayList<TaskGraphChainPrinter.Phase>();
        phases.addAll(TaskGraphChainPrinter.prepacking(roles, layout.prepackingGraphs()));
        phases.add(
                new TaskGraphChainPrinter.Phase(
                        "warm-up",
                        "once, at plan build",
                        TaskGraphChainPrinter.span(
                                layout.firstInferenceIdx(), layout.logitsIdx())));
        String chunk = "per chunk of up to " + batch + " prompt tokens";
        if (layout.fallbackLayerGraphs() > 0) {
            phases.add(
                    new TaskGraphChainPrinter.Phase(
                            "prefill chunk", chunk + " starting at position 0", primary));
            phases.add(
                    new TaskGraphChainPrinter.Phase(
                            "prefill chunk",
                            "per later chunk",
                            TaskGraphChainPrinter.concat(
                                    activation,
                                    TaskGraphChainPrinter.span(
                                            layout.fallbackLayerIdx(0),
                                            layout.fallbackLayerIdx(
                                                    layout.fallbackLayerGraphs() - 1)))));
        } else {
            phases.add(new TaskGraphChainPrinter.Phase("prefill chunk", chunk, primary));
        }
        if (layout.narrowLayerGraphs() > 0) {
            phases.add(
                    new TaskGraphChainPrinter.Phase(
                            "prefill chunk",
                            "per chunk of up to " + narrowPrefillRows() + " prompt tokens",
                            TaskGraphChainPrinter.concat(
                                    activation,
                                    TaskGraphChainPrinter.span(
                                            layout.narrowLayerIdx(0),
                                            layout.narrowLayerIdx(
                                                    layout.narrowLayerGraphs() - 1)))));
        }
        phases.add(new TaskGraphChainPrinter.Phase("decode token", "per generated token", decode));
        return new TaskGraphChainPrinter.Chain(
                "batch-prefill-decode (batch " + batch + ")",
                batchPrefillDecodeForwardPlan.getImmutableTaskGraphs(),
                batchPrefillDecodeForwardPlan.getGridScheduler(),
                phases,
                roles);
    }

    /** Graphs whose task graph already holds this plan's grid scheduler, by graph index. */
    private final java.util.BitSet gridBound = new java.util.BitSet();

    /**
     * Graph {@code graphIndex} selected, with this plan's grid scheduler. The scheduler is bound to
     * a task graph on its first selection only: the task graph keeps it, and {@code withGraph}
     * re-applies the plan's own, this one, the only scheduler this plan sets. Binding it again on
     * every execution re-checks every grid name against the graph's tasks, a quarter of a
     * millisecond a token across the decode graphs.
     */
    private TornadoExecutionPlan boundGraph(int graphIndex) {
        TornadoExecutionPlan plan = executionPlan.withGraph(graphIndex);
        if (gridBound.get(graphIndex)) {
            return plan;
        }
        gridBound.set(graphIndex);
        return plan.withGridScheduler(batchPrefillDecodeForwardPlan.getGridScheduler());
    }

    @Override
    public TornadoExecutionPlan createExecutionPlan() {
        DataType weightType = model.weights().dataType();
        this.batchPrefillDecodeForwardPlan =
                ForwardPlanFactory.createBatchPrefillDecode(weightType, state, model);
        this.taskGraphLayout = batchPrefillDecodeForwardPlan.getTaskGraphLayout();
        return ForwardPlanFactory.withFamilyCompilerFlags(
                new TornadoExecutionPlan(
                        batchPrefillDecodeForwardPlan
                                .getImmutableTaskGraphs()
                                .toArray(new ImmutableTaskGraph[0])),
                model);
    }

    // ── Initialisation ────────────────────────────────────────────────────────

    @Override
    public void resetSequenceState() {
        TornadoVMMasterPlan.resetSequenceState(
                executionPlan, state, taskGraphLayout.batchLayerIdx(0));
    }

    // @formatter:off
    @Override
    public void forceCopyInReadOnlyData() {
        state.workspace.wrapX.clear();
        state.resetPositionHolder();
        state.workspace.wrapXBatch.clear();
        state.workspace.batchStartPosHolder.init(0);
        if (state.workspace.batchStartPosHolder.getSize() > 2) {
            state.workspace.batchStartPosHolder.set(2, state.kvSlot);
        }

        for (int i = taskGraphLayout.firstInferenceIdx(); i <= taskGraphLayout.logitsIdx(); i++) {
            var g = boundGraph(i);
            if (CUDA_GRAPHS) {
                g.withCUDAGraph();
            }
            metrics.report(g.execute());
        }
    }

    // @formatter:on

    // ── Forward passes ────────────────────────────────────────────────────────

    /**
     * Batch prefill: runs graphs 0.N (activation + N layers), skips logits. Caller is responsible
     * for copying batch embeddings into state before calling this.
     */
    // @formatter:off
    @Override
    public void tornadoVMForwardBatchPrefill() {
        var batchAct = boundGraph(taskGraphLayout.batchActivationIdx());
        if (CUDA_GRAPHS) {
            batchAct.withCUDAGraph();
        }
        metrics.report(batchAct.execute());

        // Over batch-prefill layer GRAPHS, not layers: a family may hold several layers in one
        // graph, and the layout is what knows how many that leaves. Identical to a loop over
        // layers whenever it builds one graph each.
        for (int g = 0; g < taskGraphLayout.batchLayerGraphs(); g++) {
            var batchLayer = boundGraph(taskGraphLayout.batchLayerIdx(g));
            if (CUDA_GRAPHS) {
                batchLayer.withCUDAGraph();
            }
            lastBatchPrefill = metrics.report(batchLayer.execute());
        }
    }

    /** Whether this plan carries a fallback batch-prefill family. */
    @Override
    public boolean hasBatchPrefillFallback() {
        return taskGraphLayout.fallbackLayerGraphs() > 0;
    }

    /**
     * Batch prefill through the fallback family: the same layers, with the attention implementation
     * that handles a chunk whose queries do not start at position 0. The caller has already put
     * this chunk's embeddings and its start position into state, exactly as for the primary path.
     */
    // @formatter:off
    @Override
    public void tornadoVMForwardBatchPrefillFallback() {
        var batchAct = boundGraph(taskGraphLayout.batchActivationIdx());
        if (CUDA_GRAPHS) {
            batchAct.withCUDAGraph();
        }
        metrics.report(batchAct.execute());

        for (int g = 0; g < taskGraphLayout.fallbackLayerGraphs(); g++) {
            var layer = boundGraph(taskGraphLayout.fallbackLayerIdx(g));
            if (CUDA_GRAPHS) {
                layer.withCUDAGraph();
            }
            lastBatchPrefill = metrics.report(layer.execute());
        }
    }

    // @formatter:on

    /**
     * Reads one value of the last chunk's {@code wrapXBatch} back, which waits for the layer that
     * wrote it.
     */
    @Override
    public void awaitBatchPrefill() {
        if (lastBatchPrefill != null) {
            lastBatchPrefill.transferToHost(new DataRange(state.workspace.wrapXBatch).withSize(1));
        }
    }

    @Override
    public int narrowPrefillRows() {
        return batchPrefillDecodeForwardPlan.narrowPrefillRows();
    }

    /**
     * Batch prefill through the narrow family: the same layers on fewer rows, for a chunk with no
     * more tokens than {@link #narrowPrefillRows}, at any start position. The caller has staged the
     * chunk as for the primary path.
     */
    @Override
    public void tornadoVMForwardBatchPrefillNarrow() {
        // The chunk's per-chunk arrays into the primary's buffers, which the narrow graphs and
        // the decode graphs read; an index past the primary's graphs is a fallback graph's.
        batchPrefillDecodeForwardPlan
                .narrowRefreshes()
                .forEach(
                        (g, arrays) ->
                                executionPlan
                                        .withGraph(taskGraphLayout.batchLayerIdx(g))
                                        .transferToDevice(arrays));
        var batchAct = boundGraph(taskGraphLayout.batchActivationIdx());
        if (CUDA_GRAPHS) {
            batchAct.withCUDAGraph();
        }
        metrics.report(batchAct.execute());

        for (int g = 0; g < taskGraphLayout.narrowLayerGraphs(); g++) {
            var layer = boundGraph(taskGraphLayout.narrowLayerIdx(g));
            if (CUDA_GRAPHS) {
                layer.withCUDAGraph();
            }
            lastBatchPrefill = metrics.report(layer.execute());
        }
    }

    @Override
    public int verifyRows() {
        return batchPrefillDecodeForwardPlan.verifyRows();
    }

    /**
     * The verify family over the staged rows, then the verifier's logits: as {@link
     * #tornadoVMForwardBatchPrefillNarrow}, with the verify family's graphs, and the rows' argmax
     * tokens read back.
     */
    @Override
    public int[] tornadoVMForwardVerify() {
        int rows = verifyRows();
        if (rows == 0) {
            throw new UnsupportedOperationException("this plan has no speculative verifier");
        }
        batchPrefillDecodeForwardPlan
                .verifyRefreshes()
                .forEach(
                        (g, arrays) ->
                                executionPlan
                                        .withGraph(taskGraphLayout.batchLayerIdx(g))
                                        .transferToDevice(arrays));
        var batchAct = boundGraph(taskGraphLayout.batchActivationIdx());
        if (CUDA_GRAPHS) {
            batchAct.withCUDAGraph();
        }
        metrics.report(batchAct.execute());
        for (int g = 0; g < taskGraphLayout.verifyLayerGraphs(); g++) {
            var layer = boundGraph(taskGraphLayout.verifyLayerIdx(g));
            if (CUDA_GRAPHS) {
                layer.withCUDAGraph();
            }
            metrics.report(layer.execute());
        }
        var logits = boundGraph(taskGraphLayout.verifyLogitsIdx());
        if (CUDA_GRAPHS) {
            logits.withCUDAGraph();
        }
        metrics.report(logits.execute());
        IntArray tokens = batchPrefillDecodeForwardPlan.verifyLogits().tokens();
        int[] out = new int[rows];
        for (int r = 0; r < rows; r++) {
            out[r] = tokens.get(r);
        }
        return out;
    }

    /**
     * Single-token decode: runs graphs N+1.2N+2 (activation + N layers + logits). Caller is
     * responsible for copying the decode embedding into state before calling this.
     *
     * @param position sequence position
     * @return logits array for sampling
     */
    // @formatter:off
    @Override
    public FloatArray tornadoVMForwardDecode(int position) {
        state.setPosition(position);
        state.workspace.temp.clear();
        state.workspace.tempFFN.clear();

        var decodeAct = boundGraph(taskGraphLayout.decodeActivationIdx());
        if (CUDA_GRAPHS) {
            decodeAct.withCUDAGraph();
        }
        metrics.report(decodeAct.execute());

        // Over decode layer GRAPHS, not layers: a family may hold several layers in one graph,
        // and the layout is what knows how many graphs that leaves. Identical to a loop over
        // layers for every family that builds one graph each.
        for (int g = 0; g < taskGraphLayout.decodeLayerGraphs(); g++) {
            var decodeLayer = boundGraph(taskGraphLayout.decodeLayerGraphIdx(g));
            if (CUDA_GRAPHS) {
                decodeLayer.withCUDAGraph();
            }
            metrics.report(decodeLayer.execute());
        }

        state.workspace.tempLogits.clear();
        // Not wrapLogits: the logits graph uploads it once and overwrites all of it every token.

        var logits = boundGraph(taskGraphLayout.logitsIdx());
        if (CUDA_GRAPHS) {
            logits.withCUDAGraph();
        }
        metrics.report(logits.execute());

        return state.workspace.wrapLogits;
    }

    // @formatter:on

    @Override
    public void freeTornadoExecutionPlan() {
        ExecutionPlanRelease.close(executionPlan);
    }
}

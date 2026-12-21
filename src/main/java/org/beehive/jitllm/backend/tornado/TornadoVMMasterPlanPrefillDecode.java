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
import org.beehive.jitllm.backend.tornado.plan.ForwardPlanFactory;
import org.beehive.jitllm.backend.tornado.plan.PrefillDecodeForwardPlan;
import org.beehive.jitllm.backend.tornado.plan.layout.PrefillDecodeForwardTaskGraphLayout;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.runtime.backend.ExecutionInfo;
import org.beehive.jitllm.runtime.metrics.MetricsSink;
import org.beehive.jitllm.runtime.tensor.DataType;
import uk.ac.manchester.tornado.api.ImmutableTaskGraph;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;

// @formatter:off
/**
 * GPU execution plan for sequential (single-token) prefill/decode separation.
 *
 * <p>A single {@link TornadoExecutionPlan} holds all graphs so that the KV cache ({@code
 * wrapKeyCache}, {@code wrapValueCache}) is allocated once and remains on device across both
 * phases. Prefill and decode reuse the same N layer graphs; only the logits graph is skipped during
 * prefill.
 *
 * <p>Graph layout (N+2 graphs total):
 *
 * <pre>
 *   [0]      decodeActivation    single-token FP16 → FP32; KV-cache allocated on first execution
 *   [1.N]   layer_0.layer_N-1  transformer layers (attention + FFN)
 *   [N+1]    logits              final RMSNorm + wcls matmul
 * </pre>
 *
 * <p>Two forward passes:
 *
 * <ul>
 *   <li>{@link #tornadoVMForwardPrefill} — graphs 0.N (activation + layers), logits skipped. Called
 *       once per prompt token; populates the KV cache.
 *   <li>{@link #tornadoVMForwardDecode} — full pass including logits. Called once per generated
 *       token; returns logits for sampling.
 * </ul>
 */
// @formatter:on
public class TornadoVMMasterPlanPrefillDecode implements TornadoVMMasterPlan {

    /**
     * Rule 16: library code routes its output through the platform logger, so an embedder can
     * silence or redirect it. Reached only under {@code jitllm.EnableTimingForTornadoVMInit}.
     */
    private static final System.Logger LOGGER =
            System.getLogger(TornadoVMMasterPlanPrefillDecode.class.getName());

    @Override
    public ExecutionInfo executionInfo() {
        return PlanDiagnostics.describe(
                state, "prefill-decode", 1, "JIT kernels (no tensor-core MMA)", "JIT kernels");
    }

    private final State state;
    private final Model model;

    PrefillDecodeForwardPlan prefillDecodeForwardPlan;
    PrefillDecodeForwardTaskGraphLayout taskGraphLayout;
    public TornadoExecutionPlan executionPlan;

    /**
     * Rule 17 seam. Costs one boolean test per execution while the sink is the disabled default.
     */
    private final TornadoMetricsReporter metrics;

    // ── Construction ─────────────────────────────────────────────────────────
    TornadoVMMasterPlanPrefillDecode(State state, Model model, MetricsSink sink) {
        if (ENABLE_TORNADOVM_INIT_TIME) {
            LOGGER.log(System.Logger.Level.INFO, "Starting TornadoVM initialization...");
        }

        this.state = state;
        this.model = model;
        this.metrics = new TornadoMetricsReporter(sink);

        long startTime = System.nanoTime();
        this.executionPlan = createExecutionPlan();
        try {
            // Before compilation and the weight upload, so a plan that fails either still prints.
            TaskGraphChainPrinter.printIfRequested(taskGraphChain(), model);
            metrics.enableOn(executionPlan);
            long planCreationTime = System.nanoTime();

            if (CUDA_GRAPHS) {
                executionPlan.withAllGraphs().withCUDAGraph();
            }
            // Large one-shot uploads (the weights, below) chunked through pinned staging buffers
            // instead of pinning each whole segment: measured 2.6 s off a 14.3 s cold start of the
            // 27B model on CUDA, steady-state throughput unchanged; a no-op on the other backends.
            executionPlan.withStagedTransfers();
            executionPlan.withPreCompilation();
            long warmupTime = System.nanoTime();

            prefillDecodeForwardPlan.runWeightPrepacking(executionPlan);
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
        var roles = new java.util.HashMap<Integer, String>();
        roles.put(layout.activationIdx(), "activation");
        TaskGraphChainPrinter.label(roles, layout.layerIdx(0), layout.N(), "layers");
        roles.put(layout.logitsIdx(), "logits");
        var layers =
                TaskGraphChainPrinter.span(layout.layerIdx(0), layout.layerIdx(layout.N() - 1));
        var prefill =
                TaskGraphChainPrinter.concat(java.util.List.of(layout.activationIdx()), layers);
        var decode = TaskGraphChainPrinter.concat(prefill, java.util.List.of(layout.logitsIdx()));
        var phases =
                new java.util.ArrayList<>(
                        TaskGraphChainPrinter.prepacking(roles, layout.prepackingGraphs()));
        phases.add(
                new TaskGraphChainPrinter.Phase(
                        "warm-up",
                        "once, at plan build",
                        TaskGraphChainPrinter.span(
                                layout.firstInferenceIdx(), layout.logitsIdx())));
        phases.add(new TaskGraphChainPrinter.Phase("prefill token", "per prompt token", prefill));
        phases.add(new TaskGraphChainPrinter.Phase("decode token", "per generated token", decode));
        return new TaskGraphChainPrinter.Chain(
                "prefill-decode",
                prefillDecodeForwardPlan.getImmutableTaskGraphs(),
                prefillDecodeForwardPlan.getGridScheduler(),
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
        return plan.withGridScheduler(prefillDecodeForwardPlan.getGridScheduler());
    }

    @Override
    public TornadoExecutionPlan createExecutionPlan() {
        DataType weightType = model.weights().dataType();
        this.prefillDecodeForwardPlan =
                ForwardPlanFactory.createPrefillDecode(weightType, state, model);
        this.taskGraphLayout = prefillDecodeForwardPlan.getTaskGraphLayout();
        return ForwardPlanFactory.withFamilyCompilerFlags(
                new TornadoExecutionPlan(
                        prefillDecodeForwardPlan
                                .getImmutableTaskGraphs()
                                .toArray(new ImmutableTaskGraph[0])),
                model);
    }

    // ── Initialisation ────────────────────────────────────────────────────────

    @Override
    public void resetSequenceState() {
        TornadoVMMasterPlan.resetSequenceState(executionPlan, state, taskGraphLayout.layerIdx(0));
    }

    /** Runs all graphs once to trigger FIRST_EXECUTION uploads and warm up CUDA graphs. */
    // @formatter:off
    @Override
    public void forceCopyInReadOnlyData() {
        state.workspace.wrapX.clear();
        state.resetPositionHolder();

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
     * GPU prefill forward: activation + all transformer layers, logits skipped.
     *
     * @param position sequence position being processed
     */
    // @formatter:off
    public void tornadoVMForwardPrefill(int position) {
        var act = boundGraph(taskGraphLayout.activationIdx());
        if (CUDA_GRAPHS) {
            act.withCUDAGraph();
        }
        metrics.report(act.execute());

        state.setPosition(position);
        state.workspace.temp.clear();
        state.workspace.tempFFN.clear();

        for (int layer = 0; layer < taskGraphLayout.N(); layer++) {
            var l = boundGraph(taskGraphLayout.layerIdx(layer));
            if (CUDA_GRAPHS) {
                l.withCUDAGraph();
            }
            metrics.report(l.execute());
            prefillDecodeForwardPlan.afterLayerGraph(layer);
        }
    }

    // @formatter:on

    /**
     * GPU decode forward: full execution including logits.
     *
     * @param position sequence position being processed
     * @return logits array for token sampling
     */
    // @formatter:off
    @Override
    public FloatArray tornadoVMForwardDecode(int position) {
        var act = boundGraph(taskGraphLayout.activationIdx());
        if (CUDA_GRAPHS) {
            act.withCUDAGraph();
        }
        metrics.report(act.execute());

        state.setPosition(position);
        state.workspace.temp.clear();
        state.workspace.tempFFN.clear();

        for (int layer = 0; layer < taskGraphLayout.N(); layer++) {
            var l = boundGraph(taskGraphLayout.layerIdx(layer));
            if (CUDA_GRAPHS) {
                l.withCUDAGraph();
            }
            metrics.report(l.execute());
            prefillDecodeForwardPlan.afterLayerGraph(layer);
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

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
import org.beehive.jitllm.backend.tornado.TensorCoreSupport;
import org.beehive.jitllm.backend.tornado.layers.AbstractLogitsTaskGraph;
import org.beehive.jitllm.backend.tornado.layers.ActivationTaskGraph;
import org.beehive.jitllm.backend.tornado.layers.BatchPrefillTransformerLayerTaskGraphs;
import org.beehive.jitllm.backend.tornado.layers.PrefillFamily;
import org.beehive.jitllm.backend.tornado.layers.TransformerLayerTaskGraphs;
import org.beehive.jitllm.backend.tornado.layers.VerifyLogitsTaskGraph;
import org.beehive.jitllm.backend.tornado.plan.components.BatchPrefillDecodeForwardPlanComponents;
import org.beehive.jitllm.backend.tornado.plan.layout.BatchPrefillDecodeForwardTaskGraphLayout;
import org.beehive.jitllm.backend.tornado.workspace.TornadoWorkspace;
import org.beehive.jitllm.inference.speculative.SpeculativeConfig;
import org.beehive.jitllm.inference.weights.tornado.TornadoWeights;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.runtime.tensor.DataType;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.ImmutableTaskGraph;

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

    /** The verify family's rows, or 0 when the plan has none. */
    private final int verifyRows;

    /** What the verify family's build bound, or why there is none. */
    private final String verifyDescription;

    /** The per-chunk arrays the verify family reads, by the primary layer graph that holds them. */
    private final Map<Integer, Object[]> verifyRefreshes;

    /** The verifier's logits graph, or null when the plan has no verify family. */
    private final VerifyLogitsTaskGraph verifyLogits;

    public BatchPrefillDecodeForwardPlan(
            Model model,
            BatchPrefillDecodeForwardPlanComponents components,
            int batchSize,
            TornadoWorkspace workspace) {
        this(model, components, batchSize, workspace, SpeculativeConfig.OFF);
    }

    /** With a verify family for {@code speculative}'s rows, where the model admits one. */
    public BatchPrefillDecodeForwardPlan(
            Model model,
            BatchPrefillDecodeForwardPlanComponents components,
            int batchSize,
            TornadoWorkspace workspace,
            SpeculativeConfig speculative) {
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
        inference.addAll(decodeLayerGraphs);
        decodeLayers.updateGridScheduler(scheduler);
        AbstractLogitsTaskGraph logits =
                components.decodeLogits(decodeLayers.getLastFFNLayerTaskGraphID());
        inference.add(logits.getImmutableTaskGraph());
        logits.updateGridScheduler(scheduler);

        // The speculative verifier, after the decode logits so every index above stays where it
        // was: the same layers built again over the last token and the drafted ones, and a logits
        // graph that projects and argmaxes each of those rows.
        List<ImmutableTaskGraph> verifyLayerGraphs = List.of();
        Map<Integer, Object[]> verifyArrays = Map.of();
        VerifyLogitsTaskGraph verifier = null;
        String verifyWhy = verifyRefusal(model, speculative);
        if (verifyWhy == null) {
            long start = System.nanoTime();
            int rows = speculative.verifyRows();
            PrefillFamily family = primary.verify(rows, batchLayers);
            BatchPrefillTransformerLayerTaskGraphs verify =
                    family.build(workspace, () -> components.batchPrefillTransformerLayers(rows));
            verify.updateGridScheduler(scheduler);
            verifyLayerGraphs = verify.getLayerImmutableTaskGraphs();
            inference.addAll(verifyLayerGraphs);
            List<ImmutableTaskGraph> twins = new ArrayList<>(batchLayerGraphs);
            twins.addAll(fallbackLayerGraphs);
            verifyArrays = family.refreshes(twins);
            verifier =
                    new VerifyLogitsTaskGraph(
                            workspace,
                            (TornadoWeights) model.weights(),
                            model.configuration(),
                            family.batchPrefillLayer(N - 1),
                            rows);
            inference.add(verifier.getImmutableTaskGraph());
            verifier.updateGridScheduler(scheduler);
            verifyWhy =
                    String.format(
                            Locale.ROOT,
                            "%d graphs, %d rows, %d arrays bound from the primary, built in %.2f s",
                            verifyLayerGraphs.size(),
                            rows,
                            family.boundArrays(),
                            (System.nanoTime() - start) / 1e9);
        }
        this.verifyRows = verifier != null ? speculative.verifyRows() : 0;
        this.verifyDescription = verifyWhy;
        this.verifyRefreshes = verifyArrays;
        this.verifyLogits = verifier;

        // The prepacking graphs, when the plan uses weight prepacking, come first: built from the
        // weights the layer graphs above registered. The layout puts every inference index after.
        int prepackingGraphs = assembleGraphs(inference, scheduler);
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
                        narrowLayerGraphs.size(),
                        verifyLayerGraphs.size(),
                        verifier != null ? 1 : 0);
    }

    /**
     * Why this plan builds no verify family, or null when it does. The verifier's projections
     * ({@code SkinnyMatMul}) read FP16 and Q8_0 weights on tensor-core devices, and its rollback is
     * a position rewind, which only holds for a family whose whole sequence state is its key/value
     * cache: the attention-only families whose provider says so ({@link
     * org.beehive.jitllm.backend.tornado.plan.TornadoPlanProvider#speculativeVerification}).
     */
    private static String verifyRefusal(Model model, SpeculativeConfig speculative) {
        if (!speculative.enabled()) {
            return "none, speculative decoding is off";
        }
        TornadoWeights tornadoWeights = (TornadoWeights) model.weights();
        for (DataType weights :
                List.of(tornadoWeights.dataType(), tornadoWeights.wclsByteArray.dataType())) {
            if (!TornadoPlanRegistry.provider(model)
                    .map(provider -> provider.speculativeVerification(weights))
                    .orElse(false)) {
                return "none, this family does not verify "
                        + weights
                        + " weights speculatively ("
                        + "Llama, Mistral, Qwen2, Qwen3, Phi-3 and Granite verify F16 and Q8_0)";
            }
        }
        if (!TensorCoreSupport.isTensorCoreCapableBackend()) {
            return "none, the device has no tensor cores";
        }
        return null;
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

    /** The verify family's rows: the last token and the drafted ones; 0 without a verifier. */
    public int verifyRows() {
        return verifyRows;
    }

    /** The per-chunk arrays the verify family reads from the primary's buffers; see narrow's. */
    public Map<Integer, Object[]> verifyRefreshes() {
        return verifyRefreshes;
    }

    /** The verifier's logits graph, or null without a verifier. */
    public VerifyLogitsTaskGraph verifyLogits() {
        return verifyLogits;
    }

    /** What the verify family's build bound, or why there is none. */
    public String describeVerify() {
        return verifyDescription;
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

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

import org.beehive.jitllm.backend.tornado.plan.components.SingleTokenForwardPlanComponents;
import org.beehive.jitllm.backend.tornado.plan.components.StagedForwardPlanComponents;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.model.ModelType;
import org.beehive.jitllm.runtime.tensor.DataType;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.enums.TornadoVMBackendType;

// @formatter:off
/**
 * Factory for {@link ForwardPlan} instances.
 *
 * <p>Dispatches across three axes in order:
 *
 * <ol>
 *   <li>Quantization ({@link DataType} — the representation the weights were materialized in)
 *   <li>Model family ({@link ModelType})
 *   <li>Execution mode ({@link ExecutionMode})
 * </ol>
 *
 * <p>Use the typed convenience methods when the execution mode is known at the call site:
 *
 * <ul>
 *   <li>{@link #createSingleToken} — returns {@link SingleTokenForwardPlan}
 *   <li>{@link #createPrefillDecode} — returns {@link PrefillDecodeForwardPlan}
 *   <li>{@link #createBatchPrefillDecode} — returns {@link BatchPrefillDecodeForwardPlan}
 * </ul>
 */
// @formatter:on
public class ForwardPlanFactory {

    private ForwardPlanFactory() {}

    // ── Typed public API ──────────────────────────────────────────────────────

    public static SingleTokenForwardPlan createSingleToken(
            DataType quantization, State state, Model model) {
        ForwardPlan plan = create(quantization, ExecutionMode.STANDARD, state, model);
        if (plan instanceof SingleTokenForwardPlan singleToken) return singleToken;
        throw new IllegalStateException(
                "Expected SingleTokenForwardPlan for STANDARD mode but got "
                        + plan.getClass().getSimpleName());
    }

    public static PrefillDecodeForwardPlan createPrefillDecode(
            DataType quantization, State state, Model model) {
        ForwardPlan plan = create(quantization, ExecutionMode.PREFILL_DECODE, state, model);
        if (plan instanceof PrefillDecodeForwardPlan prefillDecode) return prefillDecode;
        throw new IllegalStateException(
                "Expected PrefillDecodeForwardPlan for PREFILL_DECODE mode but got "
                        + plan.getClass().getSimpleName());
    }

    public static BatchPrefillDecodeForwardPlan createBatchPrefillDecode(
            DataType quantization, State state, Model model) {
        ForwardPlan plan = create(quantization, ExecutionMode.BATCH_PREFILL_DECODE, state, model);
        if (plan instanceof BatchPrefillDecodeForwardPlan batchPrefillDecode)
            return batchPrefillDecode;
        throw new IllegalStateException(
                "Expected BatchPrefillDecodeForwardPlan for BATCH_PREFILL_DECODE mode but got "
                        + plan.getClass().getSimpleName());
    }

    // ── Pipeline stages ───────────────────────────────────────────────────────

    /**
     * {@code plan} with the CUDA compiler options {@code model}'s family asks for, if any: see
     * {@link TornadoPlanProvider#cudaCompilerFlags}. Other backends ignore them.
     */
    public static TornadoExecutionPlan withFamilyCompilerFlags(
            TornadoExecutionPlan plan, Model model) {
        String flags =
                TornadoPlanRegistry.provider(model)
                        .map(TornadoPlanProvider::cudaCompilerFlags)
                        .orElse(null);
        if (flags != null) {
            plan.withCompilerFlags(TornadoVMBackendType.CUDA, flags);
        }
        return plan;
    }

    /**
     * The multiple {@code model}'s inner stage boundaries fall on: see {@link TornadoPlanProvider}.
     */
    public static int stageLayerAlignment(Model model) {
        return TornadoPlanRegistry.provider(model)
                .orElseThrow(() -> notSplit(model))
                .stageLayerAlignment();
    }

    /**
     * The state of one stage of {@code model} split across devices, built by the family's provider:
     * see {@link TornadoPlanProvider#stageState}.
     */
    public static State stageState(
            Model model, State session, int firstLayer, int endLayer, int prefillBatchSize) {
        return TornadoPlanRegistry.provider(model)
                .orElseThrow(() -> notSplit(model))
                .stageState(model, session, firstLayer, endLayer, prefillBatchSize);
    }

    /**
     * The components that build one stage of {@code model} in {@code mode}, bound to the stage's
     * state, under the same admission as a whole-model plan.
     *
     * @throws UnsupportedOperationException when the family cannot be split, or cannot be split in
     *     this mode
     */
    public static StagedForwardPlanComponents stageComponents(
            ExecutionMode mode, State stage, Model model) {
        if (mode == ExecutionMode.PREFILL_DECODE) {
            throw new UnsupportedOperationException(
                    "a model split across devices runs single-token or with batched prefill"
                            + " (--batch-prefill-size), not sequential prefill/decode");
        }
        DataType quantization = model.weights().dataType();
        SingleTokenForwardPlanComponents components =
                TornadoPlanRegistry.components(quantization, mode, stage, model)
                        .orElseThrow(() -> notSplit(model));
        if (!(components instanceof StagedForwardPlanComponents staged)) {
            throw notSplit(model);
        }
        return staged;
    }

    private static UnsupportedOperationException notSplit(Model model) {
        return new UnsupportedOperationException(
                "the "
                        + model.architectureId()
                        + " plan cannot be split across devices; drop --devices");
    }

    // ── Generic dispatch ──────────────────────────────────────────────────────

    /**
     * Dispatches on the representation the weights were <b>materialized</b> in, not on what the
     * file held. The two differ wherever a family converts: a Q4_K file arrives here as {@link
     * DataType#Q8_0} from a family that converts it, and as Q4_K from one that keeps it, and the
     * family's provider admits exactly what its loader keeps.
     */
    static ForwardPlan create(DataType quantization, ExecutionMode mode, State state, Model model) {
        // The representation errors come first, before any provider is consulted: they are facts
        // about materialization, true for every architecture, and asking a provider about a dtype
        // that never reaches the device would scatter one answer across ten files.
        switch (quantization) {
            case F16, Q8_0, Q4_0, Q4_1, Q5_0, Q4_K, Q5_K, Q6_K, IQ4_XS, MXFP4 -> {}
            case F32 -> throw new UnsupportedOperationException("F32 plans not yet implemented");
            case BF16 ->
                    throw new UnsupportedOperationException(
                            "BF16 is narrowed to F16 when materialized for the device; it should have"
                                    + " been mapped to F16 at load");
        }

        // Absence is now a configuration error rather than a fallback: there is nothing left to
        // fall back to, and a model whose provider is missing would otherwise fail somewhere less
        // informative.
        return TornadoPlanRegistry.create(quantization, mode, state, model)
                .orElseThrow(
                        () ->
                                new UnsupportedOperationException(
                                        "no plan provider is registered for architecture '"
                                                + model.architectureId()
                                                + "' ("
                                                + model.getModelType()
                                                + "). "
                                                + "Registered: "
                                                + TornadoPlanRegistry.registeredNames()
                                                + ". A provider is a file plus a service entry; if this build was"
                                                + " shaded, check that META-INF/services survived."));
    }
}

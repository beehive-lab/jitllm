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
import org.beehive.jitllm.backend.tornado.device.TornadoDevices;
import org.beehive.jitllm.backend.tornado.kernels.Lfm2Kernels;
import org.beehive.jitllm.backend.tornado.kernels.Qwen35MoeKernels;
import org.beehive.jitllm.backend.tornado.kernels.Qwen4ExpKernels;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsQ4_K;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsQ5_K;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsQ6_K;
import org.beehive.jitllm.backend.tornado.scheduling.WorkerGridFactory;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.backend.tornado.workspace.TornadoWorkspace;
import org.beehive.jitllm.inference.weights.Qwen35ExpertWeights;
import org.beehive.jitllm.model.qwen35moe.Qwen35Experts;
import org.beehive.jitllm.runtime.backend.BackendId;
import org.beehive.jitllm.runtime.tensor.DataType;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.WorkerGrid;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

// @formatter:off
/**
 * The {@code qwen4exp} single-token feed-forward: {@code qwen35moe}'s routing, with the routed and
 * shared experts each read in its own representation (IQ4_XS and K-quant experts, a Q8_0 shared
 * expert), and the {@link Qwen4ExpFrame} around the block.
 *
 * <p>From {@code wrapXb}: the router and the shared expert's gate, the top-k, the selected experts'
 * gate/up with SwiGLU into {@code wrapMoeHidden}, the shared expert's into its own buffer, and both
 * down projections weighted into {@code wrapX}. A workgroup per output row throughout.
 */
// @formatter:on
public final class Qwen4ExpFeedForward implements Qwen35FeedForward {

    private static final int LOCAL = Qwen4ExpTasks.LOCAL;

    private final TornadoWorkspace ws;
    private final Qwen35Experts experts;
    private final Qwen35ExpertWeights<TornadoTensor> tensors;
    private final int dim;
    private final Qwen4ExpFrame frame;

    /**
     * Whether the shared expert runs a warp per row ({@code sharedGateUpSiLUQ8_0Warp}, {@code
     * sharedDownResidualQ8_0Warp}): every trunk layer's shared gate, up and down Q8_0.
     */
    private final boolean warpShared;

    /** Where the chosen experts are copied for the expert graph, or {@code null} to bind all. */
    private final Qwen4ExpExpertStaging staging;

    public Qwen4ExpFeedForward(
            TornadoWorkspace ws,
            Qwen35Experts experts,
            Qwen35ExpertWeights<TornadoTensor> tensors,
            int dim,
            int layers,
            Qwen4ExpFrame frame,
            Qwen4ExpExpertStaging staging) {
        this.staging = staging;
        if (staging != null) {
            frame.combinesFeedForwardElsewhere(staging::stages);
        }
        this.ws = ws;
        this.experts = experts;
        this.tensors = tensors;
        this.dim = dim;
        this.frame = frame;
        this.warpShared =
                java.util.stream.IntStream.range(0, layers)
                        .allMatch(
                                l ->
                                        tensors.sharedGate()[l].dataType() == DataType.Q8_0
                                                && tensors.sharedUp()[l].dataType() == DataType.Q8_0
                                                && tensors.sharedDown()[l].dataType()
                                                        == DataType.Q8_0);
    }

    @Override
    public Qwen35LayerFrame frame() {
        return frame;
    }

    @Override
    public boolean readsQuantizedActivation() {
        return false;
    }

    @Override
    public void appendTasks(
            TaskGraph layer, KernelContext context, int layerIndex, UnaryOperator<String> tn) {
        appendRoutingTasks(layer, context, layerIndex, tn);
        experts(
                layer,
                context,
                layerIndex,
                tn,
                tensors.gateExperts()[layerIndex].asByteArray(),
                tensors.upExperts()[layerIndex].asByteArray(),
                tensors.downExperts()[layerIndex].asByteArray(),
                ws.wrapSelectedExperts);
    }

    @Override
    public boolean stagesExperts() {
        return staging != null;
    }

    @Override
    public boolean stagesExperts(int layerIndex) {
        return staging != null && staging.stages(layerIndex);
    }

    @Override
    public void appendRoutingTasks(
            TaskGraph layer, KernelContext context, int layerIndex, UnaryOperator<String> tn) {
        layer.task(
                tn.apply("moe_router"),
                Qwen35MoeKernels::routerAndSharedGate,
                context,
                ws.wrapXb,
                tensors.router()[layerIndex].asFloatArray(),
                tensors.sharedGateInput()[layerIndex].asFloatArray(),
                ws.wrapRouterLogits,
                ws.wrapSharedGate,
                dim,
                experts.count());
        layer.task(
                tn.apply("moe_topk"),
                Qwen35MoeKernels::routerTopK,
                context,
                ws.wrapRouterLogits,
                ws.wrapSelectedExperts,
                ws.wrapRoutingWeights,
                experts.count(),
                experts.used());
    }

    @Override
    public Object[] routingResult() {
        return new Object[] {ws.wrapSelectedExperts};
    }

    @Override
    public void stageExperts(int layerIndex) {
        staging.stage(layerIndex, ws.wrapSelectedExperts);
    }

    @Override
    public void appendExpertTasks(
            TaskGraph layer, KernelContext context, int layerIndex, UnaryOperator<String> tn) {
        experts(
                layer,
                context,
                layerIndex,
                tn,
                staging.gate(layerIndex),
                staging.up(layerIndex),
                staging.down(layerIndex),
                staging.slotTable(layerIndex));
    }

    @Override
    public List<Object> expertGraphWeights(int layerIndex) {
        return List.of(
                tensors.sharedGate()[layerIndex],
                tensors.sharedUp()[layerIndex],
                tensors.sharedDown()[layerIndex]);
    }

    @Override
    public Object[] stagedArrays(int layerIndex) {
        return staging.arrays(layerIndex);
    }

    /**
     * The routed experts {@code selected} picks out of {@code gate}, {@code up} and {@code down}
     * (layer {@code layerIndex}'s tensors, or the slots they were staged into), the shared expert,
     * and both added into {@code wrapX}.
     */
    private void experts(
            TaskGraph layer,
            KernelContext context,
            int layerIndex,
            UnaryOperator<String> tn,
            ByteArray gate,
            ByteArray up,
            ByteArray down,
            IntArray selected) {
        int hidden = experts.hiddenDim();
        int shared = experts.sharedHiddenDim();
        int used = experts.used();
        requireSameType(
                layerIndex,
                "routed gate/up",
                tensors.gateExperts()[layerIndex],
                tensors.upExperts()[layerIndex]);
        gateUp(
                layer,
                tn.apply("moe_gate_up"),
                layerIndex,
                context,
                ws.wrapMoeHidden,
                tensors.gateExperts()[layerIndex].dataType(),
                gate,
                up,
                selected,
                hidden,
                used);

        // The shared expert as a routed one: expert 0 of a one-expert stack, always selected.
        TornadoTensor sharedGate = tensors.sharedGate()[layerIndex];
        TornadoTensor sharedUp = tensors.sharedUp()[layerIndex];
        requireSameType(layerIndex, "shared gate/up", sharedGate, sharedUp);
        if (warpShared) {
            layer.task(
                    tn.apply("moe_shared_gate_up"),
                    Qwen4ExpKernels::sharedGateUpSiLUQ8_0Warp,
                    context,
                    ws.wrapXb,
                    ws.wrapQwen4SharedHidden,
                    sharedGate.asByteArray(),
                    sharedUp.asByteArray(),
                    dim,
                    shared);
        } else {
            gateUp(
                    layer,
                    tn.apply("moe_shared_gate_up"),
                    layerIndex,
                    context,
                    ws.wrapQwen4SharedHidden,
                    sharedGate.dataType(),
                    sharedGate.asByteArray(),
                    sharedUp.asByteArray(),
                    ws.wrapQwen4SharedSlot,
                    shared,
                    1);
        }

        down(
                layer,
                tn.apply("moe_down"),
                layerIndex,
                context,
                ws.wrapMoeHidden,
                tensors.downExperts()[layerIndex].dataType(),
                down,
                selected,
                ws.wrapRoutingWeights,
                hidden,
                used);
        // Weighted by sigmoid(gate . x), which the router task wrote.
        if (warpShared) {
            layer.task(
                    tn.apply("moe_shared_down"),
                    Qwen4ExpKernels::sharedDownResidualQ8_0Warp,
                    context,
                    ws.wrapQwen4SharedHidden,
                    ws.wrapX,
                    tensors.sharedDown()[layerIndex].asByteArray(),
                    ws.wrapSharedGate,
                    shared,
                    dim);
        } else {
            down(
                    layer,
                    tn.apply("moe_shared_down"),
                    layerIndex,
                    context,
                    ws.wrapQwen4SharedHidden,
                    tensors.sharedDown()[layerIndex].dataType(),
                    tensors.sharedDown()[layerIndex].asByteArray(),
                    ws.wrapQwen4SharedSlot,
                    ws.wrapSharedGate,
                    shared,
                    1);
        }
    }

    /** {@code hb[s·H + r] = silu(gate_e[r] . xb) · (up_e[r] . xb)}, {@code e = selected[s]}. */
    private void gateUp(
            TaskGraph layer,
            String name,
            int layerIndex,
            KernelContext c,
            FloatArray hb,
            DataType type,
            ByteArray g,
            ByteArray u,
            IntArray selected,
            int hidden,
            int slots) {
        FloatArray x = ws.wrapXb;
        // The routed experts only: the shared expert comes through here too, as one slot.
        if (slots == experts.used() && hidden == experts.hiddenDim()) {
            switch (routedGateUp(type)) {
                case IQ4_XS_WARP -> {
                    layer.task(
                            name,
                            Qwen4ExpKernels::expertGateUpSiLUIQ4_XSWarp,
                            c,
                            x,
                            hb,
                            g,
                            u,
                            selected,
                            dim,
                            hidden,
                            slots);
                    return;
                }
                case Q4_K_SIMDGROUP -> {
                    layer.task(
                            name,
                            TransformerComputeKernelsQ4_K::expertGateUpSiLUQ4_KSimdgroup,
                            c,
                            x,
                            hb,
                            g,
                            u,
                            selected,
                            dim,
                            hidden,
                            slots);
                    return;
                }
                case Q5_K_SIMDGROUP -> {
                    layer.task(
                            name,
                            TransformerComputeKernelsQ5_K::expertGateUpSiLUQ5_KSimdgroup,
                            c,
                            x,
                            hb,
                            g,
                            u,
                            selected,
                            dim,
                            hidden,
                            slots);
                    return;
                }
                case Q4_K_WARP -> {
                    layer.task(
                            name,
                            Qwen4ExpKernels::expertGateUpSiLUQ4_KWarp,
                            c,
                            x,
                            hb,
                            g,
                            u,
                            selected,
                            dim,
                            hidden,
                            slots);
                    return;
                }
                case Q5_K_WARP -> {
                    layer.task(
                            name,
                            Qwen4ExpKernels::expertGateUpSiLUQ5_KWarp,
                            c,
                            x,
                            hb,
                            g,
                            u,
                            selected,
                            dim,
                            hidden,
                            slots);
                    return;
                }
                case GENERIC -> {}
            }
        }
        switch (type) {
            case IQ4_XS ->
                    layer.task(
                            name,
                            Qwen4ExpKernels::expertGateUpSiLUIQ4_XS,
                            c,
                            x,
                            hb,
                            g,
                            u,
                            selected,
                            dim,
                            hidden,
                            slots,
                            LOCAL);
            case Q4_K ->
                    layer.task(
                            name,
                            Lfm2Kernels::expertGateUpSiLUQ4_K,
                            c,
                            x,
                            hb,
                            g,
                            u,
                            selected,
                            dim,
                            hidden,
                            slots,
                            LOCAL);
            case Q5_K ->
                    layer.task(
                            name,
                            Lfm2Kernels::expertGateUpSiLUQ5_K,
                            c,
                            x,
                            hb,
                            g,
                            u,
                            selected,
                            dim,
                            hidden,
                            slots,
                            LOCAL);
            case Q6_K ->
                    layer.task(
                            name,
                            Lfm2Kernels::expertGateUpSiLUQ6_K,
                            c,
                            x,
                            hb,
                            g,
                            u,
                            selected,
                            dim,
                            hidden,
                            slots,
                            LOCAL);
            case Q8_0 ->
                    layer.task(
                            name,
                            Lfm2Kernels::expertGateUpSiLUQ8_0,
                            c,
                            x,
                            hb,
                            g,
                            u,
                            selected,
                            dim,
                            hidden,
                            slots,
                            LOCAL);
            default -> throw unsupported(layerIndex, name, type.toString());
        }
    }

    /** {@code x[r] += Σ_s weights[s] · (down_e[r] . hb[s·H ..])}, {@code e = selected[s]}. */
    private void down(
            TaskGraph layer,
            String name,
            int layerIndex,
            KernelContext c,
            FloatArray hb,
            DataType type,
            ByteArray d,
            IntArray selected,
            FloatArray weights,
            int hidden,
            int slots) {
        FloatArray x = ws.wrapX;
        // The routed experts only: the shared expert comes through here too, as one slot.
        if (slots == experts.used() && warpRowDown(type)) {
            // A warp per output row over every slot (grid: downGrid).
            switch (type) {
                case Q4_K ->
                        layer.task(
                                name,
                                Qwen4ExpKernels::expertDownResidualQ4_KWarp,
                                c,
                                hb,
                                x,
                                d,
                                selected,
                                weights,
                                dim,
                                hidden,
                                slots);
                case Q5_K ->
                        layer.task(
                                name,
                                Qwen4ExpKernels::expertDownResidualQ5_KWarp,
                                c,
                                hb,
                                x,
                                d,
                                selected,
                                weights,
                                dim,
                                hidden,
                                slots);
                default ->
                        layer.task(
                                name,
                                Qwen4ExpKernels::expertDownResidualQ6_KWarp,
                                c,
                                hb,
                                x,
                                d,
                                selected,
                                weights,
                                dim,
                                hidden,
                                slots);
            }
            return;
        }
        if (slots == experts.used() && warpDown(type)) {
            // A warp per slot over four rows (grid: downGrid).
            layer.task(
                    name,
                    switch (type) {
                        case Q4_K ->
                                TransformerComputeKernelsQ4_K::expertDownResidualQ4_KWarpPerSlot;
                        case Q5_K ->
                                TransformerComputeKernelsQ5_K::expertDownResidualQ5_KWarpPerSlot;
                        default -> TransformerComputeKernelsQ6_K::expertDownResidualQ6_KWarpPerSlot;
                    },
                    c,
                    hb,
                    x,
                    d,
                    selected,
                    weights,
                    dim,
                    hidden,
                    slots);
            return;
        }
        switch (type) {
            case IQ4_XS ->
                    layer.task(
                            name,
                            Qwen4ExpKernels::expertDownResidualIQ4_XS,
                            c,
                            hb,
                            x,
                            d,
                            selected,
                            weights,
                            dim,
                            hidden,
                            slots,
                            LOCAL);
            case Q4_K ->
                    layer.task(
                            name,
                            Lfm2Kernels::expertDownResidualQ4_K,
                            c,
                            hb,
                            x,
                            d,
                            selected,
                            weights,
                            dim,
                            hidden,
                            slots,
                            LOCAL);
            case Q5_K ->
                    layer.task(
                            name,
                            Lfm2Kernels::expertDownResidualQ5_K,
                            c,
                            hb,
                            x,
                            d,
                            selected,
                            weights,
                            dim,
                            hidden,
                            slots,
                            LOCAL);
            case Q6_K ->
                    layer.task(
                            name,
                            Lfm2Kernels::expertDownResidualQ6_K,
                            c,
                            hb,
                            x,
                            d,
                            selected,
                            weights,
                            dim,
                            hidden,
                            slots,
                            LOCAL);
            case Q8_0 ->
                    layer.task(
                            name,
                            Lfm2Kernels::expertDownResidualQ8_0,
                            c,
                            hb,
                            x,
                            d,
                            selected,
                            weights,
                            dim,
                            hidden,
                            slots,
                            LOCAL);
            default -> throw unsupported(layerIndex, name, type.toString());
        }
    }

    private static void requireSameType(int layer, String what, TornadoTensor a, TornadoTensor b) {
        if (a.dataType() != b.dataType()) {
            throw unsupported(layer, what, a.dataType() + "/" + b.dataType());
        }
    }

    private static UnsupportedOperationException unsupported(int layer, String what, String type) {
        return new UnsupportedOperationException(
                "qwen4exp layer " + layer + " " + what + " has no device kernel for " + type);
    }

    @Override
    public List<Object> layerWeights(int layerIndex) {
        if (stagesExperts(layerIndex)) {
            // The routed experts are staged, and the shared expert is read by the expert graph.
            return List.of(tensors.router()[layerIndex], tensors.sharedGateInput()[layerIndex]);
        }
        return List.of(
                tensors.router()[layerIndex],
                tensors.sharedGateInput()[layerIndex],
                tensors.gateExperts()[layerIndex],
                tensors.upExperts()[layerIndex],
                tensors.downExperts()[layerIndex],
                tensors.sharedGate()[layerIndex],
                tensors.sharedUp()[layerIndex],
                tensors.sharedDown()[layerIndex]);
    }

    @Override
    public Object[] scratch() {
        return new Object[] {
            ws.wrapRouterLogits,
            ws.wrapSelectedExperts,
            ws.wrapRoutingWeights,
            ws.wrapSharedGate,
            ws.wrapMoeHidden,
            ws.wrapQwen4SharedHidden,
            ws.wrapQwen4SharedSlot
        };
    }

    @Override
    public void addWorkerGrids(GridScheduler scheduler, String prefix) {
        throw new UnsupportedOperationException(
                "qwen4exp picks its expert kernels per layer: its grids need the layer index");
    }

    @Override
    public void addWorkerGrids(GridScheduler scheduler, String prefix, int layerIndex) {
        scheduler.addWorkerGrid(prefix + "moe_router", warpWorker(experts.count() + 1));
        scheduler.addWorkerGrid(prefix + "moe_topk", WorkerGridFactory.genericWorker(32, 32));
        if (!stagesExperts(layerIndex)) {
            addExpertTaskGrids(scheduler, prefix, layerIndex);
        }
    }

    @Override
    public void addExpertWorkerGrids(GridScheduler scheduler, String prefix, int layerIndex) {
        frame.addFeedForwardCombineGrid(scheduler, prefix);
        addExpertTaskGrids(scheduler, prefix, layerIndex);
    }

    /** Grids of layer {@code layerIndex}'s expert tasks, in whichever graph runs them. */
    private void addExpertTaskGrids(GridScheduler scheduler, String prefix, int layerIndex) {
        int routedRows = experts.used() * experts.hiddenDim();
        scheduler.addWorkerGrid(
                prefix + "moe_gate_up",
                gateUpGrid(routedGateUp(tensors.gateExperts()[layerIndex].dataType()), routedRows));
        scheduler.addWorkerGrid(
                prefix + "moe_shared_gate_up",
                warpShared
                        ? warpRows(experts.sharedHiddenDim())
                        : Qwen4ExpTasks.groups(experts.sharedHiddenDim()));
        scheduler.addWorkerGrid(
                prefix + "moe_down",
                downGrid(tensors.downExperts()[layerIndex].dataType(), experts.used()));
        scheduler.addWorkerGrid(
                prefix + "moe_shared_down", warpShared ? warpRows(dim) : Qwen4ExpTasks.groups(dim));
    }

    /** The routed gate/up kernel for a layer whose gate and up tensors are in {@code type}. */
    private enum RoutedGateUp {
        /** {@code Qwen4ExpKernels.expertGateUpSiLUIQ4_XSWarp}: a warp per row. */
        IQ4_XS_WARP,
        /** {@code TransformerComputeKernelsQ4_K.expertGateUpSiLUQ4_KSimdgroup}. */
        Q4_K_SIMDGROUP,
        /** {@code TransformerComputeKernelsQ5_K.expertGateUpSiLUQ5_KSimdgroup}. */
        Q5_K_SIMDGROUP,
        /** {@code Qwen4ExpKernels.expertGateUpSiLUQ4_KWarp}: a warp per row. */
        Q4_K_WARP,
        /** {@code Qwen4ExpKernels.expertGateUpSiLUQ5_KWarp}: a warp per row. */
        Q5_K_WARP,
        /** A workgroup per (slot, row). */
        GENERIC
    }

    /**
     * The routed gate/up kernel for {@code type}, chosen per layer since a quantizer may mix types
     * across layers: the IQ4_XS warp kernel everywhere, the K-quant warp-per-row kernels on Metal,
     * and elsewhere the warp kernels where {@code lfm2moe} runs them (the 32-lane shuffle for Q4_K,
     * CUDA for Q5_K).
     */
    private RoutedGateUp routedGateUp(DataType type) {
        if (warpPerRow()) {
            if (type == DataType.Q4_K) {
                return RoutedGateUp.Q4_K_WARP;
            }
            if (type == DataType.Q5_K) {
                return RoutedGateUp.Q5_K_WARP;
            }
        }
        return switch (type) {
            case IQ4_XS -> RoutedGateUp.IQ4_XS_WARP;
            case Q4_K ->
                    Lfm2Layers.shuffle32() ? RoutedGateUp.Q4_K_SIMDGROUP : RoutedGateUp.GENERIC;
            case Q5_K ->
                    Lfm2Layers.warpExperts() ? RoutedGateUp.Q5_K_SIMDGROUP : RoutedGateUp.GENERIC;
            default -> RoutedGateUp.GENERIC;
        };
    }

    /**
     * Whether the routed down projection in {@code type} runs a warp per slot ({@code
     * expertDownResidualQ{4,5,6}_KWarpPerSlot}), as {@code lfm2moe} decides it.
     */
    private boolean warpDown(DataType type) {
        if (experts.used() > TransformerComputeKernelsQ4_K.MAX_SLOTS
                || experts.used() > TransformerComputeKernelsQ5_K.MAX_SLOTS
                || experts.used() > TransformerComputeKernelsQ6_K.MAX_SLOTS) {
            return false;
        }
        return switch (type) {
            case Q4_K, Q5_K -> Lfm2Layers.shuffle32();
            case Q6_K -> Lfm2Layers.warpExperts();
            default -> false;
        };
    }

    /**
     * Whether the routed down projection in {@code type} runs a warp per output row ({@code
     * Qwen4ExpKernels.expertDownResidualQ{4,5,6}_KWarp}): on Metal, for Q5_K and Q6_K, and for Q4_K
     * with more slots than {@link #warpDown}'s kernel takes.
     */
    private boolean warpRowDown(DataType type) {
        return warpPerRow()
                && switch (type) {
                    case Q5_K, Q6_K -> true;
                    case Q4_K -> !warpDown(type);
                    default -> false;
                };
    }

    /** Whether the K-quant warp-per-row kernels run: on Metal, over whole 256-weight blocks. */
    private boolean warpPerRow() {
        return TornadoDevices.current().backend().equals(BackendId.METAL)
                && dim % 256 == 0
                && experts.hiddenDim() % 256 == 0;
    }

    private static WorkerGrid gateUpGrid(RoutedGateUp kernel, int rows) {
        return switch (kernel) {
            case IQ4_XS_WARP, Q4_K_WARP, Q5_K_WARP -> warpRows(rows);
            case Q4_K_SIMDGROUP ->
                    groupRowsWorker(
                            rows,
                            TransformerComputeKernelsQ4_K.SIMDGROUP_GROUP_ROWS,
                            32 * TransformerComputeKernelsQ4_K.SIMDGROUPS);
            case Q5_K_SIMDGROUP ->
                    groupRowsWorker(
                            rows,
                            TransformerComputeKernelsQ5_K.SLOT_ROWS
                                    * TransformerComputeKernelsQ5_K.SIMDGROUPS,
                            32 * TransformerComputeKernelsQ5_K.SIMDGROUPS);
            case GENERIC -> Qwen4ExpTasks.groups(rows);
        };
    }

    private static WorkerGrid groupRowsWorker(int rows, int groupRows, int threads) {
        return WorkerGridFactory.genericWorker(
                ((rows + groupRows - 1) / groupRows) * threads, threads);
    }

    /** {@code rows} rows a warp each, {@code Qwen4ExpKernels.EXPERT_WARP_ROWS} a workgroup. */
    private static WorkerGrid warpRows(int rows) {
        int per = Qwen4ExpKernels.EXPERT_WARP_ROWS;
        return WorkerGridFactory.genericWorker((rows + per - 1) / per * 32 * per, 32 * per);
    }

    private WorkerGrid downGrid(DataType type, int used) {
        if (warpRowDown(type)) {
            return warpRows(dim);
        }
        if (warpDown(type)) {
            int rowsPerGroup =
                    type == DataType.Q4_K
                            ? TransformerComputeKernelsQ4_K.SIMDGROUP_ROWS
                            : type == DataType.Q5_K
                                    ? TransformerComputeKernelsQ5_K.SLOT_ROWS
                                    : TransformerComputeKernelsQ6_K.SLOT_ROWS;
            int groups = (dim + rowsPerGroup - 1) / rowsPerGroup;
            return WorkerGridFactory.genericWorker(groups * 32 * used, 32 * used);
        }
        return Qwen4ExpTasks.groups(dim);
    }

    private static WorkerGrid warpWorker(int warps) {
        int lanes = warps * 32;
        int local = Qwen35MoeKernels.LOCAL;
        return WorkerGridFactory.genericWorker((lanes + local - 1) / local * local, local);
    }
}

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

import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import org.beehive.jitllm.backend.tornado.kernels.GroupedExpertSimdgroupKernels;
import org.beehive.jitllm.backend.tornado.kernels.Int8GemmKernels;
import org.beehive.jitllm.backend.tornado.kernels.Lfm2BatchKernels;
import org.beehive.jitllm.backend.tornado.kernels.Qwen35MoeBatchKernels;
import org.beehive.jitllm.backend.tornado.kernels.TransformerBatchPrefillSimdgroupKernels;
import org.beehive.jitllm.backend.tornado.scheduling.BatchPrefillGemmPolicy;
import org.beehive.jitllm.backend.tornado.scheduling.WorkerGridFactory;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.backend.tornado.workspace.TornadoWorkspace;
import org.beehive.jitllm.inference.weights.Qwen35ExpertWeights;
import org.beehive.jitllm.model.qwen35moe.Qwen35Experts;
import org.beehive.jitllm.runtime.tensor.DataType;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.WorkerGrid;
import uk.ac.manchester.tornado.api.WorkerGrid2D;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;

// @formatter:off
/**
 * The {@code qwen35moe} feed-forward of one layer over a prompt chunk, in place of the dense one in
 * {@link Qwen35BatchPrefillLayers}: from the normalized and quantized chunk into {@code
 * wrapXBatch}.
 *
 * <p>Batched routing, the assignments grouped by expert, the grouped expert GEMMs, the shared
 * expert as three ordinary int8 GEMMs over the chunk, and the weighted combine into the residual
 * stream. See {@link Qwen35MoeBatchKernels}. The layer graphs own the graph structure; this class
 * adds the tasks, names the weights and scratch they bind, and registers the tasks' grids.
 *
 * <p>Experts that keep the file's own representation (a {@code qwen2moe} Q4_0, Q4_1 or Q6_K file's)
 * run the grouped GEMMs for their type. The shared expert runs here on the int8 GEMMs where each of
 * its weights is Q8_0 or Q4_0 ({@link #int8Shared}); any other the caller runs ({@code sharedHere}
 * false).
 */
// @formatter:on
public final class Qwen35MoeBatchFeedForward implements Qwen35BatchFeedForward {

    /** The int8 GEMM's output tile, which the shared expert's widths must fill. */
    private static final int GEMM_TILE = 128;

    private final TornadoWorkspace workspace;
    private final Qwen35Experts experts;
    private final Qwen35ExpertWeights<TornadoTensor> tensors;
    private final int dim;
    private final int batchSize;

    /**
     * How many parts the shared expert's gate and up GEMMs split K into ({@link
     * Qwen35BatchPrefillLayers#int8GemmSplits}). Their outputs are narrow -- Qwen4 35B-A3B's 512
     * wide at a 512-row chunk is sixteen tiles, a fifth of an RTX 5090 Laptop's multiprocessors --
     * so unsplit each ran its 32 rounds on a few blocks.
     */
    private final int sharedSplits;

    /**
     * How many parts {@link Qwen35MoeBatchKernels#routerTiled} splits K into, by the same rule:
     * Qwen4 35B-A3B's 256 experts at a 512-row chunk are only 32 tiles.
     */
    private final int routerSplits;

    /**
     * Whether the experts run on Metal's SIMD-group matrices over the FP32 chunk ({@link
     * GroupedExpertSimdgroupKernels}), as {@code lfm2moe}'s do, and the shared expert on the dense
     * SIMD-group GEMMs, rather than on int8 tensor cores.
     */
    private final boolean simdgroup = BatchPrefillGemmPolicy.simdgroup();

    /**
     * @param experts the experts' shape
     * @param tensors their tensors, per layer
     * @param dim the model width
     * @param batchSize the chunk width
     */
    public Qwen35MoeBatchFeedForward(
            TornadoWorkspace workspace,
            Qwen35Experts experts,
            Qwen35ExpertWeights<TornadoTensor> tensors,
            int dim,
            int batchSize) {
        if (experts.count() > Qwen35MoeBatchKernels.GROUP_THREADS
                || batchSize % Qwen35MoeBatchKernels.ROUTER_TILE != 0) {
            throw new UnsupportedOperationException(
                    "the batched expert path needs at most 1024 experts and a chunk width that is a"
                            + " multiple of 64");
        }
        this.workspace = workspace;
        this.experts = experts;
        this.tensors = tensors;
        this.dim = dim;
        this.batchSize = batchSize;
        int sms = Qwen35BatchPrefillLayers.smCount();
        this.routerSplits = routerSplits(experts, dim, batchSize, sms);
        this.sharedSplits = sharedSplits(experts, dim, batchSize, sms);
        // The workspace sized these for every chunk width up to the plan's (allocateBatchExperts):
        // a narrow family binds its twin's arrays, so none may be replaced here.
        requireHolds("wrapMoeLogitsBatch", workspace.wrapMoeLogitsBatch, routerRows(batchSize));
        requireHolds("wrapMoeSharedGateUp", workspace.wrapMoeSharedGateUp, sharedRows(batchSize));
        requireHolds("wrapMoeSharedHidden", workspace.wrapMoeSharedHidden, sharedRows(batchSize));
    }

    private int routerRows(int rows) {
        return routerSplits * rows * experts.count();
    }

    private int sharedRows(int rows) {
        return sharedSplits * rows * experts.sharedHiddenDim();
    }

    private static void requireHolds(String name, FloatArray array, int elements) {
        if (array == null || array.getSize() < elements) {
            throw new IllegalStateException(
                    name
                            + " holds "
                            + (array == null ? 0 : array.getSize())
                            + " floats, the split GEMMs need "
                            + elements);
        }
    }

    /**
     * How many parts {@link Qwen35MoeBatchKernels#routerTiled} splits K into at a chunk of {@code
     * rows} on a device of {@code sms} multiprocessors.
     */
    static int routerSplits(Qwen35Experts experts, int dim, int rows, int sms) {
        return experts.count() % Qwen35MoeBatchKernels.ROUTER_TILE == 0
                ? Qwen35BatchPrefillLayers.int8GemmSplits(
                        (rows / Qwen35MoeBatchKernels.ROUTER_TILE)
                                * (experts.count() / Qwen35MoeBatchKernels.ROUTER_TILE),
                        dim / Qwen35MoeBatchKernels.ROUTER_K,
                        sms)
                : 1;
    }

    /**
     * How many parts the shared expert's gate and up GEMMs split K into at a chunk of {@code rows}
     * on a device of {@code sms} multiprocessors.
     */
    static int sharedSplits(Qwen35Experts experts, int dim, int rows, int sms) {
        int shared = experts.sharedHiddenDim();
        return shared > 0 && shared % GEMM_TILE == 0 && dim % Int8GemmKernels.I8_BK == 0
                ? Qwen35BatchPrefillLayers.int8GemmSplits(
                        (rows / GEMM_TILE) * (shared / GEMM_TILE), dim / Int8GemmKernels.I8_BK, sms)
                : 1;
    }

    /**
     * The floats {@code wrapMoeLogitsBatch} needs for a plan {@code batch} rows wide: the router's
     * logits, or its split partial sums, at the widest any prefill family of that plan asks for.
     */
    public static int routerLogitsElements(Qwen35Experts experts, int dim, int batch) {
        return routerLogitsElements(experts, dim, batch, Qwen35BatchPrefillLayers.smCount());
    }

    static int routerLogitsElements(Qwen35Experts experts, int dim, int batch, int sms) {
        long most = (long) batch * experts.count();
        for (int rows : familyWidths(batch)) {
            most =
                    Math.max(
                            most,
                            (long) routerSplits(experts, dim, rows, sms) * rows * experts.count());
        }
        return Math.toIntExact(most);
    }

    /**
     * The floats {@code wrapMoeSharedGateUp} and {@code wrapMoeSharedHidden} each need for a plan
     * {@code batch} rows wide, at least {@code minimum}: the shared expert's activations, or the
     * split partial sums of its gate and up GEMMs, at the widest any prefill family asks for. The
     * gate's partial sums go to the gate buffer and the up's to the hidden buffer, which the reduce
     * then overwrites in place with the SwiGLU product.
     */
    public static int sharedPartialsElements(
            Qwen35Experts experts, int dim, int batch, int minimum) {
        return sharedPartialsElements(
                experts, dim, batch, minimum, Qwen35BatchPrefillLayers.smCount());
    }

    static int sharedPartialsElements(
            Qwen35Experts experts, int dim, int batch, int minimum, int sms) {
        long most = minimum;
        for (int rows : familyWidths(batch)) {
            most =
                    Math.max(
                            most,
                            (long) sharedSplits(experts, dim, rows, sms)
                                    * rows
                                    * experts.sharedHiddenDim());
        }
        return Math.toIntExact(most);
    }

    /**
     * Every chunk width a prefill family of a plan {@code batch} rows wide can have: the plan's own
     * and each narrower multiple of {@link Qwen35MoeBatchKernels#ROUTER_TILE}, which is what the
     * batched expert path accepts. A split count is not monotonic in the width, so the widest
     * family does not bound the others.
     */
    private static int[] familyWidths(int batch) {
        int tile = Qwen35MoeBatchKernels.ROUTER_TILE;
        int narrower = (batch - 1) / tile;
        int[] widths = new int[narrower + 1];
        for (int i = 0; i < narrower; i++) {
            widths[i] = (i + 1) * tile;
        }
        widths[narrower] = batch;
        return widths;
    }

    /** Adds layer {@code layerIndex}'s feed-forward tasks. */
    @Override
    public void appendTasks(TaskGraph layer, KernelContext context, int layerIndex) {
        appendRouter(layer, context, layerIndex);
        appendSharedGateInput(layer, context, layerIndex);
        appendTopK(layer, context);
        appendExperts(layer, context, layerIndex);
    }

    /** The router's logits for every token, tiled: the expert count a multiple of 64. */
    public void appendRouter(TaskGraph layer, KernelContext context, int layerIndex) {
        if (experts.count() % Qwen35MoeBatchKernels.ROUTER_TILE != 0) {
            throw new UnsupportedOperationException(
                    "the tiled router needs an expert count that is a multiple of 64");
        }
        var ws = workspace;
        layer.task(
                "moe_router",
                Qwen35MoeBatchKernels::routerTiled,
                context,
                ws.wrapNormedBatch,
                tensors.router()[layerIndex].asFloatArray(),
                ws.wrapMoeLogitsBatch,
                ws.batchStartPosHolder,
                dim,
                experts.count(),
                routerSplits,
                batchSize * experts.count());
    }

    /** Every token's shared-expert gate. */
    public void appendSharedGateInput(TaskGraph layer, KernelContext context, int layerIndex) {
        var ws = workspace;
        layer.task(
                "moe_shared_gate_input",
                Qwen35MoeBatchKernels::sharedGateBatch,
                context,
                ws.wrapNormedBatch,
                tensors.sharedGateInput()[layerIndex].asFloatArray(),
                ws.wrapMoeSharedGateBatch,
                ws.batchStartPosHolder,
                dim);
    }

    /** Every token's experts and their weights, renormalized over the chosen ones. */
    public void appendTopK(TaskGraph layer, KernelContext context) {
        var ws = workspace;
        layer.task(
                "moe_topk",
                Qwen35MoeBatchKernels::routerTopKBatch,
                context,
                ws.wrapMoeLogitsBatch,
                ws.wrapMoeIdsBatch,
                ws.wrapMoeWeightsBatch,
                ws.batchStartPosHolder,
                experts.count(),
                experts.used(),
                routerSplits,
                batchSize * experts.count());
    }

    /**
     * From the routed ids and weights on: the assignments grouped by expert, the grouped expert
     * GEMMs, the shared expert, and the weighted combine into the residual stream.
     */
    public void appendExperts(TaskGraph layer, KernelContext context, int layerIndex) {
        appendExperts(layer, context, layerIndex, true);
    }

    /**
     * {@link #appendExperts}, with the shared expert left to the caller where {@code sharedHere} is
     * false: the caller's tasks, added before these, write {@code wrapMoeSharedOut}, which the
     * combine reads. Where it is true the shared expert must be {@link #int8Shared}.
     */
    public void appendExperts(
            TaskGraph layer, KernelContext context, int layerIndex, boolean sharedHere) {
        if (simdgroup) {
            appendSimdgroupExperts(layer, context, layerIndex);
            return;
        }
        var ws = workspace;
        int hidden = experts.hiddenDim();
        int shared = experts.sharedHiddenDim();
        layer.task(
                "moe_group",
                Qwen35MoeBatchKernels::groupByExpert,
                context,
                ws.wrapMoeIdsBatch,
                ws.batchStartPosHolder,
                ws.wrapMoeSortedToken,
                ws.wrapMoePosition,
                ws.wrapMoeTiles,
                experts.count(),
                experts.used(),
                batchSize);
        TornadoTensor gate = tensors.gateExperts()[layerIndex];
        requireSameType(gate, tensors.upExperts()[layerIndex], "routed");
        layer.task(
                "moe_gate_up",
                switch (gate.dataType()) {
                    case Q8_0 -> Qwen35MoeBatchKernels::groupedGateUpQ8_0;
                    case Q4_0 -> Qwen35MoeBatchKernels::groupedGateUpQ4_0;
                    case Q4_1 -> Qwen35MoeBatchKernels::groupedGateUpQ4_1;
                    case Q4_K -> Qwen35MoeBatchKernels::groupedGateUpQ4_K;
                    case Q5_K -> Qwen35MoeBatchKernels::groupedGateUpQ5_K;
                    case Q6_K -> Qwen35MoeBatchKernels::groupedGateUpQ6_K;
                    case IQ4_XS -> Qwen35MoeBatchKernels::groupedGateUpIQ4_XS;
                    default -> throw unsupported(gate, "routed gate and up");
                },
                context,
                ws.wrapQ8ActBatch,
                ws.wrapQ8ActScales,
                ws.wrapMoeSortedToken,
                ws.wrapMoeTiles,
                bytes(tensors.gateExperts()[layerIndex]),
                bytes(tensors.upExperts()[layerIndex]),
                ws.wrapMoeHiddenBatch,
                dim,
                hidden);
        layer.task(
                "moe_hidden_q8",
                Int8GemmKernels::quantizeActivationsQ8Warp,
                context,
                ws.wrapMoeHiddenBatch,
                ws.wrapMoeHiddenQ8,
                ws.wrapMoeHiddenScales,
                hidden);
        TornadoTensor down = tensors.downExperts()[layerIndex];
        layer.task(
                "moe_down",
                switch (down.dataType()) {
                    case Q8_0 -> Qwen35MoeBatchKernels::groupedDownQ8_0;
                    case Q4_0 -> Qwen35MoeBatchKernels::groupedDownQ4_0;
                    case Q4_1 -> Qwen35MoeBatchKernels::groupedDownQ4_1;
                    case Q4_K -> Qwen35MoeBatchKernels::groupedDownQ4_K;
                    case Q5_K -> Qwen35MoeBatchKernels::groupedDownQ5_K;
                    case Q6_K -> Qwen35MoeBatchKernels::groupedDownQ6_K;
                    default -> throw unsupported(down, "routed down");
                },
                context,
                ws.wrapMoeHiddenQ8,
                ws.wrapMoeHiddenScales,
                ws.wrapMoeTiles,
                bytes(tensors.downExperts()[layerIndex]),
                ws.wrapMoeOutBatch,
                dim,
                hidden);
        // The shared expert, over every row of the chunk, unless the caller runs it.
        if (sharedHere) {
            appendSharedExpert(layer, context, layerIndex);
        }
        layer.task(
                "moe_combine",
                Qwen35MoeBatchKernels::combine,
                context,
                ws.wrapMoeOutBatch,
                ws.wrapMoePosition,
                ws.wrapMoeWeightsBatch,
                ws.wrapMoeSharedOut,
                ws.wrapMoeSharedGateBatch,
                ws.wrapXBatch,
                ws.batchStartPosHolder,
                dim,
                experts.used());
    }

    // @formatter:off
    /**
     * {@link #appendExperts} on Metal: the grouped SIMD-group GEMMs over the FP32 chunk, gate and
     * up apart, then the shared expert as three dense SIMD-group GEMMs, then the same combine.
     */
    // @formatter:on
    private void appendSimdgroupExperts(TaskGraph layer, KernelContext context, int layerIndex) {
        var ws = workspace;
        int hidden = experts.hiddenDim();
        int shared = experts.sharedHiddenDim();
        layer.task(
                "moe_group",
                Qwen35MoeBatchKernels::groupByExpert,
                context,
                ws.wrapMoeIdsBatch,
                ws.batchStartPosHolder,
                ws.wrapMoeSortedToken,
                ws.wrapMoePosition,
                ws.wrapMoeTiles,
                experts.count(),
                experts.used(),
                batchSize);
        requireSameType(
                tensors.gateExperts()[layerIndex], tensors.upExperts()[layerIndex], "routed");
        grouped(
                layer,
                context,
                "moe_gate",
                tensors.gateExperts()[layerIndex],
                ws.wrapNormedBatch,
                ws.wrapMoeHiddenBatch,
                1,
                dim,
                hidden);
        grouped(
                layer,
                context,
                "moe_up",
                tensors.upExperts()[layerIndex],
                ws.wrapNormedBatch,
                ws.wrapMoeOutBatch,
                1,
                dim,
                hidden);
        layer.task(
                "moe_swiglu",
                Lfm2BatchKernels::siluMultiplyAssignments,
                context,
                ws.batchStartPosHolder,
                ws.wrapMoeHiddenBatch,
                ws.wrapMoeOutBatch,
                hidden,
                experts.used());
        grouped(
                layer,
                context,
                "moe_down",
                tensors.downExperts()[layerIndex],
                ws.wrapMoeHiddenBatch,
                ws.wrapMoeOutBatch,
                0,
                hidden,
                dim);
        QuantizedBatchProjections dense = denseProjections(context);
        dense.projection(
                layer,
                "moe_shared_gate",
                ws.wrapNormedBatch,
                ws.wrapMoeSharedGateUp,
                tensors.sharedGate()[layerIndex],
                dim,
                shared,
                false);
        dense.projection(
                layer,
                "moe_shared_up",
                ws.wrapNormedBatch,
                ws.wrapMoeSharedHidden,
                tensors.sharedUp()[layerIndex],
                dim,
                shared,
                false);
        layer.task(
                "moe_shared_swiglu",
                Lfm2BatchKernels::siluMultiplyAssignments,
                context,
                ws.batchStartPosHolder,
                ws.wrapMoeSharedGateUp,
                ws.wrapMoeSharedHidden,
                shared,
                1);
        dense.projection(
                layer,
                "moe_shared_down",
                ws.wrapMoeSharedGateUp,
                ws.wrapMoeSharedOut,
                tensors.sharedDown()[layerIndex],
                shared,
                dim,
                false);
        layer.task(
                "moe_combine",
                Qwen35MoeBatchKernels::combine,
                context,
                ws.wrapMoeOutBatch,
                ws.wrapMoePosition,
                ws.wrapMoeWeightsBatch,
                ws.wrapMoeSharedOut,
                ws.wrapMoeSharedGateBatch,
                ws.wrapXBatch,
                ws.batchStartPosHolder,
                dim,
                experts.used());
    }

    /** One grouped expert GEMM over the tiles {@code moe_group} wrote, on SIMD-group matrices. */
    private void grouped(
            TaskGraph layer,
            KernelContext context,
            String name,
            TornadoTensor w,
            FloatArray in,
            FloatArray out,
            int gather,
            int n,
            int d) {
        var ws = workspace;
        boolean half = groupedHalfTiles(w.dataType(), d);
        layer.task(
                name,
                switch (w.dataType()) {
                    case IQ4_XS -> GroupedExpertSimdgroupKernels::groupedExpertGemmIQ4_XSHalfTiles;
                    case Q4_K ->
                            half
                                    ? GroupedExpertSimdgroupKernels::groupedExpertGemmQ4_KHalfTiles
                                    : GroupedExpertSimdgroupKernels::groupedExpertGemmQ4_K;
                    case Q5_K ->
                            half
                                    ? GroupedExpertSimdgroupKernels::groupedExpertGemmQ5_KHalfTiles
                                    : GroupedExpertSimdgroupKernels::groupedExpertGemmQ5_K;
                    case Q6_K ->
                            half
                                    ? GroupedExpertSimdgroupKernels::groupedExpertGemmQ6_KHalfTiles
                                    : GroupedExpertSimdgroupKernels::groupedExpertGemmQ6_K;
                    case Q8_0 -> GroupedExpertSimdgroupKernels::groupedExpertGemmQ8_0;
                    default -> throw unsupported(w, name);
                },
                context,
                in,
                out,
                bytes(w),
                ws.wrapMoeTiles,
                ws.wrapMoeSortedToken,
                gather,
                n,
                d);
    }

    /**
     * Whether a grouped GEMM to {@code d} outputs stages FP16 weight tiles: always for IQ4_XS,
     * which has no other form, and by the dense GEMMs' rule otherwise.
     */
    private boolean groupedHalfTiles(DataType type, int d) {
        int maxTiles = Qwen35MoeBatchKernels.maxTiles(batchSize * experts.used(), experts.count());
        return type == DataType.IQ4_XS
                || (type != DataType.Q8_0
                        && TransformerBatchPrefillSimdgroupKernels.halfTiles(
                                (d + 63) / 64, maxTiles * 64));
    }

    private QuantizedBatchProjections denseProjections(KernelContext context) {
        return new QuantizedBatchProjections(context, workspace, batchSize, true, false, 128);
    }

    /** Grids of {@link #appendSimdgroupExperts} in layer {@code layerIndex}. */
    private void addSimdgroupExpertGrids(GridScheduler scheduler, String prefix, int layerIndex) {
        int assignments = batchSize * experts.used();
        int hidden = experts.hiddenDim();
        int shared = experts.sharedHiddenDim();
        int maxTiles = Qwen35MoeBatchKernels.maxTiles(assignments, experts.count());
        scheduler.addWorkerGrid(
                prefix + "moe_group",
                WorkerGridFactory.genericWorker(
                        Qwen35MoeBatchKernels.GROUP_THREADS, Qwen35MoeBatchKernels.GROUP_THREADS));
        WorkerGrid gateUp =
                groupedWorker(tensors.gateExperts()[layerIndex].dataType(), hidden, maxTiles);
        scheduler.addWorkerGrid(prefix + "moe_gate", gateUp);
        scheduler.addWorkerGrid(prefix + "moe_up", gateUp);
        scheduler.addWorkerGrid(
                prefix + "moe_swiglu", WorkerGridFactory.genericWorker(assignments * hidden, 256));
        scheduler.addWorkerGrid(
                prefix + "moe_down",
                groupedWorker(tensors.downExperts()[layerIndex].dataType(), dim, maxTiles));
        QuantizedBatchProjections dense = denseProjections(new KernelContext());
        scheduler.addWorkerGrid(
                prefix + "moe_shared_gate", dense.worker(tensors.sharedGate()[layerIndex], shared));
        scheduler.addWorkerGrid(
                prefix + "moe_shared_up", dense.worker(tensors.sharedUp()[layerIndex], shared));
        scheduler.addWorkerGrid(
                prefix + "moe_shared_swiglu",
                WorkerGridFactory.genericWorker(batchSize * shared, 256));
        scheduler.addWorkerGrid(
                prefix + "moe_shared_down", dense.worker(tensors.sharedDown()[layerIndex], dim));
        scheduler.addWorkerGrid(
                prefix + "moe_combine", WorkerGridFactory.genericWorker(batchSize * dim, 256));
    }

    private WorkerGrid groupedWorker(DataType type, int d, int maxTiles) {
        int threads = TransformerBatchPrefillSimdgroupKernels.threads(groupedHalfTiles(type, d));
        return WorkerGridFactory.genericWorker(((d + 63) / 64) * maxTiles * threads, threads);
    }

    /**
     * The shared expert over Q8_0 or Q4_0 weights: three int8 GEMMs over the chunk, each reading
     * its weight in its own representation.
     */
    private void appendSharedExpert(TaskGraph layer, KernelContext context, int layerIndex) {
        if (!int8Shared(layerIndex)) {
            throw new UnsupportedOperationException(
                    "the shared expert's int8 GEMMs read Q8_0 and Q4_0, not "
                            + tensors.sharedGate()[layerIndex].dataType()
                            + "/"
                            + tensors.sharedUp()[layerIndex].dataType()
                            + "/"
                            + tensors.sharedDown()[layerIndex].dataType());
        }
        var ws = workspace;
        int shared = experts.sharedHiddenDim();
        layer.task(
                "moe_shared_gate",
                q4_0(tensors.sharedGate()[layerIndex])
                        ? Int8GemmKernels::gemmInt8Q4_0
                        : Int8GemmKernels::gemmInt8Q8_0,
                context,
                ws.wrapQ8ActBatch,
                ws.wrapQ8ActScales,
                tensors.sharedGate()[layerIndex].asByteArray(),
                ws.wrapMoeSharedGateUp,
                ws.wrapMoeSharedGateUp,
                batchSize,
                shared,
                dim,
                Int8GemmKernels.EPILOGUE_STORE,
                ws.wrapMoeSharedGateUp,
                sharedSplits,
                ws.batchStartPosHolder,
                shared,
                0);
        layer.task(
                "moe_shared_up",
                q4_0(tensors.sharedUp()[layerIndex])
                        ? Int8GemmKernels::gemmInt8Q4_0
                        : Int8GemmKernels::gemmInt8Q8_0,
                context,
                ws.wrapQ8ActBatch,
                ws.wrapQ8ActScales,
                tensors.sharedUp()[layerIndex].asByteArray(),
                ws.wrapMoeSharedHidden,
                ws.wrapMoeSharedGateUp,
                batchSize,
                shared,
                dim,
                Int8GemmKernels.EPILOGUE_SWIGLU,
                ws.wrapMoeSharedHidden,
                sharedSplits,
                ws.batchStartPosHolder,
                shared,
                0);
        if (sharedSplits > 1) {
            layer.task(
                    "moe_shared_reduce",
                    Int8GemmKernels::reduceSplitsSwiGLU,
                    context,
                    ws.wrapMoeSharedGateUp,
                    ws.wrapMoeSharedHidden,
                    batchSize * shared,
                    sharedSplits,
                    ws.batchStartPosHolder,
                    shared);
        }
        layer.task(
                "moe_shared_q8",
                Int8GemmKernels::quantizeActivationsQ8Warp,
                context,
                ws.wrapMoeSharedHidden,
                ws.wrapMoeSharedQ8,
                ws.wrapMoeSharedScales,
                shared);
        layer.task(
                "moe_shared_down",
                q4_0(tensors.sharedDown()[layerIndex])
                        ? Int8GemmKernels::gemmInt8Q4_0
                        : Int8GemmKernels::gemmInt8Q8_0,
                context,
                ws.wrapMoeSharedQ8,
                ws.wrapMoeSharedScales,
                tensors.sharedDown()[layerIndex].asByteArray(),
                ws.wrapMoeSharedOut,
                ws.wrapMoeSharedOut,
                batchSize,
                dim,
                shared,
                Int8GemmKernels.EPILOGUE_STORE,
                ws.wrapMoeSharedOut,
                1,
                ws.batchStartPosHolder,
                dim,
                0);
    }

    /**
     * Whether layer {@code layerIndex}'s shared expert runs on the int8 GEMMs here: each of its
     * weights Q8_0 or Q4_0.
     */
    public boolean int8Shared(int layerIndex) {
        return int8(tensors.sharedGate()[layerIndex])
                && int8(tensors.sharedUp()[layerIndex])
                && int8(tensors.sharedDown()[layerIndex]);
    }

    private static boolean int8(TornadoTensor w) {
        return w.dataType() == DataType.Q8_0 || w.dataType() == DataType.Q4_0;
    }

    private static boolean q4_0(TornadoTensor w) {
        return w.dataType() == DataType.Q4_0;
    }

    /** A gate and an up projection one fused GEMM decodes: they must share a type. */
    private static void requireSameType(TornadoTensor gate, TornadoTensor up, String which) {
        if (gate.dataType() != up.dataType()) {
            throw new UnsupportedOperationException(
                    "the batched "
                            + which
                            + " experts' gate and up projections are "
                            + gate.dataType()
                            + " and "
                            + up.dataType()
                            + ": one grouped GEMM decodes both, so they must share a type");
        }
    }

    private static IllegalStateException unsupported(TornadoTensor w, String which) {
        return new IllegalStateException(
                "no grouped tensor-core GEMM for " + which + " experts of type " + w.dataType());
    }

    /** Routed tensors the kernels read from another array: a copy the host made. */
    private final Map<TornadoTensor, ByteArray> substitutes = new IdentityHashMap<>();

    /** Makes the kernels read {@code tensor}'s bytes from {@code array}. */
    public void substitute(TornadoTensor tensor, ByteArray array) {
        substitutes.put(tensor, array);
    }

    private ByteArray bytes(TornadoTensor tensor) {
        ByteArray substitute = substitutes.get(tensor);
        return substitute != null ? substitute : tensor.asByteArray();
    }

    /** Layer {@code layerIndex}'s expert tensors, in place of the dense gate, up and down. */
    @Override
    public List<Object> layerWeights(int layerIndex) {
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

    /** The chunk's routing and expert scratch, bound by every layer graph in turn. */
    @Override
    public Object[] scratch() {
        var ws = workspace;
        Object[] expertScratch = {
            ws.wrapMoeLogitsBatch,
            ws.wrapMoeIdsBatch,
            ws.wrapMoeWeightsBatch,
            ws.wrapMoeSharedGateBatch,
            ws.wrapMoeSortedToken,
            ws.wrapMoePosition,
            ws.wrapMoeTiles,
            ws.wrapMoeHiddenBatch,
            ws.wrapMoeHiddenQ8,
            ws.wrapMoeHiddenScales,
            ws.wrapMoeOutBatch,
            ws.wrapMoeSharedGateUp,
            ws.wrapMoeSharedHidden,
            ws.wrapMoeSharedQ8,
            ws.wrapMoeSharedScales,
            ws.wrapMoeSharedOut
        };
        return expertScratch;
    }

    /** Grids of one layer's feed-forward tasks, whose qualified names start with {@code prefix}. */
    @Override
    public void addWorkerGrids(GridScheduler scheduler, String prefix) {
        if (simdgroup) {
            throw new IllegalStateException("the SIMD-group experts' grids depend on the layer");
        }
        addRouterAndTopKGrids(scheduler, prefix);
        addSharedGateInputGrid(scheduler, prefix);
        addExpertGrids(scheduler, prefix);
    }

    @Override
    public void addWorkerGrids(GridScheduler scheduler, String prefix, int layerIndex) {
        if (!simdgroup) {
            addWorkerGrids(scheduler, prefix);
            return;
        }
        addRouterAndTopKGrids(scheduler, prefix);
        addSharedGateInputGrid(scheduler, prefix);
        addSimdgroupExpertGrids(scheduler, prefix, layerIndex);
    }

    @Override
    public boolean readsInt8Activation() {
        return !simdgroup;
    }

    /** Grids of {@link #appendRouter} and {@link #appendTopK}. */
    public void addRouterAndTopKGrids(GridScheduler scheduler, String prefix) {
        WorkerGrid router =
                new WorkerGrid2D(
                        batchSize / Qwen35MoeBatchKernels.ROUTER_TILE * 256,
                        experts.count() / Qwen35MoeBatchKernels.ROUTER_TILE * routerSplits);
        router.setLocalWork(256, 1, 1);
        scheduler.addWorkerGrid(prefix + "moe_router", router);
        scheduler.addWorkerGrid(
                prefix + "moe_topk", WorkerGridFactory.genericWorker(batchSize * 32, 32));
    }

    /** Grid of {@link #appendSharedGateInput}. */
    public void addSharedGateInputGrid(GridScheduler scheduler, String prefix) {
        scheduler.addWorkerGrid(
                prefix + "moe_shared_gate_input",
                WorkerGridFactory.genericWorker(batchSize * 32, 128));
    }

    /**
     * Grids of {@link #appendExperts} in layer {@code layerIndex}, without the shared expert's
     * where the caller runs it ({@code sharedHere} false).
     */
    public void addExpertGrids(
            GridScheduler scheduler, String prefix, int layerIndex, boolean sharedHere) {
        if (sharedHere) {
            addExpertGrids(scheduler, prefix);
        } else {
            addRoutedExpertGrids(scheduler, prefix);
        }
    }

    /** Grids of {@link #appendExperts}, with the shared expert's int8 GEMMs. */
    public void addExpertGrids(GridScheduler scheduler, String prefix) {
        addRoutedExpertGrids(scheduler, prefix);
        int shared = experts.sharedHiddenDim();
        scheduler.addWorkerGrid(
                prefix + "moe_shared_q8", WorkerGridFactory.genericWorker(batchSize * shared, 128));
        int local = Int8GemmKernels.Q8_GEMM_THREADS;
        addGemmGrid(scheduler, prefix + "moe_shared_gate", shared * sharedSplits, local);
        addGemmGrid(scheduler, prefix + "moe_shared_up", shared * sharedSplits, local);
        addGemmGrid(scheduler, prefix + "moe_shared_down", dim, local);
        if (sharedSplits > 1) {
            scheduler.addWorkerGrid(
                    prefix + "moe_shared_reduce",
                    WorkerGridFactory.genericWorker(batchSize * shared, 256));
        }
    }

    /** Grids of the grouping, the routed GEMMs, their activation's quantization and the combine. */
    private void addRoutedExpertGrids(GridScheduler scheduler, String prefix) {
        int assignments = batchSize * experts.used();
        int shared = experts.sharedHiddenDim();
        int maxTiles = Qwen35MoeBatchKernels.maxTiles(assignments, experts.count());
        scheduler.addWorkerGrid(
                prefix + "moe_group",
                WorkerGridFactory.genericWorker(
                        Qwen35MoeBatchKernels.GROUP_THREADS, Qwen35MoeBatchKernels.GROUP_THREADS));
        WorkerGrid gateUp =
                new WorkerGrid2D(
                        experts.hiddenDim()
                                / Qwen35MoeBatchKernels.TILE_COLS
                                * Qwen35MoeBatchKernels.GEMM_THREADS,
                        maxTiles);
        gateUp.setLocalWork(Qwen35MoeBatchKernels.GEMM_THREADS, 1, 1);
        scheduler.addWorkerGrid(prefix + "moe_gate_up", gateUp);
        WorkerGrid down =
                new WorkerGrid2D(
                        dim / Qwen35MoeBatchKernels.TILE_COLS * Qwen35MoeBatchKernels.GEMM_THREADS,
                        maxTiles);
        down.setLocalWork(Qwen35MoeBatchKernels.GEMM_THREADS, 1, 1);
        scheduler.addWorkerGrid(prefix + "moe_down", down);
        scheduler.addWorkerGrid(
                prefix + "moe_hidden_q8",
                WorkerGridFactory.genericWorker(assignments * experts.hiddenDim(), 128));
        scheduler.addWorkerGrid(
                prefix + "moe_combine", WorkerGridFactory.genericWorker(batchSize * dim, 256));
    }

    /** An int8 GEMM's grid: a workgroup per output tile of the chunk. */
    private void addGemmGrid(GridScheduler scheduler, String task, int outputs, int local) {
        WorkerGrid gemm = new WorkerGrid2D((batchSize / GEMM_TILE) * local, outputs / GEMM_TILE);
        gemm.setLocalWork(local, 1, 1);
        scheduler.addWorkerGrid(task, gemm);
    }
}

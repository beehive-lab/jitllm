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

import java.util.ArrayList;
import java.util.List;
import org.beehive.jitllm.backend.tornado.device.TornadoDevices;
import org.beehive.jitllm.backend.tornado.kernels.Gemma4Kernels;
import org.beehive.jitllm.backend.tornado.kernels.Qwen35AttentionKernels;
import org.beehive.jitllm.backend.tornado.kernels.Qwen35DeltaNetKernels;
import org.beehive.jitllm.backend.tornado.kernels.Qwen35MMAKernels;
import org.beehive.jitllm.backend.tornado.kernels.Qwen3Kernels;
import org.beehive.jitllm.backend.tornado.kernels.Qwen4ExpKernels;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernels;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsIQ4_XS;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsLayered;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsQ4_0;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsQ4_0Packed;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsQ4_1;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsQ4_K;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsQ5_K;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsQ6_K;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsQ8_0DP4A;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsQ8_0Packed;
import org.beehive.jitllm.backend.tornado.kernels.TransformerPagedKvKernels;
import org.beehive.jitllm.backend.tornado.plan.FusedOperandSupport;
import org.beehive.jitllm.backend.tornado.plan.UnifiedMemoryWeights;
import org.beehive.jitllm.backend.tornado.plan.prepacking.WeightPrepacker;
import org.beehive.jitllm.backend.tornado.plan.prepacking.WeightPrepacking;
import org.beehive.jitllm.backend.tornado.scheduling.LaneAttentionPolicy;
import org.beehive.jitllm.backend.tornado.scheduling.SchedulerDetectionService;
import org.beehive.jitllm.backend.tornado.scheduling.SchedulerType;
import org.beehive.jitllm.backend.tornado.scheduling.WorkerGridFactory;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.inference.state.Qwen35State;
import org.beehive.jitllm.inference.weights.tornado.Qwen35TornadoWeights;
import org.beehive.jitllm.model.qwen35.Qwen35Configuration;
import org.beehive.jitllm.runtime.backend.BackendId;
import org.beehive.jitllm.runtime.backend.Device;
import org.beehive.jitllm.runtime.backend.DeviceCapability;
import org.beehive.jitllm.runtime.tensor.DataType;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.ImmutableTaskGraph;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.WorkerGrid;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;

// @formatter:off
/**
 * The {@code qwen35} transformer layers, one task graph per block.
 *
 * <h2>Two layer kinds, one graph shape</h2>
 *
 * <p>Three quarters of the blocks mix with a Gated Delta Net and one quarter with attention, and
 * which is which is {@link Qwen35Configuration#isRecurrentLayer(int)} — the same answer the host
 * path uses. Both kinds then run the same dense SwiGLU feed-forward, and both have the same outer
 * residual shape. The per-layer arrays are indexed by <b>absolute</b> block, and are {@code null}
 * at blocks of the other kind; a layer validates the tensors its own kind needs before it builds a
 * single task, so a mis-shaped file fails naming the layer, the role and the representation rather
 * than by dereferencing null somewhere inside TornadoVM.
 *
 * <h2>Every task is selected by the representation of the tensor it reads</h2>
 *
 * <p>This is the first family whose model is genuinely mixed: Q4_0 projections and embeddings, Q4_1
 * {@code ffn_down} on the first eight blocks, Q5_K {@code ssm_out}, a Q6_K vocabulary projection,
 * F32 norms and SSM parameters. Nothing is materialized to a common representation, so a task is
 * bound to a format-specific kernel chosen <b>here</b>, before compilation — never to a kernel that
 * switches on a dtype inside its inner loop, which would cost the compiler the fixed addressing
 * that makes the loop worth writing.
 *
 * <p>The one task that reads two weights at once is the fused gate/up feed-forward. It states that
 * its operands must share a representation and refuses a mixture by name; it does not convert one
 * of them, and it does not read one block layout as another.
 *
 * <h2>What it does not do</h2>
 *
 * <p>Single-token decode only. There are no prefill or batch variants of these graphs, and the
 * provider declares none. The MTP block past the trunk is not built here: it is a draft head, not
 * part of ordinary generation, and {@code numberOfLayers()} excludes it.
 */
// @formatter:on
public class Qwen35FFNLayers
        extends AbstractTransformerLayerTaskGraphs<Qwen35TornadoWeights, Qwen35Configuration> {

    /**
     * Lanes per workgroup for a matrix-vector task: one workgroup reduces one output row. 32 on
     * Metal, one SIMD group: Qwen3.5-0.8B Q8_0 tg128 136 -> 165 tok/s on an M4 Pro against 128.
     */
    private static int matVecLocal() {
        return metalBackend() ? 32 : 128;
    }

    /** Lanes per workgroup for an elementwise task. */
    private static final int ELEMENTWISE_LOCAL = 128;

    /** The head width the split-KV warp kernel is written for: eight dimensions per lane. */
    private static final int SPLIT_KV_MAX_HEAD = 256;

    /** Lanes per split-KV workgroup: one warp per (head, split). */
    private static final int SPLIT_KV_LOCAL = 32;

    private final Qwen35State qwen35State;

    /**
     * What each weight-reading task was bound to, in construction order.
     *
     * <p>Recorded rather than derived: which kernel a task got is what changes when a tensor's
     * representation changes, and it is the only thing about a built plan a test can compare
     * without executing it. {@code Qwen35GraphTopologyTest} asserts over this.
     */
    private final List<Dispatch> dispatches = new ArrayList<>();

    // @formatter:off
    /**
     * One weight-reading task: where it is, what it reads, which kernel decodes it, and whether its
     * <b>activation</b> reached it quantized.
     *
     * <p>The last of those is not derivable from the other three. Whether a projection takes the
     * packed-integer path depends on what the buffer it reads happens to hold at that point in the
     * layer, which is a fact about ordering rather than about the tensor — so it is recorded here
     * and asserted, not inferred.
     */
    // @formatter:on
    public record Dispatch(
            int layer,
            String task,
            String role,
            DataType representation,
            boolean quantizedActivation) {}

    /**
     * The graph layer 0 consumes its activation from.
     *
     * <p>{@code activationUpdate} in the single-token plan and {@code decodeActivation} in the
     * prefill/decode one. The layer computation is identical in both — sequential prefill is these
     * graphs with the logits graph skipped — so the plan shape is the only thing that differs, and
     * it differs by a name.
     */
    private final String activationGraphName;

    /** The feed-forward of a family built on this one, or {@code null} for the dense SwiGLU. */
    protected final Qwen35FeedForward feedForward;

    /** What the family puts around each block, or {@code null} for this family's norms. */
    private Qwen35LayerFrame frame() {
        return feedForward == null ? null : feedForward.frame();
    }

    /**
     * The block input the frame wrote into {@code wrapXb}, quantized as the norm's apply would have
     * quantized it, so every projection below dispatches as it does after a norm.
     */
    private void quantizeFrameInput(TaskGraph layer, String task) {
        if (dp4a()) {
            layer.task(
                    tn(task),
                    TransformerComputeKernelsQ4_0::quantizeActivationQ8Blocks,
                    context,
                    qwen35State.workspace.wrapXb,
                    qwen35State.workspace.wrapXbQuants,
                    qwen35State.workspace.wrapXbScales,
                    qwen35State.workspace.wrapXbSums);
        }
    }

    public Qwen35FFNLayers(
            Qwen35State state,
            Qwen35TornadoWeights weights,
            Qwen35Configuration config,
            SchedulerType schedulerType) {
        this(state, weights, config, schedulerType, GraphNames.ACTIVATION_UPDATE);
    }

    public Qwen35FFNLayers(
            Qwen35State state,
            Qwen35TornadoWeights weights,
            Qwen35Configuration config,
            SchedulerType schedulerType,
            String activationGraphName) {
        this(
                state,
                weights,
                config,
                schedulerType,
                activationGraphName,
                0,
                config.numberOfLayers());
    }

    /**
     * The layers {@code [firstLayer, endLayer)} only: one stage of a model split across devices.
     * The first layer of the range takes the role layer 0 has otherwise. The key/value and
     * recurrent state keep their whole-model layout and absolute indices, so a stage's state holds
     * room for every layer and uses its own.
     */
    public Qwen35FFNLayers(
            Qwen35State state,
            Qwen35TornadoWeights weights,
            Qwen35Configuration config,
            SchedulerType schedulerType,
            String activationGraphName,
            int firstLayer,
            int endLayer) {
        this(
                state,
                weights,
                config,
                schedulerType,
                activationGraphName,
                firstLayer,
                endLayer,
                null);
    }

    /**
     * The layers {@code [firstLayer, endLayer)}, their feed-forward {@code feedForward} in place of
     * the dense SwiGLU when it is not null: a family built on this one.
     */
    public Qwen35FFNLayers(
            Qwen35State state,
            Qwen35TornadoWeights weights,
            Qwen35Configuration config,
            SchedulerType schedulerType,
            String activationGraphName,
            int firstLayer,
            int endLayer,
            Qwen35FeedForward feedForward) {
        super(state, weights, config, schedulerType);
        if (feedForward != null && feedForward.readsQuantizedActivation() && !dp4a()) {
            throw new UnsupportedOperationException(
                    "this feed-forward reads a quantized activation, which needs a device with"
                            + " packed integer dot products");
        }
        this.qwen35State = state;
        this.activationGraphName = activationGraphName;
        this.feedForward = feedForward;
        restrictToLayers(firstLayer, endLayer);
        setupFFNLayers();
    }

    /** The dispatch inventory, in construction order. */
    public List<Dispatch> dispatchInventory() {
        return List.copyOf(dispatches);
    }

    // ── validation ────────────────────────────────────────────────────────────

    /**
     * The tensor a layer's role must carry, or a failure naming what is missing.
     *
     * <p>A {@code null} here means the file disagrees with the topology the metadata declares — a
     * block the configuration calls recurrent that carries attention tensors, or the reverse. That
     * is a load-time fact, and the message says which block and which role rather than leaving a
     * null to surface as a NullPointerException inside graph construction.
     */
    private TornadoTensor require(TornadoTensor[] tensors, int layer, String role) {
        TornadoTensor tensor = tensors == null || layer >= tensors.length ? null : tensors[layer];
        if (tensor == null) {
            throw new IllegalStateException(
                    "qwen35 block "
                            + layer
                            + " is a "
                            + (config.isRecurrentLayer(layer) ? "recurrent" : "attention")
                            + " layer and must carry "
                            + role
                            + ", which this model does not hold for it");
        }
        return tensor;
    }

    // ── per-representation matrix-vector dispatch ─────────────────────────────

    /**
     * {@code out = w · x}, or {@code out += w · x}, by the representation {@code w} is in.
     *
     * <p>The selection happens here, at plan construction, so each task is compiled against one
     * block layout with fixed addressing. A representation with no kernel for this shape is refused
     * by name: converting it would double what it occupies and hide the gap.
     */
    private void matVec(
            TaskGraph graph,
            int layer,
            String task,
            String role,
            TornadoTensor w,
            FloatArray x,
            FloatArray out,
            int n,
            int d,
            boolean residual) {
        requireWholeBlocks(layer, task, role, w.dataType(), n);
        boolean packed =
                w.dataType() == DataType.Q4_0
                        && ((!residual && x == state.workspace.wrapXb && normedActivationQuantized)
                                || (residual
                                        && x == state.workspace.wrapHb
                                        && hiddenActivationQuantized));
        // ffn_down where this family holds it as Q4_1 -- the first eight blocks. The activation is
        // the one ffn_down_quantize already produced for the Q4_0 layers, so the condition is the
        // Q4_0 residual case's with the representation changed; the weights stay native Q4_1.
        boolean packedQ4_1 =
                w.dataType() == DataType.Q4_1
                        && residual
                        && x == state.workspace.wrapHb
                        && hiddenActivationQuantized;
        // The Q5_K readout projection, computed once and used both to record the dispatch and to
        // choose the kernel below: a flag that decided one and not the other would make the
        // inventory describe a plan that was not built. Eligibility is carried entirely by
        // ssmActivationQuantized, which is set only where the quantization was actually emitted --
        // that is, only under the packed gate, only in a recurrent layer, and only when the scratch
        // was long enough for the readout.
        boolean packedQ5_K =
                w.dataType() == DataType.Q5_K
                        && residual
                        && x == state.workspace.wrapSsmOut
                        && ssmActivationQuantized;
        // Q8_0 wherever the activation it reads has been quantized: the normalized input, the
        // SwiGLU output or the delta-net readout. The weight block is already signed bytes, so the
        // packed dot product needs no conversion of it.
        boolean quantizedInput =
                (!residual && x == state.workspace.wrapXb && normedActivationQuantized)
                        || (residual && x == state.workspace.wrapHb && hiddenActivationQuantized)
                        || (residual && x == state.workspace.wrapSsmOut && ssmActivationQuantized)
                        || (residual && x == state.workspace.wrapXb && gatedAttentionQuantized);
        // IQ4_XS wherever an activation is quantized, as Q8_0: the mixed K-quant files carry it.
        boolean packedIQ4_XS = w.dataType() == DataType.IQ4_XS && quantizedInput;
        boolean packedQ8_0 =
                w.dataType() == DataType.Q8_0
                        && ((!residual && x == state.workspace.wrapXb && normedActivationQuantized)
                                || (residual
                                        && x == state.workspace.wrapHb
                                        && hiddenActivationQuantized)
                                || (residual
                                        && x == state.workspace.wrapSsmOut
                                        && ssmActivationQuantized)
                                || (residual
                                        && x == state.workspace.wrapXb
                                        && gatedAttentionQuantized));
        dispatches.add(
                new Dispatch(
                        layer,
                        task,
                        role,
                        w.dataType(),
                        packed || packedQ5_K || packedQ4_1 || packedQ8_0 || packedIQ4_XS));
        switch (w.dataType()) {
            case F32 -> {
                if (residual) {
                    throw unsupported(layer, task, role, w.dataType(), "an accumulating");
                }
                graph.task(
                        tn(task),
                        TransformerComputeKernelsLayered::matrixVectorGeneric,
                        context,
                        x,
                        out,
                        w.asFloatArray(),
                        n,
                        d,
                        matVecLocal());
            }
            case F16 -> {
                if (residual) {
                    graph.task(
                            tn(task),
                            TransformerComputeKernelsLayered::matrixVectorGenericWithResidual,
                            context,
                            x,
                            out,
                            w.asHalfFloatArray(),
                            n,
                            d,
                            matVecLocal());
                } else {
                    graph.task(
                            tn(task),
                            TransformerComputeKernelsLayered::matrixVectorGeneric,
                            context,
                            x,
                            out,
                            w.asHalfFloatArray(),
                            n,
                            d,
                            matVecLocal());
                }
            }
            case Q8_0 -> {
                if (state.workspace.prepacking.prepackedQ8(w) && !packedQ8_0) {
                    prepackedQ8Tasks().add(layer + "." + task);
                    graph.task(
                            tn(task),
                            TransformerComputeKernelsQ8_0Packed::matrixVectorQ8_0PackedF32,
                            context,
                            x,
                            out,
                            w.asByteArray(),
                            n,
                            d,
                            residual ? 1 : 0);
                } else if (state.workspace.prepacking.prepackedQ8(w)) {
                    prepackedQ8Tasks().add(layer + "." + task);
                    graph.task(
                            tn(task),
                            TransformerComputeKernelsQ8_0Packed::matrixVectorQ8_0Packed,
                            context,
                            state.workspace.wrapXbQuants,
                            state.workspace.wrapXbScales,
                            out,
                            w.asByteArray(),
                            n,
                            d,
                            residual ? 1 : 0);
                } else if (packedQ8_0) {
                    graph.task(
                            tn(task),
                            residual
                                    ? TransformerComputeKernelsQ8_0DP4A
                                            ::matrixVectorGenericWithResidualQ8_0DP4A
                                    : TransformerComputeKernelsQ8_0DP4A
                                            ::matrixVectorGenericQ8_0DP4A,
                            context,
                            state.workspace.wrapXbQuants,
                            state.workspace.wrapXbScales,
                            out,
                            w.asByteArray(),
                            n,
                            d,
                            matVecLocal());
                } else if (residual) {
                    graph.task(
                            tn(task),
                            TransformerComputeKernelsLayered
                                    ::matrixVectorGenericWithResidualQ8_0Byte,
                            context,
                            x,
                            out,
                            w.asByteArray(),
                            n,
                            d,
                            matVecLocal());
                } else {
                    graph.task(
                            tn(task),
                            TransformerComputeKernelsLayered::matrixVectorGenericQ8Byte,
                            context,
                            x,
                            out,
                            w.asByteArray(),
                            n,
                            d,
                            matVecLocal());
                }
            }
            case Q4_0 -> {
                if (state.workspace.prepacking.prepackedQ4(w)) {
                    // A prepacked weight: the quantized activation where the branch made one (the
                    // two
                    // DP4A conditions below), otherwise the FP32 one.
                    boolean quantized =
                            (residual && x == state.workspace.wrapHb && hiddenActivationQuantized)
                                    || (!residual
                                            && x == state.workspace.wrapXb
                                            && normedActivationQuantized);
                    prepackedQ4Tasks().add(layer + "." + task);
                    if (quantized) {
                        graph.task(
                                tn(task),
                                TransformerComputeKernelsQ4_0Packed::matrixVectorQ4_0Packed,
                                context,
                                state.workspace.wrapXbQuants,
                                state.workspace.wrapXbScales,
                                out,
                                w.asByteArray(),
                                n,
                                d,
                                residual ? 1 : 0);
                    } else {
                        graph.task(
                                tn(task),
                                TransformerComputeKernelsQ4_0Packed::matrixVectorQ4_0PackedF32,
                                context,
                                x,
                                out,
                                w.asByteArray(),
                                n,
                                d,
                                residual ? 1 : 0);
                    }
                } else if (residual && x == state.workspace.wrapHb && hiddenActivationQuantized) {
                    graph.task(
                            tn(task),
                            TransformerComputeKernelsQ4_0::matrixVectorGenericWithResidualQ4_0DP4A,
                            context,
                            state.workspace.wrapXbQuants,
                            state.workspace.wrapXbScales,
                            state.workspace.wrapXbSums,
                            out,
                            w.asByteArray(),
                            n,
                            d,
                            matVecLocal());
                } else if (!residual && x == state.workspace.wrapXb && normedActivationQuantized) {
                    // The packed-integer path, for a projection whose input the branch already
                    // quantized. Weights stay Q4_0; the activation is what changed representation.
                    graph.task(
                            tn(task),
                            TransformerComputeKernelsQ4_0::matrixVectorGenericQ4_0DP4A,
                            context,
                            state.workspace.wrapXbQuants,
                            state.workspace.wrapXbScales,
                            state.workspace.wrapXbSums,
                            out,
                            w.asByteArray(),
                            n,
                            d,
                            matVecLocal());
                } else if (residual) {
                    graph.task(
                            tn(task),
                            TransformerComputeKernelsQ4_0::matrixVectorGenericWithResidualQ4_0,
                            context,
                            x,
                            out,
                            w.asByteArray(),
                            n,
                            d,
                            matVecLocal());
                } else {
                    graph.task(
                            tn(task),
                            TransformerComputeKernelsQ4_0::matrixVectorGenericQ4_0,
                            context,
                            x,
                            out,
                            w.asByteArray(),
                            n,
                            d,
                            matVecLocal());
                }
            }
            case Q4_1 -> {
                if (packedQ4_1) {
                    // The same contract the Q4_0 branch above uses: the activation this projection
                    // reads was quantized into the shared scratch by ffn_down_quantize, which
                    // already runs for every layer. Weights stay native Q4_1; only the activation
                    // changed representation.
                    graph.task(
                            tn(task),
                            TransformerComputeKernelsQ4_1::matrixVectorGenericWithResidualQ4_1DP4A,
                            context,
                            state.workspace.wrapXbQuants,
                            state.workspace.wrapXbScales,
                            state.workspace.wrapXbSums,
                            out,
                            w.asByteArray(),
                            n,
                            d,
                            matVecLocal());
                } else if (residual) {
                    graph.task(
                            tn(task),
                            TransformerComputeKernelsQ4_1::matrixVectorGenericWithResidualQ4_1,
                            context,
                            x,
                            out,
                            w.asByteArray(),
                            n,
                            d,
                            matVecLocal());
                } else {
                    graph.task(
                            tn(task),
                            TransformerComputeKernelsQ4_1::matrixVectorGenericQ4_1,
                            context,
                            x,
                            out,
                            w.asByteArray(),
                            n,
                            d,
                            matVecLocal());
                }
            }
            case Q4_K -> {
                if (simdgroupQ4_K(w)) {
                    // Metal: four rows per SIMD group, as QuantizedProjections runs Q4_K.
                    simdgroupQ4_KTasks().add(layer + "." + task);
                    graph.task(
                            tn(task),
                            residual
                                    ? TransformerComputeKernelsQ4_K
                                            ::matrixVectorWithResidualQ4_KSimdgroup
                                    : TransformerComputeKernelsQ4_K::matrixVectorQ4_KSimdgroup,
                            context,
                            x,
                            out,
                            w.asByteArray(),
                            n,
                            d);
                } else if (residual) {
                    graph.task(
                            tn(task),
                            TransformerComputeKernelsQ4_K::matrixVectorGenericWithResidualQ4_K,
                            context,
                            x,
                            out,
                            w.asByteArray(),
                            n,
                            d,
                            matVecLocal());
                } else {
                    graph.task(
                            tn(task),
                            TransformerComputeKernelsQ4_K::matrixVectorGenericQ4_K,
                            context,
                            x,
                            out,
                            w.asByteArray(),
                            n,
                            d,
                            matVecLocal());
                }
            }
            case Q5_K -> {
                if (simdgroupQ5_K() && (residual || !warpQ5_K())) {
                    // Four rows per SIMD group, float activation, as the Q4_K kernel. Where the
                    // warp-per-row kernel applies (CUDA, no residual) that one runs instead.
                    simdgroupQ5_KTasks.add(layer + "." + task);
                    graph.task(
                            tn(task),
                            TransformerComputeKernelsQ5_K::matrixVectorQ5_KSimdgroup,
                            context,
                            x,
                            out,
                            w.asByteArray(),
                            n,
                            d,
                            residual ? 1 : 0);
                } else if (packedQ5_K) {
                    // The packed-integer path for ssm_out, whose activation the delta-net branch
                    // has just quantized. Weights stay Q5_K; the activation is what changed
                    // representation.
                    graph.task(
                            tn(task),
                            TransformerComputeKernelsQ5_K::matrixVectorGenericWithResidualQ5_KDP4A,
                            context,
                            state.workspace.wrapXbQuants,
                            state.workspace.wrapXbScales,
                            state.workspace.wrapXbSums,
                            out,
                            w.asByteArray(),
                            n,
                            d,
                            matVecLocal());
                } else if (!residual && warpQ5_K()) {
                    // A warp per row, eight rows a workgroup (grid: projWorker).
                    warpQ5_KTasks().add(layer + "." + task);
                    graph.task(
                            tn(task),
                            TransformerComputeKernelsQ5_K::matrixVectorQ5_KWarp,
                            context,
                            x,
                            out,
                            w.asByteArray(),
                            n,
                            d);
                } else if (residual) {
                    graph.task(
                            tn(task),
                            TransformerComputeKernelsQ5_K::matrixVectorGenericWithResidualQ5_K,
                            context,
                            x,
                            out,
                            w.asByteArray(),
                            n,
                            d,
                            matVecLocal());
                } else {
                    graph.task(
                            tn(task),
                            TransformerComputeKernelsQ5_K::matrixVectorGenericQ5_K,
                            context,
                            x,
                            out,
                            w.asByteArray(),
                            n,
                            d,
                            matVecLocal());
                }
            }
            case Q6_K -> {
                if (residual) {
                    graph.task(
                            tn(task),
                            TransformerComputeKernelsQ6_K::matrixVectorGenericWithResidualQ6_K,
                            context,
                            x,
                            out,
                            w.asByteArray(),
                            n,
                            d,
                            matVecLocal());
                } else {
                    graph.task(
                            tn(task),
                            TransformerComputeKernelsQ6_K::matrixVectorGenericQ6_K,
                            context,
                            x,
                            out,
                            w.asByteArray(),
                            n,
                            d,
                            matVecLocal());
                }
            }
            case IQ4_XS -> {
                if (simdgroupIQ4_XS()) {
                    // Four rows per SIMD group, float activation, as the Q4_K kernel above.
                    simdgroupIQ4_XSTasks.add(layer + "." + task);
                    graph.task(
                            tn(task),
                            TransformerComputeKernelsIQ4_XS::matrixVectorIQ4_XSSimdgroup,
                            context,
                            x,
                            out,
                            w.asByteArray(),
                            n,
                            d,
                            residual ? 1 : 0);
                } else if (packedIQ4_XS && residual) {
                    graph.task(
                            tn(task),
                            TransformerComputeKernelsIQ4_XS
                                    ::matrixVectorGenericWithResidualIQ4_XSDP4A,
                            context,
                            state.workspace.wrapXbQuants,
                            state.workspace.wrapXbScales,
                            state.workspace.wrapXbSums,
                            out,
                            w.asByteArray(),
                            n,
                            d,
                            matVecLocal());
                } else if (packedIQ4_XS) {
                    graph.task(
                            tn(task),
                            TransformerComputeKernelsIQ4_XS::matrixVectorGenericIQ4_XSDP4A,
                            context,
                            state.workspace.wrapXbQuants,
                            state.workspace.wrapXbScales,
                            state.workspace.wrapXbSums,
                            out,
                            w.asByteArray(),
                            n,
                            d,
                            matVecLocal());
                } else if (residual) {
                    graph.task(
                            tn(task),
                            TransformerComputeKernelsIQ4_XS::matrixVectorGenericWithResidualIQ4_XS,
                            context,
                            x,
                            out,
                            w.asByteArray(),
                            n,
                            d,
                            matVecLocal());
                } else {
                    graph.task(
                            tn(task),
                            TransformerComputeKernelsIQ4_XS::matrixVectorGenericIQ4_XS,
                            context,
                            x,
                            out,
                            w.asByteArray(),
                            n,
                            d,
                            matVecLocal());
                }
            }
            default -> throw unsupported(layer, task, role, w.dataType(), "a");
        }
    }

    // @formatter:off
    /**
     * A quantized row must be a whole number of blocks.
     *
     * <p>Every block-decoding kernel here addresses a row as {@code row * blocksPerRow} blocks, so
     * it assumes each row starts on a block boundary. That holds for every projection in a real
     * file — a quantizer will not split a block across rows — and when it does not hold the kernel
     * reads a neighbouring row's blocks, producing weights of plausible magnitude and fluent, wrong
     * output. Checked here because the alternative is discovering it as a numerical disagreement on
     * a model that takes minutes to load.
     */
    // @formatter:on
    private void requireWholeBlocks(int layer, String task, String role, DataType type, int n) {
        int blockSize =
                switch (type) {
                    case Q4_0, Q4_1, Q8_0 -> 32;
                    case Q4_K, Q5_K, Q6_K, IQ4_XS -> 256;
                    default -> 1;
                };
        if (n % blockSize != 0) {
            throw new UnsupportedOperationException(
                    "qwen35 layer "
                            + layer
                            + " task '"
                            + task
                            + "' reads "
                            + role
                            + " as "
                            + type
                            + " with a row of "
                            + n
                            + " weights, which is not a whole number of "
                            + blockSize
                            + "-weight blocks. Every block-decoding kernel addresses a row by its"
                            + " block offset, so a partial row would read the next row's blocks.");
        }
    }

    private UnsupportedOperationException unsupported(
            int layer, String task, String role, DataType type, String article) {
        return new UnsupportedOperationException(
                "qwen35 layer "
                        + layer
                        + " task '"
                        + task
                        + "' reads "
                        + role
                        + " as "
                        + type
                        + ", for which this backend has no "
                        + article
                        + " matrix-vector kernel. It is not converted to another representation to"
                        + " get one: that would hide a missing kernel behind a memory cost and a"
                        + " silent change of arithmetic.");
    }

    /**
     * Layers whose gate and up weights differ in representation, or share one no fused kernel
     * reads, run by {@link #splitGateUp}.
     */
    private final java.util.Set<Integer> splitGateUpLayers = new java.util.HashSet<>();

    /**
     * Gate and up as two projections, each by its own representation, then SwiGLU: for the mixed
     * files (imatrix and "UD" K-quant mixes) whose gate and up weights were quantized differently,
     * which no fused kernel reads.
     */
    private void splitGateUp(TaskGraph graph, int layer, TornadoTensor gate, TornadoTensor up) {
        splitGateUpLayers.add(layer);
        matVec(
                graph,
                layer,
                "ffn_gate_proj",
                "ffn_gate",
                gate,
                qwen35State.workspace.wrapXb,
                qwen35State.workspace.wrapHb,
                config.dim(),
                config.hiddenDim(),
                false);
        matVec(
                graph,
                layer,
                "ffn_up_proj",
                "ffn_up",
                up,
                qwen35State.workspace.wrapXb,
                qwen35State.workspace.wrapHb2,
                config.dim(),
                config.hiddenDim(),
                false);
        graph.task(
                tn("ffn_swiglu"),
                Qwen35MMAKernels::swiGLUInPlace,
                context,
                qwen35State.workspace.wrapHb,
                qwen35State.workspace.wrapHb2,
                config.hiddenDim());
    }

    /**
     * The fused gate/up feed-forward, by the representation both weights share.
     *
     * <p>The one task here that decodes two weight matrices in one pass, so it is the one task
     * whose operands must agree. They are checked rather than assumed: a Q4_0 kernel handed a Q5_K
     * operand reads 176-byte super-blocks as ten 18-byte blocks and produces weights of plausible
     * magnitude.
     */
    private void fusedGateUp(
            TaskGraph graph, int layer, TornadoTensor gate, TornadoTensor up, FloatArray x) {
        FusedOperandSupport.requireUniform(
                "qwen35 layer " + layer + " fused gate/up feed-forward",
                List.of("ffn_gate", "ffn_up"),
                gate,
                up);
        boolean packed =
                gate.dataType() == DataType.Q4_0
                        && x == qwen35State.workspace.wrapXb
                        && normedActivationQuantized;
        boolean packedQ8_0 =
                gate.dataType() == DataType.Q8_0
                        && x == qwen35State.workspace.wrapXb
                        && normedActivationQuantized;
        dispatches.add(
                new Dispatch(
                        layer,
                        "ffn_gate_up",
                        "ffn_gate|ffn_up",
                        gate.dataType(),
                        packed || packedQ8_0));
        if (state.workspace.prepacking.prepackedQ8(gate)
                || state.workspace.prepacking.prepackedQ8(up)) {
            if (!packedQ8_0
                    || !state.workspace.prepacking.prepackedQ8(gate)
                    || !state.workspace.prepacking.prepackedQ8(up)) {
                throw WeightPrepacking.noPrepackedKernel(
                        "qwen35 layer " + layer + " fused gate/up");
            }
            prepackedQ8Tasks().add(layer + ".ffn_gate_up");
            graph.task(
                    tn("ffn_gate_up"),
                    TransformerComputeKernelsQ8_0Packed::fusedFFNGateUpSiLUQ8_0Packed,
                    context,
                    qwen35State.workspace.wrapXbQuants,
                    qwen35State.workspace.wrapXbScales,
                    qwen35State.workspace.wrapHb,
                    gate.asByteArray(),
                    up.asByteArray(),
                    config.dim(),
                    config.hiddenDim());
            return;
        }
        if (packedQ8_0) {
            graph.task(
                    tn("ffn_gate_up"),
                    TransformerComputeKernelsQ8_0DP4A::fusedFFNGateUpSiLUQ8_0DP4A,
                    context,
                    qwen35State.workspace.wrapXbQuants,
                    qwen35State.workspace.wrapXbScales,
                    qwen35State.workspace.wrapHb,
                    gate.asByteArray(),
                    up.asByteArray(),
                    config.dim(),
                    config.hiddenDim(),
                    matVecLocal());
            return;
        }
        if (state.workspace.prepacking.prepackedQ4(gate)
                || state.workspace.prepacking.prepackedQ4(up)) {
            if (!packed
                    || !state.workspace.prepacking.prepackedQ4(gate)
                    || !state.workspace.prepacking.prepackedQ4(up)) {
                throw WeightPrepacking.noPrepackedKernel(
                        "qwen35 layer " + layer + " fused gate/up");
            }
            prepackedQ4Tasks().add(layer + ".ffn_gate_up");
            graph.task(
                    tn("ffn_gate_up"),
                    TransformerComputeKernelsQ4_0Packed::fusedFFNGateUpSiLUQ4_0Packed,
                    context,
                    qwen35State.workspace.wrapXbQuants,
                    qwen35State.workspace.wrapXbScales,
                    qwen35State.workspace.wrapHb,
                    gate.asByteArray(),
                    up.asByteArray(),
                    config.dim(),
                    config.hiddenDim());
            return;
        }
        if (packed) {
            graph.task(
                    tn("ffn_gate_up"),
                    TransformerComputeKernelsQ4_0::fusedFFNGateUpSiLUQ4_0DP4A,
                    context,
                    qwen35State.workspace.wrapXbQuants,
                    qwen35State.workspace.wrapXbScales,
                    qwen35State.workspace.wrapXbSums,
                    qwen35State.workspace.wrapHb,
                    gate.asByteArray(),
                    up.asByteArray(),
                    config.dim(),
                    config.hiddenDim(),
                    matVecLocal());
            return;
        }
        switch (gate.dataType()) {
            case Q4_0 ->
                    graph.task(
                            tn("ffn_gate_up"),
                            TransformerComputeKernelsQ4_0::fusedFFNGateUpSiLUQ4_0,
                            context,
                            x,
                            qwen35State.workspace.wrapHb,
                            gate.asByteArray(),
                            up.asByteArray(),
                            config.dim(),
                            config.hiddenDim(),
                            matVecLocal());
            case Q4_K -> {
                if (simdgroupQ4_K(gate)) {
                    simdgroupQ4_KTasks().add(layer + ".ffn_gate_up");
                    graph.task(
                            tn("ffn_gate_up"),
                            TransformerComputeKernelsQ4_K::fusedFFNGateUpSiLUQ4_KSimdgroup,
                            context,
                            x,
                            qwen35State.workspace.wrapHb,
                            gate.asByteArray(),
                            up.asByteArray(),
                            config.dim(),
                            config.hiddenDim());
                } else {
                    graph.task(
                            tn("ffn_gate_up"),
                            TransformerComputeKernelsQ4_K::fusedFFNGateUpSiLUQ4_K,
                            context,
                            x,
                            qwen35State.workspace.wrapHb,
                            gate.asByteArray(),
                            up.asByteArray(),
                            config.dim(),
                            config.hiddenDim(),
                            matVecLocal());
                }
            }
            case Q8_0 ->
                    graph.task(
                            tn("ffn_gate_up"),
                            TransformerComputeKernelsLayered
                                    ::fusedFeedForwardWithSiLUAndGLUActivationQ8_0Byte,
                            context,
                            x,
                            qwen35State.workspace.wrapHb,
                            gate.asByteArray(),
                            up.asByteArray(),
                            config.dim(),
                            config.hiddenDim(),
                            matVecLocal());
            case F16 ->
                    graph.task(
                            tn("ffn_gate_up"),
                            TransformerComputeKernelsLayered
                                    ::fusedFeedForwardWithSiLUAndGLUActivation,
                            context,
                            x,
                            qwen35State.workspace.wrapHb,
                            gate.asHalfFloatArray(),
                            up.asHalfFloatArray(),
                            config.dim(),
                            config.hiddenDim(),
                            matVecLocal());
            default ->
                    throw unsupported(
                            layer, "ffn_gate_up", "ffn_gate|ffn_up", gate.dataType(), "a");
        }
    }

    // ── the layer graphs ──────────────────────────────────────────────────────

    /**
     * Whether {@code layerIndex} is the first layer of its graph, and so owns the graph's inputs.
     */
    protected final boolean firstLayerOfGraph(int layerIndex) {
        return layerIndex == firstLayer
                || !layerGraphName(layerIndex - 1).equals(layerGraphName(layerIndex));
    }

    /** Whether {@code layerIndex} is the last layer of its graph, and so publishes its outputs. */
    protected final boolean lastLayerOfGraph(int layerIndex) {
        return layerIndex == endLayer(config.numberOfLayers()) - 1
                || !layerGraphName(layerIndex + 1).equals(layerGraphName(layerIndex));
    }

    /** The prefix in force while the current layer's tasks are being added. */
    private String taskPrefix = "";

    /** Qualifies a task name with the layer it belongs to, when its graph holds more than one. */
    private String tn(String name) {
        return taskPrefix + name;
    }

    @Override
    protected TaskGraph createFFNLayerTaskGraph(int layerIndex) {
        return appendLayer(new TaskGraph(layerGraphName(layerIndex)), layerIndex);
    }

    @Override
    protected TaskGraph appendFFNLayer(TaskGraph existing, int layerIndex) {
        return appendLayer(
                existing != null ? existing : new TaskGraph(layerGraphName(layerIndex)),
                layerIndex);
    }

    // @formatter:off
    /**
     * Adds one transformer layer's tasks to {@code layer}, in order.
     *
     * <p>Separate from graph creation so a family can put more than one layer in a graph. The
     * inputs a graph consumes and the outputs it persists belong to the graph, not to each layer,
     * so they are guarded by {@link #firstLayerOfGraph} and {@link #lastLayerOfGraph}; everything
     * between is per layer and unchanged.
     */
    // @formatter:on
    protected TaskGraph appendLayer(TaskGraph layer, int layerIndex) {
        taskPrefix = layerTaskPrefix(layerIndex);

        // Only when the producer is a different graph. Within one graph the previous layer's
        // store of wrapX is an ordinary dependency between tasks and consuming it would be wrong.
        if (firstLayerOfGraph(layerIndex)) {
            String predecessor =
                    layerIndex == firstLayer
                            ? activationGraphName
                            : outputGraphName(layerIndex - 1);
            layer.consumeFromDevice(predecessor, qwen35State.workspace.wrapX);
            configureLayerDataTransfers(layer, layerIndex);
        }
        transferLayerWeights(layer, layerIndex);

        // Input normalization, shared by both mixers: xb = attn_norm ⊙ rms(x).
        // The apply carries the quantization every Q4_0 projection below reads, in one task,
        // where the capability holds. Without it the apply is the plain elementwise one and
        // nothing is quantized.
        Qwen35LayerFrame frame = frame();
        if (frame != null) {
            frame.appendBlockInput(layer, context, layerIndex, false, this::tn);
            quantizeFrameInput(layer, "attn_frame_quantize");
        } else {
            normalize(
                    layer,
                    "attn_rms_reduce",
                    "attn_rms_finalize",
                    "attn_rms_apply",
                    qwen35State.workspace.temp,
                    require(weights.rms_att_weightLayered, layerIndex, "attn_norm"),
                    dp4a());
        }
        normedActivationQuantized = dp4a();

        if (config.isRecurrentLayer(layerIndex)) {
            deltaNetBranch(layer, layerIndex);
        } else {
            attentionBranch(layer, layerIndex);
        }
        if (frame != null) {
            frame.appendBlockOutput(layer, context, layerIndex, false, this::tn);
        }

        // The feed-forward's input norm is the file's post_attention_norm; there is no ffn_norm.
        // It writes over wrapXb, so whatever was quantized from it no longer describes it.
        normedActivationQuantized = false;
        ssmActivationQuantized = false;
        gatedAttentionQuantized = false;
        // Its own quantization, of the feed-forward's own activation, carried by its own apply.
        // The branch's quants describe the attention norm's output, which this is not. The
        // scratch is the same three arrays: the branch's projections are all behind us in this
        // graph, so the buffers are free, and a second set would cost memory to say the same
        // thing.
        if (frame != null) {
            frame.appendBlockInput(layer, context, layerIndex, true, this::tn);
            quantizeFrameInput(layer, "ffn_frame_quantize");
        } else {
            normalize(
                    layer,
                    "ffn_rms_reduce",
                    "ffn_rms_finalize",
                    "ffn_rms_apply",
                    qwen35State.workspace.tempFFN,
                    require(weights.rms_ffn_weightLayered, layerIndex, "post_attention_norm"),
                    dp4a());
        }
        if (dp4a()) {
            normedActivationQuantized = true;
        }

        if (stagedLayer(layerIndex)) {
            feedForward.appendRoutingTasks(layer, context, layerIndex, this::tn);
            layer.transferToHost(DataTransferMode.EVERY_EXECUTION, feedForward.routingResult());
            persistLayerOutputs(layer);
            expertGraphs.put(layerIndex, expertGraph(layer.getTaskGraphName(), layerIndex));
            return layer;
        }
        if (feedForward != null) {
            feedForward.appendTasks(layer, context, layerIndex, this::tn);
        } else {
            denseFeedForward(layer, layerIndex);
        }
        if (frame != null) {
            frame.appendBlockOutput(layer, context, layerIndex, true, this::tn);
        }

        if (lastLayerOfGraph(layerIndex)) {
            persistLayerOutputs(layer);
        }
        return layer;
    }

    /** What a layer graph leaves on the device for the next one. */
    private void persistLayerOutputs(TaskGraph layer) {
        layer.persistOnDevice(
                qwen35State.workspace.wrapX,
                keyStore(),
                valueStore(),
                qwen35State.workspace.wrapConvState,
                qwen35State.workspace.wrapDeltaState);
        if (frame() != null) {
            layer.persistOnDevice(frame().persisted());
        }
    }

    // ── staged experts ────────────────────────────────────────────────────────

    /** Each layer's second graph, when the feed-forward stages its experts. */
    private final java.util.Map<Integer, TaskGraph> expertGraphs = new java.util.HashMap<>();

    /** Whether any layer runs as a routing graph and an expert graph ({@link #expertGraph}). */
    private boolean staged() {
        return feedForward != null && feedForward.stagesExperts();
    }

    /** Whether layer {@code layerIndex} runs as a routing graph and an expert graph. */
    private boolean stagedLayer(int layerIndex) {
        return feedForward != null && feedForward.stagesExperts(layerIndex);
    }

    /** The first layer of the run of unstaged layers that {@code layerIndex} is in. */
    private int residentRunStart(int layerIndex) {
        int start = layerIndex;
        while (start > firstLayer && !stagedLayer(start - 1)) {
            start--;
        }
        return start;
    }

    // @formatter:off
    /**
     * With staged layers, each staged layer is its own graph and the layers between them are
     * grouped as the family groups them, counted from the start of their run. Example: 33 resident
     * layers then 7 staged ones make {@code layer_0} (layers 0-32), then {@code layer_33} and
     * {@code layer_33_experts}, and so on.
     */
    // @formatter:on
    @Override
    protected String layerGraphName(int layerIndex) {
        if (!staged()) {
            return super.layerGraphName(layerIndex);
        }
        if (stagedLayer(layerIndex)) {
            return GraphNames.layer(layerIndex);
        }
        int start = residentRunStart(layerIndex);
        return GraphNames.layer(layerIndex - (layerIndex - start) % layersPerGraph());
    }

    @Override
    protected String layerTaskPrefix(int layerIndex) {
        if (!staged()) {
            return super.layerTaskPrefix(layerIndex);
        }
        if (stagedLayer(layerIndex)) {
            return "";
        }
        int slot = (layerIndex - residentRunStart(layerIndex)) % layersPerGraph();
        return slot == 0 ? "" : "l" + slot + "_";
    }

    /** The second graph of {@code layerIndex}, when staged. */
    private String expertsGraphName(int layerIndex) {
        return layerGraphName(layerIndex) + "_experts";
    }

    /** The graph that leaves {@code layerIndex}'s output for the next layer. */
    private String outputGraphName(int layerIndex) {
        return stagedLayer(layerIndex) ? expertsGraphName(layerIndex) : layerGraphName(layerIndex);
    }

    // @formatter:off
    /**
     * The layer's second graph: the experts the host staged after {@code routing} ended, the shared
     * expert, and the frame's combine, in the order the unstaged layer runs them.
     */
    // @formatter:on
    private TaskGraph expertGraph(String routing, int layerIndex) {
        TaskGraph experts = new TaskGraph(expertsGraphName(layerIndex));
        experts.consumeFromDevice(routing, qwen35State.workspace.wrapX);
        consumeWorkspace(experts, routing);
        Object[] weights = feedForward.expertGraphWeights(layerIndex).toArray();
        String source = weightSourceGraphName(layerIndex);
        if (source != null) {
            // As the routing graph binds its own: from the graph that already holds them.
            Object[] provided =
                    UnifiedMemoryWeights.consume(
                            experts, state.workspace, WeightPrepacker.deviceArrays(weights));
            if (provided.length > 0) {
                experts.consumeFromDevice(source, provided);
            }
        } else {
            state.workspace.prepacker.configureGraphInputs(
                    experts, state.workspace.prepacking, weights);
        }
        experts.consumeFromUnifiedMemory(feedForward.stagedArrays(layerIndex));
        feedForward.appendExpertTasks(experts, context, layerIndex, this::tn);
        if (frame() != null) {
            frame().appendBlockOutput(experts, context, layerIndex, true, this::tn);
        }
        persistLayerOutputs(experts);
        return experts;
    }

    @Override
    protected void setupFFNLayers() {
        if (!staged()) {
            super.setupFFNLayers();
            return;
        }
        List<ImmutableTaskGraph> graphs = new ArrayList<>();
        List<Integer> staging = new ArrayList<>();
        TaskGraph open = null;
        for (int layer = firstLayer; layer < endLayer(config.numberOfLayers()); layer++) {
            if (stagedLayer(layer)) {
                graphs.add(createFFNLayerTaskGraph(layer).snapshot());
                staging.add(layer);
                graphs.add(expertGraphs.get(layer).snapshot());
                staging.add(-1);
                lastFFNLayerTaskGraphID = expertsGraphName(layer);
                continue;
            }
            open = appendFFNLayer(open, layer);
            if (lastLayerOfGraph(layer)) {
                graphs.add(open.snapshot());
                staging.add(-1);
                lastFFNLayerTaskGraphID = open.getTaskGraphName();
                open = null;
            }
        }
        this.ffnLayerITGs = List.copyOf(graphs);
        this.stagingAfterGraph = staging.stream().mapToInt(Integer::intValue).toArray();
    }

    /** The layer whose experts are staged after each layer graph, or -1. */
    private int[] stagingAfterGraph = new int[0];

    /** Stages the experts of the layer whose routing graph {@code graphIndex} is. */
    @Override
    public void afterLayerGraph(int graphIndex) {
        if (graphIndex < stagingAfterGraph.length && stagingAfterGraph[graphIndex] >= 0) {
            feedForward.stageExperts(stagingAfterGraph[graphIndex]);
        }
    }

    /**
     * The dense feed-forward of one layer, from the normalized {@code wrapXb} into {@code wrapX}.
     */
    private void denseFeedForward(TaskGraph layer, int layerIndex) {
        TornadoTensor gate = require(weights.w1Layered, layerIndex, "ffn_gate");
        TornadoTensor up = require(weights.w3Layered, layerIndex, "ffn_up");
        boolean fusable =
                switch (gate.dataType()) {
                    case Q4_0, Q4_K, Q8_0, F16 -> true;
                    default -> false;
                };
        if (fusable && gate.dataType() == up.dataType()) {
            fusedGateUp(layer, layerIndex, gate, up, qwen35State.workspace.wrapXb);
        } else {
            splitGateUp(layer, layerIndex, gate, up);
        }
        hiddenActivationQuantized = false;
        if (dp4a()) {
            // SwiGLU's output, quantized fresh. It is neither of the activations quantized
            // earlier in this layer, and the scratch it shares with them is sized for it.
            layer.task(
                    tn("ffn_down_quantize"),
                    TransformerComputeKernelsQ4_0::quantizeActivationQ8Blocks,
                    context,
                    qwen35State.workspace.wrapHb,
                    qwen35State.workspace.wrapXbQuants,
                    qwen35State.workspace.wrapXbScales,
                    qwen35State.workspace.wrapXbSums);
            hiddenActivationQuantized = true;
        }

        matVec(
                layer,
                layerIndex,
                "ffn_down_proj",
                "ffn_down",
                require(weights.w2Layered, layerIndex, "ffn_down"),
                qwen35State.workspace.wrapHb,
                qwen35State.workspace.wrapX,
                config.hiddenDim(),
                config.dim(),
                true);
    }

    // @formatter:off
    /**
     * How many KV splits this family's decode attention runs, or one for the per-head kernel.
     *
     * <p>Split-KV decomposes each head's key/value range across {@code DECODE_ATTENTION_SPLITS}
     * warps and a combine pass; the warp kernel walks its split's positions in order, each lane
     * holding eight dimensions of the query, the key, the value and the output in registers, the
     * score a shuffle-down sum. The launch is one warp per (head, split): {@code SPLIT_KV_LOCAL}
     * lanes, and the kernel is written for a 256-wide head ({@code SPLIT_KV_MAX_HEAD}).
     *
     * <p>Restricted to <b>CUDA</b>, whose warp shuffles are the verified ones and where this was
     * measured. FP16 key/value storage is an option rather than a backend property, so the
     * capability alone would have admitted OpenCL, where nothing has run. CUDA's FP32 key/value
     * path keeps the kernel it has.
     *
     * <p>On <b>Metal</b> ({@link #laneHead256Attention}) both caches take the lane-cooperative
     * 256-wide kernels, several warps per (head, split), with {@code
     * LaneAttentionPolicy.head256Splits} splits. One is not a special case: it selects the per-head
     * kernel.
     */
    // @formatter:on
    private int attentionSplits() {
        if (laneHead256Attention()) {
            return LaneAttentionPolicy.head256Splits(Qwen35Configuration.DECODE_ATTENTION_SPLITS);
        }
        var device = TornadoDevices.target();
        boolean eligible =
                fp16Kv()
                        && config.headSize() == SPLIT_KV_MAX_HEAD
                        && BackendId.CUDA.equals(device.backend())
                        && device.capabilities().supports(DeviceCapability.SPLIT_KV_ATTENTION);
        return eligible ? Qwen35Configuration.DECODE_ATTENTION_SPLITS : 1;
    }

    /**
     * Whether decode attention runs the lane-cooperative split-KV kernels for a 256-wide head
     * (Metal), over whichever cache precision this state holds.
     */
    private boolean laneHead256Attention() {
        return LaneAttentionPolicy.laneCooperativeAttentionHead256(config.headSize());
    }

    /**
     * Whether decode attention takes 8-position key/value tiles: on Metal, where two 16-position
     * float tiles of this family's 256-wide head (32 KB) plus the query do not fit the 32 KB of
     * threadgroup memory.
     */
    private boolean narrowAttentionTiles() {
        return BackendId.METAL.equals(TornadoDevices.current().backend())
                && (2 * 16 + 1) * config.headSize() * Float.BYTES > 32 * 1024;
    }

    /** Whether this state's key/value store is half precision. */
    protected boolean fp16Kv() {
        return state.usesFp16KeyValueCache();
    }

    /** The key store the graphs bind, whichever precision it is in. */
    protected Object keyStore() {
        return fp16Kv() ? state.workspace.wrapKeyCacheFP16 : state.workspace.wrapKeyCache;
    }

    protected Object valueStore() {
        return fp16Kv() ? state.workspace.wrapValueCacheFP16 : state.workspace.wrapValueCache;
    }

    // @formatter:off
    /**
     * Whether the delta rule splits each column's reduction across eight lanes.
     *
     * <p>A property of the head's width: the split cuts the rows into eight, so the width must be a
     * multiple of eight, and the workgroup it asks for is eight times that width, which a device
     * must accept (1024 lanes at most). This family's value head is 128 wide, so the workgroup is
     * 1024.
     *
     * <p>Not a user choice and not a tuning knob. A geometry that does not satisfy it keeps the
     * one-lane-per-column kernel.
     */
    // @formatter:on
    private boolean deltaRuleIsSplit() {
        return deltaRuleGeometry() == DeltaRuleGeometry.SPLIT8;
    }

    /** The decode delta-rule kernel and the workgroup it is built for, one decision. */
    public enum DeltaRuleGeometry {
        /** {@code deltaRuleSplit8}: a workgroup of {@code 8 * headDim} lanes per value head. */
        SPLIT8(Qwen35DeltaNetKernels.DELTA_RULE_PARTS),
        /**
         * {@code deltaRuleSplit8Columns}: {@code headDim / 32} workgroups of {@code 8 * 32} lanes
         * per value head.
         */
        SPLIT8_COLUMNS(Qwen35DeltaNetKernels.DELTA_RULE_PARTS),
        /** {@code deltaRuleSplit}: a workgroup of {@code 2 * headDim} lanes per value head. */
        SPLIT2(2),
        /** {@code deltaRule}: a lane per column, the elementwise workgroup. */
        LANE_PER_COLUMN(0),
        /**
         * {@code deltaRuleTiled}: a workgroup of 256 lanes per 32-column tile of a value head, the
         * tile's state held in shared memory between the two sweeps.
         */
        TILED32(Qwen35DeltaNetKernels.DELTA_RULE_PARTS);

        final int parts;

        DeltaRuleGeometry(int parts) {
            this.parts = parts;
        }

        /** The workgroup the kernel needs, or 0 for the elementwise default. */
        int localSize(int headDim) {
            if (this == TILED32) {
                return parts * Qwen35DeltaNetKernels.DELTA_RULE_TILE_COLUMNS;
            }
            if (this == SPLIT8_COLUMNS) {
                return parts * Qwen35DeltaNetKernels.DELTA_RULE_COLUMNS;
            }
            return parts * headDim;
        }

        /** Whether a value head of {@code headDim} columns can run this geometry. */
        boolean fits(int headDim) {
            return this == SPLIT8_COLUMNS
                    ? headDim % Qwen35DeltaNetKernels.DELTA_RULE_COLUMNS == 0
                    : headDim % parts == 0;
        }
    }

    // @formatter:off
    /**
     * Which delta-rule kernel a value head of {@code headDim} columns runs on a device whose
     * largest workgroup is {@code maxWorkGroup} lanes (0 when the runtime did not say).
     *
     * <p>The split kernels map lanes to (part, column) exactly: lane {@code tid} of a workgroup of
     * {@code parts * headDim} is part {@code tid / headDim}, column {@code tid % headDim}, and the
     * parts meet through shared memory inside that workgroup. A runtime that cannot give the
     * workgroup asked for shrinks it, and a shrunk workgroup does not run a slower version of the
     * kernel, it runs a wrong one. So a split geometry is chosen only when the device reports a
     * limit that admits it, in full; an unknown limit admits none. The eight-part kernel is
     * preferred (measured +1.7-1.9% decode over the two-part one on this family's 128-wide head,
     * closer to FP64). Where its {@code 8 * headDim} lanes do not fit, the column-split form runs
     * the same arithmetic in 256-lane workgroups of 32 columns each, which also spreads a head over
     * several multiprocessors; the two-part kernel remains for a width that is not a multiple of
     * 32; the lane-per-column kernel needs no assumption beyond the elementwise workgroup and
     * always runs.
     */
    // @formatter:on
    public static DeltaRuleGeometry selectDeltaRuleGeometry(int headDim, long maxWorkGroup) {
        for (DeltaRuleGeometry g :
                new DeltaRuleGeometry[] {
                    DeltaRuleGeometry.SPLIT8,
                    DeltaRuleGeometry.SPLIT8_COLUMNS,
                    DeltaRuleGeometry.SPLIT2
                }) {
            if (g.fits(headDim) && maxWorkGroup > 0 && g.localSize(headDim) <= maxWorkGroup) {
                return g;
            }
        }
        return DeltaRuleGeometry.LANE_PER_COLUMN;
    }

    /**
     * The widest split workgroup a backend without a verified full-width launch is given: 256
     * lanes, which an NVIDIA multiprocessor holds even at the 255-register ceiling.
     */
    static final long PORTABLE_SPLIT_WORKGROUP = 256;

    /** The tiled delta rule's workgroup: eight row parts of a 32-column tile. */
    static final long TILED32_LOCAL =
            (long) Qwen35DeltaNetKernels.DELTA_RULE_PARTS
                    * Qwen35DeltaNetKernels.DELTA_RULE_TILE_COLUMNS;

    /**
     * Whether HIP decode runs the column-tiled delta rule (on by default; {@code
     * -Djitllm.qwen35.tiledDeltaRule=false} keeps the whole-head kernels).
     */
    static final boolean TILED_DELTA_RULE =
            Boolean.parseBoolean(System.getProperty("jitllm.qwen35.tiledDeltaRule", "true"));

    // @formatter:off
    /**
     * The workgroup limit the delta-rule geometry is chosen against on {@code device}.
     *
     * <p>The device's own maximum is an upper bound for a kernel, not a promise to every kernel: a
     * kernel's real limit is fixed when the driver compiles it, from the registers it ends up
     * using, and TornadoVM compiles after the geometry is chosen. The eight-part kernel's 1024-lane
     * launch was refused on NVIDIA through OpenCL ({@code CL_OUT_OF_RESOURCES}) and on an A100
     * through CUDA ({@code CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES}), on every recurrent layer. So every
     * backend is capped at {@link #PORTABLE_SPLIT_WORKGROUP}, which admits the two-part kernel for
     * this family's 128-wide value head.
     */
    // @formatter:on
    public static long deltaRuleWorkGroupLimit(Device device) {
        return Math.min(device.maxWorkGroupSize(), PORTABLE_SPLIT_WORKGROUP);
    }

    private DeltaRuleGeometry deltaRuleGeometry() {
        int headDim = config.headValueDim();
        if (BackendId.HIP.equals(TornadoDevices.current().backend())
                && TILED_DELTA_RULE
                && headDim % Qwen35DeltaNetKernels.DELTA_RULE_TILE_COLUMNS == 0
                && headDim <= Qwen35DeltaNetKernels.DELTA_RULE_TILE_MAX_ROWS
                && deltaRuleWorkGroupLimit(TornadoDevices.target()) >= TILED32_LOCAL) {
            return DeltaRuleGeometry.TILED32;
        }
        return selectDeltaRuleGeometry(
                config.headValueDim(), deltaRuleWorkGroupLimit(TornadoDevices.target()));
    }

    // @formatter:off
    /**
     * Whether the delta-net L2 norm takes a workgroup per head rather than a lane per head.
     *
     * <p>The same condition {@link #gatedNormIsWide} applies, read on the <b>key</b> head's width
     * because that is what the L2 norm reduces over: the shared tree halves a power-of-two width at
     * every step and its local work size is that width. This model's key head is 128 wide.
     */
    // @formatter:on
    private boolean l2NormIsWide() {
        int headDim = config.headKeyDim();
        return headDim > 0 && (headDim & (headDim - 1)) == 0;
    }

    // @formatter:off
    /**
     * Whether the gated norm takes a workgroup per head rather than a lane per head.
     *
     * <p>A property of the head's width, not a user choice and not a backend one: the wide kernel
     * reduces through a shared tree, which halves a power-of-two width at every step, and its local
     * work size is that width. Anything else keeps the per-head lane. This model's value head is
     * 128 wide.
     */
    // @formatter:on
    private boolean gatedNormIsWide() {
        int headDim = config.headValueDim();
        boolean wide = headDim > 0 && (headDim & (headDim - 1)) == 0;
        if (!wide && frame() != null && frame().logisticDeltaNetGate()) {
            throw new UnsupportedOperationException(
                    "the logistic-gated delta-net readout needs a power-of-two value head, not "
                            + headDim);
        }
        return wide;
    }

    /** {@code xb = weight ⊙ rms(x)} — the reduction, its finalize where needed, and the apply. */
    private void normalize(
            TaskGraph layer,
            String reduce,
            String finalize,
            String apply,
            FloatArray scratch,
            TornadoTensor weight) {
        normalize(layer, reduce, finalize, apply, scratch, weight, false);
    }

    // @formatter:off
    /**
     * The reduce, the optional finalize, and the apply — with the apply folded into the block
     * quantization when {@code quantize} is set.
     *
     * <p>Only the <b>apply</b> is folded. It is elementwise, so the quantization's 32-lane
     * workgroup owns exactly the elements its own lanes would have normalized and nothing
     * synchronizes across a workgroup; the reduce, which does span the row, stays its own task
     * because folding it would need exactly that. {@code wrapXb} is still written — the F32 {@code
     * ssm_alpha} and {@code ssm_beta} projections read it, and so does every non-packed projection
     * — so what goes away is the second launch and the read-back, not the store.
     *
     * <p>The fused task takes the apply's name and the quantization's grid. A caller that folds
     * must not also emit a separate quantization task for the same activation.
     */
    // @formatter:on
    private void normalize(
            TaskGraph layer,
            String reduce,
            String finalize,
            String apply,
            FloatArray scratch,
            TornadoTensor weight,
            boolean quantize) {
        layer.task(
                tn(reduce),
                rmsReduceKernel(),
                context,
                scratch,
                qwen35State.workspace.wrapX,
                config.dim(),
                config.rmsNormEps(),
                qwen35State.localSize);
        if (shouldUseFinalNormalization()) {
            layer.task(
                    tn(finalize),
                    TransformerComputeKernelsLayered::reductionFinalNormalization,
                    context,
                    scratch,
                    config.dim(),
                    config.rmsNormEps());
        }
        if (quantize) {
            layer.task(
                    tn(apply),
                    TransformerComputeKernelsQ4_0::rmsApplyAndQuantizeActivationQ8Blocks,
                    context,
                    qwen35State.workspace.wrapXb,
                    qwen35State.workspace.wrapX,
                    weight.asFloatArray(),
                    scratch,
                    qwen35State.workspace.wrapXbQuants,
                    qwen35State.workspace.wrapXbScales,
                    qwen35State.workspace.wrapXbSums);
            return;
        }
        layer.task(
                tn(apply),
                TransformerComputeKernelsLayered::reductionOneBlock2WithLayer,
                context,
                qwen35State.workspace.wrapXb,
                qwen35State.workspace.wrapX,
                weight.asFloatArray(),
                scratch);
    }

    // @formatter:off
    /**
     * Whether {@code wrapXb} still holds the activation {@code xb_quantize} quantized.
     *
     * <p>The buffer is reused inside a layer — the attention branch writes its gated output into
     * it, and the feed-forward norm writes over it again — so the identity of the array a
     * projection reads says nothing about <b>which</b> activation is in it. This says. It is set
     * where the quantization is emitted and cleared at every point the contents change, and it is
     * what the packed-integer dispatch consults; without it, a projection reading {@code wrapXb}
     * after either of those writes would silently consume the previous activation's quants. Today
     * the one projection that would — {@code attn_output_proj} — is excluded for the unrelated
     * reason that it folds a residual, which is not a property worth depending on.
     */
    // @formatter:on
    private boolean normedActivationQuantized;

    /**
     * Whether {@code wrapHb} holds the activation the feed-forward's own quantization describes.
     *
     * <p>Separate from {@link #normedActivationQuantized} because it is a different buffer holding
     * a different activation: SwiGLU's output, which only {@code ffn_down} reads.
     */
    private boolean hiddenActivationQuantized;

    // @formatter:off
    /**
     * Whether this device's Q4_0 projections read a quantized activation and a packed integer dot
     * product rather than a floating-point one.
     *
     * <p>A device fact, not a user choice: the packed path needs {@code dp4a} to be lowered, and it
     * is worth taking only where that has been measured. Everything else about the decision is a
     * property of the projection — Q4_0 weights, no residual, and an input the branch has already
     * quantized — and is decided where the task is built.
     *
     * <p>Prefill is untouched. What the path costs is in the parity record: the activation is
     * quantized to eight bits, so the logits move by far more than the floating-point path's bounds
     * allow — relative L2 2.45e-2 against a 1e-4 bound, cosine 0.99970 — while the decisions did
     * not, at 0/63 argmax disagreements and token-identical greedy output over 120 tokens.
     */
    // @formatter:on
    private static boolean dp4a() {
        return PackedActivationTasks.enabled();
    }

    /**
     * Whether {@code wrapSsmOut} holds the activation {@code ssm_out_quantize} quantized.
     *
     * <p>Separate from the two flags above for the same reason they are separate from each other: a
     * different buffer holding a different activation, with exactly one reader.
     */
    private boolean ssmActivationQuantized;

    /**
     * Whether the shared Q8-block scratch holds the gated attention output in {@code wrapXb}, which
     * only {@code attn_output_proj} reads. Separate from {@link #normedActivationQuantized}: same
     * buffer, a different activation.
     */
    private boolean gatedAttentionQuantized;

    /**
     * Whether the shared Q8-block scratch is long enough for an activation of {@code elements}.
     *
     * <p>It is sized for the widest activation the Q4_0 projections read, and the delta-net readout
     * is not one of those, so its width is a fact to check rather than assume. On the 27B it is
     * 6144 against a scratch sized for 17408; a configuration where it were not would otherwise
     * quantize past the end of three arrays.
     */
    private boolean packedScratchHolds(int elements) {
        return elements <= Math.max(config.dim(), config.hiddenDim()) && elements % 32 == 0;
    }

    // @formatter:off
    /**
     * A full-attention block, from the normalized {@code wrapXb} back into {@code wrapX}.
     *
     * <p>Follows the host branch operation for operation. Three things separate it from Qwen3's:
     * the query projection is twice as wide and carries an interleaved output gate; the rotation
     * covers 64 of a 256-wide head; and the attention result is gated by a logistic before the
     * output projection.
     */
    // @formatter:on
    private void attentionBranch(TaskGraph layer, int layerIndex) {
        final int headDim = config.numberOfHeadsKey();
        final int kvDim = config.kvDim();
        final int attnDim = config.attentionOutputInputDim();

        matVec(
                layer,
                layerIndex,
                "attn_q_proj",
                "attn_q",
                require(weights.wqLayered, layerIndex, "attn_q"),
                qwen35State.workspace.wrapXb,
                qwen35State.workspace.wrapQ,
                config.dim(),
                config.queryGateDim(),
                false);
        matVec(
                layer,
                layerIndex,
                "attn_k_proj",
                "attn_k",
                require(weights.wkLayered, layerIndex, "attn_k"),
                qwen35State.workspace.wrapXb,
                qwen35State.workspace.wrapK,
                config.dim(),
                kvDim,
                false);
        matVec(
                layer,
                layerIndex,
                "attn_v_proj",
                "attn_v",
                require(weights.wvLayered, layerIndex, "attn_v"),
                qwen35State.workspace.wrapXb,
                qwen35State.workspace.wrapV,
                config.dim(),
                kvDim,
                false);

        layer.task(
                tn("attn_split_query_gate"),
                Qwen35AttentionKernels::splitQueryGate,
                context,
                qwen35State.workspace.wrapQ,
                qwen35State.workspace.wrapAttnQ,
                qwen35State.workspace.wrapAttnGate,
                config.numberOfHeads(),
                headDim);

        layer.task(
                tn("attn_qk_norm"),
                Qwen3Kernels::fusedQKRmsNorm,
                context,
                qwen35State.workspace.wrapAttnQ,
                qwen35State.workspace.wrapK,
                require(weights.attnQNorm, layerIndex, "attn_q_norm").asFloatArray(),
                require(weights.attnKNorm, layerIndex, "attn_k_norm").asFloatArray(),
                config.numberOfHeads(),
                config.numberOfKeyValueHeads(),
                headDim,
                headDim,
                config.rmsNormEps());

        layer.task(
                tn("attn_rope"),
                Qwen35AttentionKernels::ropeNeoxPartial,
                context,
                qwen35State.workspace.positionHolder,
                qwen35State.workspace.wrapAttnQ,
                qwen35State.workspace.wrapK,
                weights.freq_cis_realFlat.asFloatArray(),
                weights.freq_cis_imagFlat.asFloatArray(),
                config.numberOfHeads(),
                config.numberOfKeyValueHeads(),
                headDim,
                config.ropeDimensionCount());

        // The key/value store is sized by the blocks that attend, so this layer addresses it by
        // its dense index. Its own index would run four times past the end of the store.
        int kvLayer = config.keyValueLayerIndex(layerIndex);
        if (fp16Kv()) {
            layer.task(
                    tn("attn_kv_append"),
                    Qwen35AttentionKernels::appendKeyValueFP16Paged,
                    context,
                    qwen35State.workspace.positionHolder,
                    qwen35State.workspace.wrapK,
                    qwen35State.workspace.wrapV,
                    qwen35State.workspace.wrapKeyCacheFP16,
                    qwen35State.workspace.wrapValueCacheFP16,
                    qwen35State.workspace.wrapBlockTable,
                    kvDim,
                    kvLayer,
                    qwen35State.kvBlockCfg,
                    qwen35State.kvBlockStride);
        } else {
            layer.task(
                    tn("attn_kv_append"),
                    Qwen35AttentionKernels::appendKeyValuePaged,
                    context,
                    qwen35State.workspace.positionHolder,
                    qwen35State.workspace.wrapK,
                    qwen35State.workspace.wrapV,
                    qwen35State.workspace.wrapKeyCache,
                    qwen35State.workspace.wrapValueCache,
                    qwen35State.workspace.wrapBlockTable,
                    kvDim,
                    kvLayer,
                    qwen35State.kvBlockCfg,
                    qwen35State.kvBlockStride);
        }

        // @formatter:off
        // Split-KV decode attention where attentionSplits() admits it: on Metal the
        // lane-cooperative 256-wide kernels over either cache, several warps per (head, split);
        // on CUDA a warp per (head, split) over the FP16 store; the single-workgroup
        // online-softmax kernel otherwise. The single-workgroup kernel sizes its shared memory from
        // the head width; the shared 128-wide split-KV kernel of the other families cannot take
        // this family's head.
        // @formatter:on
        Qwen35LayerFrame.KeyValuePages pages =
                new Qwen35LayerFrame.KeyValuePages(
                        qwen35State.workspace.positionHolder,
                        qwen35State.workspace.wrapBlockTable,
                        kvLayer,
                        qwen35State.kvBlockCfg,
                        qwen35State.kvBlockStride);
        if (frame() != null) {
            pages = frame().appendSelection(layer, context, layerIndex, pages, this::tn);
        }
        int splits = attentionSplits();
        if (splits > 1 && laneHead256Attention()) {
            // Phase 1 on Metal: several warps per (head, split), each streaming its own subset of
            // the split's positions, folded in the group; partials in the combine's layout.
            if (fp16Kv()) {
                layer.task(
                        tn("attention"),
                        TransformerPagedKvKernels
                                ::processHeadsFlashAttentionSplitKVFP16PagedLaneHead256,
                        context,
                        qwen35State.workspace.wrapAttnQ,
                        qwen35State.workspace.wrapKeyCacheFP16,
                        qwen35State.workspace.wrapValueCacheFP16,
                        qwen35State.workspace.wrapAttSplit,
                        config.numberOfHeads(),
                        headDim,
                        kvDim,
                        config.kvMul(),
                        pages.positionHolder(),
                        pages.layer(),
                        pages.blockTable(),
                        pages.blockCfg(),
                        pages.blockStride(),
                        splits);
            } else {
                layer.task(
                        tn("attention"),
                        TransformerPagedKvKernels
                                ::processHeadsFlashAttentionSplitKVPagedLaneHead256,
                        context,
                        qwen35State.workspace.wrapAttnQ,
                        qwen35State.workspace.wrapKeyCache,
                        qwen35State.workspace.wrapValueCache,
                        qwen35State.workspace.wrapAttSplit,
                        config.numberOfHeads(),
                        headDim,
                        kvDim,
                        config.kvMul(),
                        pages.positionHolder(),
                        pages.layer(),
                        pages.blockTable(),
                        pages.blockCfg(),
                        pages.blockStride(),
                        splits);
            }
            layer.task(
                    tn("attention_combine"),
                    TransformerComputeKernelsLayered::combineSplitKVAttention,
                    context,
                    qwen35State.workspace.wrapAttSplit,
                    qwen35State.workspace.wrapXb,
                    config.numberOfHeads(),
                    headDim,
                    splits);
        } else if (splits > 1) {
            // Phase 1: each head's key/value range split across `splits` workgroups, partials into
            // wrapAttSplit in the compact layout the combine expects.
            layer.task(
                    tn("attention"),
                    TransformerPagedKvKernels::processHeadsFlashAttentionSplitKVFP16PagedWarp,
                    context,
                    qwen35State.workspace.wrapAttnQ,
                    qwen35State.workspace.wrapKeyCacheFP16,
                    qwen35State.workspace.wrapValueCacheFP16,
                    qwen35State.workspace.wrapAttSplit,
                    config.numberOfHeads(),
                    headDim,
                    kvDim,
                    config.kvMul(),
                    pages.positionHolder(),
                    pages.layer(),
                    pages.blockTable(),
                    pages.blockCfg(),
                    pages.blockStride(),
                    splits);
            // Phase 2: merge the per-head partials into wrapXb, where the per-head kernel would
            // have written directly.
            layer.task(
                    tn("attention_combine"),
                    TransformerComputeKernelsLayered::combineSplitKVAttention,
                    context,
                    qwen35State.workspace.wrapAttSplit,
                    qwen35State.workspace.wrapXb,
                    config.numberOfHeads(),
                    headDim,
                    splits);
        } else if (fp16Kv()) {
            layer.task(
                    tn("attention"),
                    narrowAttentionTiles()
                            ? TransformerPagedKvKernels::processHeadsFlashAttentionFP16PagedTile8
                            : TransformerPagedKvKernels::processHeadsFlashAttentionFP16Paged,
                    context,
                    qwen35State.workspace.wrapAttnQ,
                    qwen35State.workspace.wrapKeyCacheFP16,
                    qwen35State.workspace.wrapValueCacheFP16,
                    qwen35State.workspace.wrapXb,
                    config.numberOfHeads(),
                    headDim,
                    kvDim,
                    config.kvMul(),
                    pages.positionHolder(),
                    pages.layer(),
                    pages.blockTable(),
                    pages.blockCfg(),
                    pages.blockStride());
        } else {
            layer.task(
                    tn("attention"),
                    narrowAttentionTiles()
                            ? TransformerPagedKvKernels::processHeadsFlashAttentionPagedTile8
                            : TransformerPagedKvKernels::processHeadsFlashAttentionPaged,
                    context,
                    qwen35State.workspace.wrapAttnQ,
                    qwen35State.workspace.wrapKeyCache,
                    qwen35State.workspace.wrapValueCache,
                    qwen35State.workspace.wrapXb,
                    config.numberOfHeads(),
                    headDim,
                    kvDim,
                    config.kvMul(),
                    pages.positionHolder(),
                    pages.layer(),
                    pages.blockTable(),
                    pages.blockCfg(),
                    pages.blockStride());
        }

        // A logistic, not a SiLU: reusing the SwiGLU kernel would multiply by the gate twice.
        // The gated attention output lands in wrapXb, over the activation that was quantized.
        normedActivationQuantized = false;
        layer.task(
                tn("attn_output_gate"),
                Qwen35AttentionKernels::applyOutputGate,
                context,
                qwen35State.workspace.wrapXb,
                qwen35State.workspace.wrapAttnGate,
                attnDim);

        gatedAttentionQuantized = false;
        if (dp4a() && packedScratchHolds(attnDim)) {
            // The gated output, quantized fresh into the branch's scratch: the projections that
            // read the normed input's quants are all behind us in this graph.
            layer.task(
                    tn("attn_out_quantize"),
                    TransformerComputeKernelsQ4_0::quantizeActivationQ8Blocks,
                    context,
                    qwen35State.workspace.wrapXb,
                    qwen35State.workspace.wrapXbQuants,
                    qwen35State.workspace.wrapXbScales,
                    qwen35State.workspace.wrapXbSums);
            gatedAttentionQuantized = true;
        }

        matVec(
                layer,
                layerIndex,
                "attn_output_proj",
                "attn_output",
                require(weights.woLayered, layerIndex, "attn_output"),
                qwen35State.workspace.wrapXb,
                qwen35State.workspace.wrapX,
                attnDim,
                config.dim(),
                true);
    }

    // @formatter:off
    /**
     * A Gated Delta Net block, from the normalized {@code wrapXb} back into {@code wrapX}.
     *
     * <p>Follows the host branch operation for operation, including the two orderings that are not
     * interchangeable: the fused projection is convolved <b>before</b> it is split, and the queries
     * and keys are normalized <b>after</b> the convolution.
     *
     * <p>The convolution window and the delta-net state are per-layer slices of one array each, so
     * a layer passes its offset rather than binding its own buffer — 48 buffers per kind would be
     * 48 transfers to arrange and keep resident.
     */
    // @formatter:on
    private void deltaNetBranch(TaskGraph layer, int layerIndex) {
        final int convDim = config.deltaNetConvDim();
        final int keyDim = config.deltaNetKeyDim();
        final int valueDim = config.deltaNetValueDim();
        final int valueHeads = config.numberOfValueHeads();
        final int headK = config.headKeyDim();
        final int headV = config.headValueDim();
        final int recurrent = config.recurrentLayerIndex(layerIndex);

        matVec(
                layer,
                layerIndex,
                "ssm_qkv_proj",
                "attn_qkv",
                require(weights.ssmQkv, layerIndex, "attn_qkv"),
                qwen35State.workspace.wrapXb,
                qwen35State.workspace.wrapSsmQkv,
                config.dim(),
                convDim,
                false);
        matVec(
                layer,
                layerIndex,
                "ssm_gate_proj",
                "attn_gate",
                require(weights.ssmGate, layerIndex, "attn_gate"),
                qwen35State.workspace.wrapXb,
                qwen35State.workspace.wrapSsmZ,
                config.dim(),
                valueDim,
                false);
        matVec(
                layer,
                layerIndex,
                "ssm_beta_proj",
                "ssm_beta",
                require(weights.ssmBeta, layerIndex, "ssm_beta"),
                qwen35State.workspace.wrapXb,
                qwen35State.workspace.wrapSsmBeta,
                config.dim(),
                valueHeads,
                false);
        matVec(
                layer,
                layerIndex,
                "ssm_alpha_proj",
                "ssm_alpha",
                require(weights.ssmAlpha, layerIndex, "ssm_alpha"),
                qwen35State.workspace.wrapXb,
                qwen35State.workspace.wrapSsmAlpha,
                config.dim(),
                valueHeads,
                false);

        layer.task(
                tn("ssm_decay_beta"),
                Qwen35DeltaNetKernels::decayAndBeta,
                context,
                qwen35State.workspace.wrapSsmAlpha,
                qwen35State.workspace.wrapSsmBeta,
                require(weights.ssmDtBias, layerIndex, "ssm_dt.bias").asFloatArray(),
                require(weights.ssmA, layerIndex, "ssm_a").asFloatArray(),
                valueHeads);

        layer.task(
                tn("ssm_conv"),
                Qwen35DeltaNetKernels::causalConv1d,
                context,
                qwen35State.workspace.wrapSsmQkv,
                require(weights.ssmConv1d, layerIndex, "ssm_conv1d").asFloatArray(),
                qwen35State.workspace.wrapConvState,
                qwen35State.workspace.wrapSsmConvOut,
                convDim,
                config.ssmConvKernel(),
                recurrent * config.convStateSize());
        layer.task(
                tn("ssm_conv_silu"),
                Qwen35DeltaNetKernels::siluInPlace,
                context,
                qwen35State.workspace.wrapSsmConvOut,
                convDim);

        layer.task(
                tn("ssm_split_qkv"),
                TransformerComputeKernels::splitThreeWay,
                context,
                qwen35State.workspace.wrapSsmConvOut,
                qwen35State.workspace.wrapSsmQ,
                qwen35State.workspace.wrapSsmK,
                qwen35State.workspace.wrapSsmV,
                keyDim,
                keyDim,
                valueDim);

        if (l2NormIsWide()) {
            // A workgroup per key head and a lane per element. Same equation, same epsilon
            // placement; the sum of squares becomes a shared tree, which is why this is not
            // bit-identical to the per-head lane.
            layer.task(
                    tn("ssm_l2norm_q"),
                    Qwen35DeltaNetKernels::l2NormPerHeadWide,
                    context,
                    qwen35State.workspace.wrapSsmQ,
                    headK,
                    config.rmsNormEps());
            layer.task(
                    tn("ssm_l2norm_k"),
                    Qwen35DeltaNetKernels::l2NormPerHeadWide,
                    context,
                    qwen35State.workspace.wrapSsmK,
                    headK,
                    config.rmsNormEps());
        } else {
            layer.task(
                    tn("ssm_l2norm_q"),
                    Qwen35DeltaNetKernels::l2NormPerHead,
                    context,
                    qwen35State.workspace.wrapSsmQ,
                    config.numberOfKeyHeads(),
                    headK,
                    config.rmsNormEps());
            layer.task(
                    tn("ssm_l2norm_k"),
                    Qwen35DeltaNetKernels::l2NormPerHead,
                    context,
                    qwen35State.workspace.wrapSsmK,
                    config.numberOfKeyHeads(),
                    headK,
                    config.rmsNormEps());
        }
        layer.task(
                tn("ssm_scale_q"),
                TransformerComputeKernels::scaleInPlace,
                context,
                qwen35State.workspace.wrapSsmQ,
                (float) (1.0 / Math.sqrt(headK)),
                keyDim);

        DeltaRuleGeometry geometry = deltaRuleGeometry();
        if (geometry == DeltaRuleGeometry.TILED32) {
            // A workgroup per 32-column tile; bit-identical to the eight-part kernel.
            layer.task(
                    tn("ssm_delta_rule"),
                    Qwen35DeltaNetKernels::deltaRuleTiled,
                    context,
                    qwen35State.workspace.wrapSsmQ,
                    qwen35State.workspace.wrapSsmK,
                    qwen35State.workspace.wrapSsmV,
                    qwen35State.workspace.wrapSsmAlpha,
                    qwen35State.workspace.wrapSsmBeta,
                    qwen35State.workspace.wrapDeltaState,
                    qwen35State.workspace.wrapSsmOut,
                    config.numberOfKeyHeads(),
                    headV,
                    recurrent * config.deltaNetStateSize());
        } else if (geometry == DeltaRuleGeometry.SPLIT8) {
            // Eight lanes a column, each taking sixteen rows. Same per-element arithmetic; the
            // two reductions are sums of eight folds, so this is not bit-identical to a one-lane
            // column.
            layer.task(
                    tn("ssm_delta_rule"),
                    Qwen35DeltaNetKernels::deltaRuleSplit8,
                    context,
                    qwen35State.workspace.wrapSsmQ,
                    qwen35State.workspace.wrapSsmK,
                    qwen35State.workspace.wrapSsmV,
                    qwen35State.workspace.wrapSsmAlpha,
                    qwen35State.workspace.wrapSsmBeta,
                    qwen35State.workspace.wrapDeltaState,
                    qwen35State.workspace.wrapSsmOut,
                    config.numberOfKeyHeads(),
                    headV,
                    recurrent * config.deltaNetStateSize());
        } else if (geometry == DeltaRuleGeometry.SPLIT8_COLUMNS) {
            // SPLIT8's arithmetic with a head's columns over several workgroups, so the heads
            // reach every multiprocessor; bit-identical to SPLIT8.
            layer.task(
                    tn("ssm_delta_rule"),
                    Qwen35DeltaNetKernels::deltaRuleSplit8Columns,
                    context,
                    qwen35State.workspace.wrapSsmQ,
                    qwen35State.workspace.wrapSsmK,
                    qwen35State.workspace.wrapSsmV,
                    qwen35State.workspace.wrapSsmAlpha,
                    qwen35State.workspace.wrapSsmBeta,
                    qwen35State.workspace.wrapDeltaState,
                    qwen35State.workspace.wrapSsmOut,
                    valueHeads,
                    config.numberOfKeyHeads(),
                    headV,
                    recurrent * config.deltaNetStateSize());
        } else if (geometry == DeltaRuleGeometry.SPLIT2) {
            // Two lanes a column: the kernel the eight-part one replaced, for a device whose
            // workgroup limit admits 2 * headDim but not 8 * headDim.
            layer.task(
                    tn("ssm_delta_rule"),
                    Qwen35DeltaNetKernels::deltaRuleSplit,
                    context,
                    qwen35State.workspace.wrapSsmQ,
                    qwen35State.workspace.wrapSsmK,
                    qwen35State.workspace.wrapSsmV,
                    qwen35State.workspace.wrapSsmAlpha,
                    qwen35State.workspace.wrapSsmBeta,
                    qwen35State.workspace.wrapDeltaState,
                    qwen35State.workspace.wrapSsmOut,
                    config.numberOfKeyHeads(),
                    headV,
                    recurrent * config.deltaNetStateSize());
        } else {
            layer.task(
                    tn("ssm_delta_rule"),
                    Qwen35DeltaNetKernels::deltaRule,
                    context,
                    qwen35State.workspace.wrapSsmQ,
                    qwen35State.workspace.wrapSsmK,
                    qwen35State.workspace.wrapSsmV,
                    qwen35State.workspace.wrapSsmAlpha,
                    qwen35State.workspace.wrapSsmBeta,
                    qwen35State.workspace.wrapDeltaState,
                    qwen35State.workspace.wrapSsmOut,
                    valueHeads,
                    config.numberOfKeyHeads(),
                    headV,
                    recurrent * config.deltaNetStateSize());
        }

        if (frame() != null && frame().logisticDeltaNetGate()) {
            // The same norm, gated by a logistic rather than a SiLU, on the wide grid.
            layer.task(
                    tn("ssm_gated_norm"),
                    Qwen4ExpKernels::gatedNormLogisticWide,
                    context,
                    qwen35State.workspace.wrapSsmOut,
                    qwen35State.workspace.wrapSsmZ,
                    require(weights.ssmNorm, layerIndex, "ssm_norm").asFloatArray(),
                    headV,
                    config.rmsNormEps());
        } else if (gatedNormIsWide()) {
            // A workgroup per head and a lane per element. Same equation, same gate position,
            // same epsilon; the sum of squares becomes a shared tree, which is why this is not
            // bit-identical to the per-head lane below.
            layer.task(
                    tn("ssm_gated_norm"),
                    Qwen35DeltaNetKernels::gatedNormPerHeadWide,
                    context,
                    qwen35State.workspace.wrapSsmOut,
                    qwen35State.workspace.wrapSsmZ,
                    require(weights.ssmNorm, layerIndex, "ssm_norm").asFloatArray(),
                    headV,
                    config.rmsNormEps());
        } else {
            layer.task(
                    tn("ssm_gated_norm"),
                    Qwen35DeltaNetKernels::gatedNormPerHead,
                    context,
                    qwen35State.workspace.wrapSsmOut,
                    qwen35State.workspace.wrapSsmZ,
                    require(weights.ssmNorm, layerIndex, "ssm_norm").asFloatArray(),
                    valueHeads,
                    headV,
                    config.rmsNormEps());
        }

        ssmActivationQuantized = false;
        if (dp4a() && packedScratchHolds(config.deltaNetValueDim())) {
            // The delta-net readout, quantized fresh. It is none of the activations quantized
            // elsewhere in this layer, and it reuses their scratch: every projection that read
            // those is behind us in this graph, and the arrays are sized for the feed-forward's
            // hidden width, which is wider than this.
            layer.task(
                    tn("ssm_out_quantize"),
                    TransformerComputeKernelsQ4_0::quantizeActivationQ8Blocks,
                    context,
                    qwen35State.workspace.wrapSsmOut,
                    qwen35State.workspace.wrapXbQuants,
                    qwen35State.workspace.wrapXbScales,
                    qwen35State.workspace.wrapXbSums);
            // The scratch now describes the readout, so whatever the branch quantized from wrapXb
            // no longer holds -- and this is the point at which a later reader would be wrong.
            normedActivationQuantized = false;
            ssmActivationQuantized = true;
        }

        matVec(
                layer,
                layerIndex,
                "ssm_out_proj",
                "ssm_out",
                require(weights.ssmOut, layerIndex, "ssm_out"),
                qwen35State.workspace.wrapSsmOut,
                qwen35State.workspace.wrapX,
                valueDim,
                config.dim(),
                true);
    }

    // ── transfers ─────────────────────────────────────────────────────────────

    // @formatter:off
    /**
     * The graph that has already uploaded this layer's weights, or {@code null} to upload them
     * here.
     *
     * <p>A weight array bound with {@code transferToDevice} in two graphs of one execution plan
     * gets a device buffer in each, so a plan holding both a batch-prefill and a decode family
     * would hold the model twice. The decode family consumes what the batch family uploaded.
     */
    // @formatter:on
    protected String weightSourceGraphName(int layerIndex) {
        return null;
    }

    /**
     * This layer's weights, uploaded once in the graph that first reads them.
     *
     * <p>A weight array bound with {@code transferToDevice} in two graphs of one execution plan
     * gets a device buffer in each, so a layer uploads only its own and never another's.
     */
    private void transferLayerWeights(TaskGraph layer, int layerIndex) {
        List<Object> tensors = new ArrayList<>();
        if (frame() != null) {
            // The frame's tensors in place of the block norms, which such a family has none of.
            tensors.addAll(frame().layerWeights(layerIndex));
        } else {
            tensors.add(weights.rms_att_weightLayered[layerIndex].asFloatArray());
            tensors.add(weights.rms_ffn_weightLayered[layerIndex].asFloatArray());
        }
        if (feedForward != null) {
            tensors.addAll(feedForward.layerWeights(layerIndex));
        } else {
            tensors.add(require(weights.w1Layered, layerIndex, "ffn_gate"));
            tensors.add(require(weights.w2Layered, layerIndex, "ffn_down"));
            tensors.add(require(weights.w3Layered, layerIndex, "ffn_up"));
        }
        if (config.isRecurrentLayer(layerIndex)) {
            tensors.add(require(weights.ssmQkv, layerIndex, "attn_qkv"));
            tensors.add(require(weights.ssmGate, layerIndex, "attn_gate"));
            tensors.add(require(weights.ssmAlpha, layerIndex, "ssm_alpha"));
            tensors.add(require(weights.ssmBeta, layerIndex, "ssm_beta"));
            tensors.add(require(weights.ssmOut, layerIndex, "ssm_out"));
            tensors.add(require(weights.ssmConv1d, layerIndex, "ssm_conv1d").asFloatArray());
            tensors.add(require(weights.ssmDtBias, layerIndex, "ssm_dt.bias").asFloatArray());
            tensors.add(require(weights.ssmA, layerIndex, "ssm_a").asFloatArray());
            tensors.add(require(weights.ssmNorm, layerIndex, "ssm_norm").asFloatArray());
        } else {
            tensors.add(require(weights.wqLayered, layerIndex, "attn_q"));
            tensors.add(require(weights.wkLayered, layerIndex, "attn_k"));
            tensors.add(require(weights.wvLayered, layerIndex, "attn_v"));
            tensors.add(require(weights.woLayered, layerIndex, "attn_output"));
            tensors.add(require(weights.attnQNorm, layerIndex, "attn_q_norm").asFloatArray());
            tensors.add(require(weights.attnKNorm, layerIndex, "attn_k_norm").asFloatArray());
        }
        String source = weightSourceGraphName(layerIndex);
        if (source != null) {
            // Mapped weights are read in place here too, as in the graph that provides them:
            // consumed from it they would be ordinary buffers over the same pages.
            Object[] provided =
                    UnifiedMemoryWeights.consume(
                            layer,
                            state.workspace,
                            WeightPrepacker.deviceArrays(tensors.toArray()));
            if (provided.length > 0) {
                layer.consumeFromDevice(source, provided);
            }
        } else {
            state.workspace.prepacker.configureGraphInputs(
                    layer, state.workspace.prepacking, tensors.toArray());
        }
    }

    /** A tensor's device array, in whatever representation it is retained in. */
    private static Object deviceArray(TornadoTensor tensor) {
        return switch (tensor.dataType()) {
            case F32 -> tensor.asFloatArray();
            case F16 -> tensor.asHalfFloatArray();
            default -> tensor.asByteArray();
        };
    }

    @Override
    protected TaskGraph configureLayerDataTransfers(TaskGraph layer, int layerIndex) {
        if (layerIndex == firstLayer) {
            layer.transferToDevice(
                    DataTransferMode.EVERY_EXECUTION,
                    qwen35State.workspace.positionHolder,
                    qwen35State.workspace.temp,
                    qwen35State.workspace.tempFFN,
                    qwen35State.workspace.wrapBlockTable);
            layer.transferToDevice(
                    DataTransferMode.FIRST_EXECUTION,
                    context,
                    qwen35State.workspace.wrapXb,
                    qwen35State.workspace.wrapQ,
                    qwen35State.workspace.wrapAttnQ,
                    qwen35State.workspace.wrapAttnGate,
                    qwen35State.workspace.wrapK,
                    qwen35State.workspace.wrapV,
                    keyStore(),
                    valueStore(),
                    qwen35State.workspace.wrapAtt,
                    qwen35State.workspace.wrapAttSplit,
                    qwen35State.workspace.wrapHb,
                    qwen35State.workspace.wrapHb2);
            if (dp4a()) {
                layer.transferToDevice(
                        DataTransferMode.FIRST_EXECUTION,
                        qwen35State.workspace.wrapXbQuants,
                        qwen35State.workspace.wrapXbScales,
                        qwen35State.workspace.wrapXbSums);
            }
            if (feedForward != null) {
                layer.transferToDevice(DataTransferMode.FIRST_EXECUTION, feedForward.scratch());
            }
            if (frame() != null) {
                layer.transferToDevice(DataTransferMode.EVERY_EXECUTION, frame().perExecution());
                layer.transferToDevice(DataTransferMode.FIRST_EXECUTION, frame().scratch());
            }
            // The recurrent state persists across tokens and is updated in place, so it is
            // uploaded once — zeroed — and never read back. Uploading it every execution would
            // overwrite the device's own history with the host's stale copy.
            layer.transferToDevice(
                    DataTransferMode.FIRST_EXECUTION,
                    qwen35State.workspace.wrapSsmQkv,
                    qwen35State.workspace.wrapSsmConvOut,
                    qwen35State.workspace.wrapSsmZ,
                    qwen35State.workspace.wrapSsmAlpha,
                    qwen35State.workspace.wrapSsmBeta,
                    qwen35State.workspace.wrapSsmQ,
                    qwen35State.workspace.wrapSsmK,
                    qwen35State.workspace.wrapSsmV,
                    qwen35State.workspace.wrapSsmOut,
                    qwen35State.workspace.wrapConvState,
                    qwen35State.workspace.wrapDeltaState);
        } else {
            // The graph holding the previous layer, which is not "layer_{i-1}" when a family
            // puts several layers in one graph.
            consumeWorkspace(layer, outputGraphName(layerIndex - 1));
        }
        return layer;
    }

    /** Every buffer the layer graphs share, consumed from {@code predecessor}. */
    private void consumeWorkspace(TaskGraph layer, String predecessor) {
        layer.consumeFromDevice(
                predecessor,
                context,
                qwen35State.workspace.wrapXb,
                qwen35State.workspace.wrapQ,
                qwen35State.workspace.wrapAttnQ,
                qwen35State.workspace.wrapAttnGate,
                qwen35State.workspace.wrapK,
                qwen35State.workspace.wrapV,
                keyStore(),
                valueStore(),
                qwen35State.workspace.wrapAtt,
                qwen35State.workspace.wrapAttSplit,
                qwen35State.workspace.wrapHb,
                qwen35State.workspace.wrapHb2,
                qwen35State.workspace.positionHolder);
        layer.consumeFromDevice(predecessor, qwen35State.workspace.wrapBlockTable);
        if (dp4a()) {
            layer.consumeFromDevice(
                    predecessor,
                    qwen35State.workspace.wrapXbQuants,
                    qwen35State.workspace.wrapXbScales,
                    qwen35State.workspace.wrapXbSums);
        }
        if (feedForward != null) {
            layer.consumeFromDevice(predecessor, feedForward.scratch());
        }
        if (frame() != null) {
            layer.consumeFromDevice(predecessor, frame().perExecution());
            layer.consumeFromDevice(predecessor, frame().scratch());
        }
        layer.consumeFromDevice(
                predecessor,
                qwen35State.workspace.temp,
                qwen35State.workspace.tempFFN,
                qwen35State.workspace.wrapSsmQkv,
                qwen35State.workspace.wrapSsmConvOut,
                qwen35State.workspace.wrapSsmZ,
                qwen35State.workspace.wrapSsmAlpha,
                qwen35State.workspace.wrapSsmBeta,
                qwen35State.workspace.wrapSsmQ,
                qwen35State.workspace.wrapSsmK,
                qwen35State.workspace.wrapSsmV,
                qwen35State.workspace.wrapSsmOut,
                qwen35State.workspace.wrapConvState,
                qwen35State.workspace.wrapDeltaState);
    }

    // ── worker grids ──────────────────────────────────────────────────────────

    @Override
    public GridScheduler updateGridScheduler(GridScheduler scheduler) {
        WorkerGrid rmsReduce =
                rmsReduceWorker(
                        WorkerGridFactory.createRmsNormWorker(config.dim(), state.localSize));
        WorkerGrid rmsApply = WorkerGridFactory.createRmsNormWorker(config.dim(), state.localSize);
        WorkerGrid rmsFinalize =
                WorkerGridFactory.createRmsNormWorker(config.dim(), state.localSize);

        final int headDim = config.numberOfHeadsKey();
        WorkerGrid queryGate =
                WorkerGridFactory.genericWorker(config.queryGateDim(), ELEMENTWISE_LOCAL);
        WorkerGrid qkNorm =
                WorkerGridFactory.genericWorker(
                        (config.numberOfHeads() + config.numberOfKeyValueHeads()) * headDim,
                        headDim);
        WorkerGrid rope =
                WorkerGridFactory.genericWorker(
                        config.numberOfHeads() * (config.ropeDimensionCount() / 2), 32);
        WorkerGrid kvAppend = WorkerGridFactory.genericWorker(config.kvDim(), ELEMENTWISE_LOCAL);
        int splits = attentionSplits();
        // Split-KV launches nHeads*splits warps of SPLIT_KV_LOCAL lanes (on Metal, groups of
        // several warps), followed by a combine pass of one workgroup per head. With splits == 1
        // the per-head kernel keeps the worker it has always had.
        WorkerGrid attention =
                splits > 1 && laneHead256Attention()
                        ? LaneAttentionPolicy.head256Worker(config.numberOfHeads() * splits)
                        : splits > 1
                                ? WorkerGridFactory.genericWorker(
                                        config.numberOfHeads() * splits * SPLIT_KV_LOCAL,
                                        SPLIT_KV_LOCAL)
                                : WorkerGridFactory.createAttentionWorker(
                                        config.numberOfHeads(), headDim);
        WorkerGrid attentionCombine =
                WorkerGridFactory.createAttentionWorker(config.numberOfHeads(), headDim);
        WorkerGrid outputGate =
                WorkerGridFactory.genericWorker(
                        config.attentionOutputInputDim(), ELEMENTWISE_LOCAL);

        WorkerGrid convDim =
                WorkerGridFactory.genericWorker(config.deltaNetConvDim(), ELEMENTWISE_LOCAL);
        WorkerGrid keyDim =
                WorkerGridFactory.genericWorker(config.deltaNetKeyDim(), ELEMENTWISE_LOCAL);
        WorkerGrid keyHeads =
                WorkerGridFactory.genericWorker(
                        config.numberOfKeyHeads(), config.numberOfKeyHeads());
        WorkerGrid valueHeads =
                WorkerGridFactory.genericWorker(
                        config.numberOfValueHeads(), config.numberOfValueHeads());
        // A workgroup per key head, a lane per element of it, on the same terms as the value
        // head's grid below.
        WorkerGrid l2NormWide =
                WorkerGridFactory.genericWorker(
                        config.numberOfKeyHeads() * config.headKeyDim(), config.headKeyDim());
        // A workgroup per value head, a lane per element of it, where the head's width allows
        // the shared tree; otherwise the one-lane-per-head grid below is what is registered.
        WorkerGrid gatedNormWide =
                WorkerGridFactory.genericWorker(
                        config.numberOfValueHeads() * config.headValueDim(), config.headValueDim());
        // The grid follows the same decision as the task: a workgroup of parts * headDim per
        // value head for a split kernel, the elementwise default for the lane-per-column one.
        WorkerGrid deltaRule = deltaRuleWorker(deltaRuleGeometry(), config);

        for (int layer = firstLayer; layer < endLayer(config.numberOfLayers()); layer++) {
            // The same graph and the same task qualification the tasks were built with; a
            // grouped family puts two layers in one graph and distinguishes them by task prefix.
            String prefix = layerGraphName(layer) + "." + layerTaskPrefix(layer);
            scheduler.addWorkerGrid(prefix + "attn_rms_reduce", rmsReduce);
            scheduler.addWorkerGrid(prefix + "ffn_rms_reduce", rmsReduce);
            if (shouldUseFinalNormalization()) {
                scheduler.addWorkerGrid(prefix + "attn_rms_finalize", rmsFinalize);
                scheduler.addWorkerGrid(prefix + "ffn_rms_finalize", rmsFinalize);
            }
            // Where the apply carries the quantization it takes the quantization's grid: one
            // 32-lane workgroup per block, which is the ownership the block maximum needs.
            if (dp4a()) {
                scheduler.addWorkerGrid(
                        prefix + "attn_rms_apply",
                        WorkerGridFactory.genericWorker(config.dim(), 32));
                scheduler.addWorkerGrid(
                        prefix + "ffn_rms_apply",
                        WorkerGridFactory.genericWorker(config.dim(), 32));
                scheduler.addWorkerGrid(
                        prefix + "ffn_down_quantize",
                        WorkerGridFactory.genericWorker(config.hiddenDim(), 32));
            } else {
                scheduler.addWorkerGrid(prefix + "attn_rms_apply", rmsApply);
                scheduler.addWorkerGrid(prefix + "ffn_rms_apply", rmsApply);
            }
            if (frame() != null) {
                frame().addWorkerGrids(scheduler, prefix, layer);
                WorkerGrid frameQuantize = WorkerGridFactory.genericWorker(config.dim(), 32);
                scheduler.addWorkerGrid(prefix + "attn_frame_quantize", frameQuantize);
                scheduler.addWorkerGrid(prefix + "ffn_frame_quantize", frameQuantize);
            }
            if (feedForward != null) {
                feedForward.addWorkerGrids(scheduler, prefix, layer);
                if (stagedLayer(layer)) {
                    feedForward.addExpertWorkerGrids(
                            scheduler,
                            expertsGraphName(layer) + "." + layerTaskPrefix(layer),
                            layer);
                }
            } else {
                if (splitGateUpLayers.contains(layer)) {
                    scheduler.addWorkerGrid(
                            prefix + "ffn_gate_proj",
                            projWorker(layer, "ffn_gate_proj", config.hiddenDim()));
                    scheduler.addWorkerGrid(
                            prefix + "ffn_up_proj",
                            projWorker(layer, "ffn_up_proj", config.hiddenDim()));
                    scheduler.addWorkerGrid(
                            prefix + "ffn_swiglu",
                            WorkerGridFactory.genericWorker(config.hiddenDim(), ELEMENTWISE_LOCAL));
                } else {
                    scheduler.addWorkerGrid(
                            prefix + "ffn_gate_up",
                            projWorker(layer, "ffn_gate_up", config.hiddenDim()));
                }
                scheduler.addWorkerGrid(
                        prefix + "ffn_down_proj", projWorker(layer, "ffn_down_proj", config.dim()));
            }

            if (config.isRecurrentLayer(layer)) {
                scheduler.addWorkerGrid(
                        prefix + "ssm_qkv_proj",
                        projWorker(layer, "ssm_qkv_proj", config.deltaNetConvDim()));
                scheduler.addWorkerGrid(
                        prefix + "ssm_gate_proj",
                        projWorker(layer, "ssm_gate_proj", config.deltaNetValueDim()));
                if (dp4a() && packedScratchHolds(config.deltaNetValueDim())) {
                    scheduler.addWorkerGrid(
                            prefix + "ssm_out_quantize",
                            WorkerGridFactory.genericWorker(config.deltaNetValueDim(), 32));
                }
                scheduler.addWorkerGrid(
                        prefix + "ssm_beta_proj",
                        projWorker(layer, "ssm_beta_proj", config.numberOfValueHeads()));
                scheduler.addWorkerGrid(
                        prefix + "ssm_alpha_proj",
                        projWorker(layer, "ssm_alpha_proj", config.numberOfValueHeads()));
                scheduler.addWorkerGrid(prefix + "ssm_decay_beta", valueHeads);
                scheduler.addWorkerGrid(prefix + "ssm_conv", convDim);
                scheduler.addWorkerGrid(prefix + "ssm_conv_silu", convDim);
                scheduler.addWorkerGrid(prefix + "ssm_split_qkv", convDim);
                scheduler.addWorkerGrid(
                        prefix + "ssm_l2norm_q", l2NormIsWide() ? l2NormWide : keyHeads);
                scheduler.addWorkerGrid(
                        prefix + "ssm_l2norm_k", l2NormIsWide() ? l2NormWide : keyHeads);
                scheduler.addWorkerGrid(prefix + "ssm_scale_q", keyDim);
                scheduler.addWorkerGrid(prefix + "ssm_delta_rule", deltaRule);
                scheduler.addWorkerGrid(
                        prefix + "ssm_gated_norm", gatedNormIsWide() ? gatedNormWide : valueHeads);
                scheduler.addWorkerGrid(
                        prefix + "ssm_out_proj", projWorker(layer, "ssm_out_proj", config.dim()));
            } else {
                scheduler.addWorkerGrid(
                        prefix + "attn_q_proj",
                        projWorker(layer, "attn_q_proj", config.queryGateDim()));
                scheduler.addWorkerGrid(
                        prefix + "attn_k_proj", projWorker(layer, "attn_k_proj", config.kvDim()));
                scheduler.addWorkerGrid(
                        prefix + "attn_v_proj", projWorker(layer, "attn_v_proj", config.kvDim()));
                scheduler.addWorkerGrid(prefix + "attn_split_query_gate", queryGate);
                scheduler.addWorkerGrid(prefix + "attn_qk_norm", qkNorm);
                scheduler.addWorkerGrid(prefix + "attn_rope", rope);
                scheduler.addWorkerGrid(prefix + "attn_kv_append", kvAppend);
                scheduler.addWorkerGrid(prefix + "attention", attention);
                if (splits > 1) {
                    scheduler.addWorkerGrid(prefix + "attention_combine", attentionCombine);
                }
                scheduler.addWorkerGrid(prefix + "attn_output_gate", outputGate);
                if (dp4a() && packedScratchHolds(config.attentionOutputInputDim())) {
                    scheduler.addWorkerGrid(
                            prefix + "attn_out_quantize",
                            WorkerGridFactory.genericWorker(config.attentionOutputInputDim(), 32));
                }
                scheduler.addWorkerGrid(
                        prefix + "attn_output_proj",
                        projWorker(layer, "attn_output_proj", config.dim()));
            }
        }
        return scheduler;
    }

    /**
     * The decode tasks whose weight is prepacked Q8_0 ({@code "layer.task"}), with their
     * workgroup-per-8-rows grid.
     */
    // Not initialised at its declaration: the task graphs may be built from a superclass
    // constructor, before this class's field initialisers have run.
    private java.util.Set<String> prepackedQ8Tasks;

    private java.util.Set<String> prepackedQ8Tasks() {
        if (prepackedQ8Tasks == null) {
            prepackedQ8Tasks = new java.util.HashSet<>();
        }
        return prepackedQ8Tasks;
    }

    /** The decode tasks whose weight is prepacked Q4_0, with their workgroup-per-16-rows grid. */
    private java.util.Set<String> prepackedQ4Tasks;

    private java.util.Set<String> prepackedQ4Tasks() {
        if (prepackedQ4Tasks == null) {
            prepackedQ4Tasks = new java.util.HashSet<>();
        }
        return prepackedQ4Tasks;
    }

    /**
     * The decode tasks on the SIMD-group Q4_K kernels, with their four-rows-per-SIMD-group grid.
     */
    private java.util.Set<String> simdgroupQ4_KTasks;

    private java.util.Set<String> simdgroupQ4_KTasks() {
        if (simdgroupQ4_KTasks == null) {
            simdgroupQ4_KTasks = new java.util.HashSet<>();
        }
        return simdgroupQ4_KTasks;
    }

    /** The decode tasks on {@code matrixVectorQ5_KWarp}, with its eight-rows-a-workgroup grid. */
    private java.util.Set<String> warpQ5_KTasks;

    private java.util.Set<String> warpQ5_KTasks() {
        if (warpQ5_KTasks == null) {
            warpQ5_KTasks = new java.util.HashSet<>();
        }
        return warpQ5_KTasks;
    }

    /**
     * Whether Q5_K projections without a residual run a warp per row: on CUDA, as LFM2's warp
     * expert kernels ({@link Lfm2Layers#warpExperts}).
     */
    private static boolean warpQ5_K() {
        return Lfm2Layers.warpExperts();
    }

    /**
     * Whether {@code w} runs the SIMD-group Q4_K kernels: Q4_K where a 32-lane shuffle is verified.
     */
    private static boolean simdgroupQ4_K(TornadoTensor w) {
        return w.dataType() == DataType.Q4_K
                && SchedulerDetectionService.isSubgroupShuffle32Supported();
    }

    /** The decode tasks on {@code matrixVectorQ5_KSimdgroup}. */
    private final java.util.Set<String> simdgroupQ5_KTasks = new java.util.HashSet<>();

    /**
     * Whether Q5_K projections run the SIMD-group kernel: where a 32-lane shuffle is verified,
     * unless {@code -Djitllm.q5k.simdgroup=false}.
     */
    private static boolean simdgroupQ5_K() {
        return SchedulerDetectionService.isSubgroupShuffle32Supported()
                && !"false".equalsIgnoreCase(System.getProperty("jitllm.q5k.simdgroup"));
    }

    /** The decode tasks on {@code matrixVectorIQ4_XSSimdgroup}. */
    private final java.util.Set<String> simdgroupIQ4_XSTasks = new java.util.HashSet<>();

    /**
     * Whether IQ4_XS projections run the SIMD-group kernel: where a 32-lane shuffle is verified,
     * unless {@code -Djitllm.iq4xs.simdgroup=false}.
     */
    private static boolean simdgroupIQ4_XS() {
        return SchedulerDetectionService.isSubgroupShuffle32Supported()
                && !"false".equalsIgnoreCase(System.getProperty("jitllm.iq4xs.simdgroup"));
    }

    /**
     * {@link #matVecWorker}, or the prepacked kernels' grid where the task's weight is prepacked.
     */
    private WorkerGrid projWorker(int layer, String task, int rows) {
        if (warpQ5_KTasks().contains(layer + "." + task)) {
            int rowsPerGroup = Gemma4Kernels.WARP_ROWS_PER_GROUP;
            return WorkerGridFactory.genericWorker(
                    (rows + rowsPerGroup - 1) / rowsPerGroup * 256, 256);
        }
        if (simdgroupQ5_KTasks.contains(layer + "." + task)) {
            int rowsPerGroup = TransformerComputeKernelsQ5_K.SIMDGROUP_GROUP_ROWS;
            int threads = 32 * TransformerComputeKernelsQ5_K.SIMDGROUPS;
            return WorkerGridFactory.genericWorker(
                    (rows + rowsPerGroup - 1) / rowsPerGroup * threads, threads);
        }
        if (simdgroupIQ4_XSTasks.contains(layer + "." + task)) {
            int rowsPerGroup = TransformerComputeKernelsIQ4_XS.SIMDGROUP_GROUP_ROWS;
            int threads = 32 * TransformerComputeKernelsIQ4_XS.SIMDGROUPS;
            return WorkerGridFactory.genericWorker(
                    (rows + rowsPerGroup - 1) / rowsPerGroup * threads, threads);
        }
        if (simdgroupQ4_KTasks().contains(layer + "." + task)) {
            int rowsPerGroup = TransformerComputeKernelsQ4_K.SIMDGROUP_GROUP_ROWS;
            int threads = 32 * TransformerComputeKernelsQ4_K.SIMDGROUPS;
            return WorkerGridFactory.genericWorker(
                    (rows + rowsPerGroup - 1) / rowsPerGroup * threads, threads);
        }
        if (prepackedQ4Tasks().contains(layer + "." + task)) {
            int local =
                    task.equals("ffn_gate_up")
                            ? TransformerComputeKernelsQ4_0Packed.FUSED_LOCAL
                            : TransformerComputeKernelsQ4_0Packed.matVecLocal(rows);
            return WorkerGridFactory.genericWorker(rows / 16 * local, local);
        }
        if (prepackedQ8Tasks().contains(layer + "." + task)) {
            int local =
                    task.equals("ffn_gate_up")
                            ? TransformerComputeKernelsQ8_0Packed.FUSED_LOCAL
                            : TransformerComputeKernelsQ8_0Packed.LOCAL;
            return WorkerGridFactory.genericWorker(rows / 8 * local, local);
        }
        return matVecWorker(rows);
    }

    /** One workgroup per output row, which is how every matrix-vector kernel here is written. */
    private static WorkerGrid matVecWorker(int rows) {
        return WorkerGridFactory.genericWorker(rows * matVecLocal(), matVecLocal());
    }

    /**
     * The delta-rule worker grid for a geometry: one workgroup per value head, or per 32 columns of
     * one for {@link DeltaRuleGeometry#SPLIT8_COLUMNS}.
     */
    static WorkerGrid deltaRuleWorker(DeltaRuleGeometry geometry, Qwen35Configuration config) {
        int headDim = config.headValueDim();
        if (geometry == DeltaRuleGeometry.LANE_PER_COLUMN) {
            return WorkerGridFactory.genericWorker(
                    config.numberOfValueHeads() * headDim, ELEMENTWISE_LOCAL);
        }
        if (geometry == DeltaRuleGeometry.TILED32) {
            int tiles = headDim / Qwen35DeltaNetKernels.DELTA_RULE_TILE_COLUMNS;
            return WorkerGridFactory.genericWorker(
                    config.numberOfValueHeads() * tiles * geometry.localSize(headDim),
                    geometry.localSize(headDim));
        }
        if (geometry == DeltaRuleGeometry.SPLIT8_COLUMNS) {
            return WorkerGridFactory.genericWorker(
                    config.numberOfValueHeads()
                            * (headDim / Qwen35DeltaNetKernels.DELTA_RULE_COLUMNS)
                            * geometry.localSize(headDim),
                    geometry.localSize(headDim));
        }
        return WorkerGridFactory.genericWorker(
                config.numberOfValueHeads() * geometry.localSize(headDim),
                geometry.localSize(headDim));
    }
}

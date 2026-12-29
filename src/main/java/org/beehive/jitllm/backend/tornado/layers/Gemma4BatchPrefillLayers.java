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

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Optional;
import org.beehive.jitllm.backend.tornado.TensorCoreSupport;
import org.beehive.jitllm.backend.tornado.device.TornadoDevices;
import org.beehive.jitllm.backend.tornado.kernels.BatchMmaKernels;
import org.beehive.jitllm.backend.tornado.kernels.Gemma4AttentionKernels;
import org.beehive.jitllm.backend.tornado.kernels.Gemma4BatchPrefillKernels;
import org.beehive.jitllm.backend.tornado.kernels.Gemma4BatchPrefillSimdgroupAttentionFP16Kernels;
import org.beehive.jitllm.backend.tornado.kernels.Gemma4BatchPrefillSimdgroupAttentionKernels;
import org.beehive.jitllm.backend.tornado.kernels.FragmentGemmKernels;
import org.beehive.jitllm.backend.tornado.kernels.Int8GemmKernels;
import org.beehive.jitllm.backend.tornado.kernels.MetalGemmAttentionKernels;
import org.beehive.jitllm.backend.tornado.kernels.MlxPrefillKernels;
import org.beehive.jitllm.backend.tornado.kernels.TensorCoreAttentionKernels;
import org.beehive.jitllm.backend.tornado.kernels.TransformerBatchPrefillKernels;
import org.beehive.jitllm.backend.tornado.kernels.TransformerBatchPrefillSimdgroupKernels;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsQ4_K;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsQ5_K;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsQ6_K;
import org.beehive.jitllm.backend.tornado.memory.BatchPrefillWorkspace;
import org.beehive.jitllm.backend.tornado.ops.LayerProjections;
import org.beehive.jitllm.backend.tornado.ops.Operands;
import org.beehive.jitllm.backend.tornado.ops.Region;
import org.beehive.jitllm.backend.tornado.ops.Step;
import org.beehive.jitllm.backend.tornado.ops.Target;
import org.beehive.jitllm.backend.tornado.ops.WorkPlan;
import org.beehive.jitllm.backend.tornado.ops.jit.JitLayerProjections;
import org.beehive.jitllm.backend.tornado.ops.nativelib.apple.MlxPrefill;
import org.beehive.jitllm.backend.tornado.ops.nativelib.nvidia.CublasLayerProjections;
import org.beehive.jitllm.backend.tornado.plan.UnifiedMemoryWeights;
import org.beehive.jitllm.backend.tornado.plan.prepacking.WeightPrepacking;
import org.beehive.jitllm.backend.tornado.scheduling.BatchPrefillGemmPolicy;
import org.beehive.jitllm.backend.tornado.scheduling.WorkerGridFactory;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.backend.tornado.workspace.TornadoWorkspaces;
import org.beehive.jitllm.inference.state.Gemma4State;
import org.beehive.jitllm.inference.weights.tornado.Gemma4TornadoWeights;
import org.beehive.jitllm.model.gemma4.Gemma4Configuration;
import org.beehive.jitllm.program.op.MatMul;
import org.beehive.jitllm.program.op.OperandRef;
import org.beehive.jitllm.program.op.Operation;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.beehive.jitllm.runtime.tensor.TensorRole;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.ImmutableTaskGraph;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.WorkerGrid;
import uk.ac.manchester.tornado.api.WorkerGrid1D;
import uk.ac.manchester.tornado.api.WorkerGrid2D;
import uk.ac.manchester.tornado.api.WorkerGrid3D;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

// @formatter:off
/**
 * The batched-prefill transformer layers for Gemma 4, Q8_0 weights, on the tensor cores.
 *
 * <p><b>Why this exists.</b> Until it did, this family's prompt processing was its decode loop run
 * once per prompt token, so every token read every weight: five hundred and twelve sweeps of the
 * model to ingest five hundred and twelve tokens. A chunk-wide graph reads each weight once for the
 * whole chunk, which is the entire difference between a matrix-vector product and a matrix-matrix
 * one, and it is why the reference implementation is two orders of magnitude faster at this and not
 * at decode.
 *
 * <p><b>What is this family's and what is not.</b> The GEMMs are the repository's own — {@code
 * gemmMMAQ8}, {@code gemmMMAQKVQ8}, {@code gemmMMAGateUpQ8} and {@code gemmMMA} are written in
 * terms of M, N and K and know nothing about any architecture — and so are the RMS reductions and
 * the FP32-to-FP16 cast. Everything that is Gemma 4's is in {@link Gemma4BatchPrefillKernels}: the
 * sandwich norms, the query/key/value head norms, the table-driven NeoX rotation into this family's
 * flat KV cache, the sliding window, the GeGLU, and the per-layer-embedding block.
 *
 * <p><b>Two head widths and two feed-forward widths.</b> Four layers in five attend through a
 * 256-wide head and a 512-position window; the fifth attends through a 512-wide head over the whole
 * context. Blocks 0-14 have a 6144-wide feed-forward and blocks 15-34 a 12288-wide one. Every
 * chunk-wide buffer is therefore allocated at the widest and addressed with the layer's own stride,
 * and every worker grid is built per layer rather than once — a grid keyed on a task name is wrong
 * the moment one name maps to two shapes.
 *
 * <p><b>Twenty layers project no key and no value.</b> {@code shared_kv_layers} is 20, so fifteen
 * layers own a cache and the rest read an earlier layer's. Those twenty run the query projection
 * alone, rotate the query alone, and their attention addresses the cache their source layer filled.
 *
 * <p><b>Numerically this is not the decode path.</b> The GEMM operands are FP16 with FP32
 * accumulation, and the two per-layer-embedding projections — which this file's weights hold in
 * FP32 — are narrowed to FP16 once at construction so they can be a GEMM's B operand at all. That
 * is a new approximation on the prefill path and it is gated as one, at the decision level, not by
 * a bound that was widened to admit it.
 */
// @formatter:on
public class Gemma4BatchPrefillLayers
        implements BatchPrefillTransformerLayerTaskGraphs, LayerProjections.Tasks {

    @Override
    public String describeNativeLibraries() {
        return mlx != null ? "MLX" : nativeProjections ? "cuBLAS" : "none";
    }

    @Override
    public String describeProjections() {
        if (mlx != null) {
            return mlx.projections() == MlxPrefill.Projections.AFFINE
                    ? "MLX quantized GEMMs (Q8_0 weights repacked to MLX's affine format)"
                    : "MLX GEMMs (Q8_0 weights decoded once to resident FP16 copies)";
        }
        return simdgroup
                ? "Metal SIMD-group GEMMs (Q8_0 weights dequantized as they are staged)"
                : "FP16 tensor-core MMA (quantized weights dequantized where needed)";
    }

    /** One workgroup per token for the RMS reductions, as the other MMA prefill families use. */
    private static final int RMS_LOCAL_SIZE = 256;

    /** Lanes per (row, head) in the per-head norms and in attention. */
    private static final int HEAD_LOCAL_SIZE = 128;

    // @formatter:off
    /**
     * Which of the two attention kernels this plan dispatches.
     *
     * <p>An exact-comparison switch, not a tuning knob: the two are bit-identical by construction
     * and the property exists so one build can measure both. The retained kernel is the staged one.
     */
    // @formatter:on
    private static final boolean STAGED_ATTENTION =
            !Boolean.getBoolean("jitllm.gemma4.unstagedAttention");

    // @formatter:off
    /**
     * Depth slices for the two projections whose output is too narrow to fill the device.
     *
     * <p>Four: it takes {@code w2Proj} and {@code woProj} from forty-eight thread blocks to a
     * hundred and ninety-two on a hundred-and-twenty-eight-SM device, and four divides every depth
     * they are given — 6144 and 12288 for the feed-forward, 2048 and 4096 for the attention output
     * — into whole 32-weight blocks. A property selects one slice, which is the unsplit kernel, for
     * exact comparison; not a tuning knob.
     */
    // @formatter:on
    public static final int SPLIT_K_SLICES = 4;

    private static final boolean SPLIT_K = !Boolean.getBoolean("jitllm.gemma4.noSplitK");

    // @formatter:off
    /**
     * Whether a projection's weights are decoded to FP16 before its GEMM.
     *
     * <p>Exact-comparison switches, not tuning knobs. The Q8_0 GEMMs convert every staged operand
     * in software because TornadoVM reaches the hardware conversion only through a store to a half
     * array (TornadoVM #1096, #1097), and that conversion is most of what those kernels do.
     */
    // @formatter:on
    private static final boolean DEQUANT_GATE_UP =
            !Boolean.getBoolean("jitllm.gemma4.noDequantGateUp");

    private static final boolean DEQUANT_PROJECTIONS =
            !Boolean.getBoolean("jitllm.gemma4.noDequantProjections");

    /** The split-K pair separately, so its own A/B does not also revert the query/key/value one. */
    private static final boolean DEQUANT_SPLIT_K =
            DEQUANT_PROJECTIONS && !Boolean.getBoolean("jitllm.gemma4.noDequantSplitK");

    private final Gemma4State state;
    private final Gemma4TornadoWeights weights;
    private final Gemma4Configuration config;
    private final KernelContext context;
    private final PrefillFamily family;
    private final int batchSize;

    /** Whether the state holds its key/value cache in half precision; decided at allocation. */
    private final boolean fp16KeyValue;

    private final int paddedBatch;

    private final int nHead;
    private final int dim;
    private final int nEmbdPerLayer;
    private final int perLayerTotal;
    private final float embedScale;
    private final float perLayerProjScale;
    private final float perLayerInputScale;

    /**
     * The two per-layer-embedding projections in FP16.
     *
     * <p>This file holds {@code inp_gate} and {@code proj} in FP32, and the tensor-core GEMM's B
     * operand is FP16. They are narrowed once here rather than per chunk: together they are 786,432
     * elements a layer, 55 MB across the trunk in FP16, which is less than one chunk's worth of
     * re-narrowing traffic and is paid at plan construction instead of inside the timed window.
     */
    private final HalfFloatArray[] pleGateF16;

    private final HalfFloatArray[] pleProjF16;

    /**
     * The per-layer model projection in FP16, narrowed the same way as the two above. The file
     * holds it as BF16, which materializes to F16 — but a file that held it as anything else would
     * have met an unchecked cast here instead of the refusal by name this class promises everywhere
     * else.
     */
    private final HalfFloatArray pleModelProjF16;

    // @formatter:off
    /**
     * Whether the plan runs the projections on cuBLAS: each layer's projections decoded to FP16
     * row-major matrices, several tensors copied into one contiguous matrix (query, key and value;
     * gate and up) so one GEMM computes them side by side. Otherwise the JIT kernels run them.
     */
    // @formatter:on
    private final boolean nativeProjections;

    /**
     * One layer's projections, a region each: q|k|v (the query alone in a layer that reads an
     * earlier layer's cache), the output, gate|up and down, and with per-layer embeddings their
     * gate and projection ({@code null} without).
     */
    private record LayerRegions(
            Region qkv, Region output, Region gateUp, Region down, Region pleGate, Region pleProj) {

        List<Region> all() {
            List<Region> all = new ArrayList<>(List.of(qkv, output, gateUp, down));
            if (pleGate != null) {
                all.add(pleGate);
                all.add(pleProj);
            }
            return all;
        }
    }

    /** By layer, the regions of the layers this stack builds; {@code null} for the others. */
    private final LayerRegions[] regions;

    /** Layer 0's per-layer model projection, or {@code null} without per-layer embeddings. */
    private final Region pleModel;

    /** Which of cuBLAS and the JIT kernels runs each projection. */
    private final WorkPlan plan;

    /**
     * No arrays: the plan picks only {@link LayerProjections}, which reads none, because the tasks
     * this class adds name their buffers themselves.
     */
    private static final Operands NO_OPERANDS =
            Operands.of(java.util.Map.of(), (role, layer) -> null, List.of());

    /** The weight names of the per-layer-embedding projections, which have no role of their own. */
    private static final String PLE_GATE = "inp_gate";

    private static final String PLE_PROJ = "proj";

    private static final String PLE_MODEL_PROJ = "per_layer_model_proj";

    // @formatter:off
    /**
     * Whether the projections run on the Metal SIMD-group GEMMs ({@code simdgroup_matrix}) instead
     * of the tensor-core ones; see {@link BatchPrefillGemmPolicy#simdgroup()}.
     */
    // @formatter:on
    private final boolean simdgroup = BatchPrefillGemmPolicy.simdgroup();

    // @formatter:off
    /**
     * With native libraries ({@code --with-native-libraries}) on Metal: the query/key/value,
     * output, gate/up and down projections as MLX GEMMs over each layer's weights in MLX's form
     * ({@link MlxPrefill#projections()}), query, key and value contiguous in one matrix and gate
     * and up in another; otherwise {@code null}. Attention, the norms and the per-layer-embedding
     * GEMMs stay on the Metal kernels.
     */
    // @formatter:on
    private final MlxPrefill mlx;

    private MlxPrefillProjections.Matrix[] mlxQkv;
    private MlxPrefillProjections.Matrix[] mlxWo;
    private MlxPrefillProjections.Matrix[] mlxGateUp;
    private MlxPrefillProjections.Matrix[] mlxDown;

    // @formatter:off
    /**
     * The MLX GEMMs' FP16 operands and products, and the down projection's row factors.
     *
     * <p>MLX takes an array only at its exact extent, and this family's layers differ in head and
     * feed-forward width, so a buffer exists per width ({@code paddedBatch} rows of it) rather than
     * one at the widest: the packed {@code [q|k|v]} product, the attention output the output
     * projection reads, the gate/up product and the GeGLU the down projection reads. Each is
     * uploaded by the first layer graph that uses it and bound from that graph by the others.
     */
    // @formatter:on
    private final java.util.Map<Integer, HalfFloatArray> mlxQkvOut = new java.util.TreeMap<>();

    private final java.util.Map<Integer, HalfFloatArray> mlxAttnIn = new java.util.TreeMap<>();
    private final java.util.Map<Integer, HalfFloatArray> mlxGateUpOut = new java.util.TreeMap<>();
    private final java.util.Map<Integer, HalfFloatArray> mlxHbIn = new java.util.TreeMap<>();
    private HalfFloatArray mlxOutHalf; // paddedBatch × dim
    private FloatArray mlxDownRowScale; // paddedBatch

    /**
     * The FP16 operands of the query/key/value and gate/up projections: the workspace's, except in
     * the narrow family on MLX ({@link PrefillFamily}), whose GEMMs take arrays exactly its rows
     * long.
     */
    private final HalfFloatArray xbFP16;

    private final HalfFloatArray normedFFNFP16;

    /** For each MLX buffer, the first layer whose graph uses it, and so uploads it. */
    private final java.util.Map<Object, Integer> mlxFirstUser = new java.util.IdentityHashMap<>();

    /** Threads per row of the down projection's row-scale reduction. */
    private static final int ROW_THREADS = 256;

    /** The SIMD-group projections with their output counts, for their grids. */
    private final java.util.Map<String, Integer> simdgroupTasks = new java.util.LinkedHashMap<>();

    private final List<ImmutableTaskGraph> layerITGs;
    private String lastLayerTaskGraphID;

    /** Whether the model has per-layer input embeddings; the 31B has none. */
    private final boolean ple;

    /** The layers {@code [firstLayer, endLayer)} this stack builds: all of them, or one stage's. */
    private final int firstLayer;

    private final int endLayer;

    /** By layer: whether its query/key/value, output, gate/up and down GEMMs are int8. */
    private final boolean[] int8Qkv;

    private final boolean[] int8Wo;

    private final boolean[] int8GateUp;

    private final boolean[] int8Down;

    /** The int8 tasks' worker grids, by qualified task name, recorded as the graphs are built. */
    private final java.util.Map<String, WorkerGrid> int8Grids = new java.util.LinkedHashMap<>();

    /**
     * The worker grids of the other JIT projection tasks, by qualified task name, recorded where
     * each task is added: a GEMM, a split-K GEMM's reduction, a decoder into the FP16 scratch. A
     * cuBLAS call has none; its decoders do. Example: {@code batchPrefillLayer_3.qkvProj} over the
     * padded rows and q|k|v's columns.
     */
    private final java.util.Map<String, WorkerGrid> projectionGrids =
            new java.util.LinkedHashMap<>();

    /**
     * Whether the attention runs as FP16 tensor-core GEMMs over the cache gathered per key/value
     * head: scores, a causal sliding-window softmax and the weighted values, a pass of query heads
     * at a time. Needs the FP16 cache.
     */
    private boolean gemmAttention;

    private int paddedPositions;
    private int headsPerPass;
    private HalfFloatArray queriesF16;
    private HalfFloatArray keysF16;
    private HalfFloatArray valuesTF16;
    private FloatArray scores;
    private HalfFloatArray probs;
    private FloatArray attnF32;

    public Gemma4BatchPrefillLayers(
            Gemma4State state,
            Gemma4TornadoWeights weights,
            Gemma4Configuration config,
            int batchSize) {
        this(state, weights, config, batchSize, 0, config.numberOfLayers());
    }

    /**
     * The layers {@code [firstLayer, endLayer)} only: one stage of a model split across devices. A
     * stage after the first takes its activation from the graph named {@code prefillActivation}.
     */
    public Gemma4BatchPrefillLayers(
            Gemma4State state,
            Gemma4TornadoWeights weights,
            Gemma4Configuration config,
            int batchSize,
            int firstLayer,
            int endLayer) {
        if (firstLayer < 0 || endLayer > config.numberOfLayers() || firstLayer >= endLayer) {
            throw new IllegalArgumentException(
                    "layer range [" + firstLayer + ", " + endLayer + ") outside the model");
        }
        if (firstLayer > 0 && config.hasPerLayerEmbeddings()) {
            throw new UnsupportedOperationException(
                    "a gemma4 model with per-layer embeddings cannot be split across devices");
        }
        this.firstLayer = firstLayer;
        this.endLayer = endLayer;
        this.ple = config.hasPerLayerEmbeddings();
        this.state = state;
        this.family = PrefillFamily.of(state);
        // The narrow family takes its primary's context, weight copies and attention arrays.
        Gemma4BatchPrefillLayers primary = family.primary(Gemma4BatchPrefillLayers.class);
        this.context = primary != null ? primary.context : new KernelContext();
        this.weights = weights;
        this.config = config;
        this.batchSize = batchSize;
        this.fp16KeyValue = state.usesFp16KeyValueCache();
        this.paddedBatch = (batchSize + 127) & ~127;
        this.nHead = config.numberOfHeads();
        this.dim = config.dim();
        this.nEmbdPerLayer = config.embeddingLengthPerLayer();
        this.perLayerTotal = config.numberOfLayers() * nEmbdPerLayer;
        this.embedScale = (float) Math.sqrt(dim);
        this.perLayerProjScale = (float) (1.0 / Math.sqrt(dim));
        this.perLayerInputScale = (float) (1.0 / Math.sqrt(2.0));

        int layers = config.numberOfLayers();
        this.pleGateF16 = primary != null ? primary.pleGateF16 : new HalfFloatArray[layers];
        this.pleProjF16 = primary != null ? primary.pleProjF16 : new HalfFloatArray[layers];
        for (int l = firstLayer; ple && primary == null && l < endLayer; l++) {
            int pleElements = dim * nEmbdPerLayer;
            pleGateF16[l] =
                    narrowToF16(weights.perLayerInpGate[l], pleElements, "blk." + l + ".inp_gate");
            pleProjF16[l] = narrowToF16(weights.perLayerProj[l], pleElements, "blk." + l + ".proj");
        }
        this.pleModelProjF16 =
                !ple
                        ? null
                        : primary != null
                                ? primary.pleModelProjF16
                                : narrowToF16(
                                        weights.perLayerModelProj,
                                        perLayerTotal * dim,
                                        "per_layer_model_proj");

        this.regions = new LayerRegions[config.numberOfLayers()];
        List<Region> all = new ArrayList<>();
        this.pleModel =
                ple && firstLayer == 0
                        ? region(
                                0,
                                "per-layer model projection",
                                pleMatMul(PLE_MODEL_PROJ, "x16", "pleAll", perLayerTotal, dim))
                        : null;
        if (pleModel != null) {
            all.add(pleModel);
        }
        for (int l = firstLayer; l < endLayer; l++) {
            regions[l] = layerRegions(l);
            all.addAll(regions[l].all());
        }
        this.plan =
                WorkPlan.of(
                        primary != null ? primary.plan : null,
                        all,
                        List.of(new CublasLayerProjections(this), new JitLayerProjections(this)),
                        Target.of(state.executionPolicy()),
                        context,
                        state.workspace.prepacking);
        this.nativeProjections = plan.runs(regions[firstLayer].qkv(), "cuBLAS");
        this.mlx = mlxPrefill(state.executionPolicy(), weights.dataType(), config).orElse(null);
        if (mlx != null) {
            buildMlxProjections(primary);
        }
        boolean ownOperands = mlx != null && family.isNarrow();
        this.xbFP16 =
                ownOperands
                        ? family.own(new HalfFloatArray(paddedBatch * dim))
                        : state.workspace.wrapXbFP16Batch;
        this.normedFFNFP16 =
                ownOperands
                        ? family.own(new HalfFloatArray(paddedBatch * dim))
                        : state.workspace.normedXFFNFP16;

        this.gemmAttention = fp16KeyValue && TensorCoreSupport.isTensorCoreCapableBackend();
        if (gemmAttention && primary != null) {
            // The primary's arrays and its heads per pass, which fit fewer rows.
            paddedPositions = primary.paddedPositions;
            headsPerPass = primary.headsPerPass;
            queriesF16 = primary.queriesF16;
            keysF16 = primary.keysF16;
            valuesTF16 = primary.valuesTF16;
            scores = primary.scores;
            probs = primary.probs;
            attnF32 = primary.attnF32;
        } else if (gemmAttention) {
            paddedPositions = (config.contextLength() + 127) / 128 * 128;
            headsPerPass = headsPerPass(nHead, paddedBatch, paddedPositions);
            int qWidth = nHead * config.maxHeadDim();
            queriesF16 = TornadoWorkspaces.halfFloats(paddedBatch * qWidth);
            keysF16 = TornadoWorkspaces.halfFloats(config.maxKeyValueDim() * paddedPositions);
            valuesTF16 = TornadoWorkspaces.halfFloats(config.maxKeyValueDim() * paddedPositions);
            scores = TornadoWorkspaces.floats(paddedBatch * headsPerPass * paddedPositions);
            probs = TornadoWorkspaces.halfFloats(paddedBatch * headsPerPass * paddedPositions);
            attnF32 = TornadoWorkspaces.floats(paddedBatch * qWidth);
        }
        if (!gemmAttention && anyMetalGemmAttention()) {
            if (primary != null) {
                paddedPositions = primary.paddedPositions;
                queriesF16 = primary.queriesF16;
                keysF16 = primary.keysF16;
                valuesTF16 = primary.valuesTF16;
                scores = primary.scores;
                probs = primary.probs;
                attnF32 = primary.attnF32;
            } else {
                // One query head a pass: its scores against every position are 32 MB at 16K.
                paddedPositions = (config.contextLength() + 127) / 128 * 128;
                int qWidth = nHead * config.maxHeadDim();
                queriesF16 = TornadoWorkspaces.halfFloats(paddedBatch * qWidth);
                keysF16 = TornadoWorkspaces.halfFloats(config.maxKeyValueDim() * paddedPositions);
                valuesTF16 =
                        TornadoWorkspaces.halfFloats(config.maxKeyValueDim() * paddedPositions);
                scores = TornadoWorkspaces.floats(paddedBatch * paddedPositions);
                probs = TornadoWorkspaces.halfFloats(paddedBatch * paddedPositions);
                attnF32 = TornadoWorkspaces.floats(paddedBatch * qWidth);
            }
        }
        this.int8Qkv = new boolean[layers];
        this.int8Wo = new boolean[layers];
        this.int8GateUp = new boolean[layers];
        this.int8Down = new boolean[layers];
        for (int l = firstLayer; l < endLayer; l++) {
            int8Qkv[l] =
                    config.hasOwnKv(l)
                            ? int8(weights.wqLayered[l], weights.wkLayered[l], valueWeights(l))
                            : int8(weights.wqLayered[l]);
            int8Wo[l] = int8(weights.woLayered[l]);
            int8GateUp[l] = int8(weights.w1Layered[l], weights.w3Layered[l]);
            int8Down[l] = int8(weights.w2Layered[l]);
        }

        List<ImmutableTaskGraph> graphs = new ArrayList<>(endLayer - firstLayer);
        for (int l = firstLayer; l < endLayer; l++) {
            graphs.add(createBatchPrefillLayerTaskGraph(l).snapshot());
        }
        this.layerITGs = List.copyOf(graphs);
    }

    /**
     * Whether these projections take the int8 GEMM: each Q8_0 or Q4_0, JIT kernels, tensor cores.
     */
    private boolean int8(TornadoTensor... tensors) {
        for (TornadoTensor t : tensors) {
            if (t.dataType() != DataType.Q8_0 && t.dataType() != DataType.Q4_0) {
                return false;
            }
        }
        return !nativeProjections
                && mlx == null
                && TensorCoreSupport.isTensorCoreCapableBackend()
                && !PrefillFragments.enabled();
    }

    // @formatter:off
    /**
     * {@code c[m][n] = a[m][k] . b[n][k]ᵀ} for a plain FP16 weight: on matrix fragments where the
     * process runs them ({@link PrefillFragments}) and the shape tiles, otherwise the {@code mma}
     * kernel. Both take the same grid. On HIP the int8 GEMM is not taken
     * ({@link #int8}), so every Q8_0 projection is decoded to FP16 and arrives here.
     */
    // @formatter:on
    private void plainGemm(
            TaskGraph layer,
            String task,
            HalfFloatArray a,
            HalfFloatArray b,
            FloatArray c,
            int m,
            int n,
            int k) {
        if (PrefillFragments.enabled() && m % 128 == 0 && n % 128 == 0 && k % 32 == 0) {
            layer.task(task, FragmentGemmKernels::gemm, context, a, b, c, m, n, k, 1, n, 0);
        } else {
            layer.task(task, TransformerBatchPrefillKernels::gemmMMA, context, a, b, c, m, n, k);
        }
    }

    /**
     * The split-K form of {@link #plainGemm}: {@code slices} partial products, {@code m} rows
     * apart, for {@link Gemma4BatchPrefillKernels#splitKReduce}. Same grid either way.
     */
    private void splitGemm(
            TaskGraph layer,
            String task,
            HalfFloatArray a,
            HalfFloatArray b,
            FloatArray partial,
            int m,
            int n,
            int k,
            int slices) {
        if (PrefillFragments.enabled()
                && m % 128 == 0
                && n % 128 == 0
                && k % (32 * slices) == 0) {
            layer.task(
                    task, FragmentGemmKernels::gemm, context, a, b, partial, m, n, k, slices, n, 0);
        } else {
            layer.task(
                    task,
                    Gemma4BatchPrefillKernels::gemmMMASplitK,
                    context,
                    a,
                    b,
                    partial,
                    m,
                    n,
                    k,
                    slices);
        }
    }

    // @formatter:off
    /**
     * Whether layer {@code l}'s prefill attention runs on Metal as matrix products: a global layer
     * over the FP16 cache, where the SIMD-group kernels run. Off unless {@code
     * -Djitllm.gemma4.gemmGlobalAttention=true}: an experiment against the streaming kernel ({@code
     * batchedSlidingWindowAttentionKVFP16Head512}).
     */
    // @formatter:on
    private boolean metalGemmAttention(int l) {
        return simdgroup
                && fp16KeyValue
                && !gemmAttention
                && !config.isSwa(l)
                && config.headDim(l) % 64 == 0
                && "true".equals(System.getProperty("jitllm.gemma4.gemmGlobalAttention"));
    }

    private boolean anyMetalGemmAttention() {
        for (int l = firstLayer; l < endLayer; l++) {
            if (metalGemmAttention(l)) {
                return true;
            }
        }
        return false;
    }

    /** The first layer of this stack whose attention is {@link #metalGemmAttention}. */
    private int firstMetalGemmAttention() {
        for (int l = firstLayer; l < endLayer; l++) {
            if (metalGemmAttention(l)) {
                return l;
            }
        }
        return -1;
    }

    /**
     * Declares the buffers of {@link #metalGemmAttention}: uploaded by the first layer using them.
     */
    private void declareMetalGemmAttention(TaskGraph layer, int l) {
        Object[] buffers = {queriesF16, keysF16, valuesTF16, scores, probs, attnF32};
        int first = firstMetalGemmAttention();
        if (first == l) {
            layer.transferToDevice(DataTransferMode.FIRST_EXECUTION, buffers);
        } else {
            layer.consumeFromDevice(family.batchPrefillLayer(first), buffers);
        }
    }

    // @formatter:off
    /**
     * The chunk's global attention as matrix products on Metal: the layer's cache rows so far
     * gathered per key/value head (values transposed), the queries in FP16, then for each query
     * head its scores against every position so far, the causal softmax (this family's attention
     * scale is one) and the probabilities against the values; the output in FP16 for the output
     * projection. Both products stop where the prompt has reached.
     */
    // @formatter:on
    private void metalGemmAttention(
            TaskGraph layer,
            int hd,
            int kvMul,
            int qDim,
            int kvDim,
            int stride,
            int cacheBaseOffset,
            int window,
            HalfFloatArray attnOut) {
        var ws = state.workspace;
        int npad = paddedPositions;
        int rowTiles = (paddedBatch + 63) / 64;
        int threads = MetalGemmAttentionKernels.THREADS;
        String graph = layer.getTaskGraphName() + ".";
        layer.task(
                "attn_gather",
                TensorCoreAttentionKernels::gatherKeyValues,
                context,
                ws.batchStartPosHolder,
                ws.wrapKeyCacheFP16,
                ws.wrapValueCacheFP16,
                keysF16,
                valuesTF16,
                cacheBaseOffset,
                kvDim,
                hd,
                npad);
        projectionGrids.put(graph + "attn_gather", elementwise(npad * kvDim, 256));
        layer.task(
                "attn_q16",
                TensorCoreAttentionKernels::queriesToHalf,
                context,
                ws.qkvResultBatch,
                queriesF16,
                qDim,
                stride,
                paddedBatch * qDim);
        projectionGrids.put(graph + "attn_q16", elementwise(paddedBatch * qDim, 256));
        for (int h = 0; h < nHead; h++) {
            int g = h / kvMul;
            layer.task(
                    "attn_scores_" + h,
                    MetalGemmAttentionKernels::gemmHalfFP16Spanned,
                    context,
                    ws.batchStartPosHolder,
                    queriesF16,
                    scores,
                    keysF16,
                    hd,
                    npad,
                    paddedBatch,
                    npad,
                    0,
                    qDim,
                    h * hd,
                    hd,
                    g * npad * hd,
                    1,
                    0);
            projectionGrids.put(
                    graph + "attn_scores_" + h,
                    WorkerGridFactory.genericWorker((npad / 64) * rowTiles * threads, threads));
            layer.task(
                    "attn_softmax_" + h,
                    TensorCoreAttentionKernels::windowedSoftmax,
                    context,
                    ws.batchStartPosHolder,
                    scores,
                    probs,
                    1,
                    npad,
                    1.0f,
                    window);
            WorkerGrid1D softmax =
                    new WorkerGrid1D(paddedBatch * TensorCoreAttentionKernels.SOFTMAX_LANES);
            softmax.setLocalWork(TensorCoreAttentionKernels.SOFTMAX_LANES, 1, 1);
            projectionGrids.put(graph + "attn_softmax_" + h, softmax);
            layer.task(
                    "attn_values_" + h,
                    MetalGemmAttentionKernels::gemmHalfFP16Spanned,
                    context,
                    ws.batchStartPosHolder,
                    probs,
                    attnF32,
                    valuesTF16,
                    npad,
                    hd,
                    paddedBatch,
                    qDim,
                    h * hd,
                    npad,
                    0,
                    npad,
                    g * hd * npad,
                    0,
                    1);
            projectionGrids.put(
                    graph + "attn_values_" + h,
                    WorkerGridFactory.genericWorker((hd / 64) * rowTiles * threads, threads));
        }
        layer.task(
                "attn_out16",
                MlxPrefillKernels::toHalf,
                context,
                attnF32,
                attnOut,
                paddedBatch * qDim);
        projectionGrids.put(graph + "attn_out16", elementwise(paddedBatch * qDim, 256));
    }

    /** The most query heads per attention pass whose scores fit in 64 MB, a divisor of all. */
    private static int headsPerPass(int heads, int rows, int positions) {
        long budget = 64L << 20;
        for (int h = heads; h >= 1; h--) {
            if (heads % h == 0 && (long) rows * h * positions * 4 <= budget) {
                return h;
            }
        }
        return 1;
    }

    // @formatter:off
    /**
     * The chunk's attention as FP16 tensor-core GEMMs: the layer's cache rows up to the chunk's
     * last position gathered per key/value head, the queries in FP16, then per pass of {@link
     * #headsPerPass} query heads the scores (each head against its key/value head), the causal
     * sliding-window softmax (this family's attention scale is one), and the weighted values; the
     * output in FP16 for the output projection.
     */
    // @formatter:on
    private void gemmAttention(
            TaskGraph layer,
            int hd,
            int kvMul,
            int qDim,
            int kvDim,
            int stride,
            int cacheBaseOffset,
            int window) {
        var ws = state.workspace;
        int npad = paddedPositions;
        String graph = layer.getTaskGraphName() + ".";
        layer.task(
                "attn_gather",
                TensorCoreAttentionKernels::gatherKeyValues,
                context,
                ws.batchStartPosHolder,
                ws.wrapKeyCacheFP16,
                ws.wrapValueCacheFP16,
                keysF16,
                valuesTF16,
                cacheBaseOffset,
                kvDim,
                hd,
                npad);
        int8Grids.put(graph + "attn_gather", elementwise(npad * kvDim, 256));
        layer.task(
                "attn_q16",
                TensorCoreAttentionKernels::queriesToHalf,
                context,
                ws.qkvResultBatch,
                queriesF16,
                qDim,
                stride,
                paddedBatch * qDim);
        int8Grids.put(graph + "attn_q16", elementwise(paddedBatch * qDim, 256));
        // Fragment tiles have no tail: the scores step through hd 32 at a time, the values write hd
        // in whole 128-column tiles. Other head sizes stay on the MMA kernels.
        boolean fragmentScores = PrefillFragments.enabled() && hd % 32 == 0;
        boolean fragmentValues = PrefillFragments.enabled() && hd % 128 == 0;
        int hp = headsPerPass;
        for (int pass = 0; pass * hp < nHead; pass++) {
            int z0 = pass * hp;
            String sTask = "attn_scores_" + pass;
            layer.task(
                    sTask,
                    fragmentScores
                            ? FragmentGemmKernels::gemmStrided
                            : BatchMmaKernels::gemmMMAStrided,
                    context,
                    queriesF16,
                    keysF16,
                    scores,
                    paddedBatch,
                    npad,
                    hd,
                    qDim,
                    hd,
                    hp * npad,
                    hd,
                    npad * hd,
                    npad,
                    ws.batchStartPosHolder,
                    1,
                    0,
                    z0,
                    z0,
                    kvMul,
                    0);
            int8Grids.put(graph + sTask, mma3(paddedBatch, npad, hp));
            String pTask = "attn_softmax_" + pass;
            layer.task(
                    pTask,
                    TensorCoreAttentionKernels::windowedSoftmax,
                    context,
                    ws.batchStartPosHolder,
                    scores,
                    probs,
                    hp,
                    npad,
                    1.0f,
                    window);
            WorkerGrid1D softmax =
                    new WorkerGrid1D(paddedBatch * hp * TensorCoreAttentionKernels.SOFTMAX_LANES);
            softmax.setLocalWork(TensorCoreAttentionKernels.SOFTMAX_LANES, 1, 1);
            int8Grids.put(graph + pTask, softmax);
            String aTask = "attn_values_" + pass;
            layer.task(
                    aTask,
                    fragmentValues
                            ? FragmentGemmKernels::gemmStrided
                            : BatchMmaKernels::gemmMMAStrided,
                    context,
                    probs,
                    valuesTF16,
                    attnF32,
                    paddedBatch,
                    hd,
                    npad,
                    hp * npad,
                    npad,
                    qDim,
                    npad,
                    hd * npad,
                    hd,
                    ws.batchStartPosHolder,
                    0,
                    1,
                    0,
                    z0,
                    kvMul,
                    z0);
            int8Grids.put(graph + aTask, mma3(paddedBatch, hd, hp));
        }
        layer.task(
                "attn_out16",
                BatchMmaKernels::toHalf,
                context,
                attnF32,
                ws.attnOutFP16,
                paddedBatch * qDim);
        int8Grids.put(graph + "attn_out16", elementwise(paddedBatch * qDim, 256));
    }

    private static WorkerGrid mma3(int m, int n, int batches) {
        WorkerGrid3D grid = new WorkerGrid3D((m / 128) * 256, n / 128, batches);
        grid.setLocalWork(256, 1, 1);
        return grid;
    }

    /**
     * Quantizes {@code k}-wide FP16 rows of the padded chunk to int8 blocks for the GEMMs after.
     */
    private void int8Quantize(TaskGraph layer, String task, HalfFloatArray x, int k) {
        int total = paddedBatch * k;
        layer.task(
                task,
                Int8GemmKernels::quantizeActivationsQ8WarpFP16,
                context,
                x,
                state.workspace.wrapQ8ActBatch,
                state.workspace.wrapQ8ActScales,
                total);
        WorkerGrid1D g = new WorkerGrid1D(total);
        g.setLocalWork(256, 1, 1);
        int8Grids.put(layer.getTaskGraphName() + "." + task, g);
    }

    // @formatter:off
    /**
     * {@code out[r * ldo + colOffset + c] = x8[r] . w[c]} over the quantized chunk, for {@code n}
     * outputs over {@code k} inputs. With {@code split} the GEMM may cut K into parts, so its tiles
     * fill the device, and a pass adds the parts into a plain {@code out}.
     */
    // @formatter:on
    private void int8Gemm(
            TaskGraph layer,
            String task,
            TornadoTensor w,
            FloatArray out,
            int n,
            int k,
            int ldo,
            int colOffset,
            boolean split) {
        int splits = split ? gemmSplits(n, k) : 1;
        FloatArray partial = splits > 1 ? state.workspace.splitKPartialBatch : out;
        String graph = layer.getTaskGraphName() + ".";
        layer.task(
                task,
                state.workspace.prepacking.prepackedQ4(w)
                        ? Int8GemmKernels::gemmInt8Q4_0Packed
                        : w.dataType() == DataType.Q4_0
                                ? Int8GemmKernels::gemmInt8Q4_0
                                : Int8GemmKernels::gemmInt8Q8_0,
                context,
                state.workspace.wrapQ8ActBatch,
                state.workspace.wrapQ8ActScales,
                w.asByteArray(),
                out,
                out,
                paddedBatch,
                n,
                k,
                Int8GemmKernels.EPILOGUE_STORE,
                partial,
                splits,
                state.workspace.batchStartPosHolder,
                ldo,
                colOffset);
        WorkerGrid2D g =
                new WorkerGrid2D(
                        (paddedBatch / Int8GemmKernels.I8_BM) * Int8GemmKernels.Q8_GEMM_THREADS,
                        n / Int8GemmKernels.I8_BN * splits);
        g.setLocalWork(Int8GemmKernels.Q8_GEMM_THREADS, 1, 1);
        int8Grids.put(graph + task, g);
        if (splits > 1) {
            int total = paddedBatch * n;
            layer.task(
                    task + "_reduce",
                    Int8GemmKernels::reduceSplitsQ8_0,
                    context,
                    state.workspace.splitKPartialBatch,
                    out,
                    total,
                    splits,
                    Int8GemmKernels.EPILOGUE_STORE,
                    state.workspace.batchStartPosHolder,
                    n);
            int8Grids.put(graph + task + "_reduce", elementwise(total, 256));
        }
    }

    /** The streaming multiprocessors of the device this plan is built for; 0 when unknown. */
    private static int smCount() {
        return TornadoDevices.target().computeUnits();
    }

    // @formatter:off
    /**
     * How many parts an int8 GEMM of {@code outputs} over {@code k} cuts K into: the count with the
     * fewest (waves x rounds) on this device, a block to a multiprocessor, taken only where it
     * saves a tenth, and no more than the partial-sum buffer holds.
     */
    // @formatter:on
    private int gemmSplits(int outputs, int k) {
        int sms = smCount();
        if (sms <= 0) {
            return 1;
        }
        int tiles = (paddedBatch / Int8GemmKernels.I8_BM) * (outputs / Int8GemmKernels.I8_BN);
        int rounds = k / Int8GemmKernels.I8_BK;
        long unsplit = (long) ((tiles + sms - 1) / sms) * rounds;
        int best = 1;
        long bestCost = unsplit;
        for (int splits = 2; splits <= SPLIT_K_SLICES && splits <= rounds; splits++) {
            long waves = ((long) tiles * splits + sms - 1) / sms;
            long cost = waves * ((rounds + splits - 1) / splits);
            if (cost < bestCost) {
                best = splits;
                bestCost = cost;
            }
        }
        return bestCost * 10 <= unsplit * 9 ? best : 1;
    }

    // @formatter:off
    /**
     * The value projection of a layer. A layer without one takes its value from the raw key, so
     * projecting the key a second time into the value's slot gives the packed {@code [q|k|v]} row
     * the head norms and the cache writes already read.
     */
    // @formatter:on
    private TornadoTensor valueWeights(int l) {
        return weights.wvLayered[l] != null ? weights.wvLayered[l] : weights.wkLayered[l];
    }

    // @formatter:off
    /**
     * The B operand of a tensor-core GEMM in FP16, from whatever the file holds.
     *
     * <p>Refused by name rather than by a fallthrough: reading a Q8_0 block layout as FP16 halves
     * is a plausible-looking activation and wrong output, and a quantization this method does not
     * know is a missing case and not a reason to guess.
     */
    // @formatter:on
    private static HalfFloatArray narrowToF16(TornadoTensor t, int elements, String name) {
        HalfFloatArray out = new HalfFloatArray(elements);
        switch (t.dataType()) {
            case F16 ->
                    // One bulk copy: an element loop costs a MemorySegment access per weight, which
                    // some native-image builds run through a method handle.
                    MemorySegment.copy(
                            t.asHalfFloatArray().getSegment(),
                            0,
                            out.getSegment(),
                            0,
                            (long) elements * Short.BYTES);
            case F32 -> {
                // In chunks through heap arrays, for the same reason; Float.floatToFloat16 is the
                // conversion HalfFloat(float) uses, so the result is bit-identical.
                MemorySegment src = t.asFloatArray().getSegment();
                MemorySegment dst = out.getSegment();
                int chunk = Math.min(elements, 1 << 16);
                float[] floats = new float[chunk];
                short[] halves = new short[chunk];
                for (int start = 0; start < elements; start += chunk) {
                    int n = Math.min(chunk, elements - start);
                    MemorySegment.copy(
                            src, ValueLayout.JAVA_FLOAT, (long) start * Float.BYTES, floats, 0, n);
                    for (int i = 0; i < n; i++) {
                        halves[i] = Float.floatToFloat16(floats[i]);
                    }
                    MemorySegment.copy(
                            halves, 0, dst, ValueLayout.JAVA_SHORT, (long) start * Short.BYTES, n);
                }
            }
            default ->
                    throw new UnsupportedOperationException(
                            "gemma4 batched prefill has no tensor-core operand for "
                                    + t.dataType()
                                    + " ("
                                    + name
                                    + "); the per-layer-embedding projections must be F32 or F16");
        }
        return out;
    }

    // @formatter:off
    /**
     * Refuses a projection this plan has no decoder for, by name.
     *
     * <p>Six block layouts reach the trunk: 34 bytes to thirty-two weights for Q8_0, 18 for Q4_0,
     * 20 for Q4_1 ({@code ffn_down} on blocks 0-3 of the Q4_0 file), and 144, 176 and 210 bytes to
     * 256 for Q4_K, Q5_K and Q6_K, which a K-quant file kept as it is mixes per tensor. Reading one
     * as another is a plausible-looking activation and wrong output, so an unknown representation
     * is a missing case and not something to guess at.
     */
    // @formatter:on
    private static void requireDecodable(TornadoTensor t, String name) {
        DataType type = t.dataType();
        if (type != DataType.Q8_0
                && type != DataType.Q4_0
                && type != DataType.Q4_1
                && type != DataType.Q4_K
                && type != DataType.Q5_K
                && type != DataType.Q6_K
                && type != DataType.F16) {
            throw new UnsupportedOperationException(
                    "gemma4 batched prefill has no decoder for "
                            + type
                            + " ("
                            + name
                            + "); the trunk must be Q8_0, Q4_0, Q4_1, Q4_K, Q5_K, Q6_K or F16");
        }
    }

    /** Whether every one of these is Q8_0, which is what the direct Q8_0 GEMMs require. */
    private static boolean allQ8(TornadoTensor... tensors) {
        for (TornadoTensor t : tensors) {
            if (t.dataType() != DataType.Q8_0) {
                return false;
            }
        }
        return true;
    }

    /**
     * Records {@code grid} as the worker grid of the projection task {@code task} in {@code layer}.
     */
    private void projectionGrid(TaskGraph layer, String task, WorkerGrid grid) {
        projectionGrids.put(layer.getTaskGraphName() + "." + task, grid);
    }

    /**
     * Whether each Q8_0 projection decoded for the fragment GEMMs keeps its own FP16 copy, decoded
     * on the first chunk only, rather than decoding into the shared scratch every chunk: on HIP with
     * matrix fragments, as the residency resolves ({@link FP16Projections#resident}). The narrow
     * family, which may allocate only its twin's arrays, keeps the scratch.
     */
    private boolean residentDecodes() {
        return PrefillFragments.enabled()
                && !family.isNarrow()
                && FP16Projections.resident(state.executionPolicy(), config.projectionWeights());
    }

    /** The resident copy the decodes of the current GEMM write, or null for the shared scratch. */
    private HalfFloatArray decodeCopy;

    /** That copy's decoded flag. */
    private IntArray decodeFlag;

    private int decodeMarkCount;

    /**
     * Starts the decodes of one GEMM's weight of {@code elements} halves: into a resident copy of
     * its own when the residency allows, otherwise into the shared scratch. A weight that is not
     * all Q8_0 decodes into the scratch, as before.
     */
    private void beginDecode(TaskGraph layer, long elements, TornadoTensor... decoded) {
        decodeCopy = null;
        decodeFlag = null;
        if (residentDecodes() && allQ8(decoded)) {
            decodeCopy = new HalfFloatArray(Math.toIntExact(elements));
            decodeFlag = new IntArray(1);
            layer.transferToDevice(DataTransferMode.FIRST_EXECUTION, decodeCopy, decodeFlag);
        }
    }

    /**
     * The weight operand of the GEMM after {@link #beginDecode}: the resident copy, whose decoded
     * flag is set after the decodes, or the shared scratch.
     */
    private HalfFloatArray decodeTarget(TaskGraph layer) {
        if (decodeCopy == null) {
            return state.workspace.contiguousF16WeightsScratch;
        }
        HalfFloatArray copy = decodeCopy;
        String mark = "decoded" + decodeMarkCount++;
        projectionGrid(layer, mark, elementwise(1, 1));
        layer.task(mark, TransformerBatchPrefillKernels::markDecoded, context, decodeFlag, 0);
        decodeCopy = null;
        decodeFlag = null;
        return copy;
    }

    // @formatter:off
    /**
     * Decodes one projection into the shared FP16 scratch, choosing the decoder from the tensor's
     * own representation rather than from the model's.
     */
    // @formatter:on
    private void addDequant(TaskGraph layer, String taskName, TornadoTensor w, int destOffset) {
        if (state.workspace.prepacking.prepackedQ4(w)) {
            // A prepacked weight has only the int8 GEMM (-Djitllm.gemma4.noInt8Prefill and native
            // projections are not open to it).
            throw WeightPrepacking.noPrepackedKernel(
                    "gemma4 batch-prefill task '" + taskName + "'");
        }
        if (decodeCopy != null && w.dataType() == DataType.Q8_0) {
            int n = Math.toIntExact(w.shape().elementCount());
            projectionGrid(
                    layer,
                    taskName,
                    elementwise(
                            Math.min(n, TransformerBatchPrefillKernels.DECODE_ONCE_LANES), 256));
            layer.task(
                    taskName,
                    TransformerBatchPrefillKernels::dequantizeQ8_0ToFP16Once,
                    context,
                    w.asByteArray(),
                    decodeCopy,
                    destOffset,
                    n,
                    decodeFlag,
                    0);
            return;
        }
        // A lane per weight.
        projectionGrid(
                layer, taskName, elementwise(Math.toIntExact(w.shape().elementCount()), 256));
        switch (w.dataType()) {
            case Q8_0 ->
                    layer.task(
                            taskName,
                            Gemma4BatchPrefillKernels::dequantizeQ8ToFP16,
                            context,
                            w.asByteArray(),
                            state.workspace.contiguousF16WeightsScratch,
                            destOffset);
            case Q4_0 ->
                    layer.task(
                            taskName,
                            Gemma4BatchPrefillKernels::dequantizeQ4_0ToFP16,
                            context,
                            w.asByteArray(),
                            state.workspace.contiguousF16WeightsScratch,
                            destOffset);
            case Q4_1 ->
                    layer.task(
                            taskName,
                            Gemma4BatchPrefillKernels::dequantizeQ4_1ToFP16,
                            context,
                            w.asByteArray(),
                            state.workspace.contiguousF16WeightsScratch,
                            destOffset);
            case Q4_K, Q5_K, Q6_K ->
                    layer.task(
                            taskName,
                            switch (w.dataType()) {
                                case Q4_K -> TransformerComputeKernelsQ4_K::dequantizeQ4_KToFP16;
                                case Q5_K -> TransformerComputeKernelsQ5_K::dequantizeQ5_KToFP16;
                                default -> TransformerComputeKernelsQ6_K::dequantizeQ6_KToFP16;
                            },
                            context,
                            w.asByteArray(),
                            state.workspace.contiguousF16WeightsScratch,
                            destOffset,
                            // Elements: 256 to a super-block of 144, 176 or 210 bytes.
                            w.asByteArray().getSize()
                                    / switch (w.dataType()) {
                                        case Q4_K -> 144;
                                        case Q5_K -> 176;
                                        default -> 210;
                                    }
                                    * 256);
            case F16 ->
                    layer.task(
                            taskName,
                            Gemma4BatchPrefillKernels::copyF16,
                            context,
                            w.asHalfFloatArray(),
                            state.workspace.contiguousF16WeightsScratch,
                            destOffset,
                            w.asHalfFloatArray().getSize());
            default ->
                    throw new UnsupportedOperationException(
                            "gemma4 batched prefill has no decoder for " + w.dataType());
        }
    }

    // @formatter:off
    /**
     * Whether a layer's prefill attention runs on the tensor cores: over the FP16 cache, on a
     * tensor-core device, for heads a whole number of 256-wide halves wide.
     */
    // @formatter:on
    private boolean tensorCoreAttention(int layerIndex) {
        if (simdgroupAttention(layerIndex)) {
            return false;
        }
        return fp16KeyValue
                && config.headDim(layerIndex) % Gemma4AttentionKernels.TC_HEAD == 0
                && TensorCoreSupport.isTensorCoreCapableBackend();
    }

    // ── MLX projections ──────────────────────────────────────────────────────

    /**
     * The MLX prefill a session running {@code policy} builds over this model, or empty when its
     * batched prefill keeps the Metal kernels. The one answer the prefill layers, the decode layers
     * that bind their weights and the memory preflight all read.
     */
    public static Optional<MlxPrefill> mlxPrefill(
            ExecutionPolicy policy, DataType weights, Gemma4Configuration config) {
        return MlxPrefill.resolve(policy, weights, config);
    }

    /**
     * What the MLX projections allocate besides the model's own weights: the projections in MLX's
     * form (resident FP16 copies, or the affine repack), and the FP16 operands and products of
     * {@code paddedBatch} rows, one per distinct width, with the row factors.
     */
    public static BatchPrefillWorkspace mlxWorkspace(
            DataType weights, Gemma4Configuration config, int batchSize) {
        long rows = (batchSize + 127) & ~127;
        java.util.Set<Integer> qkv = new java.util.HashSet<>();
        java.util.Set<Integer> attn = new java.util.HashSet<>();
        java.util.Set<Integer> ffn = new java.util.HashSet<>();
        for (int l = 0; l < config.numberOfLayers(); l++) {
            int qDim = config.numberOfHeads() * config.headDim(l);
            qkv.add(config.hasOwnKv(l) ? qDim + 2 * config.keyValueDim(l) : qDim);
            attn.add(qDim);
            ffn.add(config.feedForwardLength(l));
        }
        long widths = config.dim();
        for (int w : qkv) {
            widths += w;
        }
        for (int w : attn) {
            widths += w;
        }
        for (int w : ffn) {
            widths += 3L * w;
        }
        long staging = Short.BYTES * rows * widths + Float.BYTES * rows;
        long projections = config.projectionWeights();
        return new BatchPrefillWorkspace(
                projections,
                staging + FP16Projections.residentBytes(projections),
                staging + MlxPrefill.affineBytes(weights, projections));
    }

    /** Each layer's projections in MLX's form, and the FP16 buffers the GEMMs share. */
    private void buildMlxProjections(Gemma4BatchPrefillLayers primary) {
        int layers = config.numberOfLayers();
        // The narrow family takes the primary's copies, already made.
        mlxQkv = primary != null ? primary.mlxQkv : new MlxPrefillProjections.Matrix[layers];
        mlxWo = primary != null ? primary.mlxWo : new MlxPrefillProjections.Matrix[layers];
        mlxGateUp = primary != null ? primary.mlxGateUp : new MlxPrefillProjections.Matrix[layers];
        mlxDown = primary != null ? primary.mlxDown : new MlxPrefillProjections.Matrix[layers];
        MlxPrefill.Projections form = mlx.projections();
        for (int l = firstLayer; primary == null && l < endLayer; l++) {
            TornadoTensor[] qkv =
                    config.hasOwnKv(l)
                            ? new TornadoTensor[] {
                                weights.wqLayered[l], weights.wkLayered[l], valueWeights(l)
                            }
                            : new TornadoTensor[] {weights.wqLayered[l]};
            String name = "blk." + l;
            // MLX reads its own form of every projection, so the decode graphs upload them.
            for (TornadoTensor t : qkv) {
                state.workspace.weightBindings.recordReplaced(t);
            }
            for (TornadoTensor t :
                    new TornadoTensor[] {
                        weights.woLayered[l],
                        weights.w1Layered[l],
                        weights.w3Layered[l],
                        weights.w2Layered[l]
                    }) {
                state.workspace.weightBindings.recordReplaced(t);
            }
            mlxQkv[l] = MlxPrefillProjections.matrix(form, requireMlx(name + ".attn_qkv", qkv));
            mlxWo[l] =
                    MlxPrefillProjections.matrix(
                            form, requireMlx(name + ".attn_output", weights.woLayered[l]));
            mlxGateUp[l] =
                    MlxPrefillProjections.matrix(
                            form,
                            requireMlx(
                                    name + ".ffn_gate_up",
                                    weights.w1Layered[l],
                                    weights.w3Layered[l]));
            mlxDown[l] =
                    MlxPrefillProjections.matrix(
                            form, requireMlx(name + ".ffn_down", weights.w2Layered[l]));
        }
        // MLX takes an array as exactly the matrix the dimensions describe, so these are each
        // family's own, paddedBatch rows long.
        mlxOutHalf = family.own(new HalfFloatArray(paddedBatch * dim));
        mlxDownRowScale = family.own(new FloatArray(paddedBatch));
        for (int l = firstLayer; l < endLayer; l++) {
            int qDim = nHead * config.headDim(l);
            int ffnLen = config.feedForwardLength(l);
            for (Object buffer :
                    new Object[] {
                        mlxBuffer(mlxQkvOut, qkvStride(l)),
                        mlxBuffer(mlxAttnIn, qDim),
                        mlxBuffer(mlxGateUpOut, 2 * ffnLen),
                        mlxBuffer(mlxHbIn, ffnLen),
                        mlxOutHalf,
                        mlxDownRowScale
                    }) {
                mlxFirstUser.putIfAbsent(buffer, l);
            }
        }
    }

    /** The buffer of {@code paddedBatch} rows of {@code width} in {@code byWidth}, made once. */
    private HalfFloatArray mlxBuffer(java.util.Map<Integer, HalfFloatArray> byWidth, int width) {
        return byWidth.computeIfAbsent(width, w -> family.own(new HalfFloatArray(paddedBatch * w)));
    }

    /**
     * Refuses, by name, a projection the MLX prefill was not resolved for: another type, or a
     * prepacked weight. Never handed back to the Metal kernels, so the decode layers that ask the
     * same {@link #mlxPrefill} which weights these graphs bind are always right.
     */
    private TornadoTensor[] requireMlx(String name, TornadoTensor... tensors) {
        for (TornadoTensor t : tensors) {
            if (state.workspace.prepacking.prepacked(t)) {
                throw WeightPrepacking.noPrepackedKernel(
                        "The gemma4 MLX batched prefill (" + name + ")");
            }
            if (t.dataType() != mlx.weights()) {
                throw new IllegalStateException(
                        "the gemma4 MLX batched prefill was resolved for "
                                + mlx.weights()
                                + " weights, but "
                                + name
                                + " is "
                                + t.dataType());
            }
        }
        return tensors;
    }

    /**
     * The GEMM over contiguous query, key and value on MLX into the packed {@code [q|k|v]} rows the
     * head norms and the rotation read, in FP32.
     */
    private void mlxQkvProjection(TaskGraph layer, int layerIndex, int stride) {
        MlxPrefillProjections.gemm(
                layer,
                "qkvProj",
                xbFP16,
                mlxQkv[layerIndex],
                mlxQkvOut.get(stride),
                paddedBatch,
                dim,
                stride);
        layer.task(
                "mlx_qkv_float",
                MlxPrefillKernels::toFloat,
                context,
                mlxQkvOut.get(stride),
                state.workspace.qkvResultBatch,
                batchSize * stride);
    }

    /**
     * Declares the MLX buffers layer {@code l}'s graph uses: uploaded by the first graph that uses
     * each, bound from that graph by every later one. From that graph and not the previous one: a
     * graph that declares an array none of its tasks reads never allocates it.
     */
    private void declareMlxBuffers(TaskGraph layer, int l) {
        int qDim = nHead * config.headDim(l);
        int ffnLen = config.feedForwardLength(l);
        for (Object buffer :
                new Object[] {
                    mlxQkvOut.get(qkvStride(l)),
                    mlxAttnIn.get(qDim),
                    mlxGateUpOut.get(2 * ffnLen),
                    mlxHbIn.get(ffnLen),
                    mlxOutHalf,
                    mlxDownRowScale
                }) {
            int firstUser = mlxFirstUser.get(buffer);
            if (firstUser == l) {
                layer.transferToDevice(DataTransferMode.FIRST_EXECUTION, buffer);
            } else {
                layer.consumeFromDevice(family.batchPrefillLayer(firstUser), buffer);
            }
        }
    }

    /** Layer {@code l}'s projections in MLX's form, which its graph uploads. */
    private Object[] mlxWeights(int l) {
        List<Object> arrays = new ArrayList<>();
        for (MlxPrefillProjections.Matrix m :
                new MlxPrefillProjections.Matrix[] {
                    mlxQkv[l], mlxWo[l], mlxGateUp[l], mlxDown[l]
                }) {
            arrays.addAll(List.of(m.arrays()));
        }
        return arrays.toArray();
    }

    // @formatter:off
    /**
     * {@code out[m][n] = x[m][k] . w[n][k]} as one cuBLAS GEMM: FP16 operands, FP32 accumulation
     * and output. Row-major on both sides, which is {@code out^T = w . x^T} in cuBLAS's
     * column-major terms: the weight transposed, the activation as is.
     */
    // @formatter:on
    private void nativeGemm(
            TaskGraph layer,
            String task,
            HalfFloatArray w,
            HalfFloatArray x,
            FloatArray out,
            int n,
            int k) {
        layer.libraryTask(
                task,
                uk.ac.manchester.tornado.cublas.CuBlas::cublasGemmExFP16FP32,
                1,
                0,
                n,
                paddedBatch,
                k,
                1.0f,
                w,
                k,
                x,
                k,
                0.0f,
                out,
                n);
    }

    // @formatter:off
    /**
     * {@code out[m * ldo + off + r] = x[m] . w[r]} on the Metal SIMD-group GEMMs, the FP16
     * activations read as they are staged: one projection written into its columns of a packed row.
     */
    // @formatter:on
    private void simdgroupGemm(
            TaskGraph layer,
            String task,
            HalfFloatArray x,
            Object w,
            FloatArray out,
            int n,
            int d,
            int ldo,
            int off) {
        simdgroupTasks.put(layer.getTaskGraphName() + "." + task, d);
        if (w instanceof TornadoTensor t) {
            layer.task(
                    task,
                    switch (t.dataType()) {
                        case Q8_0 ->
                                TransformerBatchPrefillSimdgroupKernels::batchedGemmHalfQ8Strided;
                        case Q4_0 ->
                                TransformerBatchPrefillSimdgroupKernels::batchedGemmHalfQ4_0Strided;
                        case Q4_1 ->
                                TransformerBatchPrefillSimdgroupKernels::batchedGemmHalfQ4_1Strided;
                        case Q4_K ->
                                TransformerBatchPrefillSimdgroupKernels::batchedGemmHalfQ4_KStrided;
                        case Q5_K ->
                                TransformerBatchPrefillSimdgroupKernels::batchedGemmHalfQ5_KStrided;
                        case Q6_K ->
                                TransformerBatchPrefillSimdgroupKernels::batchedGemmHalfQ6_KStrided;
                        default ->
                                throw new UnsupportedOperationException(
                                        "gemma4 batched prefill on Metal has no SIMD-group GEMM for "
                                                + t.dataType()
                                                + " projections");
                    },
                    context,
                    x,
                    out,
                    t.asByteArray(),
                    n,
                    d,
                    batchSize,
                    ldo,
                    off);
        } else {
            layer.task(
                    task,
                    TransformerBatchPrefillSimdgroupKernels::batchedGemmHalfFP16Strided,
                    context,
                    x,
                    out,
                    (HalfFloatArray) w,
                    n,
                    d,
                    batchSize,
                    ldo,
                    off);
        }
    }

    // @formatter:off
    /**
     * Whether a layer's prefill attention runs on the Metal SIMD-group kernels: over either cache,
     * for the 256- and 512-wide heads they are written for. On with the SIMD-group projections;
     * {@code -Djitllm.metal.simdgroupAttention=false} keeps the scalar kernel.
     */
    // @formatter:on
    private boolean simdgroupAttention(int layerIndex) {
        int headDim = config.headDim(layerIndex);
        return simdgroup
                && (headDim == 256 || headDim == 512)
                && !"false".equals(System.getProperty("jitllm.metal.simdgroupAttention"));
    }

    /** The key cache in the representation the state allocated. */
    private Object keyCache() {
        return fp16KeyValue ? state.workspace.wrapKeyCacheFP16 : state.workspace.wrapKeyCache;
    }

    /** The value cache in the representation the state allocated. */
    private Object valueCache() {
        return fp16KeyValue ? state.workspace.wrapValueCacheFP16 : state.workspace.wrapValueCache;
    }

    // @formatter:off
    /**
     * This layer's RoPE pair: uploaded by the first layer of its kind, bound from that graph by
     * every later one.
     *
     * <p>From that graph and not the previous one: a graph that declares an array none of its tasks
     * reads never allocates it, and a sliding layer's graph never reads the full-attention pair.
     * Without this every layer graph held its own device copy of its pair.
     */
    // @formatter:on
    private void bindRopeTables(
            TaskGraph layer, boolean isSwa, FloatArray freqCisReal, FloatArray freqCisImag) {
        int firstUser = -1;
        for (int l = firstLayer; l < endLayer; l++) {
            if (config.isSwa(l) == isSwa) {
                firstUser = l;
                break;
            }
        }
        String graphName = layer.getTaskGraphName();
        if (graphName.equals(family.batchPrefillLayer(firstUser))) {
            layer.transferToDevice(DataTransferMode.FIRST_EXECUTION, freqCisReal, freqCisImag);
        } else {
            layer.consumeFromDevice(family.batchPrefillLayer(firstUser), freqCisReal, freqCisImag);
        }
    }

    /** The packed [q|k|v] row stride this layer's projection writes. */
    private int qkvStride(int layerIndex) {
        int headDim = config.headDim(layerIndex);
        int qDim = nHead * headDim;
        return config.hasOwnKv(layerIndex)
                ? qDim + 2 * config.keyValueHeads(layerIndex) * headDim
                : qDim;
    }

    // @formatter:off
    private TaskGraph createBatchPrefillLayerTaskGraph(int layerIndex) {
        String graphName = GraphNames.batchPrefillLayer(layerIndex);
        if (layerIndex == endLayer - 1) {
            lastLayerTaskGraphID = graphName;
        }
        TaskGraph layer = family.taskGraph(graphName);

        final int headDim = config.headDim(layerIndex);
        final boolean isSwa = config.isSwa(layerIndex);
        final boolean hasOwnKv = config.hasOwnKv(layerIndex);
        final int nHeadKv = config.keyValueHeads(layerIndex);
        final int kvMul = config.kvMul(layerIndex);
        final int qDim = nHead * headDim;
        final int kvDim = nHeadKv * headDim;
        final int ffnLen = config.feedForwardLength(layerIndex);
        final int cacheBaseOffset = state.cacheLayerBaseOffset[layerIndex];
        final int windowSize = isSwa ? config.slidingWindowSize() : config.contextLength();
        final var freqCisReal =
                (isSwa ? weights.freqCisRealSwa : weights.freqCisRealFull).asFloatArray();
        final var freqCisImag =
                (isSwa ? weights.freqCisImagSwa : weights.freqCisImagFull).asFloatArray();
        final int peOffset = layerIndex * nEmbdPerLayer;
        final int stride = qkvStride(layerIndex);

        requireDecodable(weights.wqLayered[layerIndex], "blk." + layerIndex + ".attn_q");
        requireDecodable(weights.woLayered[layerIndex], "blk." + layerIndex + ".attn_output");
        requireDecodable(weights.w1Layered[layerIndex], "blk." + layerIndex + ".ffn_gate");
        requireDecodable(weights.w3Layered[layerIndex], "blk." + layerIndex + ".ffn_up");
        requireDecodable(weights.w2Layered[layerIndex], "blk." + layerIndex + ".ffn_down");

        // ── Transfers ──────────────────────────────────────────────────────────
        if (layerIndex == firstLayer) {
            layer.transferToDevice(
                    DataTransferMode.EVERY_EXECUTION,
                    state.workspace.batchStartPosHolder,
                    state.workspace.wrapPerLayerTokenEmbedRowBatch);
            layer.transferToDevice(
                    DataTransferMode.FIRST_EXECUTION,
                    context,
                    state.workspace.attnScaleBatch,
                    state.workspace.ffnScaleBatch,
                    state.workspace.branchScaleBatch,
                    xbFP16,
                    state.workspace.qkvResultBatch,
                    state.workspace.attnOutFP16,
                    state.workspace.attnScoresBatch,
                    state.workspace.splitKPartialBatch,
                    state.workspace.contiguousF16WeightsScratch,
                    state.workspace.woOut,
                    normedFFNFP16,
                    state.workspace.gateUpResultBatch,
                    state.workspace.wrapHbFP16Batch,
                    state.workspace.w2Out,
                    state.workspace.wrapQ8ActBatch,
                    state.workspace.wrapQ8ActScales);
            layer.transferToDevice(
                    DataTransferMode.FIRST_EXECUTION,
                    keyCache(),
                    valueCache(),
                    state.workspace.wrapXFP16Batch,
                    state.workspace.wrapPerLayerInputsBatch,
                    state.workspace.wrapPerLayerProjScratchBatch,
                    state.workspace.wrapPerLayerGateBatch,
                    state.workspace.wrapPerLayerGateFP16Batch,
                    state.workspace.wrapPerLayerOutBatch);
            if (fp16KeyValue) {
                layer.transferToDevice(
                        DataTransferMode.FIRST_EXECUTION,
                        state.workspace.attnOutF32Batch,
                        state.workspace.attnProbStageBatch);
            }
            if (gemmAttention) {
                layer.transferToDevice(
                        DataTransferMode.FIRST_EXECUTION,
                        queriesF16,
                        keysF16,
                        valuesTF16,
                        scores,
                        probs,
                        attnF32);
            }
            if (ple) {
                UnifiedMemoryWeights.upload(
                        layer,
                        state.workspace,
                        pleModelProjF16,
                        weights.perLayerProjNorm.asFloatArray());
            }
            layer.consumeFromDevice(GraphNames.PREFILL_ACTIVATION, state.workspace.wrapXBatch);
        } else {
            String pred = family.batchPrefillLayer(layerIndex - 1);
            layer.consumeFromDevice(
                    pred,
                    context,
                    state.workspace.wrapXBatch,
                    state.workspace.batchStartPosHolder,
                    state.workspace.attnScaleBatch,
                    state.workspace.ffnScaleBatch,
                    state.workspace.branchScaleBatch,
                    xbFP16,
                    state.workspace.qkvResultBatch,
                    state.workspace.attnOutFP16,
                    state.workspace.attnScoresBatch,
                    state.workspace.splitKPartialBatch,
                    state.workspace.contiguousF16WeightsScratch,
                    state.workspace.woOut,
                    normedFFNFP16,
                    state.workspace.gateUpResultBatch,
                    state.workspace.wrapHbFP16Batch,
                    state.workspace.w2Out,
                    state.workspace.wrapQ8ActBatch,
                    state.workspace.wrapQ8ActScales);
            layer.consumeFromDevice(
                    pred,
                    keyCache(),
                    valueCache(),
                    state.workspace.wrapXFP16Batch,
                    state.workspace.wrapPerLayerInputsBatch,
                    state.workspace.wrapPerLayerProjScratchBatch,
                    state.workspace.wrapPerLayerGateBatch,
                    state.workspace.wrapPerLayerGateFP16Batch,
                    state.workspace.wrapPerLayerOutBatch);
            if (fp16KeyValue) {
                // From the graph that allocated them, not the previous one: the full-attention
                // layers never hand them to a task.
                layer.consumeFromDevice(
                        family.batchPrefillLayer(firstLayer),
                        state.workspace.attnOutF32Batch,
                        state.workspace.attnProbStageBatch);
            }
            if (gemmAttention) {
                layer.consumeFromDevice(
                        pred, queriesF16, keysF16, valuesTF16, scores, probs, attnF32);
            }
        }

        UnifiedMemoryWeights.upload(
                layer,
                state.workspace,
                weights.rms_att_weightLayered[layerIndex].asFloatArray(),
                weights.attnQNorm[layerIndex].asFloatArray(),
                weights.attnPostNorm[layerIndex].asFloatArray(),
                weights.rms_ffn_weightLayered[layerIndex].asFloatArray(),
                weights.ffnPostNorm[layerIndex].asFloatArray());
        if (ple) {
            UnifiedMemoryWeights.upload(
                    layer,
                    state.workspace,
                    pleGateF16[layerIndex],
                    pleProjF16[layerIndex],
                    weights.perLayerPostNorm[layerIndex].asFloatArray());
        }
        // Each projection in the file's representation: the int8 and FP16 GEMMs read it, and
        // cuBLAS reads it decoded into the shared FP16 scratch. MLX reads its own form instead, so
        // the decode layers upload the file's projections themselves.
        Object[] projections = {
            weights.wqLayered[layerIndex],
            weights.woLayered[layerIndex],
            weights.w1Layered[layerIndex],
            weights.w3Layered[layerIndex],
            weights.w2Layered[layerIndex]
        };
        if (metalGemmAttention(layerIndex)) {
            declareMetalGemmAttention(layer, layerIndex);
        }
        if (mlx != null) {
            declareMlxBuffers(layer, layerIndex);
            UnifiedMemoryWeights.upload(layer, state.workspace, mlxWeights(layerIndex));
        } else {
            state.workspace.prepacker.configureGraphInputs(
                    layer, state.workspace.prepacking, projections);
        }
        if (hasOwnKv) {
            requireDecodable(weights.wkLayered[layerIndex], "blk." + layerIndex + ".attn_k");
            requireDecodable(valueWeights(layerIndex), "blk." + layerIndex + ".attn_v");
            UnifiedMemoryWeights.upload(
                    layer, state.workspace, weights.attnKNorm[layerIndex].asFloatArray());
            if (mlx == null) {
                state.workspace.prepacker.configureGraphInputs(
                        layer, state.workspace.prepacking, weights.wkLayered[layerIndex]);
                if (weights.wvLayered[layerIndex] != null) {
                    state.workspace.prepacker.configureGraphInputs(
                            layer, state.workspace.prepacking, weights.wvLayered[layerIndex]);
                }
            }
        }
        if (weights.layerOutputScale[layerIndex] != null) {
            UnifiedMemoryWeights.upload(
                    layer, state.workspace, weights.layerOutputScale[layerIndex].asFloatArray());
        }

        bindRopeTables(layer, isSwa, freqCisReal, freqCisImag);
        if (layerIndex == 0) {
            appendScaleEmbedding(layer);
            if (ple) {
                appendPleSetup(layer);
            }
        }

        // ── Attention ──────────────────────────────────────────────────────────
        layer.task(
                "batch_attn_rms",
                TransformerBatchPrefillKernels::batchedRmsReduceParallel,
                context,
                state.workspace.wrapXBatch,
                state.workspace.attnScaleBatch,
                dim,
                config.rmsNormEps(),
                RMS_LOCAL_SIZE);
        layer.task(
                "batch_attn_rms_apply",
                TransformerBatchPrefillKernels::batchedRmsApplyFP16,
                context,
                xbFP16,
                state.workspace.wrapXBatch,
                weights.rms_att_weightLayered[layerIndex].asFloatArray(),
                state.workspace.attnScaleBatch,
                dim);

        if (hasOwnKv) {
            if (mlx != null) {
                mlxQkvProjection(layer, layerIndex, stride);
            } else {
                emit(layer, regions[layerIndex].qkv());
            }
            layer.task(
                    "batch_qkv_norm",
                    Gemma4BatchPrefillKernels::batchedQkvHeadNorms,
                    context,
                    state.workspace.qkvResultBatch,
                    weights.attnQNorm[layerIndex].asFloatArray(),
                    weights.attnKNorm[layerIndex].asFloatArray(),
                    nHead,
                    nHeadKv,
                    headDim,
                    stride,
                    HEAD_LOCAL_SIZE,
                    config.rmsNormEps());
            if (fp16KeyValue) {
                layer.task(
                        "batch_rope_kv",
                        Gemma4AttentionKernels::batchedRopeAndCacheFP16,
                        context,
                        state.workspace.batchStartPosHolder,
                        state.workspace.qkvResultBatch,
                        state.workspace.wrapKeyCacheFP16,
                        state.workspace.wrapValueCacheFP16,
                        freqCisReal,
                        freqCisImag,
                        nHead,
                        nHeadKv,
                        headDim,
                        kvDim,
                        stride,
                        cacheBaseOffset);
            } else {
                layer.task(
                        "batch_rope_kv",
                        Gemma4BatchPrefillKernels::batchedRopeAndCache,
                        context,
                        state.workspace.batchStartPosHolder,
                        state.workspace.qkvResultBatch,
                        state.workspace.wrapKeyCache,
                        state.workspace.wrapValueCache,
                        freqCisReal,
                        freqCisImag,
                        nHead,
                        nHeadKv,
                        headDim,
                        kvDim,
                        stride,
                        cacheBaseOffset);
            }
        } else {
            if (mlx != null) {
                mlxQkvProjection(layer, layerIndex, stride);
            } else {
                emit(layer, regions[layerIndex].qkv());
            }
            layer.task(
                    "batch_qkv_norm",
                    Gemma4BatchPrefillKernels::batchedQHeadNorm,
                    context,
                    state.workspace.qkvResultBatch,
                    weights.attnQNorm[layerIndex].asFloatArray(),
                    nHead,
                    headDim,
                    stride,
                    HEAD_LOCAL_SIZE,
                    config.rmsNormEps());
            layer.task(
                    "batch_rope_kv",
                    Gemma4BatchPrefillKernels::batchedRopeQOnly,
                    context,
                    state.workspace.batchStartPosHolder,
                    state.workspace.qkvResultBatch,
                    freqCisReal,
                    freqCisImag,
                    nHead,
                    headDim,
                    stride);
        }

        // On MLX the attention writes straight into the output projection's exact-width operand.
        final HalfFloatArray attnOut =
                mlx != null ? mlxAttnIn.get(qDim) : state.workspace.attnOutFP16;
        if (metalGemmAttention(layerIndex)) {
            metalGemmAttention(
                    layer,
                    headDim,
                    kvMul,
                    qDim,
                    kvDim,
                    stride,
                    cacheBaseOffset,
                    windowSize,
                    attnOut);
        } else if (simdgroupAttention(layerIndex)) {
            if (fp16KeyValue) {
                layer.task(
                        "batch_attention",
                        headDim == 256
                                ? Gemma4BatchPrefillSimdgroupAttentionFP16Kernels
                                        ::batchedSlidingWindowAttentionKVFP16Head256
                                : Gemma4BatchPrefillSimdgroupAttentionFP16Kernels
                                        ::batchedSlidingWindowAttentionKVFP16Head512,
                        context,
                        state.workspace.batchStartPosHolder,
                        state.workspace.qkvResultBatch,
                        state.workspace.wrapKeyCacheFP16,
                        state.workspace.wrapValueCacheFP16,
                        attnOut,
                        nHead,
                        headDim,
                        kvDim,
                        kvMul,
                        stride,
                        cacheBaseOffset,
                        windowSize);
            } else {
                layer.task(
                        "batch_attention",
                        headDim == 256
                                ? Gemma4BatchPrefillSimdgroupAttentionKernels
                                        ::batchedSlidingWindowAttentionHead256
                                : Gemma4BatchPrefillSimdgroupAttentionKernels
                                        ::batchedSlidingWindowAttentionHead512,
                        context,
                        state.workspace.batchStartPosHolder,
                        state.workspace.qkvResultBatch,
                        state.workspace.wrapKeyCache,
                        state.workspace.wrapValueCache,
                        attnOut,
                        nHead,
                        headDim,
                        kvDim,
                        kvMul,
                        stride,
                        cacheBaseOffset,
                        windowSize);
            }
        } else if (gemmAttention) {
            gemmAttention(layer, headDim, kvMul, qDim, kvDim, stride, cacheBaseOffset, windowSize);
        } else if (tensorCoreAttention(layerIndex)) {
            layer.task(
                    "batch_attention",
                    Gemma4AttentionKernels::attentionPrefillTensorCoreFP16,
                    context,
                    state.workspace.batchStartPosHolder,
                    state.workspace.qkvResultBatch,
                    state.workspace.wrapKeyCacheFP16,
                    state.workspace.wrapValueCacheFP16,
                    state.workspace.attnOutF32Batch,
                    attnOut,
                    state.workspace.attnScoresBatch,
                    state.workspace.attnProbStageBatch,
                    nHead,
                    headDim,
                    kvDim,
                    kvMul,
                    stride,
                    cacheBaseOffset,
                    windowSize,
                    config.contextLength(),
                    Gemma4AttentionKernels.tcScoreKeys(windowSize, config.contextLength()));
        } else if (fp16KeyValue) {
            layer.task(
                    "batch_attention",
                    Gemma4AttentionKernels::batchedSlidingWindowAttentionStagedFP16,
                    context,
                    state.workspace.batchStartPosHolder,
                    state.workspace.qkvResultBatch,
                    state.workspace.wrapKeyCacheFP16,
                    state.workspace.wrapValueCacheFP16,
                    attnOut,
                    state.workspace.attnScoresBatch,
                    nHead,
                    headDim,
                    kvDim,
                    kvMul,
                    stride,
                    cacheBaseOffset,
                    windowSize,
                    config.contextLength(),
                    HEAD_LOCAL_SIZE);
        } else {
            layer.task(
                    "batch_attention",
                    STAGED_ATTENTION
                            ? Gemma4BatchPrefillKernels::batchedSlidingWindowAttentionStaged
                            : Gemma4BatchPrefillKernels::batchedSlidingWindowAttention,
                    context,
                    state.workspace.batchStartPosHolder,
                    state.workspace.qkvResultBatch,
                    state.workspace.wrapKeyCache,
                    state.workspace.wrapValueCache,
                    attnOut,
                    state.workspace.attnScoresBatch,
                    nHead,
                    headDim,
                    kvDim,
                    kvMul,
                    stride,
                    cacheBaseOffset,
                    windowSize,
                    config.contextLength(),
                    HEAD_LOCAL_SIZE);
        }

        if (mlx != null) {
            MlxPrefillProjections.gemm(
                    layer,
                    "woProj",
                    attnOut,
                    mlxWo[layerIndex],
                    mlxOutHalf,
                    paddedBatch,
                    qDim,
                    dim);
            layer.task(
                    "mlx_wo_float",
                    MlxPrefillKernels::toFloat,
                    context,
                    mlxOutHalf,
                    state.workspace.woOut,
                    batchSize * dim);
        } else {
            emit(layer, regions[layerIndex].output());
        }
        layer.task(
                "batch_post_attn_rms",
                TransformerBatchPrefillKernels::batchedRmsReduceParallel,
                context,
                state.workspace.woOut,
                state.workspace.branchScaleBatch,
                dim,
                config.rmsNormEps(),
                RMS_LOCAL_SIZE);
        layer.task(
                "batch_post_attn_apply",
                Gemma4BatchPrefillKernels::batchedRmsApplyWithResidual,
                context,
                state.workspace.wrapXBatch,
                state.workspace.woOut,
                weights.attnPostNorm[layerIndex].asFloatArray(),
                state.workspace.branchScaleBatch,
                dim);

        // ── Feed-forward ───────────────────────────────────────────────────────
        layer.task(
                "batch_ffn_rms",
                TransformerBatchPrefillKernels::batchedRmsReduceParallel,
                context,
                state.workspace.wrapXBatch,
                state.workspace.ffnScaleBatch,
                dim,
                config.rmsNormEps(),
                RMS_LOCAL_SIZE);
        layer.task(
                "batch_ffn_rms_apply",
                TransformerBatchPrefillKernels::batchedRmsApplyFP16,
                context,
                normedFFNFP16,
                state.workspace.wrapXBatch,
                weights.rms_ffn_weightLayered[layerIndex].asFloatArray(),
                state.workspace.ffnScaleBatch,
                dim);
        if (mlx != null) {
            // The GeGLU product of a token can pass FP16's range; its row is scaled into range
            // before the down GEMM, and the scale undone in FP32 after it.
            // Over the padded rows too: the down GEMM reads every row of its operand.
            MlxPrefillProjections.gemm(
                    layer,
                    "gateUpProj",
                    normedFFNFP16,
                    mlxGateUp[layerIndex],
                    mlxGateUpOut.get(2 * ffnLen),
                    paddedBatch,
                    dim,
                    2 * ffnLen);
            layer.task(
                    "mlx_ffn_row_scale",
                    MlxPrefillKernels::gegluRowScale,
                    context,
                    mlxGateUpOut.get(2 * ffnLen),
                    mlxDownRowScale,
                    ffnLen,
                    paddedBatch,
                    ROW_THREADS);
            layer.task(
                    "batch_geglu",
                    MlxPrefillKernels::gegluScaled,
                    context,
                    mlxGateUpOut.get(2 * ffnLen),
                    mlxHbIn.get(ffnLen),
                    mlxDownRowScale,
                    ffnLen,
                    paddedBatch * ffnLen);
        } else {
            emit(layer, regions[layerIndex].gateUp());
        }
        if (mlx == null) {
            layer.task(
                    "batch_geglu",
                    Gemma4BatchPrefillKernels::batchedGeGLUFP16Packed,
                    context,
                    state.workspace.wrapHbFP16Batch,
                    state.workspace.gateUpResultBatch,
                    ffnLen);
        }
        if (mlx != null) {
            MlxPrefillProjections.gemm(
                    layer,
                    "w2Proj",
                    mlxHbIn.get(ffnLen),
                    mlxDown[layerIndex],
                    mlxOutHalf,
                    paddedBatch,
                    ffnLen,
                    dim);
            layer.task(
                    "mlx_w2_float",
                    MlxPrefillKernels::toFloatRowScaled,
                    context,
                    mlxOutHalf,
                    state.workspace.w2Out,
                    mlxDownRowScale,
                    dim,
                    batchSize * dim);
        } else {
            emit(layer, regions[layerIndex].down());
        }
        layer.task(
                "batch_post_ffn_rms",
                TransformerBatchPrefillKernels::batchedRmsReduceParallel,
                context,
                state.workspace.w2Out,
                state.workspace.branchScaleBatch,
                dim,
                config.rmsNormEps(),
                RMS_LOCAL_SIZE);
        layer.task(
                "batch_post_ffn_apply",
                Gemma4BatchPrefillKernels::batchedRmsApplyWithResidual,
                context,
                state.workspace.wrapXBatch,
                state.workspace.w2Out,
                weights.ffnPostNorm[layerIndex].asFloatArray(),
                state.workspace.branchScaleBatch,
                dim);

        // ── Per-layer embedding ────────────────────────────────────────────────
        if (ple) {
            layer.task(
                    "batch_x_cast",
                    TransformerBatchPrefillKernels::batchedConvertFP32toFP16,
                    context,
                    state.workspace.wrapXBatch,
                    state.workspace.wrapXFP16Batch);
            emit(layer, regions[layerIndex].pleGate());
            layer.task(
                    "batch_ple_gate_gelu",
                    Gemma4BatchPrefillKernels::batchedPleGateGeluMul,
                    context,
                    state.workspace.wrapPerLayerGateFP16Batch,
                    state.workspace.wrapPerLayerGateBatch,
                    state.workspace.wrapPerLayerInputsBatch,
                    peOffset,
                    nEmbdPerLayer,
                    perLayerTotal);
            emit(layer, regions[layerIndex].pleProj());
            layer.task(
                    "batch_ple_post_rms",
                    TransformerBatchPrefillKernels::batchedRmsReduceParallel,
                    context,
                    state.workspace.wrapPerLayerOutBatch,
                    state.workspace.branchScaleBatch,
                    dim,
                    config.rmsNormEps(),
                    RMS_LOCAL_SIZE);
            layer.task(
                    "batch_ple_post_apply",
                    Gemma4BatchPrefillKernels::batchedRmsApplyWithResidual,
                    context,
                    state.workspace.wrapXBatch,
                    state.workspace.wrapPerLayerOutBatch,
                    weights.perLayerPostNorm[layerIndex].asFloatArray(),
                    state.workspace.branchScaleBatch,
                    dim);
        }

        if (weights.layerOutputScale[layerIndex] != null) {
            layer.task(
                    "batch_layer_output_scale",
                    Gemma4BatchPrefillKernels::batchedScaleInPlaceFromTensor,
                    context,
                    state.workspace.wrapXBatch,
                    weights.layerOutputScale[layerIndex].asFloatArray());
        }

        layer.persistOnDevice(
                state.workspace.wrapXBatch,
                state.workspace.wrapKeyCache,
                state.workspace.wrapValueCache);
        return layer;
    }

    /** Layer {@code l}'s projection regions. */
    private LayerRegions layerRegions(int l) {
        int qDim = nHead * config.headDim(l);
        int kvDim = config.keyValueHeads(l) * config.headDim(l);
        int ffnLen = config.feedForwardLength(l);
        MatMul q =
                matMul(
                        TensorRole.ATTENTION_QUERY,
                        "attnIn",
                        "qkv",
                        qDim,
                        dim,
                        weights.wqLayered[l].dataType());
        Region qkv =
                config.hasOwnKv(l)
                        ? region(
                                l,
                                "q|k|v",
                                q,
                                matMul(
                                        TensorRole.ATTENTION_KEY,
                                        "attnIn",
                                        "qkv",
                                        kvDim,
                                        dim,
                                        weights.wkLayered[l].dataType()),
                                matMul(
                                        TensorRole.ATTENTION_VALUE,
                                        "attnIn",
                                        "qkv",
                                        kvDim,
                                        dim,
                                        valueWeights(l).dataType()))
                        : region(l, "q", q);
        return new LayerRegions(
                qkv,
                region(
                        l,
                        "output",
                        matMul(
                                TensorRole.ATTENTION_OUTPUT,
                                "attn",
                                "o",
                                dim,
                                qDim,
                                weights.woLayered[l].dataType())),
                region(
                        l,
                        "gate|up",
                        matMul(
                                TensorRole.FFN_GATE,
                                "ffnIn",
                                "gateUp",
                                ffnLen,
                                dim,
                                weights.w1Layered[l].dataType()),
                        matMul(
                                TensorRole.FFN_UP,
                                "ffnIn",
                                "gateUp",
                                ffnLen,
                                dim,
                                weights.w3Layered[l].dataType())),
                region(
                        l,
                        "down",
                        matMul(
                                TensorRole.FFN_DOWN,
                                "hidden",
                                "down",
                                dim,
                                ffnLen,
                                weights.w2Layered[l].dataType())),
                ple
                        ? region(
                                l,
                                "per-layer gate",
                                pleMatMul(PLE_GATE, "x16", "pleGate", nEmbdPerLayer, dim))
                        : null,
                ple
                        ? region(
                                l,
                                "per-layer projection",
                                pleMatMul(PLE_PROJ, "pleGated", "pleOut", dim, nEmbdPerLayer))
                        : null);
    }

    private Region region(int layer, String name, Operation... ops) {
        return new Region(layer, name, batchSize, List.of(ops));
    }

    /** {@code input} times the layer's weight with {@code role}: {@code outputs} values per row. */
    private MatMul matMul(
            TensorRole role, String input, String output, int outputs, int inputs, DataType type) {
        return new MatMul(
                new OperandRef.Weight(role.name().toLowerCase(Locale.ROOT), role),
                new OperandRef.Activation(input),
                new OperandRef.Activation(output),
                outputs,
                inputs,
                paddedBatch,
                type);
    }

    /** A per-layer-embedding projection over its FP16 copy, named {@code name}. */
    private MatMul pleMatMul(String name, String input, String output, int outputs, int inputs) {
        return new MatMul(
                new OperandRef.Weight(name, TensorRole.OTHER),
                new OperandRef.Activation(input),
                new OperandRef.Activation(output),
                outputs,
                inputs,
                paddedBatch,
                DataType.F16);
    }

    @Override
    public boolean cublasForm(Step step) {
        return true;
    }

    /**
     * Adds {@code region}'s projection to {@code layer} on what the plan picked for it. The weight
     * bindings passed are the plan's one record of who uploads each weight; the adapter reads none.
     */
    private void emit(TaskGraph layer, Region region) {
        plan.emit(layer, region, NO_OPERANDS, state.workspace.weightBindings);
    }

    @Override
    public void project(TaskGraph graph, Step step, Operands operands, boolean cublas) {
        int layerIndex = step.layer();
        OperandRef.Weight weight = step.first(MatMul.class).weight();
        switch (weight.role()) {
            case ATTENTION_QUERY -> qkvProjection(graph, layerIndex, cublas);
            case ATTENTION_OUTPUT -> outputProjection(graph, layerIndex, cublas);
            case FFN_GATE -> gateUpProjection(graph, layerIndex, cublas);
            case FFN_DOWN -> downProjection(graph, layerIndex, cublas);
            case OTHER -> {
                switch (weight.name()) {
                    case PLE_GATE -> pleGateProjection(graph, layerIndex, cublas);
                    case PLE_PROJ -> pleProjection(graph, layerIndex, cublas);
                    case PLE_MODEL_PROJ -> pleModelProjection(graph, cublas);
                    default ->
                            throw new IllegalArgumentException(
                                    "not a projection of this layer: " + step);
                }
            }
            default ->
                    throw new IllegalArgumentException("not a projection of this layer: " + step);
        }
    }

    /**
     * The query, key and value projections into the packed [q|k|v] row; the query alone in a layer
     * that reads an earlier layer's cache.
     */
    private void qkvProjection(TaskGraph layer, int layerIndex, boolean cublas) {
        final int qDim = nHead * config.headDim(layerIndex);
        final int kvDim = config.keyValueHeads(layerIndex) * config.headDim(layerIndex);
        final int stride = qkvStride(layerIndex);
        if (config.hasOwnKv(layerIndex)) {
            boolean qkvDirect =
                    !DEQUANT_PROJECTIONS
                            && allQ8(
                                    weights.wqLayered[layerIndex],
                                    weights.wkLayered[layerIndex],
                                    valueWeights(layerIndex));
            if (simdgroup) {
                simdgroupGemm(
                        layer,
                        "qkvProj",
                        xbFP16,
                        weights.wqLayered[layerIndex],
                        state.workspace.qkvResultBatch,
                        dim,
                        qDim,
                        stride,
                        0);
                simdgroupGemm(
                        layer,
                        "kProj",
                        xbFP16,
                        weights.wkLayered[layerIndex],
                        state.workspace.qkvResultBatch,
                        dim,
                        kvDim,
                        stride,
                        qDim);
                simdgroupGemm(
                        layer,
                        "vProj",
                        xbFP16,
                        weights.wvLayered[layerIndex],
                        state.workspace.qkvResultBatch,
                        dim,
                        kvDim,
                        stride,
                        qDim + kvDim);
            } else if (int8Qkv[layerIndex]) {
                // Three GEMMs over one quantized activation, each into its slot of the packed
                // [q|k|v] row; a layer without a value projection projects the key again.
                int8Quantize(layer, "qkv_q8", xbFP16, dim);
                int8Gemm(
                        layer,
                        "q_i8",
                        weights.wqLayered[layerIndex],
                        state.workspace.qkvResultBatch,
                        qDim,
                        dim,
                        stride,
                        0,
                        false);
                int8Gemm(
                        layer,
                        "k_i8",
                        weights.wkLayered[layerIndex],
                        state.workspace.qkvResultBatch,
                        kvDim,
                        dim,
                        stride,
                        qDim,
                        false);
                int8Gemm(
                        layer,
                        "v_i8",
                        valueWeights(layerIndex),
                        state.workspace.qkvResultBatch,
                        kvDim,
                        dim,
                        stride,
                        qDim + kvDim,
                        false);
            } else if (cublas) {
                addDequant(layer, "qDequant", weights.wqLayered[layerIndex], 0);
                addDequant(layer, "kDequant", weights.wkLayered[layerIndex], qDim * dim);
                addDequant(layer, "vDequant", valueWeights(layerIndex), (qDim + kvDim) * dim);
                nativeGemm(
                        layer,
                        "qkvProj",
                        state.workspace.contiguousF16WeightsScratch,
                        xbFP16,
                        state.workspace.qkvResultBatch,
                        qDim + 2 * kvDim,
                        dim);
            } else if (!qkvDirect) {
                // Query, key and value laid end to end make one [qDim + 2*kvDim, dim] matrix, so a
                // single plain GEMM writes exactly the packed [q|k|v] row the head norms and the
                // rotation already read.
                beginDecode(layer, (qDim + 2 * kvDim) * (dim), weights.wqLayered[layerIndex], weights.wkLayered[layerIndex], valueWeights(layerIndex));
                addDequant(layer, "qDequant", weights.wqLayered[layerIndex], 0);
                addDequant(layer, "kDequant", weights.wkLayered[layerIndex], qDim * dim);
                addDequant(layer, "vDequant", valueWeights(layerIndex), (qDim + kvDim) * dim);
                plainGemm(
                    layer,
                    "qkvProj",
                    xbFP16,
                    decodeTarget(layer),
                    state.workspace.qkvResultBatch,
                    paddedBatch,
                    qDim + 2 * kvDim,
                    dim);
                projectionGrid(layer, "qkvProj", mmaGrid(paddedBatch, qDim + 2 * kvDim));
            } else {
                layer.task(
                        "qkvProj",
                        TransformerBatchPrefillKernels::gemmMMAQKVQ8,
                        context,
                        xbFP16,
                        weights.wqLayered[layerIndex].asByteArray(),
                        weights.wkLayered[layerIndex].asByteArray(),
                        valueWeights(layerIndex).asByteArray(),
                        state.workspace.qkvResultBatch,
                        paddedBatch,
                        qDim,
                        kvDim,
                        dim);
                projectionGrid(layer, "qkvProj", mmaGrid(paddedBatch, qDim + 2 * kvDim));
            }
        } else {
            if (simdgroup) {
                simdgroupGemm(
                        layer,
                        "qkvProj",
                        xbFP16,
                        weights.wqLayered[layerIndex],
                        state.workspace.qkvResultBatch,
                        dim,
                        qDim,
                        stride,
                        0);
            } else if (int8Qkv[layerIndex]) {
                int8Quantize(layer, "qkv_q8", xbFP16, dim);
                int8Gemm(
                        layer,
                        "q_i8",
                        weights.wqLayered[layerIndex],
                        state.workspace.qkvResultBatch,
                        qDim,
                        dim,
                        stride,
                        0,
                        false);
            } else if (cublas) {
                addDequant(layer, "qDequant", weights.wqLayered[layerIndex], 0);
                nativeGemm(
                        layer,
                        "qkvProj",
                        state.workspace.contiguousF16WeightsScratch,
                        xbFP16,
                        state.workspace.qkvResultBatch,
                        qDim,
                        dim);
            } else if (!DEQUANT_PROJECTIONS && allQ8(weights.wqLayered[layerIndex])) {
                layer.task(
                        "qkvProj",
                        TransformerBatchPrefillKernels::gemmMMAQ8,
                        context,
                        xbFP16,
                        weights.wqLayered[layerIndex].asByteArray(),
                        state.workspace.qkvResultBatch,
                        paddedBatch,
                        qDim,
                        dim);
                projectionGrid(layer, "qkvProj", mmaGrid(paddedBatch, qDim));
            } else {
                beginDecode(layer, (qDim) * (dim), weights.wqLayered[layerIndex]);
                addDequant(layer, "qDequant", weights.wqLayered[layerIndex], 0);
                plainGemm(
                    layer,
                    "qkvProj",
                    xbFP16,
                    decodeTarget(layer),
                    state.workspace.qkvResultBatch,
                    paddedBatch,
                    qDim,
                    dim);
                projectionGrid(layer, "qkvProj", mmaGrid(paddedBatch, qDim));
            }
        }
    }

    /** The attention output projection into {@code woOut}. */
    private void outputProjection(TaskGraph layer, int layerIndex, boolean cublas) {
        final int qDim = nHead * config.headDim(layerIndex);
        if (simdgroup) {
            simdgroupGemm(
                    layer,
                    "woProj",
                    state.workspace.attnOutFP16,
                    weights.woLayered[layerIndex],
                    state.workspace.woOut,
                    qDim,
                    dim,
                    dim,
                    0);
        } else if (int8Wo[layerIndex]) {
            int8Quantize(layer, "wo_q8", state.workspace.attnOutFP16, qDim);
            int8Gemm(
                    layer,
                    "wo_i8",
                    weights.woLayered[layerIndex],
                    state.workspace.woOut,
                    dim,
                    qDim,
                    dim,
                    0,
                    true);
        } else if (cublas) {
            addDequant(layer, "woDequant", weights.woLayered[layerIndex], 0);
            nativeGemm(
                    layer,
                    "woProj",
                    state.workspace.contiguousF16WeightsScratch,
                    state.workspace.attnOutFP16,
                    state.workspace.woOut,
                    dim,
                    qDim);
        } else if (SPLIT_K && (DEQUANT_SPLIT_K || !allQ8(weights.woLayered[layerIndex]))) {
            beginDecode(layer, (dim) * (qDim), weights.woLayered[layerIndex]);
            addDequant(layer, "woDequant", weights.woLayered[layerIndex], 0);
            splitGemm(
                    layer,
                    "woProj",
                    state.workspace.attnOutFP16,
                    decodeTarget(layer),
                    state.workspace.splitKPartialBatch,
                    paddedBatch,
                    dim,
                    qDim,
                    SPLIT_K_SLICES);
            projectionGrid(layer, "woProj", mmaSplitKGrid(paddedBatch, dim));
            layer.task(
                    "woReduce",
                    Gemma4BatchPrefillKernels::splitKReduce,
                    context,
                    state.workspace.splitKPartialBatch,
                    state.workspace.woOut,
                    paddedBatch * dim,
                    SPLIT_K_SLICES);
            projectionGrid(layer, "woReduce", elementwise(paddedBatch * dim, 256));
        } else if (SPLIT_K) {
            layer.task(
                    "woProj",
                    Gemma4BatchPrefillKernels::gemmMMAQ8SplitK,
                    context,
                    state.workspace.attnOutFP16,
                    weights.woLayered[layerIndex].asByteArray(),
                    state.workspace.splitKPartialBatch,
                    paddedBatch,
                    dim,
                    qDim,
                    SPLIT_K_SLICES);
            projectionGrid(layer, "woProj", mmaSplitKGrid(paddedBatch, dim));
            layer.task(
                    "woReduce",
                    Gemma4BatchPrefillKernels::splitKReduce,
                    context,
                    state.workspace.splitKPartialBatch,
                    state.workspace.woOut,
                    paddedBatch * dim,
                    SPLIT_K_SLICES);
            projectionGrid(layer, "woReduce", elementwise(paddedBatch * dim, 256));
        } else {
            layer.task(
                    "woProj",
                    TransformerBatchPrefillKernels::gemmMMAQ8,
                    context,
                    state.workspace.attnOutFP16,
                    weights.woLayered[layerIndex].asByteArray(),
                    state.workspace.woOut,
                    paddedBatch,
                    dim,
                    qDim);
            projectionGrid(layer, "woProj", mmaGrid(paddedBatch, dim));
        }
    }

    /** Gate and up into the packed [gate|up] row the GeGLU reads. */
    private void gateUpProjection(TaskGraph layer, int layerIndex, boolean cublas) {
        final int ffnLen = config.feedForwardLength(layerIndex);
        if (simdgroup) {
            simdgroupGemm(
                    layer,
                    "gateProj",
                    normedFFNFP16,
                    weights.w1Layered[layerIndex],
                    state.workspace.gateUpResultBatch,
                    dim,
                    ffnLen,
                    2 * ffnLen,
                    0);
            simdgroupGemm(
                    layer,
                    "upProj",
                    normedFFNFP16,
                    weights.w3Layered[layerIndex],
                    state.workspace.gateUpResultBatch,
                    dim,
                    ffnLen,
                    2 * ffnLen,
                    ffnLen);
        } else if (int8GateUp[layerIndex]) {
            // Gate and up into the two halves of the packed [gate|up] row the activation reads.
            int8Quantize(layer, "ffn_q8", normedFFNFP16, dim);
            int8Gemm(
                    layer,
                    "gate_i8",
                    weights.w1Layered[layerIndex],
                    state.workspace.gateUpResultBatch,
                    ffnLen,
                    dim,
                    2 * ffnLen,
                    0,
                    false);
            int8Gemm(
                    layer,
                    "up_i8",
                    weights.w3Layered[layerIndex],
                    state.workspace.gateUpResultBatch,
                    ffnLen,
                    dim,
                    2 * ffnLen,
                    ffnLen,
                    false);
        } else if (cublas) {
            addDequant(layer, "gateDequant", weights.w1Layered[layerIndex], 0);
            addDequant(layer, "upDequant", weights.w3Layered[layerIndex], ffnLen * dim);
            nativeGemm(
                    layer,
                    "gateUpProj",
                    state.workspace.contiguousF16WeightsScratch,
                    normedFFNFP16,
                    state.workspace.gateUpResultBatch,
                    2 * ffnLen,
                    dim);
        } else if (DEQUANT_GATE_UP
                || !allQ8(weights.w1Layered[layerIndex], weights.w3Layered[layerIndex])) {
            // Gate into the first half of the scratch and up into the second, so the pair is one
            // contiguous [2*ffnLen, dim] matrix and one GEMM produces the packed [gate|up] rows the
            // activation expects — no second kernel, and the same output layout as before.
            beginDecode(layer, (2 * ffnLen) * (dim), weights.w1Layered[layerIndex], weights.w3Layered[layerIndex]);
            addDequant(layer, "gateDequant", weights.w1Layered[layerIndex], 0);
            addDequant(layer, "upDequant", weights.w3Layered[layerIndex], ffnLen * dim);
            plainGemm(
                    layer,
                    "gateUpProj",
                    normedFFNFP16,
                    decodeTarget(layer),
                    state.workspace.gateUpResultBatch,
                    paddedBatch,
                    2 * ffnLen,
                    dim);
            projectionGrid(layer, "gateUpProj", mmaGrid(paddedBatch, 2 * ffnLen));
        } else {
            layer.task(
                    "gateUpProj",
                    TransformerBatchPrefillKernels::gemmMMAGateUpQ8,
                    context,
                    normedFFNFP16,
                    weights.w1Layered[layerIndex].asByteArray(),
                    weights.w3Layered[layerIndex].asByteArray(),
                    state.workspace.gateUpResultBatch,
                    paddedBatch,
                    ffnLen,
                    dim);
            projectionGrid(layer, "gateUpProj", mmaGrid(paddedBatch, 2 * ffnLen));
        }
    }

    /** The down projection into {@code w2Out}. */
    private void downProjection(TaskGraph layer, int layerIndex, boolean cublas) {
        final int ffnLen = config.feedForwardLength(layerIndex);
        if (simdgroup) {
            simdgroupGemm(
                    layer,
                    "w2Proj",
                    state.workspace.wrapHbFP16Batch,
                    weights.w2Layered[layerIndex],
                    state.workspace.w2Out,
                    ffnLen,
                    dim,
                    dim,
                    0);
        } else if (int8Down[layerIndex]) {
            int8Quantize(layer, "down_q8", state.workspace.wrapHbFP16Batch, ffnLen);
            int8Gemm(
                    layer,
                    "down_i8",
                    weights.w2Layered[layerIndex],
                    state.workspace.w2Out,
                    dim,
                    ffnLen,
                    dim,
                    0,
                    true);
        } else if (cublas) {
            addDequant(layer, "w2Dequant", weights.w2Layered[layerIndex], 0);
            nativeGemm(
                    layer,
                    "w2Proj",
                    state.workspace.contiguousF16WeightsScratch,
                    state.workspace.wrapHbFP16Batch,
                    state.workspace.w2Out,
                    dim,
                    ffnLen);
        } else if (SPLIT_K && (DEQUANT_SPLIT_K || !allQ8(weights.w2Layered[layerIndex]))) {
            beginDecode(layer, (dim) * (ffnLen), weights.w2Layered[layerIndex]);
            addDequant(layer, "w2Dequant", weights.w2Layered[layerIndex], 0);
            splitGemm(
                    layer,
                    "w2Proj",
                    state.workspace.wrapHbFP16Batch,
                    decodeTarget(layer),
                    state.workspace.splitKPartialBatch,
                    paddedBatch,
                    dim,
                    ffnLen,
                    SPLIT_K_SLICES);
            projectionGrid(layer, "w2Proj", mmaSplitKGrid(paddedBatch, dim));
            layer.task(
                    "w2Reduce",
                    Gemma4BatchPrefillKernels::splitKReduce,
                    context,
                    state.workspace.splitKPartialBatch,
                    state.workspace.w2Out,
                    paddedBatch * dim,
                    SPLIT_K_SLICES);
            projectionGrid(layer, "w2Reduce", elementwise(paddedBatch * dim, 256));
        } else if (SPLIT_K) {
            layer.task(
                    "w2Proj",
                    Gemma4BatchPrefillKernels::gemmMMAQ8SplitK,
                    context,
                    state.workspace.wrapHbFP16Batch,
                    weights.w2Layered[layerIndex].asByteArray(),
                    state.workspace.splitKPartialBatch,
                    paddedBatch,
                    dim,
                    ffnLen,
                    SPLIT_K_SLICES);
            projectionGrid(layer, "w2Proj", mmaSplitKGrid(paddedBatch, dim));
            layer.task(
                    "w2Reduce",
                    Gemma4BatchPrefillKernels::splitKReduce,
                    context,
                    state.workspace.splitKPartialBatch,
                    state.workspace.w2Out,
                    paddedBatch * dim,
                    SPLIT_K_SLICES);
            projectionGrid(layer, "w2Reduce", elementwise(paddedBatch * dim, 256));
        } else {
            layer.task(
                    "w2Proj",
                    TransformerBatchPrefillKernels::gemmMMAQ8,
                    context,
                    state.workspace.wrapHbFP16Batch,
                    weights.w2Layered[layerIndex].asByteArray(),
                    state.workspace.w2Out,
                    paddedBatch,
                    dim,
                    ffnLen);
            projectionGrid(layer, "w2Proj", mmaGrid(paddedBatch, dim));
        }
    }

    /** The per-layer-embedding gate projection. */
    private void pleGateProjection(TaskGraph layer, int layerIndex, boolean cublas) {
        if (simdgroup) {
            simdgroupGemm(
                    layer,
                    "pleGateProj",
                    state.workspace.wrapXFP16Batch,
                    pleGateF16[layerIndex],
                    state.workspace.wrapPerLayerGateBatch,
                    dim,
                    nEmbdPerLayer,
                    nEmbdPerLayer,
                    0);
        } else if (cublas) {
            nativeGemm(
                    layer,
                    "pleGateProj",
                    pleGateF16[layerIndex],
                    state.workspace.wrapXFP16Batch,
                    state.workspace.wrapPerLayerGateBatch,
                    nEmbdPerLayer,
                    dim);
        } else {
            plainGemm(
                    layer,
                    "pleGateProj",
                    state.workspace.wrapXFP16Batch,
                    pleGateF16[layerIndex],
                    state.workspace.wrapPerLayerGateBatch,
                    paddedBatch,
                    nEmbdPerLayer,
                    dim);
            projectionGrid(layer, "pleGateProj", mmaGrid(paddedBatch, nEmbdPerLayer));
        }
    }

    /** The per-layer-embedding projection back to the model width. */
    private void pleProjection(TaskGraph layer, int layerIndex, boolean cublas) {
        if (simdgroup) {
            simdgroupGemm(
                    layer,
                    "pleProj",
                    state.workspace.wrapPerLayerGateFP16Batch,
                    pleProjF16[layerIndex],
                    state.workspace.wrapPerLayerOutBatch,
                    nEmbdPerLayer,
                    dim,
                    dim,
                    0);
        } else if (cublas) {
            nativeGemm(
                    layer,
                    "pleProj",
                    pleProjF16[layerIndex],
                    state.workspace.wrapPerLayerGateFP16Batch,
                    state.workspace.wrapPerLayerOutBatch,
                    dim,
                    nEmbdPerLayer);
        } else {
            plainGemm(
                    layer,
                    "pleProj",
                    state.workspace.wrapPerLayerGateFP16Batch,
                    pleProjF16[layerIndex],
                    state.workspace.wrapPerLayerOutBatch,
                    paddedBatch,
                    dim,
                    nEmbdPerLayer);
            projectionGrid(layer, "pleProj", mmaGrid(paddedBatch, dim));
        }
    }

    /** Layer 0's per-layer model projection of the scaled embeddings. */
    private void pleModelProjection(TaskGraph layer, boolean cublas) {
        if (simdgroup) {
            simdgroupGemm(
                    layer,
                    "pleModelProj",
                    state.workspace.wrapXFP16Batch,
                    pleModelProjF16,
                    state.workspace.wrapPerLayerProjScratchBatch,
                    dim,
                    perLayerTotal,
                    perLayerTotal,
                    0);
        } else if (cublas) {
            nativeGemm(
                    layer,
                    "pleModelProj",
                    pleModelProjF16,
                    state.workspace.wrapXFP16Batch,
                    state.workspace.wrapPerLayerProjScratchBatch,
                    perLayerTotal,
                    dim);
        } else {
            plainGemm(
                    layer,
                    "pleModelProj",
                    state.workspace.wrapXFP16Batch,
                    pleModelProjF16,
                    state.workspace.wrapPerLayerProjScratchBatch,
                    paddedBatch,
                    perLayerTotal,
                    dim);
            projectionGrid(layer, "pleModelProj", mmaGrid(paddedBatch, perLayerTotal));
        }
    }

    /**
     * The chunk-wide form of layer 0's one-time-per-token per-layer-embedding setup: scale the
     * embeddings, project them to the per-layer inputs, normalize each layer's segment, and merge
     * with the host-gathered per-layer token embedding rows.
     */
    private void appendPleSetup(TaskGraph layer) {
        layer.task(
                "batch_embed_cast",
                TransformerBatchPrefillKernels::batchedConvertFP32toFP16,
                context,
                state.workspace.wrapXBatch,
                state.workspace.wrapXFP16Batch);
        emit(layer, pleModel);
        layer.task(
                "batch_ple_proj_scale_norm",
                Gemma4BatchPrefillKernels::batchedPleProjScaleAndNormalize,
                context,
                state.workspace.wrapPerLayerProjScratchBatch,
                weights.perLayerProjNorm.asFloatArray(),
                nEmbdPerLayer,
                HEAD_LOCAL_SIZE,
                perLayerProjScale,
                config.rmsNormEps());
        layer.task(
                "batch_ple_merge",
                Gemma4BatchPrefillKernels::batchedAddAndScale,
                context,
                state.workspace.wrapPerLayerInputsBatch,
                state.workspace.wrapPerLayerProjScratchBatch,
                state.workspace.wrapPerLayerTokenEmbedRowBatch,
                perLayerInputScale);
    }

    /** Layer 0 scales the embeddings by the square root of the model width. */
    private void appendScaleEmbedding(TaskGraph layer) {
        layer.task(
                "batch_scale_embedding",
                Gemma4BatchPrefillKernels::batchedScaleInPlace,
                context,
                state.workspace.wrapXBatch,
                embedScale);
    }

    // @formatter:on

    /** The {@code gemmMMA} family: 256 threads per block, one block per (M-tile, N-tile). */
    private static WorkerGrid mmaGrid(int paddedM, int n) {
        WorkerGrid2D g = new WorkerGrid2D((paddedM / 128) * 256, n / 128);
        g.setLocalWork(256, 1, 1);
        return g;
    }

    /** The split-K family: the {@code gemmMMA} grid with a third dimension, one slice per plane. */
    private static WorkerGrid mmaSplitKGrid(int paddedM, int n) {
        WorkerGrid3D g = new WorkerGrid3D((paddedM / 128) * 256, n / 128, SPLIT_K_SLICES);
        g.setLocalWork(256, 1, 1);
        return g;
    }

    private static WorkerGrid elementwise(int n, int local) {
        int l = Math.min(local, n);
        while (l > 1 && n % l != 0) {
            l--;
        }
        WorkerGrid1D g = new WorkerGrid1D(n);
        g.setLocalWork(l, 1, 1);
        return g;
    }

    // @formatter:off
    /**
     * Worker grids, built per layer.
     *
     * <p>Per layer and not once: this family's head width, feed-forward width and whether a layer
     * projects a key at all differ between layers sharing a task name, and a grid keyed on a task
     * name is wrong the moment one name maps to two shapes.
     */
    // @formatter:on
    public void updateGridScheduler(GridScheduler scheduler) {
        WorkerGrid rmsWorker =
                WorkerGridFactory.genericWorker(batchSize * RMS_LOCAL_SIZE, RMS_LOCAL_SIZE);
        WorkerGrid dimApplyWorker = elementwise(batchSize * dim, 256);
        WorkerGrid pleGateGeluWorker = ple ? elementwise(batchSize * nEmbdPerLayer, 256) : null;

        for (int l = firstLayer; l < endLayer; l++) {
            String p = family.batchPrefillLayer(l) + ".";
            int headDim = config.headDim(l);
            int nHeadKv = config.keyValueHeads(l);
            int ffnLen = config.feedForwardLength(l);
            boolean hasOwnKv = config.hasOwnKv(l);

            scheduler.addWorkerGrid(p + "batch_attn_rms", rmsWorker);
            scheduler.addWorkerGrid(p + "batch_attn_rms_apply", dimApplyWorker);
            // The projections' grids were recorded with their tasks (int8Grids, projectionGrids,
            // simdgroupTasks); a cuBLAS or MLX GEMM is a library call and takes none.
            if (mlx != null) {
                // MLX library tasks have no grids; only the glue around them does.
                int stride = qkvStride(l);
                scheduler.addWorkerGrid(p + "mlx_qkv_float", elementwise(batchSize * stride, 256));
                scheduler.addWorkerGrid(p + "mlx_wo_float", dimApplyWorker);
                scheduler.addWorkerGrid(
                        p + "mlx_ffn_row_scale",
                        WorkerGridFactory.genericWorker(paddedBatch * ROW_THREADS, ROW_THREADS));
                scheduler.addWorkerGrid(p + "mlx_w2_float", dimApplyWorker);
            }

            int normSlots = hasOwnKv ? nHead + 2 * nHeadKv : nHead;
            scheduler.addWorkerGrid(
                    p + "batch_qkv_norm",
                    WorkerGridFactory.genericWorker(
                            batchSize * normSlots * HEAD_LOCAL_SIZE, HEAD_LOCAL_SIZE));
            scheduler.addWorkerGrid(
                    p + "batch_rope_kv", elementwise(batchSize * nHead * (headDim / 2), 256));
            // Over the PADDED rows, not the real ones. The output projection is a GEMM at
            // M = paddedBatch and reads every row of attnOutFP16; launching attention at batchSize
            // would leave the rows between the two untouched, and the kernel's own guard — which
            // writes zeros and returns — would never run for them. It matters only when the chunk
            // width is not a multiple of 128, which nothing rounds it to.
            if (!gemmAttention && !metalGemmAttention(l))
                scheduler.addWorkerGrid(
                        p + "batch_attention",
                        simdgroupAttention(l)
                                ? WorkerGridFactory.genericWorker(
                                        ((batchSize
                                                                + Gemma4BatchPrefillSimdgroupAttentionKernels
                                                                        .QUERY_TILE
                                                                - 1)
                                                        / Gemma4BatchPrefillSimdgroupAttentionKernels
                                                                .QUERY_TILE)
                                                * nHead
                                                * Gemma4BatchPrefillSimdgroupAttentionKernels
                                                        .THREADS,
                                        Gemma4BatchPrefillSimdgroupAttentionKernels.THREADS)
                                : tensorCoreAttention(l)
                                        ? WorkerGridFactory.genericWorker(
                                                paddedBatch
                                                        / Gemma4AttentionKernels.TC_QUERIES
                                                        * nHead
                                                        * Gemma4AttentionKernels.TC_LANES,
                                                Gemma4AttentionKernels.TC_LANES)
                                        : WorkerGridFactory.genericWorker(
                                                paddedBatch * nHead * HEAD_LOCAL_SIZE,
                                                HEAD_LOCAL_SIZE));
            scheduler.addWorkerGrid(p + "batch_post_attn_rms", rmsWorker);
            scheduler.addWorkerGrid(p + "batch_post_attn_apply", dimApplyWorker);

            scheduler.addWorkerGrid(p + "batch_ffn_rms", rmsWorker);
            scheduler.addWorkerGrid(p + "batch_ffn_rms_apply", dimApplyWorker);
            scheduler.addWorkerGrid(
                    p + "batch_geglu",
                    elementwise((mlx != null ? paddedBatch : batchSize) * ffnLen, 256));
            scheduler.addWorkerGrid(p + "batch_post_ffn_rms", rmsWorker);
            scheduler.addWorkerGrid(p + "batch_post_ffn_apply", dimApplyWorker);

            if (ple) {
                scheduler.addWorkerGrid(p + "batch_x_cast", dimApplyWorker);
                scheduler.addWorkerGrid(p + "batch_ple_gate_gelu", pleGateGeluWorker);
                scheduler.addWorkerGrid(p + "batch_ple_post_rms", rmsWorker);
                scheduler.addWorkerGrid(p + "batch_ple_post_apply", dimApplyWorker);
            }
            if (weights.layerOutputScale[l] != null) {
                scheduler.addWorkerGrid(p + "batch_layer_output_scale", dimApplyWorker);
            }
        }

        int8Grids.forEach(scheduler::addWorkerGrid);
        projectionGrids.forEach(scheduler::addWorkerGrid);
        if (firstLayer > 0) {
            return;
        }
        String p0 = family.batchPrefillLayer(0) + ".";
        scheduler.addWorkerGrid(p0 + "batch_scale_embedding", dimApplyWorker);
        if (!ple) {
            return;
        }
        scheduler.addWorkerGrid(p0 + "batch_embed_cast", dimApplyWorker);
        scheduler.addWorkerGrid(
                p0 + "batch_ple_proj_scale_norm",
                WorkerGridFactory.genericWorker(
                        batchSize * config.numberOfLayers() * HEAD_LOCAL_SIZE, HEAD_LOCAL_SIZE));
        scheduler.addWorkerGrid(
                p0 + "batch_ple_merge", elementwise(batchSize * perLayerTotal, 256));
        int sgLocal = TransformerBatchPrefillSimdgroupKernels.THREADS;
        for (var task : simdgroupTasks.entrySet()) {
            scheduler.addWorkerGrid(
                    task.getKey(),
                    WorkerGridFactory.genericWorker(
                            ((task.getValue() + 63) / 64) * ((batchSize + 63) / 64) * sgLocal,
                            sgLocal));
        }
    }

    public List<ImmutableTaskGraph> getLayerImmutableTaskGraphs() {
        return layerITGs;
    }

    public String getLastLayerTaskGraphID() {
        return lastLayerTaskGraphID;
    }

    public KernelContext getContext() {
        return context;
    }
}

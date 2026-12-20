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

import org.beehive.jitllm.backend.tornado.TensorCoreSupport;
import org.beehive.jitllm.backend.tornado.device.TornadoDevices;
import org.beehive.jitllm.backend.tornado.kernels.BatchMmaKernels;
import org.beehive.jitllm.backend.tornado.kernels.FragmentAttentionKernels;
import org.beehive.jitllm.backend.tornado.kernels.TensorCoreAttentionKernels;
import org.beehive.jitllm.backend.tornado.kernels.WindowAttentionKernels;
import org.beehive.jitllm.backend.tornado.scheduling.WorkerGridFactory;
import org.beehive.jitllm.backend.tornado.workspace.TornadoWorkspaces;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.runtime.backend.BackendId;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.WorkerGrid;
import uk.ac.manchester.tornado.api.WorkerGrid1D;
import uk.ac.manchester.tornado.api.WorkerGrid3D;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;

// @formatter:off
/**
 * A batched prefill's attention as FP16 tensor-core GEMMs over the paged FP16 cache, for the layer
 * graphs of the tensor-core prefill paths.
 *
 * <p>Per layer: the layer's cache up to the chunk's last position gathered per key/value head
 * ({@code keys[g][t][d]}, {@code valuesT[g][d][t]}), the queries in FP16, then per pass of a few
 * query heads the scores ({@code Q . K^T}), the causal softmax, and the weighted values ({@code P .
 * V}), each head against its key/value head; finally the output in FP16 in the {@code attnOutFP16}
 * layout the output projection reads. Positions past the chunk's last one are neither scored nor
 * read.
 *
 * <p>The GEMM tiles columns 128 at a time. A head 128 wide (or a multiple) writes its values
 * straight into the output; any other width (64, 96) is computed rounded up to the next 128 into a
 * scratch with that many columns per head and narrowed on the way to FP16. The extra columns read
 * the next key/value head's rows, so the transposed values carry that much zero padding past the
 * last head.
 *
 * <p>A head 64, 96 or 128 wide instead runs {@link
 * TensorCoreAttentionKernels#flashAttentionHead128} or its 64- and 96-wide forms, which keep the
 * scores on chip: no scores, probabilities or FP32 output in memory.
 *
 * <p>Where the prefill GEMMs run on matrix fragments ({@link PrefillFragments}), a head 128 wide
 * runs {@link FragmentAttentionKernels#flashHead128} (64 and 96 wide, {@code flashHead64} and
 * {@code flashHead96}) instead, over the keys and values in plain order. Each query head's 64-row
 * block is split over the key blocks into {@link #splits} parts, enough work-groups to fill the
 * device, which {@link FragmentAttentionKernels#combine} merges.
 */
// @formatter:on
public final class TensorCoreBatchAttention {

    /** The query heads per pass whose FP32 scores fit in this many bytes. */
    private static final long SCORES_BUDGET = 64L << 20;

    private static final int TILE = 128;

    /** The work-groups the fragment attention aims for, before splitting along the keys. */
    private static final int TARGET_GROUPS =
            Integer.getInteger("jitllm.prefill.attentionGroups", 512);

    private static final int MAX_SPLITS = 16;

    /**
     * {@code -Djitllm.prefill.attentionSoftmax=local}: the fragment attention's softmax through
     * local memory, one lane per row, instead of on the score fragments.
     */
    private static final boolean LOCAL_SOFTMAX =
            "local".equals(System.getProperty("jitllm.prefill.attentionSoftmax"));

    /**
     * Whether the 128-wide fragment attention reads keys and values from the paged cache directly
     * instead of gathering them first: on HIP, unless {@code
     * -Djitllm.prefill.pagedAttention=false}; {@code =true} turns it on elsewhere.
     */
    private static final boolean PAGED_DEFAULT = pagedDefault();

    private static boolean pagedDefault() {
        String v = System.getProperty("jitllm.prefill.pagedAttention");
        if (v != null) {
            return Boolean.parseBoolean(v);
        }
        try {
            return BackendId.HIP.equals(TornadoDevices.target().backend());
        } catch (RuntimeException | LinkageError e) {
            return false;
        }
    }

    /** Whether this layer's attention runs {@link FragmentAttentionKernels#flashHead128Paged}. */
    private boolean paged() {
        return fragments
                && PAGED_DEFAULT
                && headSize == 128
                && !LOCAL_SOFTMAX
                && (state.kvBlockCfg & 0xFFFF) % 16 == 0;
    }

    private final State state;
    private final int qDim;
    private final int kvDim;
    private final int headSize;
    private final int heads;
    private final int kvMul;
    private final int rows;
    private final int paddedPositions;
    private final int headsPerPass;
    private final int wide;
    private final boolean flash;
    private final boolean fragments;
    private final int splits;
    private final HalfFloatArray queries;
    private final HalfFloatArray keys;
    private final HalfFloatArray valuesT;
    private final FloatArray scores;
    private final HalfFloatArray probs;
    private final FloatArray attn;
    private final FloatArray partialO;
    private final FloatArray partialML;

    /**
     * The FP32 query rows, {@link #queryStride} apart; null for the packed {@code qkvResultBatch}.
     */
    private final FloatArray querySource;

    private final int queryStride;

    /** The FP16 output rows; null for {@code attnOutFP16}. */
    private final HalfFloatArray output;

    /**
     * Whether a layer of this shape takes the tensor-core attention: an FP16 cache, a padded batch
     * of whole 128-row tiles, a head a multiple of 16 wide (the GEMM's depth step), and tensor
     * cores.
     */
    public static boolean applies(boolean fp16Cache, int paddedRows, int headSize) {
        return fp16Cache
                && paddedRows % TILE == 0
                && headSize % 16 == 0
                && TensorCoreSupport.isTensorCoreCapableBackend();
    }

    /**
     * @param rows the padded batch: the GEMMs' row count, a multiple of 128
     * @param contextLength the positions the cache holds
     */
    public TensorCoreBatchAttention(
            State state,
            int qDim,
            int kvDim,
            int headSize,
            int heads,
            int kvMul,
            int rows,
            int contextLength) {
        this(state, qDim, kvDim, headSize, heads, kvMul, rows, contextLength, null, 0, null);
    }

    /**
     * As {@link #TensorCoreBatchAttention(State, int, int, int, int, int, int, int)}, the queries
     * read from {@code querySource} ({@code queryStride} floats apart) and the output written to
     * {@code output} instead of the packed {@code qkvResultBatch} and {@code attnOutFP16}.
     */
    public TensorCoreBatchAttention(
            State state,
            int qDim,
            int kvDim,
            int headSize,
            int heads,
            int kvMul,
            int rows,
            int contextLength,
            FloatArray querySource,
            int queryStride,
            HalfFloatArray output) {
        this.querySource = querySource;
        this.queryStride = queryStride;
        this.output = output;
        this.state = state;
        this.qDim = qDim;
        this.kvDim = kvDim;
        this.headSize = headSize;
        this.heads = heads;
        this.kvMul = kvMul;
        this.rows = rows;
        this.paddedPositions = paddedPositions(contextLength);
        this.headsPerPass = headsPerPass(heads, rows, paddedPositions);
        this.wide = wide(headSize);
        this.flash = flash(headSize);
        this.fragments = fragments(headSize);
        this.splits = fragments ? splits(rows, heads) : 0;
        int scoreRows = rows * headsPerPass * paddedPositions;
        this.queries = TornadoWorkspaces.halfFloats(rows * qDim);
        this.keys = TornadoWorkspaces.halfFloats(kvDim * paddedPositions);
        this.valuesT =
                TornadoWorkspaces.halfFloats(
                        kvDim * paddedPositions
                                + (flash ? 0 : valuesPad(headSize, paddedPositions)));
        this.scores = flash ? null : TornadoWorkspaces.floats(scoreRows);
        this.probs = flash ? null : TornadoWorkspaces.halfFloats(scoreRows);
        this.attn = flash ? null : TornadoWorkspaces.floats(rows * heads * wide);
        long partialRows = fragments ? partialRows(rows, heads) : 0;
        this.partialO = fragments ? TornadoWorkspaces.floats((int) (partialRows * qDim)) : null;
        this.partialML =
                fragments ? TornadoWorkspaces.floats((int) (partialRows * heads * 2)) : null;
    }

    /**
     * The same attention over {@code rows} of {@code wider}'s rows, sharing every array it holds:
     * the gathered keys and values cover the same positions, and the queries, scores and output use
     * the leading rows. The passes keep {@code wider}'s heads, so the score arrays fit.
     */
    private TensorCoreBatchAttention(TensorCoreBatchAttention wider, int rows) {
        this.querySource = wider.querySource;
        this.queryStride = wider.queryStride;
        this.output = wider.output;
        this.state = wider.state;
        this.qDim = wider.qDim;
        this.kvDim = wider.kvDim;
        this.headSize = wider.headSize;
        this.heads = wider.heads;
        this.kvMul = wider.kvMul;
        this.rows = rows;
        this.paddedPositions = wider.paddedPositions;
        this.headsPerPass = wider.headsPerPass;
        this.wide = wider.wide;
        this.flash = wider.flash;
        this.fragments = wider.fragments;
        this.splits = fragments ? splits(rows, heads) : 0;
        this.queries = wider.queries;
        this.keys = wider.keys;
        this.valuesT = wider.valuesT;
        this.scores = wider.scores;
        this.probs = wider.probs;
        this.attn = wider.attn;
        this.partialO = wider.partialO;
        this.partialML = wider.partialML;
    }

    /**
     * This attention over its first {@code rows} rows, a whole number of 128-row tiles no more than
     * its own, on the same arrays: for the narrow family ({@link PrefillFamily}), whose graphs bind
     * them from this one's.
     */
    public TensorCoreBatchAttention narrowed(int rows) {
        if (rows % TILE != 0 || rows > this.rows) {
            throw new IllegalArgumentException(
                    "a narrower attention takes whole tiles within "
                            + this.rows
                            + " rows, not "
                            + rows);
        }
        return new TensorCoreBatchAttention(this, rows);
    }

    /** Whether a head this wide runs the flash kernel. */
    private static boolean flash(int headSize) {
        return headSize == 64 || headSize == 96 || headSize == 128;
    }

    /**
     * Whether a head this wide runs the fragment attention: 128, 96 or 64 wide, on fragments,
     * unless {@code -Djitllm.prefill.fragmentAttention=false}.
     */
    private static boolean fragments(int headSize) {
        return (headSize == 128 || headSize == 96 || headSize == 64)
                && PrefillFragments.enabled()
                && !"false"
                        .equalsIgnoreCase(System.getProperty("jitllm.prefill.fragmentAttention"));
    }

    /** The parts the fragment attention splits each 64-row block's keys into, for {@code rows}. */
    private static int splits(int rows, int heads) {
        int groups = rows / FragmentAttentionKernels.ROWS * heads;
        return Math.max(1, Math.min(MAX_SPLITS, (TARGET_GROUPS + groups - 1) / groups));
    }

    /**
     * The partial rows ({@code splits x rows}) the fragment attention needs at its widest over
     * {@code rows} and every narrower attention of whole tiles.
     */
    private static long partialRows(int rows, int heads) {
        long most = 0;
        for (int r = TILE; r <= rows; r += TILE) {
            most = Math.max(most, (long) splits(r, heads) * r);
        }
        return most;
    }

    /** The device bytes {@link #TensorCoreBatchAttention} allocates for this shape. */
    public static long bytes(
            int qDim, int kvDim, int headSize, int heads, int rows, int contextLength) {
        int positions = paddedPositions(contextLength);
        if (flash(headSize)) {
            long total = ((long) rows * qDim + 2L * kvDim * positions) * Short.BYTES;
            if (fragments(headSize)) {
                total += partialRows(rows, heads) * (qDim + heads * 2L) * Float.BYTES;
            }
            return total;
        }
        long scoreRows = (long) rows * headsPerPass(heads, rows, positions) * positions;
        long halfs =
                (long) rows * qDim // queries
                        + (long) kvDim * positions // keys
                        + (long) kvDim * positions
                        + valuesPad(headSize, positions) // values, transposed
                        + scoreRows; // probabilities
        long floats = scoreRows + (long) rows * heads * wide(headSize); // scores, output
        return halfs * Short.BYTES + floats * Float.BYTES;
    }

    private static int paddedPositions(int contextLength) {
        return (contextLength + TILE - 1) / TILE * TILE;
    }

    private static int wide(int headSize) {
        return (headSize + TILE - 1) / TILE * TILE;
    }

    private static int valuesPad(int headSize, int positions) {
        int wide = wide(headSize);
        return wide == headSize ? 0 : (wide - headSize) * positions;
    }

    /** The most query heads per pass whose scores fit the budget, a divisor of all of them. */
    private static int headsPerPass(int heads, int rows, int positions) {
        for (int h = heads; h >= 1; h--) {
            if (heads % h == 0 && (long) rows * h * positions * 4 <= SCORES_BUDGET) {
                return h;
            }
        }
        return 1;
    }

    private FloatArray querySource() {
        return querySource != null ? querySource : state.workspace.qkvResultBatch;
    }

    private HalfFloatArray output() {
        return output != null ? output : state.workspace.attnOutFP16;
    }

    /** The device buffers the tasks use, for the layer graphs' transfers. */
    public Object[] buffers() {
        if (fragments) {
            return new Object[] {queries, keys, valuesT, partialO, partialML};
        }
        return flash
                ? new Object[] {queries, keys, valuesT}
                : new Object[] {queries, keys, valuesT, scores, probs, attn};
    }

    // @formatter:off
    /**
     * Appends the attention of cache layer {@code kvLayer} to {@code layer}, reading the queries
     * from the packed {@code qkvResultBatch} rows and writing {@code attnOutFP16}.
     */
    // @formatter:on
    public void appendTasks(TaskGraph layer, KernelContext context, int kvLayer) {
        appendTasks(layer, context, kvLayer, "");
    }

    /** {@link #appendTasks(TaskGraph, KernelContext, int)} with task ids prefixed by {@code tp}. */
    public void appendTasks(TaskGraph layer, KernelContext context, int kvLayer, String tp) {
        appendTasks(layer, context, kvLayer, tp, 0);
    }

    /**
     * {@link #appendTasks(TaskGraph, KernelContext, int, String)} where each row sees only the
     * {@code window} positions up to its own, or all of them with 0. A window needs a head 128 wide
     * and, on matrix fragments, the attention that reads the paged cache.
     */
    public void appendTasks(
            TaskGraph layer, KernelContext context, int kvLayer, String tp, int window) {
        if (window > 0 && (headSize != 128 || (fragments ? !paged() : !flash))) {
            throw new UnsupportedOperationException(
                    "the batched prefill has no sliding-window attention for heads "
                            + headSize
                            + " wide on this device");
        }
        int qkvStride = querySource != null ? queryStride : qDim + 2 * kvDim;
        if (fragments) {
            appendFragmentTasks(layer, context, kvLayer, tp, qkvStride, window);
            return;
        }
        if (flash) {
            appendFlashTasks(layer, context, kvLayer, tp, qkvStride, window);
            return;
        }
        layer.task(
                tp + "attn_gather",
                TensorCoreAttentionKernels::gatherPagedKeyValues,
                context,
                state.workspace.batchStartPosHolder,
                state.workspace.wrapKeyCacheFP16,
                state.workspace.wrapValueCacheFP16,
                keys,
                valuesT,
                kvLayer,
                kvDim,
                headSize,
                state.workspace.wrapBlockTable,
                state.kvBlockCfg,
                state.kvBlockStride,
                paddedPositions);
        layer.task(
                tp + "attn_q16",
                TensorCoreAttentionKernels::queriesToHalf,
                context,
                querySource(),
                queries,
                qDim,
                qkvStride,
                rows * qDim);
        int hp = headsPerPass;
        boolean narrow = wide != headSize;
        for (int pass = 0; pass * hp < heads; pass++) {
            int z0 = pass * hp;
            layer.task(
                    tp + "attn_scores_" + pass,
                    BatchMmaKernels::gemmMMAStrided,
                    context,
                    queries,
                    keys,
                    scores,
                    rows,
                    paddedPositions,
                    headSize,
                    qDim,
                    headSize,
                    hp * paddedPositions,
                    headSize,
                    paddedPositions * headSize,
                    paddedPositions,
                    state.workspace.batchStartPosHolder,
                    1,
                    0,
                    z0,
                    z0,
                    kvMul,
                    0);
            layer.task(
                    tp + "attn_softmax_" + pass,
                    BatchMmaKernels::causalSoftmax,
                    context,
                    state.workspace.batchStartPosHolder,
                    scores,
                    probs,
                    hp,
                    paddedPositions,
                    (float) (1.0 / Math.sqrt(headSize)));
            layer.task(
                    tp + "attn_values_" + pass,
                    BatchMmaKernels::gemmMMAStrided,
                    context,
                    probs,
                    valuesT,
                    attn,
                    rows,
                    wide,
                    paddedPositions,
                    hp * paddedPositions,
                    paddedPositions,
                    narrow ? heads * wide : qDim,
                    paddedPositions,
                    headSize * paddedPositions,
                    wide,
                    state.workspace.batchStartPosHolder,
                    0,
                    1,
                    0,
                    z0,
                    kvMul,
                    z0);
        }
        if (narrow) {
            layer.task(
                    tp + "attn_out16",
                    BatchMmaKernels::narrowHeadsToHalf,
                    context,
                    attn,
                    output(),
                    heads,
                    headSize,
                    wide,
                    rows * qDim);
        } else {
            layer.task(
                    tp + "attn_out16",
                    BatchMmaKernels::toHalf,
                    context,
                    attn,
                    output(),
                    rows * qDim);
        }
    }

    private void appendFlashTasks(
            TaskGraph layer,
            KernelContext context,
            int kvLayer,
            String tp,
            int qkvStride,
            int window) {
        layer.task(
                tp + "attn_gather",
                TensorCoreAttentionKernels::gatherPagedKeysTransposed,
                context,
                state.workspace.batchStartPosHolder,
                state.workspace.wrapKeyCacheFP16,
                state.workspace.wrapValueCacheFP16,
                keys,
                valuesT,
                kvLayer,
                kvDim,
                headSize,
                state.workspace.wrapBlockTable,
                state.kvBlockCfg,
                state.kvBlockStride,
                paddedPositions);
        layer.task(
                tp + "attn_q16",
                TensorCoreAttentionKernels::queriesToHalf,
                context,
                querySource(),
                queries,
                qDim,
                qkvStride,
                rows * qDim);
        if (window > 0) {
            layer.task(
                    tp + "attn_flash",
                    WindowAttentionKernels::prefillTensorCoreHead128Window,
                    context,
                    state.workspace.batchStartPosHolder,
                    queries,
                    keys,
                    valuesT,
                    output(),
                    heads,
                    kvMul,
                    qDim,
                    rows / TensorCoreAttentionKernels.FLASH_ROWS,
                    paddedPositions,
                    (float) (1.0 / Math.sqrt(headSize)),
                    window);
            return;
        }
        layer.task(
                tp + "attn_flash",
                headSize == 64
                        ? TensorCoreAttentionKernels::flashAttentionHead64
                        : headSize == 96
                                ? TensorCoreAttentionKernels::flashAttentionHead96
                                : TensorCoreAttentionKernels::flashAttentionHead128,
                context,
                state.workspace.batchStartPosHolder,
                queries,
                keys,
                valuesT,
                output(),
                heads,
                kvMul,
                qDim,
                rows / TensorCoreAttentionKernels.FLASH_ROWS,
                paddedPositions,
                (float) (1.0 / Math.sqrt(headSize)));
    }

    private void appendFragmentTasks(
            TaskGraph layer,
            KernelContext context,
            int kvLayer,
            String tp,
            int qkvStride,
            int window) {
        if (paged()) {
            layer.task(
                    tp + "attn_q16",
                    TensorCoreAttentionKernels::queriesToHalf,
                    context,
                    querySource(),
                    queries,
                    qDim,
                    qkvStride,
                    rows * qDim);
            layer.task(
                    tp + "attn_vtail",
                    FragmentAttentionKernels::zeroPagedValueTail,
                    context,
                    state.workspace.batchStartPosHolder,
                    state.workspace.wrapValueCacheFP16,
                    kvLayer,
                    kvDim,
                    state.workspace.wrapBlockTable,
                    state.kvBlockCfg,
                    state.kvBlockStride);
            if (window > 0) {
                layer.task(
                        tp + "attn_flash",
                        WindowAttentionKernels::prefillFragmentHead128Window,
                        context,
                        state.workspace.batchStartPosHolder,
                        queries,
                        state.workspace.wrapKeyCacheFP16,
                        state.workspace.wrapValueCacheFP16,
                        partialO,
                        partialML,
                        heads,
                        kvMul,
                        qDim,
                        rows / FragmentAttentionKernels.ROWS,
                        splits,
                        (float) (1.0 / Math.sqrt(headSize)),
                        kvLayer,
                        kvDim,
                        state.workspace.wrapBlockTable,
                        state.kvBlockCfg,
                        state.kvBlockStride,
                        window);
            } else {
                layer.task(
                        tp + "attn_flash",
                        FragmentAttentionKernels::flashHead128Paged,
                        context,
                        state.workspace.batchStartPosHolder,
                        queries,
                        state.workspace.wrapKeyCacheFP16,
                        state.workspace.wrapValueCacheFP16,
                        partialO,
                        partialML,
                        heads,
                        kvMul,
                        qDim,
                        rows / FragmentAttentionKernels.ROWS,
                        splits,
                        (float) (1.0 / Math.sqrt(headSize)),
                        kvLayer,
                        kvDim,
                        state.workspace.wrapBlockTable,
                        state.kvBlockCfg,
                        state.kvBlockStride);
            }
            appendCombine(layer, context, tp);
            return;
        }
        layer.task(
                tp + "attn_gather",
                FragmentAttentionKernels::gatherPagedKeyValues,
                context,
                state.workspace.batchStartPosHolder,
                state.workspace.wrapKeyCacheFP16,
                state.workspace.wrapValueCacheFP16,
                keys,
                valuesT,
                kvLayer,
                kvDim,
                headSize,
                state.workspace.wrapBlockTable,
                state.kvBlockCfg,
                state.kvBlockStride,
                paddedPositions);
        layer.task(
                tp + "attn_q16",
                TensorCoreAttentionKernels::queriesToHalf,
                context,
                querySource(),
                queries,
                qDim,
                qkvStride,
                rows * qDim);
        if (headSize == 64 || headSize == 96) {
            layer.task(
                    tp + "attn_flash",
                    headSize == 64
                            ? FragmentAttentionKernels::flashHead64
                            : FragmentAttentionKernels::flashHead96,
                    context,
                    state.workspace.batchStartPosHolder,
                    queries,
                    keys,
                    valuesT,
                    partialO,
                    partialML,
                    heads,
                    kvMul,
                    qDim,
                    rows / FragmentAttentionKernels.ROWS,
                    paddedPositions,
                    splits,
                    (float) (1.0 / Math.sqrt(headSize)));
        } else if (LOCAL_SOFTMAX) {
            layer.task(
                    tp + "attn_flash",
                    FragmentAttentionKernels::flashHead128LocalSoftmax,
                    context,
                    state.workspace.batchStartPosHolder,
                    queries,
                    keys,
                    valuesT,
                    partialO,
                    partialML,
                    heads,
                    kvMul,
                    qDim,
                    rows / FragmentAttentionKernels.ROWS,
                    paddedPositions,
                    splits,
                    (float) (1.0 / Math.sqrt(headSize)));
        } else {
            layer.task(
                    tp + "attn_flash",
                    FragmentAttentionKernels::flashHead128,
                    context,
                    state.workspace.batchStartPosHolder,
                    queries,
                    keys,
                    valuesT,
                    partialO,
                    partialML,
                    heads,
                    kvMul,
                    qDim,
                    rows / FragmentAttentionKernels.ROWS,
                    paddedPositions,
                    splits,
                    (float) (1.0 / Math.sqrt(headSize)));
        }
        appendCombine(layer, context, tp);
    }

    private void appendCombine(TaskGraph layer, KernelContext context, String tp) {
        layer.task(
                tp + "attn_combine",
                FragmentAttentionKernels::combine,
                context,
                state.workspace.batchStartPosHolder,
                partialO,
                partialML,
                output(),
                heads,
                qDim,
                rows,
                splits,
                headSize);
    }

    /** Registers the grids of {@link #appendTasks} for the layer graph named {@code graph}. */
    public void addGrids(GridScheduler scheduler, String graph) {
        addGrids(scheduler, graph, "");
    }

    /** {@link #addGrids(GridScheduler, String)} for task ids prefixed by {@code tp}. */
    public void addGrids(GridScheduler scheduler, String graph, String tp) {
        String p = graph + "." + tp;
        if (!paged()) {
            scheduler.addWorkerGrid(p + "attn_gather", elementwise(paddedPositions * kvDim));
        } else {
            scheduler.addWorkerGrid(
                    p + "attn_vtail", elementwise(FragmentAttentionKernels.TAIL_ROWS * kvDim));
        }
        scheduler.addWorkerGrid(p + "attn_q16", elementwise(rows * qDim));
        if (fragments) {
            int threads = FragmentAttentionKernels.THREADS;
            WorkerGrid1D grid =
                    new WorkerGrid1D(
                            rows / FragmentAttentionKernels.ROWS * heads * splits * threads);
            grid.setLocalWork(threads, 1, 1);
            scheduler.addWorkerGrid(p + "attn_flash", grid);
            scheduler.addWorkerGrid(p + "attn_combine", elementwise(rows * qDim));
            return;
        }
        if (flash) {
            int threads = TensorCoreAttentionKernels.FLASH_THREADS;
            WorkerGrid1D grid =
                    new WorkerGrid1D(
                            rows / TensorCoreAttentionKernels.FLASH_ROWS * heads * threads);
            grid.setLocalWork(threads, 1, 1);
            scheduler.addWorkerGrid(p + "attn_flash", grid);
            return;
        }
        int hp = headsPerPass;
        for (int pass = 0; pass * hp < heads; pass++) {
            scheduler.addWorkerGrid(p + "attn_scores_" + pass, mmaGrid(rows, paddedPositions, hp));
            WorkerGrid1D softmax = new WorkerGrid1D(rows * hp * BatchMmaKernels.GROUP);
            softmax.setLocalWork(BatchMmaKernels.GROUP, 1, 1);
            scheduler.addWorkerGrid(p + "attn_softmax_" + pass, softmax);
            scheduler.addWorkerGrid(p + "attn_values_" + pass, mmaGrid(rows, wide, hp));
        }
        scheduler.addWorkerGrid(p + "attn_out16", elementwise(rows * qDim));
    }

    private static WorkerGrid mmaGrid(int m, int n, int batches) {
        WorkerGrid3D grid = new WorkerGrid3D((m / TILE) * 256, n / TILE, batches);
        grid.setLocalWork(256, 1, 1);
        return grid;
    }

    private static WorkerGrid elementwise(int n) {
        return WorkerGridFactory.genericWorker((n + 255) / 256 * 256, 256);
    }
}

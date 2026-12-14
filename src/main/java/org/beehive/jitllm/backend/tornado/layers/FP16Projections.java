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
import java.util.LinkedHashMap;
import java.util.Map;
import org.beehive.jitllm.backend.tornado.device.TornadoDevices;
import org.beehive.jitllm.backend.tornado.kernels.Qwen35MMAKernels;
import org.beehive.jitllm.backend.tornado.kernels.TransformerBatchPrefillKernels;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsIQ4_XS;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsQ4_0;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsQ4_1;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsQ4_K;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsQ5_0;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsQ5_K;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsQ6_K;
import org.beehive.jitllm.backend.tornado.plan.prepacking.WeightPrepacking;
import org.beehive.jitllm.backend.tornado.scheduling.WorkerGridFactory;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.runtime.backend.BackendId;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.beehive.jitllm.runtime.tensor.DataType;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

// @formatter:off
/**
 * The projections of a tensor-core batched prefill as FP16 GEMMs over one contiguous buffer per
 * GEMM: each weight decoded (Q8_0) or copied (F16) into it after the one before, then one GEMM over
 * all of them. cuBLAS multiplies one matrix per call, and this buffer is what lets the F16 Q, K and
 * V, or gate and up, go through it as one call:
 *
 * <pre>
 *   Model weights: 3 arrays               Contiguous buffer: 1 array
 *
 *   wq  +------------+                    +------------+  row 0
 *       | qDim rows  |                    | wq rows    |
 *       +------------+                    +------------+  row qDim
 *                                         | wk rows    |
 *   wk  +------------+                    +------------+  row qDim + kvDim
 *       | kvDim rows |                    | wv rows    |
 *       +------------+                    +------------+  row qDim + 2 * kvDim
 *
 *   wv  +------------+
 *       | kvDim rows |
 *       +------------+
 *
 *   One GEMM over the buffer fills each batch row with all three results, side by side:
 *
 *       +-------------+-------------+-------------+
 *       | q (qDim)    | k (kvDim)   | v (kvDim)   |
 *       +-------------+-------------+-------------+
 * </pre>
 *
 * <p>The Q8_0 GEMM decodes every weight again for every 128-row tile of the batch, inside its inner
 * loop. Decoding once per chunk costs one pass over the weights and runs the GEMM at the FP16 rate.
 * The scratch is the size of the widest projection the caller multiplies.
 *
 * <p>A projection wide enough to fill the device is decoded in the tile order {@link
 * Qwen35MMAKernels#gemmMMATiledB} stages, whose B tiles then arrive by {@code cp.async} from
 * contiguous words. A narrower one is decoded row-major for {@link SplitKGemm}, which splits its
 * depth.
 *
 * <p>When the decoded weights of the whole model fit in {@link #RESIDENT_BYTES}, each projection
 * keeps its own contiguous FP16 copy instead, decoded on the first chunk only: a small model's
 * decode costs a sixth of its prefill, and its FP16 weights are a few gigabytes.
 */
// @formatter:on
public final class FP16Projections {

    /**
     * The FP16 bytes up to which the backend keeps every projection decoded when the policy leaves
     * it the choice and no budget is known. A load that knows its budget resolves the choice
     * against the budget alone ({@code MemoryPreflight.resolveDecodedProjections}).
     */
    public static final long RESIDENT_BYTES = 6L << 30;

    /**
     * Whether a batched prefill under {@code policy} keeps resident decoded copies of layers that
     * hold {@code weights} weights.
     */
    public static boolean resident(ExecutionPolicy policy, long weights) {
        return switch (policy.decodedProjections()) {
            case RESIDENT -> true;
            case PER_CHUNK -> false;
            case BACKEND -> residentBytes(weights) <= RESIDENT_BYTES;
        };
    }

    /** The device bytes of resident FP16 copies of {@code weights} weights. */
    public static long residentBytes(long weights) {
        return 2 * weights;
    }

    /**
     * The device bytes a {@link FP16Projections} allocates besides any resident copies: the
     * per-chunk scratch (when not resident), the decode flags and the split-K partial products.
     */
    public static long workspaceBytes(
            boolean resident,
            long widest,
            int rows,
            int widestSplit,
            int projectionCalls,
            boolean nativeGemm) {
        return 2 * (resident ? 1 : widest)
                + (long) (projectionCalls + 1) * Integer.BYTES
                + SplitKGemm.bytes(rows, widestSplit, nativeGemm);
    }

    private final KernelContext context;
    private final WeightPrepacking prepacking;
    private final HalfFloatArray contiguousScratch;
    private final SplitKGemm gemm;
    private final Map<String, Integer> decodeTasks = new LinkedHashMap<>();
    private final java.util.List<String> markTasks = new java.util.ArrayList<>();
    private final boolean resident;
    private final IntArray decoded;
    private final int neverDecoded;
    private int nextFlag;

    /** A resident copy and its decode flag. */
    private record Copy(HalfFloatArray weights, int flag) {}

    /** The resident copies, by the first weight each holds. */
    private final Map<TornadoTensor, Copy> copies;

    /**
     * Whether these are the narrow family's, which take the primary's copies ({@link #narrowed}).
     */
    private final boolean narrow;

    /**
     * @param prepacking the plan's weight prepacking: a prepacked weight has no FP16 decode here
     * @param widest the most weights one projection call multiplies, all its tensors together
     * @param rows the padded batch, the GEMMs' row count
     * @param widestSplit the widest output a split projection writes
     */
    public FP16Projections(
            KernelContext context,
            WeightPrepacking prepacking,
            long widest,
            int rows,
            int widestSplit,
            boolean resident,
            int projectionCalls,
            boolean nativeGemm) {
        this.context = context;
        this.prepacking = prepacking;
        this.resident = resident;
        // One flag per resident projection, and a last one never set for the per-chunk decodes.
        this.decoded = new IntArray(projectionCalls + 1);
        this.neverDecoded = projectionCalls;
        this.contiguousScratch = new HalfFloatArray(resident ? 1 : Math.toIntExact(widest));
        this.gemm = new SplitKGemm(context, rows, widestSplit, nativeGemm);
        this.copies = new IdentityHashMap<>();
        this.narrow = false;
    }

    /** {@code wider}'s projections, copies, flags and scratch, multiplied by {@code gemm}. */
    private FP16Projections(FP16Projections wider, SplitKGemm gemm) {
        this.context = wider.context;
        this.prepacking = wider.prepacking;
        this.resident = wider.resident;
        this.decoded = wider.decoded;
        this.neverDecoded = wider.neverDecoded;
        this.contiguousScratch = wider.contiguousScratch;
        this.gemm = gemm;
        this.copies = wider.copies;
        this.narrow = true;
    }

    /**
     * These projections, their resident copies, decode flags and scratch, multiplied over {@code
     * rows} and split as this one splits them ({@link SplitKGemm#narrowed}): for the narrow family
     * ({@link PrefillFamily}), whose graphs bind them from this one's.
     */
    public FP16Projections narrowed(int rows, int widestSplit) {
        return new FP16Projections(this, gemm.narrowed(rows, widestSplit));
    }

    /** The buffers, which every layer graph transfers or consumes with its intermediates. */
    public Object[] buffers() {
        return new Object[] {contiguousScratch, gemm.partial(), decoded};
    }

    // @formatter:off
    /**
     * {@code c[m][N] = a[m][k] . [W_0 | W_1 | ...]^T} as task {@code task}: each Q8_0 weight
     * ({@code [N_i][k]}, row-major) decoded into the scratch after the one before it, then one FP16
     * GEMM over their rows, so the output columns are the weights' rows in order. The GEMM's grid
     * is the caller's, under {@code task}; {@link #addGrids} registers the decode tasks'.
     */
    // @formatter:on
    public void project(
            TaskGraph layer,
            String task,
            HalfFloatArray a,
            FloatArray c,
            int m,
            int k,
            TornadoTensor... ws) {
        if (perWeightNative(ws)) {
            // F16 weights need no decode: each goes through the library as it is, into its own
            // columns of c, instead of being copied into the scratch beside the others first.
            int rows = 0;
            for (TornadoTensor w : ws) {
                rows += Math.toIntExact(elements(w) / k);
            }
            int column = 0;
            for (int i = 0; i < ws.length; i++) {
                int n = Math.toIntExact(elements(ws[i]) / k);
                gemm.gemmInto(
                        layer,
                        i == 0 ? task : task + "Part" + i,
                        a,
                        ws[i].asHalfFloatArray(),
                        c,
                        m,
                        n,
                        k,
                        rows,
                        column);
                column += n;
            }
            return;
        }
        // Q8_0 weights go to the fragment GEMM as they are, resident copies or not: reading the
        // blocks costs less than reading a decoded copy, and no copy is made.
        if (q8InKernel(ws, k)) {
            int n0 = Math.toIntExact(elements(ws[0]) / k);
            int n1 = ws.length > 1 ? Math.toIntExact(elements(ws[1]) / k) : 0;
            int columns = 0;
            for (TornadoTensor w : ws) {
                columns += Math.toIntExact(elements(w) / k);
            }
            if (gemm.q8Fragments(m, columns, k)) {
                gemm.gemmQ8(
                        layer,
                        task,
                        a,
                        ws[0].asByteArray(),
                        ws[ws.length > 1 ? 1 : 0].asByteArray(),
                        ws[ws.length - 1].asByteArray(),
                        n0,
                        n1,
                        c,
                        m,
                        columns,
                        k);
                return;
            }
        }
        HalfFloatArray b = contiguousScratch;
        int flag = 0;
        if (resident) {
            // The narrow family multiplies the same weights: it takes the primary's copy and flag.
            Copy copy = narrow ? copies.get(ws[0]) : null;
            if (copy == null) {
                if (narrow) {
                    throw new IllegalStateException(
                            "the narrow family multiplies weights the primary has no copy of: "
                                    + task);
                }
                long total = 0;
                for (TornadoTensor w : ws) {
                    total += elements(w);
                }
                copy = new Copy(new HalfFloatArray(Math.toIntExact(total)), nextFlag++);
                copies.put(ws[0], copy);
            }
            b = copy.weights();
            layer.transferToDevice(DataTransferMode.FIRST_EXECUTION, b);
            flag = copy.flag();
        }
        long total = 0;
        boolean wholeRowBlocks = k % 32 == 0;
        for (TornadoTensor w : ws) {
            if (prepacking.prepacked(w)) {
                throw WeightPrepacking.noPrepackedKernel("Q8_0 batch-prefill task '" + task + "'");
            }
            long elements = elements(w);
            total += elements;
            wholeRowBlocks &= (elements / k) % 128 == 0;
        }
        int columns = Math.toIntExact(total / k);
        boolean tileDecodable = true;
        for (TornadoTensor w : ws) {
            tileDecodable &= w.dataType() != DataType.F16;
        }
        if (tileDecodable
                && !gemm.nativeGemm()
                && wholeRowBlocks
                && m % 128 == 0
                && gemm.tiled(m, columns, k)) {
            projectTiled(layer, task, a, c, m, k, b, resident ? flag : neverDecoded, ws);
            return;
        }
        int offset = 0;
        for (int i = 0; i < ws.length; i++) {
            if (prepacking.prepacked(ws[i])) {
                throw WeightPrepacking.noPrepackedKernel("Q8_0 batch-prefill task '" + task + "'");
            }
            int n = (int) elements(ws[i]);
            String decode = task + "Decode" + i;
            if (ws[i].dataType() == DataType.F16) {
                layer.task(
                        decode,
                        TransformerBatchPrefillKernels::copyFP16Once,
                        context,
                        ws[i].asHalfFloatArray(),
                        b,
                        offset,
                        n,
                        decoded,
                        resident ? flag : neverDecoded);
            } else if (decodesOnceOnly(ws[i])) {
                // Q4_0, Q4_1, Q5_0, Q5_K and IQ4_XS have the decode-once form only; a per-chunk
                // decode passes it the flag that is never set.
                layer.task(
                        decode,
                        switch (ws[i].dataType()) {
                            case Q4_0 -> TransformerComputeKernelsQ4_0::dequantizeQ4_0ToFP16Once;
                            case Q4_1 -> TransformerComputeKernelsQ4_1::dequantizeQ4_1ToFP16Once;
                            case Q5_0 -> TransformerComputeKernelsQ5_0::dequantizeQ5_0ToFP16Once;
                            case IQ4_XS ->
                                    TransformerComputeKernelsIQ4_XS::dequantizeIQ4_XSToFP16Once;
                            default -> TransformerComputeKernelsQ5_K::dequantizeQ5_KToFP16Once;
                        },
                        context,
                        ws[i].asByteArray(),
                        b,
                        offset,
                        n,
                        decoded,
                        resident ? flag : neverDecoded);
            } else if (ws[i].dataType() == DataType.Q4_K || ws[i].dataType() == DataType.Q6_K) {
                boolean q4k = ws[i].dataType() == DataType.Q4_K;
                if (resident) {
                    layer.task(
                            decode,
                            q4k
                                    ? TransformerComputeKernelsQ4_K::dequantizeQ4_KToFP16Once
                                    : TransformerComputeKernelsQ6_K::dequantizeQ6_KToFP16Once,
                            context,
                            ws[i].asByteArray(),
                            b,
                            offset,
                            n,
                            decoded,
                            flag);
                } else {
                    layer.task(
                            decode,
                            q4k
                                    ? TransformerComputeKernelsQ4_K::dequantizeQ4_KToFP16
                                    : TransformerComputeKernelsQ6_K::dequantizeQ6_KToFP16,
                            context,
                            ws[i].asByteArray(),
                            b,
                            offset,
                            n);
                }
            } else if (resident) {
                layer.task(
                        decode,
                        TransformerBatchPrefillKernels::dequantizeQ8_0ToFP16Once,
                        context,
                        ws[i].asByteArray(),
                        b,
                        offset,
                        n,
                        decoded,
                        flag);
            } else {
                layer.task(
                        decode,
                        TransformerBatchPrefillKernels::dequantizeQ8_0ToFP16,
                        context,
                        ws[i].asByteArray(),
                        b,
                        offset,
                        n);
            }
            boolean striding =
                    resident || ws[i].dataType() == DataType.F16 || decodesOnceOnly(ws[i]);
            // The per-chunk Q4_K and Q6_K decoders take four weights per lane.
            boolean quads = ws[i].dataType() == DataType.Q4_K || ws[i].dataType() == DataType.Q6_K;
            decodeTasks.put(
                    layer.getTaskGraphName() + "." + decode,
                    striding
                            ? Math.min(n, TransformerBatchPrefillKernels.DECODE_ONCE_LANES)
                            : quads ? n / 4 : n);
            offset += n;
        }
        if (resident) {
            String mark = task + "Decoded";
            layer.task(mark, TransformerBatchPrefillKernels::markDecoded, context, decoded, flag);
            markTasks.add(layer.getTaskGraphName() + "." + mark);
        }
        gemm.gemm(layer, task, a, b, c, m, offset / k, k);
    }

    /**
     * {@code -Djitllm.prefill.q8InKernel=false}: decode per-chunk Q8_0 weights into the scratch first
     * instead of inside the fragment GEMM.
     */
    private static final boolean Q8_IN_KERNEL =
            !"false".equalsIgnoreCase(System.getProperty("jitllm.prefill.q8InKernel"));

    // @formatter:off
    /**
     * Whether the weights go to {@link SplitKGemm#gemmQ8} as they are: one to
     * three Q8_0 tensors of whole 128-row tiles over whole Q8_0 blocks, none prepacked. The kernel
     * reads 34 bytes per 32 weights where the FP16 GEMM reads 64 from a resident copy or from a
     * scratch decoded per chunk (Mistral-7B Q8_0 pp2048 on an R9700: 4703 tok/s against 4455
     * resident and 2908 per chunk).
     */
    // @formatter:on
    private boolean q8InKernel(TornadoTensor[] ws, int k) {
        if (!Q8_IN_KERNEL || ws.length > 3 || k % 32 != 0) {
            return false;
        }
        for (TornadoTensor w : ws) {
            if (w.dataType() != DataType.Q8_0
                    || prepacking.prepacked(w)
                    || (elements(w) / k) % 128 != 0) {
                return false;
            }
        }
        return true;
    }

    /**
     * On HIP, F16 weights multiplied by the native GEMM without a resident copy go one GEMM per
     * weight rather than through the per-chunk copy; {@code -Djitllm.prefill.f16PerWeightGemm=false}
     * restores the copy.
     */
    private static final boolean PER_WEIGHT_F16 =
            !"false".equals(System.getProperty("jitllm.prefill.f16PerWeightGemm"));

    private boolean perWeightNative(TornadoTensor... ws) {
        if (resident || !PER_WEIGHT_F16 || !gemm.nativeGemm() || !hip()) {
            return false;
        }
        for (TornadoTensor w : ws) {
            if (w.dataType() != DataType.F16 || prepacking.prepacked(w)) {
                return false;
            }
        }
        return true;
    }

    private static boolean hip() {
        try {
            return BackendId.HIP.equals(TornadoDevices.target().backend());
        } catch (RuntimeException | LinkageError e) {
            return false;
        }
    }

    /** Whether {@code w}'s type has only the decode-once FP16 decoder. */
    private static boolean decodesOnceOnly(TornadoTensor w) {
        DataType type = w.dataType();
        return type == DataType.Q4_0
                || type == DataType.Q4_1
                || type == DataType.Q5_0
                || type == DataType.Q5_K
                || type == DataType.IQ4_XS;
    }

    /**
     * Weights in {@code w}: FP16; Q8_0, Q4_0, Q4_1 and Q5_0 at 34, 18, 20 and 22 bytes to 32
     * weights; Q4_K, Q5_K, Q6_K and IQ4_XS at 144, 176, 210 and 136 bytes to 256.
     */
    private static long elements(TornadoTensor w) {
        return switch (w.dataType()) {
            case F16 -> w.asHalfFloatArray().getSize();
            case Q4_0 -> (long) w.asByteArray().getSize() / 18 * 32;
            case Q4_1 -> (long) w.asByteArray().getSize() / 20 * 32;
            case Q5_0 -> (long) w.asByteArray().getSize() / 22 * 32;
            case Q4_K -> (long) w.asByteArray().getSize() / 144 * 256;
            case Q5_K -> (long) w.asByteArray().getSize() / 176 * 256;
            case Q6_K -> (long) w.asByteArray().getSize() / 210 * 256;
            case IQ4_XS -> (long) w.asByteArray().getSize() / 136 * 256;
            default -> (long) w.asByteArray().getSize() / 34 * 32;
        };
    }

    /**
     * The tile-order decodes of {@code ws} (any quantized type) into {@code b}, then {@code
     * gemmMMATiledB}.
     */
    private void projectTiled(
            TaskGraph layer,
            String task,
            HalfFloatArray a,
            FloatArray c,
            int m,
            int k,
            HalfFloatArray b,
            int flag,
            TornadoTensor... ws) {
        int offset = 0;
        for (int i = 0; i < ws.length; i++) {
            int n = (int) elements(ws[i]);
            String decode = task + "Decode" + i;
            layer.task(
                    decode,
                    switch (ws[i].dataType()) {
                        case Q4_0 -> Qwen35MMAKernels::dequantizeQ4_0ToFP16Tiled;
                        case Q4_1 -> Qwen35MMAKernels::dequantizeQ4_1ToFP16Tiled;
                        case Q5_0 -> Qwen35MMAKernels::dequantizeQ5_0ToFP16Tiled;
                        case Q4_K -> Qwen35MMAKernels::dequantizeQ4_KToFP16Tiled;
                        case Q5_K -> Qwen35MMAKernels::dequantizeQ5_KToFP16Tiled;
                        case Q6_K -> Qwen35MMAKernels::dequantizeQ6_KToFP16Tiled;
                        case IQ4_XS -> Qwen35MMAKernels::dequantizeIQ4_XSToFP16Tiled;
                        default -> Qwen35MMAKernels::dequantizeQ8_0ToFP16Tiled;
                    },
                    context,
                    ws[i].asByteArray(),
                    b,
                    offset,
                    n,
                    k,
                    decoded,
                    flag);
            decodeTasks.put(
                    layer.getTaskGraphName() + "." + decode,
                    Math.min(n, Qwen35MMAKernels.TILED_DECODE_LANES));
            offset += n;
        }
        if (resident) {
            String mark = task + "Decoded";
            layer.task(mark, TransformerBatchPrefillKernels::markDecoded, context, decoded, flag);
            markTasks.add(layer.getTaskGraphName() + "." + mark);
        }
        gemm.gemmTiled(layer, task, a, b, c, m, offset / k, k);
    }

    /**
     * Registers the grids of the decode tasks and the split projections {@link #project} added,
     * replacing the caller's grid for a split projection. Call after the caller's grids.
     */
    public void addGrids(GridScheduler scheduler) {
        decodeTasks.forEach(
                (name, n) ->
                        scheduler.addWorkerGrid(
                                name, WorkerGridFactory.genericWorker((n + 255) / 256 * 256, 256)));
        markTasks.forEach(
                name -> scheduler.addWorkerGrid(name, WorkerGridFactory.genericWorker(1, 1)));
        gemm.addGrids(scheduler);
    }

    /** Whether the projections run as cuBLAS GEMMs rather than jitllm's kernels. */
    public boolean nativeGemm() {
        return gemm.nativeGemm();
    }
}

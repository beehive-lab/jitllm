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
package org.beehive.jitllm.backend.tornado.kernels;

import static org.junit.Assert.assertTrue;
import static org.junit.Assume.assumeTrue;

import java.util.Arrays;
import java.util.Collections;
import java.util.Locale;
import java.util.Random;
import org.beehive.jitllm.backend.tornado.TensorCoreSupport;
import org.beehive.jitllm.backend.tornado.scheduling.LaneAttentionPolicy;
import org.beehive.jitllm.backend.tornado.scheduling.WorkerGridFactory;
import org.beehive.jitllm.model.nemochonk.NemochonkConfiguration;
import org.junit.Test;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.WorkerGrid;
import uk.ac.manchester.tornado.api.WorkerGrid1D;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.types.HalfFloat;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

// @formatter:off
/**
 * {@code nemochonk}'s decode attention at its own shape, sixteen 256-wide query heads over one
 * key/value head, on a paged cache whose pages are shuffled: the split-KV kernels plus their
 * combine against an FP64 reference and against the one-workgroup-per-head kernels they replace,
 * over the FP16 cache (a warp per head and split) and the FP32 one (eight warps per head and
 * split).
 *
 * <p>The split kernels must be no further from FP64 than the per-head kernels, at depths from one
 * position (most splits empty) to past a page boundary and the model's 2048-position limit.
 */
// @formatter:on
public class NemochonkDecodeAttentionAccelTest {

    private static final int HEADS = 16;
    private static final int HEAD_SIZE = 256;
    private static final int KV_DIM = NemochonkConfiguration.KEY_VALUE_HEADS * HEAD_SIZE;
    private static final int KV_MUL = HEADS / NemochonkConfiguration.KEY_VALUE_HEADS;
    private static final int BLOCK_SIZE = 16;
    private static final int SPLITS = NemochonkConfiguration.DECODE_ATTENTION_SPLITS;
    private static final int[] DEPTHS = {1, 2, 31, 33, 100, 361, 512, 1000, 2048};

    /** A paged single-slot cache of {@code seqLen} positions, in both precisions. */
    private static final class Store {
        final int seqLen;
        final int blockCfg;
        final int blockStride;
        final IntArray blockTable;
        final FloatArray keys;
        final FloatArray values;
        final HalfFloatArray keysFP16;
        final HalfFloatArray valuesFP16;

        Store(int seqLen, long seed) {
            this.seqLen = seqLen;
            int blocksPerSlot = (seqLen + BLOCK_SIZE - 1) / BLOCK_SIZE + 1;
            blockCfg = BLOCK_SIZE | (blocksPerSlot << 16);
            blockStride = BLOCK_SIZE * KV_DIM;
            int physical = blocksPerSlot + 3;
            Random rng = new Random(seed);
            keys = new FloatArray(physical * blockStride);
            values = new FloatArray(physical * blockStride);
            keysFP16 = new HalfFloatArray(physical * blockStride);
            valuesFP16 = new HalfFloatArray(physical * blockStride);
            for (int i = 0; i < keys.getSize(); i++) {
                // Rounded to half first, so both precisions hold the same values.
                float k = new HalfFloat((float) rng.nextGaussian() * 0.5f).getFloat32();
                float v = new HalfFloat((float) rng.nextGaussian()).getFloat32();
                keys.set(i, k);
                values.set(i, v);
                keysFP16.set(i, new HalfFloat(k));
                valuesFP16.set(i, new HalfFloat(v));
            }
            Integer[] pages = new Integer[physical];
            for (int i = 0; i < physical; i++) {
                pages[i] = i;
            }
            Collections.shuffle(Arrays.asList(pages), rng);
            blockTable = new IntArray(blocksPerSlot);
            for (int i = 0; i < blocksPerSlot; i++) {
                blockTable.set(i, pages[i]);
            }
        }

        int base(int p) {
            return blockTable.get(p / BLOCK_SIZE) * blockStride + (p % BLOCK_SIZE) * KV_DIM;
        }
    }

    private static FloatArray queries(long seed) {
        Random rng = new Random(seed);
        FloatArray q = new FloatArray(HEADS * HEAD_SIZE);
        for (int i = 0; i < q.getSize(); i++) {
            float v = (float) rng.nextGaussian();
            // A few large components, so some positions dominate their head's softmax.
            q.set(i, rng.nextInt(64) == 0 ? v * 6.0f : v);
        }
        return q;
    }

    private static double[] reference(Store store, FloatArray q) {
        double[] out = new double[HEADS * HEAD_SIZE];
        double invSqrt = 1.0 / Math.sqrt(HEAD_SIZE);
        for (int h = 0; h < HEADS; h++) {
            double[] scores = new double[store.seqLen];
            double max = Double.NEGATIVE_INFINITY;
            for (int p = 0; p < store.seqLen; p++) {
                int base = store.base(p);
                double s = 0;
                for (int d = 0; d < HEAD_SIZE; d++) {
                    s += (double) q.get(h * HEAD_SIZE + d) * store.keys.get(base + d);
                }
                scores[p] = s * invSqrt;
                max = Math.max(max, scores[p]);
            }
            double sum = 0;
            for (int p = 0; p < store.seqLen; p++) {
                scores[p] = Math.exp(scores[p] - max);
                sum += scores[p];
            }
            for (int p = 0; p < store.seqLen; p++) {
                int base = store.base(p);
                double weight = scores[p] / sum;
                for (int d = 0; d < HEAD_SIZE; d++) {
                    out[h * HEAD_SIZE + d] += weight * store.values.get(base + d);
                }
            }
        }
        return out;
    }

    private static IntArray position(Store store) {
        IntArray position = new IntArray(2);
        position.set(0, store.seqLen - 1);
        position.set(1, 0);
        return position;
    }

    private static FloatArray execute(TaskGraph graph, FloatArray xb, GridScheduler scheduler) {
        graph.transferToHost(DataTransferMode.EVERY_EXECUTION, xb);
        try (TornadoExecutionPlan plan = new TornadoExecutionPlan(graph.snapshot())) {
            plan.withGridScheduler(scheduler).execute();
        } catch (Exception e) {
            throw new IllegalStateException(e);
        }
        return xb;
    }

    private static FloatArray perHead(Store store, FloatArray q, boolean fp16) {
        FloatArray xb = new FloatArray(HEADS * HEAD_SIZE);
        xb.init(Float.NaN);
        IntArray position = position(store);
        String name = "perHead" + (fp16 ? "16_" : "32_") + store.seqLen;
        TaskGraph graph = new TaskGraph(name);
        if (fp16) {
            graph.transferToDevice(
                            DataTransferMode.EVERY_EXECUTION,
                            q,
                            store.keysFP16,
                            store.valuesFP16,
                            position,
                            store.blockTable,
                            xb)
                    .task(
                            "a",
                            TransformerPagedKvKernels::processHeadsFlashAttentionFP16Paged,
                            new KernelContext(),
                            q,
                            store.keysFP16,
                            store.valuesFP16,
                            xb,
                            HEADS,
                            HEAD_SIZE,
                            KV_DIM,
                            KV_MUL,
                            position,
                            0,
                            store.blockTable,
                            store.blockCfg,
                            store.blockStride);
        } else {
            graph.transferToDevice(
                            DataTransferMode.EVERY_EXECUTION,
                            q,
                            store.keys,
                            store.values,
                            position,
                            store.blockTable,
                            xb)
                    .task(
                            "a",
                            TransformerPagedKvKernels::processHeadsFlashAttentionPaged,
                            new KernelContext(),
                            q,
                            store.keys,
                            store.values,
                            xb,
                            HEADS,
                            HEAD_SIZE,
                            KV_DIM,
                            KV_MUL,
                            position,
                            0,
                            store.blockTable,
                            store.blockCfg,
                            store.blockStride);
        }
        GridScheduler scheduler = new GridScheduler();
        scheduler.addWorkerGrid(
                name + ".a", WorkerGridFactory.createAttentionWorker(HEADS, HEAD_SIZE));
        return execute(graph, xb, scheduler);
    }

    private static FloatArray split(Store store, FloatArray q, boolean fp16) {
        FloatArray xb = new FloatArray(HEADS * HEAD_SIZE);
        xb.init(Float.NaN);
        FloatArray att = new FloatArray(HEADS * SPLITS * (HEAD_SIZE + 2));
        att.init(Float.NaN);
        IntArray position = position(store);
        String name = "split" + (fp16 ? "16_" : "32_") + store.seqLen;
        TaskGraph graph = new TaskGraph(name);
        WorkerGrid splitWorker;
        if (fp16) {
            graph.transferToDevice(
                            DataTransferMode.EVERY_EXECUTION,
                            q,
                            store.keysFP16,
                            store.valuesFP16,
                            position,
                            store.blockTable,
                            att,
                            xb)
                    .task(
                            "s",
                            TransformerPagedKvKernels
                                    ::processHeadsFlashAttentionSplitKVFP16PagedWarp,
                            new KernelContext(),
                            q,
                            store.keysFP16,
                            store.valuesFP16,
                            att,
                            HEADS,
                            HEAD_SIZE,
                            KV_DIM,
                            KV_MUL,
                            position,
                            0,
                            store.blockTable,
                            store.blockCfg,
                            store.blockStride,
                            SPLITS);
            WorkerGrid1D warps = new WorkerGrid1D(HEADS * SPLITS * 32);
            warps.setLocalWork(32, 1, 1);
            splitWorker = warps;
        } else {
            graph.transferToDevice(
                            DataTransferMode.EVERY_EXECUTION,
                            q,
                            store.keys,
                            store.values,
                            position,
                            store.blockTable,
                            att,
                            xb)
                    .task(
                            "s",
                            TransformerPagedKvKernels
                                    ::processHeadsFlashAttentionSplitKVPagedLaneHead256,
                            new KernelContext(),
                            q,
                            store.keys,
                            store.values,
                            att,
                            HEADS,
                            HEAD_SIZE,
                            KV_DIM,
                            KV_MUL,
                            position,
                            0,
                            store.blockTable,
                            store.blockCfg,
                            store.blockStride,
                            SPLITS);
            splitWorker = LaneAttentionPolicy.head256Worker(HEADS * SPLITS);
        }
        graph.task(
                "c",
                TransformerComputeKernelsLayered::combineSplitKVAttention,
                new KernelContext(),
                att,
                xb,
                HEADS,
                HEAD_SIZE,
                SPLITS);
        GridScheduler scheduler = new GridScheduler();
        scheduler.addWorkerGrid(name + ".s", splitWorker);
        scheduler.addWorkerGrid(
                name + ".c", WorkerGridFactory.createAttentionWorker(HEADS, HEAD_SIZE));
        return execute(graph, xb, scheduler);
    }

    /** {relative L2, max abs} of {@code got} against {@code ref}; every value must be finite. */
    private static double[] errors(FloatArray got, double[] ref, String what) {
        double num = 0;
        double den = 0;
        double maxAbs = 0;
        for (int i = 0; i < ref.length; i++) {
            assertTrue(what + ": not finite at " + i, Float.isFinite(got.get(i)));
            double e = got.get(i) - ref[i];
            num += e * e;
            den += ref[i] * ref[i];
            maxAbs = Math.max(maxAbs, Math.abs(e));
        }
        return new double[] {Math.sqrt(num / den), maxAbs};
    }

    private static void compare(boolean fp16) {
        assumeTrue("CUDA only (warp shuffles)", TensorCoreSupport.isTensorCoreCapableBackend());
        String cache = fp16 ? "FP16" : "FP32";
        for (int depth : DEPTHS) {
            Store store = new Store(depth, 7L + depth);
            FloatArray q = queries(13L + depth);
            double[] ref = reference(store, q);
            double[] old = errors(perHead(store, q, fp16), ref, cache + " per-head " + depth);
            double[] now = errors(split(store, q, fp16), ref, cache + " split " + depth);
            System.out.printf(
                    Locale.ROOT,
                    "[nemochonk-attn] %s depth %4d: per-head relL2 %.3e maxAbs %.3e | split relL2 %.3e maxAbs %.3e%n",
                    cache,
                    depth,
                    old[0],
                    old[1],
                    now[0],
                    now[1]);
            // Both are FP32 arithmetic over the same values, in different orders: the split
            // kernel may not be measurably worse than the kernel it replaces.
            assertTrue(
                    cache + " depth " + depth + ": split relL2 " + now[0] + " vs " + old[0],
                    now[0] <= Math.max(2 * old[0], 1e-6));
            assertTrue(
                    cache + " depth " + depth + ": split maxAbs " + now[1] + " vs " + old[1],
                    now[1] <= Math.max(2 * old[1], 1e-5));
        }
    }

    @Test
    public void theFp16SplitKernelMatchesThePerHeadKernelAtNemochonksShape() {
        compare(true);
    }

    @Test
    public void theFp32SplitKernelMatchesThePerHeadKernelAtNemochonksShape() {
        compare(false);
    }
}

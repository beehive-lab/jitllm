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

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;
import static org.junit.Assume.assumeTrue;

import java.util.List;
import org.beehive.jitllm.backend.tornado.scheduling.LaneAttentionPolicy;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.Parameterized;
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
 * The lane-cooperative attention kernels, at every head width {@link LaneAttentionPolicy} has one
 * for, against a host reference, before any model runs them. The kernel and its grid are the ones
 * the policy hands the layers.
 *
 * <p>The reference is computed on the CPU in FP32 from the <b>same FP16 values the cache holds</b>,
 * so the only differences left are summation order and the transcendental, not quantisation. It is
 * a plain three-pass softmax attention, deliberately not an online one, so that a mistake in the
 * kernel's running-maximum bookkeeping cannot be mirrored by the thing it is checked against.
 *
 * <p>Both halves of the operator are checked: the split partials the kernel writes, for finiteness
 * and for the layout the combine expects, and the combined output. A non-finite value or a wrong
 * shape fails before any numerical metric is computed, because a NaN that reaches a relative error
 * is reported as a small number.
 *
 * <p>Sequence lengths are chosen for the boundaries, not for realism: one and two positions, which
 * leave most splits empty; lengths either side of a warp (32), of the 16-warp block's stride (512),
 * of a page (64) and of an even split; and 512 and 2048 because those are the depths the decode
 * measurements are taken at. The block table is a reversed permutation and the slot is nonzero, so
 * a kernel that assumed physically contiguous pages or slot zero fails here. Q, K and V are three
 * unrelated functions with magnitudes spanning two orders, so a kernel that happened to work on
 * uniform input does not pass.
 *
 * <p>The scaled kernels, which take the score scale as an argument for a family whose attention
 * multiplier is not {@code 1/sqrt(headSize)} (Granite), are checked the same way at every width
 * that has one, with Granite 3.x's multiplier 1/64, which is neither width's {@code 1/sqrt}.
 *
 * <p>Everything that names a TornadoVM type lives in {@link Device}. Surefire looks for a JUnit 3
 * {@code suite()} method on each test class in Maven's own JVM, where TornadoVM is not on the class
 * path (the forked test JVM gets it from the SDK's argfile). A test class whose own methods use
 * TornadoVM types cannot be linked there, and the whole run stops before any test starts.
 */
// @formatter:on
@RunWith(Parameterized.class)
public class LaneAttentionAccelTest {

    @Parameterized.Parameters(name = "head {0}")
    public static List<Integer> headSizes() {
        return List.of(64, 96, 128);
    }

    private final int headSize;
    private final int kvDim;

    public LaneAttentionAccelTest(int headSize) {
        this.headSize = headSize;
        this.kvDim = KV_HEADS * headSize;
    }

    private static final int HEADS = 4;
    private static final int KV_HEADS = 2;
    private static final int KV_MUL = HEADS / KV_HEADS;
    private static final int SPLITS = 8;
    private static final int PAGE = 64;
    private static final int SLOT = 1;
    private static final int SLOTS = 2;

    private static final int[] LENGTHS = {
        1, 2, 5, 16, 31, 32, 33, 63, 64, 65, 127, 128, 129, 257, 511, 512, 513, 2048
    };

    /** Granite 3.x's attention multiplier: neither 1/sqrt(64) nor 1/sqrt(128). */
    private static final float GRANITE_SCORE_SCALE = 1.0f / 64.0f;

    /** Deliberately spread: the largest query element is ~30x the smallest non-zero one. */
    private static float q(int head, int d) {
        return (float) (Math.sin(0.017 * d + 0.31 * head) * (1.0 + 4.0 * ((d + head) % 7)));
    }

    private static float k(int pos, int kvHead, int d) {
        return (float)
                (Math.cos(0.011 * d + 0.007 * pos + 0.9 * kvHead) * (0.05 + 0.5 * ((pos + d) % 5)));
    }

    private static float v(int pos, int kvHead, int d) {
        return (float)
                ((Math.sin(0.019 * d - 0.013 * pos + 0.4 * kvHead) + 0.25) * (0.1 + (d % 11)));
    }

    @Test
    public void theLaneKernelAgreesWithAHostReferenceAtEveryBoundary() throws Exception {
        assumeTrue(
                "this device does not select the lane-cooperative attention kernel",
                LaneAttentionPolicy.laneCooperativeAttention(headSize));
        for (int seqLen : LENGTHS) {
            check(seqLen, false, (float) (1.0 / Math.sqrt(headSize)));
        }
    }

    @Test
    public void theScaledLaneKernelAgreesWithAHostReferenceAtEveryBoundary() throws Exception {
        assumeTrue(
                "this device has no scaled lane-cooperative attention kernel for this width",
                LaneAttentionPolicy.scaledLaneCooperativeAttention(headSize));
        for (int seqLen : LENGTHS) {
            check(seqLen, true, GRANITE_SCORE_SCALE);
        }
    }

    /**
     * Runs the kernel (the scaled one when {@code scaled}) and the combine for {@code seqLen}
     * positions and checks both against the host reference, whose scores are scaled by {@code
     * scale}.
     */
    private void check(int seqLen, boolean scaled, float scale) throws Exception {
        Device.Result r = Device.attend(headSize, kvDim, seqLen, scaled, scale);
        float[] att = r.att();
        float[] xb = r.xb();
        float[] query = r.query();
        float[][][] kHost = r.kHost();
        float[][][] vHost = r.vHost();
        int attSize = HEADS * SPLITS * (headSize + 2);

        // --- shape and finiteness, before any metric ---------------------------------------
        assertEquals("partial buffer size", attSize, att.length);
        assertEquals("output size", HEADS * headSize, xb.length);
        for (int h = 0; h < HEADS; h++) {
            int headBase = h * SPLITS * (headSize + 2);
            int mBase = headBase + SPLITS * headSize;
            int lBase = mBase + SPLITS;
            int chunk = (seqLen + SPLITS - 1) / SPLITS;
            for (int s = 0; s < SPLITS; s++) {
                float ms = att[mBase + s];
                float ls = att[lBase + s];
                boolean empty = s * chunk >= seqLen;
                String at = "seqLen " + seqLen + " head " + h + " split " + s;
                assertTrue(at + ": L must be finite, was " + ls, Float.isFinite(ls));
                if (empty) {
                    assertTrue(
                            at + ": an empty split must be -inf, was " + ms,
                            ms == Float.NEGATIVE_INFINITY);
                    assertEquals(
                            at + ": an empty split's denominator must be zero", 0.0f, ls, 0.0f);
                } else {
                    assertTrue(
                            at + ": a non-empty split's M must be finite, was " + ms,
                            Float.isFinite(ms));
                    assertTrue(
                            at + ": a non-empty split's L must be positive, was " + ls, ls > 0.0f);
                }
                for (int d = 0; d < headSize; d++) {
                    float n = att[headBase + s * headSize + d];
                    assertTrue(
                            at + " dim " + d + ": numerator not finite (" + n + ")",
                            Float.isFinite(n));
                    if (empty) {
                        assertEquals(
                                "seqLen "
                                        + seqLen
                                        + ": an empty split's numerator must be an"
                                        + " explicit zero, not left unwritten",
                                0.0f,
                                n,
                                0.0f);
                    }
                }
            }
        }
        for (int i = 0; i < xb.length; i++) {
            assertTrue(
                    "seqLen " + seqLen + ": output not finite at " + i + " (" + xb[i] + ")",
                    Float.isFinite(xb[i]));
        }

        // --- against the host reference -----------------------------------------------------
        double worstRel = 0;
        int worstAt = -1;
        double largest = 0;
        double sumSqDiff = 0;
        double sumSqRef = 0;
        for (int h = 0; h < HEADS; h++) {
            int kv = h / KV_MUL;
            double[] scores = new double[seqLen];
            double max = Double.NEGATIVE_INFINITY;
            for (int p = 0; p < seqLen; p++) {
                double dot = 0;
                for (int d = 0; d < headSize; d++) {
                    dot += (double) query[h * headSize + d] * kHost[p][kv][d];
                }
                scores[p] = dot * scale;
                max = Math.max(max, scores[p]);
            }
            double denom = 0;
            for (int p = 0; p < seqLen; p++) {
                scores[p] = Math.exp(scores[p] - max);
                denom += scores[p];
            }
            for (int d = 0; d < headSize; d++) {
                double acc = 0;
                for (int p = 0; p < seqLen; p++) {
                    acc += scores[p] * vHost[p][kv][d];
                }
                double ref = acc / denom;
                double got = xb[h * headSize + d];
                largest = Math.max(largest, Math.abs(ref));
                double rel = Math.abs(ref - got) / Math.max(1e-3, Math.abs(ref));
                sumSqDiff += (ref - got) * (ref - got);
                sumSqRef += ref * ref;
                if (rel > worstRel) {
                    worstRel = rel;
                    worstAt = h * headSize + d;
                }
            }
        }
        double relL2 = Math.sqrt(sumSqDiff / sumSqRef);
        System.out.printf(
                "[LANEATTN] %s head %d seqLen %4d: relL2 %.3g, worst elementwise %.3g at %d,"
                        + " largest |ref| %.3g%n",
                scaled ? "scaled" : "plain", headSize, seqLen, relL2, worstRel, worstAt, largest);
        assertTrue("seqLen " + seqLen + ": nothing was written", largest > 0);
        assertTrue(
                "seqLen "
                        + seqLen
                        + ": worst relative error "
                        + worstRel
                        + " at element "
                        + worstAt,
                worstRel <= 2e-3);
        assertTrue("seqLen " + seqLen + ": relative L2 " + relL2, relL2 <= 1e-4);
    }

    /** The device half of a check: everything that names a TornadoVM type (see the class doc). */
    private static final class Device {

        /** What the kernel wrote, and the FP32 inputs the reference reads. */
        record Result(
                float[] att, float[] xb, float[] query, float[][][] kHost, float[][][] vHost) {}

        static Result attend(int headSize, int kvDim, int seqLen, boolean scaled, float scale)
                throws Exception {
            int blocksPerSlot = (seqLen + PAGE - 1) / PAGE + 1;
            int blockCfg = PAGE | (blocksPerSlot << 16);
            int blockStride = PAGE * kvDim;

            // A reversed mapping, so logical order is not physical order anywhere.
            IntArray blockTable = new IntArray(SLOTS * blocksPerSlot);
            for (int s = 0; s < SLOTS; s++) {
                for (int b = 0; b < blocksPerSlot; b++) {
                    blockTable.set(
                            s * blocksPerSlot + b, s * blocksPerSlot + (blocksPerSlot - 1 - b));
                }
            }

            int physBlocks = SLOTS * blocksPerSlot;
            HalfFloatArray keyCache = new HalfFloatArray(physBlocks * blockStride);
            HalfFloatArray valueCache = new HalfFloatArray(physBlocks * blockStride);
            keyCache.init(new HalfFloat(0.0f));
            valueCache.init(new HalfFloat(0.0f));

            // Only the slot under test is filled; the other holds zeros, so reading the wrong slot
            // produces a visibly wrong answer rather than a plausible one.
            float[][][] kHost = new float[seqLen][KV_HEADS][headSize];
            float[][][] vHost = new float[seqLen][KV_HEADS][headSize];
            for (int p = 0; p < seqLen; p++) {
                int phys = blockTable.get(SLOT * blocksPerSlot + p / PAGE);
                int base = phys * blockStride + (p % PAGE) * kvDim;
                for (int kv = 0; kv < KV_HEADS; kv++) {
                    for (int d = 0; d < headSize; d++) {
                        HalfFloat kh = new HalfFloat(k(p, kv, d));
                        HalfFloat vh = new HalfFloat(v(p, kv, d));
                        keyCache.set(base + kv * headSize + d, kh);
                        valueCache.set(base + kv * headSize + d, vh);
                        // The reference reads back what was stored, so FP16 rounding is common to
                        // both.
                        kHost[p][kv][d] = kh.getFloat32();
                        vHost[p][kv][d] = vh.getFloat32();
                    }
                }
            }

            FloatArray query = new FloatArray(HEADS * headSize);
            for (int h = 0; h < HEADS; h++) {
                for (int d = 0; d < headSize; d++) {
                    query.set(h * headSize + d, q(h, d));
                }
            }
            IntArray position = new IntArray(2);
            position.set(0, seqLen - 1);
            position.set(1, SLOT);

            FloatArray att = new FloatArray(HEADS * SPLITS * (headSize + 2));
            att.init(Float.NaN);
            FloatArray xb = new FloatArray(HEADS * headSize);
            xb.init(Float.NaN);

            TaskGraph graph =
                    new TaskGraph("lane_" + seqLen)
                            .transferToDevice(
                                    DataTransferMode.EVERY_EXECUTION,
                                    query,
                                    keyCache,
                                    valueCache,
                                    position,
                                    blockTable,
                                    att,
                                    xb);
            if (scaled) {
                graph.task(
                        "split",
                        LaneAttentionPolicy.scaledKernel(headSize),
                        new KernelContext(),
                        query,
                        keyCache,
                        valueCache,
                        att,
                        HEADS,
                        headSize,
                        kvDim,
                        KV_MUL,
                        position,
                        0,
                        blockTable,
                        blockCfg,
                        blockStride,
                        SPLITS,
                        scale);
            } else {
                graph.task(
                        "split",
                        LaneAttentionPolicy.kernel(headSize),
                        new KernelContext(),
                        query,
                        keyCache,
                        valueCache,
                        att,
                        HEADS,
                        headSize,
                        kvDim,
                        KV_MUL,
                        position,
                        0,
                        blockTable,
                        blockCfg,
                        blockStride,
                        SPLITS);
            }
            graph.task(
                            "combine",
                            TransformerComputeKernelsLayered::combineSplitKVAttention,
                            new KernelContext(),
                            att,
                            xb,
                            HEADS,
                            headSize,
                            SPLITS)
                    .transferToHost(DataTransferMode.EVERY_EXECUTION, att, xb);

            String name = "lane_" + seqLen;
            WorkerGrid split = LaneAttentionPolicy.worker(HEADS * SPLITS, headSize);
            WorkerGrid1D combine = new WorkerGrid1D(HEADS * 64);
            combine.setLocalWork(64, 1, 1);
            GridScheduler scheduler = new GridScheduler();
            scheduler.addWorkerGrid(name + ".split", split);
            scheduler.addWorkerGrid(name + ".combine", combine);

            try (TornadoExecutionPlan plan = new TornadoExecutionPlan(graph.snapshot())) {
                plan.withGridScheduler(scheduler).execute();
            }
            return new Result(
                    att.toHeapArray(), xb.toHeapArray(), query.toHeapArray(), kHost, vHost);
        }
    }
}

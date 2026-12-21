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
import static org.junit.Assume.assumeTrue;

import org.beehive.jitllm.backend.tornado.device.TornadoDevices;
import org.beehive.jitllm.runtime.backend.BackendId;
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

/**
 * Decode attention that reads a key once for several query heads, against a host reference: around
 * the block, step and window boundaries, over pages in reverse order, with NaN in every position
 * the cache has not written.
 */
public class SharedHeadsAttentionAccelTest {

    private static final int HEADS = 32;
    private static final int KV_HEADS = 2;
    private static final int HEAD = 128;
    private static final int KV_DIM = KV_HEADS * HEAD;
    private static final int SPLITS = 8;
    private static final int PAGE = 64;
    private static final int[] LENGTHS = {1, 7, 8, 9, 33, 128, 129, 300, 1024, 1025, 1500};

    private static float key(int pos, int d) {
        return (float) (Math.cos(0.011 * d + 0.07 * pos) * (0.05 + 0.1 * ((pos + d) % 5)));
    }

    private static float value(int pos, int d) {
        return (float) ((Math.sin(0.019 * d - 0.013 * pos) + 0.25) * (0.1 + (d % 11)));
    }

    private static float query(int i) {
        return (float) (Math.sin(0.017 * i) * (1.0 + (i % 7)));
    }

    @Test
    public void matrixProductsMatchTheHost() throws Exception {
        assumeTrue(
                "8x8 SIMD-group matrices are Metal's",
                BackendId.METAL.equals(TornadoDevices.target().backend()));
        check();
    }

    private static void check() throws Exception {
        for (int window : new int[] {64, 1000, Integer.MAX_VALUE}) {
            for (int length : LENGTHS) {
                check(length, window);
            }
        }
    }

    private static void check(int length, int window) throws Exception {
        int pages = (length + PAGE - 1) / PAGE + 1;
        FloatArray q = new FloatArray(HEADS * HEAD);
        for (int i = 0; i < q.getSize(); i++) {
            q.set(i, query(i));
        }
        HalfFloatArray keys = new HalfFloatArray(pages * PAGE * KV_DIM);
        HalfFloatArray values = new HalfFloatArray(pages * PAGE * KV_DIM);
        keys.init(new HalfFloat(Float.NaN));
        values.init(new HalfFloat(Float.NaN));
        IntArray table = new IntArray(pages);
        for (int p = 0; p < pages; p++) {
            table.set(p, pages - 1 - p);
        }
        for (int pos = 0; pos < length; pos++) {
            int at = (table.get(pos / PAGE) * PAGE + pos % PAGE) * KV_DIM;
            for (int d = 0; d < KV_DIM; d++) {
                keys.set(at + d, new HalfFloat(key(pos, d)));
                values.set(at + d, new HalfFloat(value(pos, d)));
            }
        }
        IntArray position = IntArray.fromElements(length - 1, 0);
        FloatArray att = new FloatArray(HEADS * SPLITS * (HEAD + 2));
        att.init(Float.NaN);
        TaskGraph graph =
                new TaskGraph("shared")
                        .transferToDevice(
                                DataTransferMode.FIRST_EXECUTION,
                                q,
                                keys,
                                values,
                                position,
                                table,
                                att)
                        .task(
                                "attention",
                                WindowAttentionKernels::decodeSplitSimdgroupHeads128Window,
                                new KernelContext(),
                                q,
                                keys,
                                values,
                                att,
                                HEADS,
                                HEAD,
                                KV_DIM,
                                HEADS / KV_HEADS,
                                position,
                                0,
                                table,
                                PAGE | (pages << 16),
                                PAGE * KV_DIM,
                                SPLITS,
                                window)
                        .transferToHost(DataTransferMode.EVERY_EXECUTION, att);
        int shared = WindowAttentionKernels.SIMDGROUP_SHARED_HEADS;
        WorkerGrid grid = new WorkerGrid1D(HEADS / shared * SPLITS * 128);
        grid.setLocalWork(128, 1, 1);
        try (TornadoExecutionPlan plan = new TornadoExecutionPlan(graph.snapshot())) {
            plan.withGridScheduler(new GridScheduler("shared.attention", grid)).execute();
        }
        String at = "length " + length + " window " + window;
        assertEquals(at, 0, relativeError(q, keys, values, table, att, length, window), 1e-4);
    }

    private static double relativeError(
            FloatArray q,
            HalfFloatArray keys,
            HalfFloatArray values,
            IntArray table,
            FloatArray att,
            int length,
            int window) {
        double error = 0;
        double norm = 0;
        for (int h = 0; h < HEADS; h++) {
            int head = h / (HEADS / KV_HEADS) * HEAD;
            double[] expected = new double[HEAD];
            double total = 0;
            for (int pos = Math.max(0, length - window); pos < length; pos++) {
                int base = (table.get(pos / PAGE) * PAGE + pos % PAGE) * KV_DIM + head;
                double score = 0;
                for (int d = 0; d < HEAD; d++) {
                    score += (double) q.get(h * HEAD + d) * keys.get(base + d).getFloat32();
                }
                double p = Math.exp(score / Math.sqrt(HEAD));
                total += p;
                for (int d = 0; d < HEAD; d++) {
                    expected[d] += p * values.get(base + d).getFloat32();
                }
            }
            int base = h * SPLITS * (HEAD + 2);
            double deviceTotal = 0;
            double[] got = new double[HEAD];
            for (int s = 0; s < SPLITS; s++) {
                double scale = Math.exp(att.get(base + SPLITS * HEAD + s));
                deviceTotal += scale * att.get(base + SPLITS * HEAD + SPLITS + s);
                for (int d = 0; d < HEAD; d++) {
                    got[d] += scale * att.get(base + s * HEAD + d);
                }
            }
            for (int d = 0; d < HEAD; d++) {
                error += Math.pow(got[d] / deviceTotal - expected[d] / total, 2);
                norm += Math.pow(expected[d] / total, 2);
            }
        }
        return Math.sqrt(error / norm);
    }
}

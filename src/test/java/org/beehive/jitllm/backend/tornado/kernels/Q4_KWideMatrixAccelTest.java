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

import java.util.Random;
import org.beehive.jitllm.backend.tornado.scheduling.SchedulerDetectionService;
import org.junit.Test;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.WorkerGrid;
import uk.ac.manchester.tornado.api.WorkerGrid1D;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.types.HalfFloat;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;

/** The Q4_K kernels for wide matrices on the device against the host decode. */
public class Q4_KWideMatrixAccelTest {

    private static ByteArray blocks(int count, long seed) {
        byte[] raw = new byte[count * 144];
        new Random(seed).nextBytes(raw);
        for (int b = 0; b < count; b++) {
            raw[b * 144] = (byte) (b * 13);
            raw[b * 144 + 1] = (byte) (0x1C | (b & 1) << 7);
            raw[b * 144 + 2] = (byte) (b * 7);
            raw[b * 144 + 3] = (byte) 0x1C;
        }
        return ByteArray.fromArray(raw);
    }

    private static float weight(ByteArray w, int k, int row, int column) {
        int block = row * (k / 256) + column / 256;
        return TransformerComputeKernelsQ4_K.decode(w, block * 144, column % 256);
    }

    private static void run(TaskGraph graph, String task, int global, int local) throws Exception {
        WorkerGrid grid = new WorkerGrid1D(global);
        grid.setLocalWork(local, 1, 1);
        try (TornadoExecutionPlan plan = new TornadoExecutionPlan(graph.snapshot())) {
            plan.withGridScheduler(new GridScheduler(task, grid)).execute();
        }
    }

    /** Two matrices decoded end to end, as a fused projection decodes them. */
    @Test
    public void theTiledPairsAreTheHostDecodeInTileOrder() throws Exception {
        int rows = 256;
        int k = 768;
        int n = rows * k;
        ByteArray w = blocks(n / 256, 7);
        HalfFloatArray out = new HalfFloatArray(2 * n);
        out.init(new HalfFloat(-7.0f));
        TaskGraph graph =
                new TaskGraph("pairs")
                        .transferToDevice(DataTransferMode.FIRST_EXECUTION, w, out)
                        .task(
                                "decode",
                                TransformerComputeKernelsQ4_K::dequantizeQ4_KToFP16TiledPairs,
                                new KernelContext(),
                                w,
                                out,
                                n,
                                n,
                                k)
                        .transferToHost(DataTransferMode.EVERY_EXECUTION, out);
        run(graph, "pairs.decode", n / 16, 256);
        for (int h = 0; h < n; h++) {
            assertEquals("before the offset, " + h, -7.0f, out.get(h).getFloat32(), 0f);
            int tile = h >>> 11;
            int idx = (h >>> 1) & 1023;
            int row = (tile / (k / 16)) * 128 + ((idx >>> 6) << 3) + ((idx & 3) << 1) + (h & 1);
            int column = (tile % (k / 16)) * 16 + ((idx & 63) >>> 2);
            float expected = new HalfFloat(weight(w, k, row, column)).getFloat32();
            assertEquals("position " + h, expected, out.get(n + h).getFloat32(), 0f);
        }
    }

    private static float[] product(ByteArray w, FloatArray x, int rows, int k) {
        float[] y = new float[rows];
        for (int r = 0; r < rows; r++) {
            double sum = 0;
            for (int c = 0; c < k; c++) {
                sum += (double) weight(w, k, r, c) * x.get(c);
            }
            y[r] = (float) sum;
        }
        return y;
    }

    private static FloatArray activation(int k) {
        FloatArray x = new FloatArray(k);
        Random random = new Random(3);
        for (int i = 0; i < k; i++) {
            x.set(i, (float) random.nextGaussian());
        }
        return x;
    }

    private static void assertClose(float[] expected, FloatArray got) {
        double error = 0;
        double norm = 0;
        for (int i = 0; i < expected.length; i++) {
            error += Math.pow(expected[i] - got.get(i), 2);
            norm += Math.pow(expected[i], 2);
        }
        assertEquals("relative L2 error", 0, Math.sqrt(error / norm), 1e-5);
    }

    /** A row count that leaves part of the last work-group without rows. */
    @Test
    public void twoRowsPerSimdGroupMatchTheHostProduct() throws Exception {
        assumeTrue(SchedulerDetectionService.isSubgroupShuffle32Supported());
        int rows = 130;
        int k = 1536;
        ByteArray w = blocks(rows * k / 256, 11);
        FloatArray x = activation(k);
        FloatArray out = new FloatArray(rows);
        TaskGraph graph =
                new TaskGraph("pair")
                        .transferToDevice(DataTransferMode.FIRST_EXECUTION, w, x, out)
                        .task(
                                "mv",
                                TransformerComputeKernelsQ4_K::matrixVectorQ4_KSimdgroupPair,
                                new KernelContext(),
                                x,
                                out,
                                w,
                                k,
                                rows)
                        .transferToHost(DataTransferMode.EVERY_EXECUTION, out);
        int groups = (rows + 3) / TransformerComputeKernelsQ4_K.PAIR_GROUP_ROWS;
        run(graph, "pair.mv", groups * 64, 64);
        assertClose(product(w, x, rows, k), out);
    }

    @Test
    public void theFusedGateAndUpMatchTheHostSwiGlu() throws Exception {
        assumeTrue(SchedulerDetectionService.isSubgroupShuffle32Supported());
        int rows = 129;
        int k = 1536;
        ByteArray gate = blocks(rows * k / 256, 12);
        ByteArray up = blocks(rows * k / 256, 13);
        FloatArray x = activation(k);
        FloatArray out = new FloatArray(rows);
        TaskGraph graph =
                new TaskGraph("fused")
                        .transferToDevice(DataTransferMode.FIRST_EXECUTION, gate, up, x, out)
                        .task(
                                "ffn",
                                TransformerComputeKernelsQ4_K::fusedFFNGateUpSiLUQ4_KSimdgroupPair,
                                new KernelContext(),
                                x,
                                out,
                                gate,
                                up,
                                k,
                                rows)
                        .transferToHost(DataTransferMode.EVERY_EXECUTION, out);
        int groups = (rows + 1) / TransformerComputeKernelsQ4_K.PAIR_GATE_UP_GROUP_ROWS;
        run(graph, "fused.ffn", groups * 64, 64);
        float[] expected = product(gate, x, rows, k);
        float[] u = product(up, x, rows, k);
        for (int r = 0; r < rows; r++) {
            expected[r] = expected[r] / (1f + (float) Math.exp(-expected[r])) * u[r];
        }
        assertClose(expected, out);
    }
}

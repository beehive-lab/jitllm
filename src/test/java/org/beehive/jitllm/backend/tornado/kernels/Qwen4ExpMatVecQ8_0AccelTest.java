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

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Random;
import org.beehive.jitllm.tensor.standard.FloatTensor;
import org.beehive.jitllm.tensor.standard.Q8_0FloatTensor;
import org.junit.Test;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.WorkerGrid;
import uk.ac.manchester.tornado.api.WorkerGrid1D;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;

/**
 * {@link Qwen4ExpKernels#matVecQ8_0}, the long-row single-token projection, against the host Q8_0
 * decode. The row is not a whole number of a workgroup's block step, so the tail is exercised.
 */
public class Qwen4ExpMatVecQ8_0AccelTest {

    private static final int BLOCK_BYTES = 34;

    private static final int N = 1280;

    private static final int D = 7;

    private static final int LOCAL = 256;

    @Test
    public void everyRowMatchesTheHostDecode() throws Exception {
        int blocks = D * N / 32;
        byte[] raw = new byte[blocks * BLOCK_BYTES];
        new Random(21).nextBytes(raw);
        for (int b = 0; b < blocks; b++) {
            // A small, normal fp16 scale, different per block.
            raw[b * BLOCK_BYTES] = (byte) (b & 0xFF);
            raw[b * BLOCK_BYTES + 1] = 0x24;
        }
        Random rng = new Random(22);
        FloatArray x = new FloatArray(N);
        for (int i = 0; i < N; i++) {
            x.set(i, (float) rng.nextGaussian());
        }
        ByteArray w = new ByteArray(raw.length);
        for (int i = 0; i < raw.length; i++) {
            w.set(i, raw[i]);
        }
        FloatArray out = new FloatArray(D);

        TaskGraph g =
                new TaskGraph("m")
                        .transferToDevice(DataTransferMode.EVERY_EXECUTION, x, w)
                        .task(
                                "t",
                                Qwen4ExpKernels::matVecQ8_0,
                                new KernelContext(),
                                x,
                                out,
                                w,
                                N,
                                D,
                                LOCAL)
                        .transferToHost(DataTransferMode.EVERY_EXECUTION, out);
        WorkerGrid grid = new WorkerGrid1D(D * LOCAL);
        grid.setLocalWork(LOCAL, 1, 1);
        GridScheduler s = new GridScheduler();
        s.addWorkerGrid("m.t", grid);
        try (TornadoExecutionPlan plan = new TornadoExecutionPlan(g.snapshot())) {
            plan.withGridScheduler(s).execute();
        }

        try (Arena arena = Arena.ofConfined()) {
            MemorySegment segment = arena.allocate(raw.length);
            MemorySegment.copy(raw, 0, segment, ValueLayout.JAVA_BYTE, 0, raw.length);
            FloatTensor host = new Q8_0FloatTensor(D * N, segment);
            for (int r = 0; r < D; r++) {
                double expected = 0;
                for (int c = 0; c < N; c++) {
                    expected += host.getFloat(r * N + c) * x.get(c);
                }
                assertEquals(
                        "row " + r, expected, out.get(r), 1e-4 * Math.max(1, Math.abs(expected)));
            }
        }
    }
}

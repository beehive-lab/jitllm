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
import org.beehive.jitllm.tensor.standard.IQ4_XSFloatTensor;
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
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

/**
 * {@link Qwen4ExpKernels#expertGateUpSiLUIQ4_XSWarp} against the host IQ4_XS decode: {@code
 * silu(gate . x) * (up . x)} for every hidden row of every selected expert, the experts picked out
 * of order so a slot-to-expert mix-up shows.
 */
public class Qwen4ExpExpertGateUpAccelTest {

    private static final int BLOCK_BYTES = 136;

    private static final int N = 768;

    private static final int HIDDEN = 40;

    private static final int EXPERTS = 5;

    private static byte[] weights(long seed) {
        int blocks = EXPERTS * HIDDEN * (N / 256);
        byte[] raw = new byte[blocks * BLOCK_BYTES];
        new Random(seed).nextBytes(raw);
        for (int b = 0; b < blocks; b++) {
            // A small, normal fp16 super-block scale, different per block.
            raw[b * BLOCK_BYTES] = (byte) (b & 0xFF);
            raw[b * BLOCK_BYTES + 1] = 0x24;
        }
        return raw;
    }

    private static float[] decode(byte[] raw) {
        float[] out = new float[EXPERTS * HIDDEN * N];
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment segment = arena.allocate(raw.length);
            MemorySegment.copy(raw, 0, segment, ValueLayout.JAVA_BYTE, 0, raw.length);
            FloatTensor t = new IQ4_XSFloatTensor(out.length, segment);
            for (int i = 0; i < out.length; i++) {
                out[i] = t.getFloat(i);
            }
        }
        return out;
    }

    private static ByteArray device(byte[] raw) {
        ByteArray a = new ByteArray(raw.length);
        for (int i = 0; i < raw.length; i++) {
            a.set(i, raw[i]);
        }
        return a;
    }

    @Test
    public void everySelectedExpertsRowMatchesTheHostDecode() throws Exception {
        byte[] gateRaw = weights(11);
        byte[] upRaw = weights(12);
        int[] chosen = {3, 0, 4};
        int used = chosen.length;
        Random rng = new Random(13);
        FloatArray x = new FloatArray(N);
        for (int i = 0; i < N; i++) {
            x.set(i, (float) rng.nextGaussian());
        }
        IntArray selected = IntArray.fromArray(chosen);
        FloatArray hb = new FloatArray(used * HIDDEN);
        ByteArray gate = device(gateRaw);
        ByteArray up = device(upRaw);

        TaskGraph g =
                new TaskGraph("e")
                        .transferToDevice(DataTransferMode.EVERY_EXECUTION, x, gate, up, selected)
                        .task(
                                "t",
                                Qwen4ExpKernels::expertGateUpSiLUIQ4_XSWarp,
                                new KernelContext(),
                                x,
                                hb,
                                gate,
                                up,
                                selected,
                                N,
                                HIDDEN,
                                used)
                        .transferToHost(DataTransferMode.EVERY_EXECUTION, hb);
        int blocks =
                (used * HIDDEN + Qwen4ExpKernels.EXPERT_WARP_ROWS - 1)
                        / Qwen4ExpKernels.EXPERT_WARP_ROWS;
        int local = Qwen4ExpKernels.EXPERT_WARP_ROWS * 32;
        WorkerGrid grid = new WorkerGrid1D(blocks * local);
        grid.setLocalWork(local, 1, 1);
        GridScheduler s = new GridScheduler();
        s.addWorkerGrid("e.t", grid);
        try (TornadoExecutionPlan plan = new TornadoExecutionPlan(g.snapshot())) {
            plan.withGridScheduler(s).execute();
        }

        float[] gw = decode(gateRaw);
        float[] uw = decode(upRaw);
        for (int slot = 0; slot < used; slot++) {
            for (int r = 0; r < HIDDEN; r++) {
                int row = (chosen[slot] * HIDDEN + r) * N;
                double gd = 0;
                double ud = 0;
                for (int c = 0; c < N; c++) {
                    gd += gw[row + c] * x.get(c);
                    ud += uw[row + c] * x.get(c);
                }
                double expected = gd / (1 + Math.exp(-gd)) * ud;
                float actual = hb.get(slot * HIDDEN + r);
                assertEquals(
                        "slot " + slot + " row " + r,
                        expected,
                        actual,
                        1e-4 * Math.max(1, Math.abs(expected)));
            }
        }
    }
}

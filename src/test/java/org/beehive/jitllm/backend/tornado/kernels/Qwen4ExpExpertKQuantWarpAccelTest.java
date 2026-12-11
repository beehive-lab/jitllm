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
import org.beehive.jitllm.tensor.standard.Q4_KFloatTensor;
import org.beehive.jitllm.tensor.standard.Q5_KFloatTensor;
import org.beehive.jitllm.tensor.standard.Q6_KFloatTensor;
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
 * The K-quant warp-per-row expert kernels of {@link Qwen4ExpKernels} against the host decode of the
 * same bytes: {@code expertGateUpSiLUQ4_KWarp} and {@code ...Q5_KWarp} give {@code silu(gate . x) *
 * (up . x)} for every hidden row of every selected expert; {@code expertDownResidualQ4_KWarp},
 * {@code ...Q5_KWarp} and {@code ...Q6_KWarp} add {@code Σ_s weights[s] · (down_e[r] . hb[s])} to
 * every output row, a number of rows that is not a multiple of the workgroup's. The experts are
 * picked out of order so a slot-to-expert mix-up shows.
 */
public class Qwen4ExpExpertKQuantWarpAccelTest {

    private enum Kind {
        Q4_K(144),
        Q5_K(176),
        Q6_K(210);

        final int blockBytes;

        Kind(int blockBytes) {
            this.blockBytes = blockBytes;
        }
    }

    private static final int EXPERTS = 5;

    private static final int[] CHOSEN = {3, 0, 4};

    /** Random blocks with small, normal FP16 scales where each format keeps them. */
    private static byte[] weights(Kind kind, int rows, int n, long seed) {
        int blocks = rows * (n / 256);
        byte[] raw = new byte[blocks * kind.blockBytes];
        new Random(seed).nextBytes(raw);
        for (int b = 0; b < blocks; b++) {
            int at = b * kind.blockBytes;
            if (kind == Kind.Q6_K) {
                raw[at + 208] = (byte) (b & 0xFF);
                raw[at + 209] = 0x1C;
            } else {
                raw[at] = (byte) (b & 0xFF);
                raw[at + 1] = 0x20;
                raw[at + 2] = (byte) ((b * 7) & 0xFF);
                raw[at + 3] = 0x1C;
            }
        }
        return raw;
    }

    private static float[] decode(Kind kind, byte[] raw, int size) {
        float[] out = new float[size];
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment segment = arena.allocate(raw.length);
            MemorySegment.copy(raw, 0, segment, ValueLayout.JAVA_BYTE, 0, raw.length);
            FloatTensor t =
                    switch (kind) {
                        case Q4_K -> new Q4_KFloatTensor(size, segment);
                        case Q5_K -> new Q5_KFloatTensor(size, segment);
                        case Q6_K -> new Q6_KFloatTensor(size, segment);
                    };
            for (int i = 0; i < size; i++) {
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

    private static FloatArray gaussian(int size, long seed) {
        Random rng = new Random(seed);
        FloatArray a = new FloatArray(size);
        for (int i = 0; i < size; i++) {
            a.set(i, (float) rng.nextGaussian());
        }
        return a;
    }

    private static GridScheduler warpRows(String task, int rows) {
        int per = Qwen4ExpKernels.EXPERT_WARP_ROWS;
        WorkerGrid grid = new WorkerGrid1D((rows + per - 1) / per * 32 * per);
        grid.setLocalWork(32 * per, 1, 1);
        GridScheduler s = new GridScheduler();
        s.addWorkerGrid(task, grid);
        return s;
    }

    private static void gateUp(Kind kind) throws Exception {
        int n = 768;
        int hidden = 40;
        int used = CHOSEN.length;
        byte[] gateRaw = weights(kind, EXPERTS * hidden, n, 11);
        byte[] upRaw = weights(kind, EXPERTS * hidden, n, 12);
        FloatArray x = gaussian(n, 13);
        IntArray selected = IntArray.fromArray(CHOSEN);
        FloatArray hb = new FloatArray(used * hidden);
        ByteArray gate = device(gateRaw);
        ByteArray up = device(upRaw);
        String name = "gateUp" + kind;
        TaskGraph g =
                new TaskGraph(name)
                        .transferToDevice(DataTransferMode.EVERY_EXECUTION, x, gate, up, selected);
        if (kind == Kind.Q4_K) {
            g.task(
                    "t",
                    Qwen4ExpKernels::expertGateUpSiLUQ4_KWarp,
                    new KernelContext(),
                    x,
                    hb,
                    gate,
                    up,
                    selected,
                    n,
                    hidden,
                    used);
        } else {
            g.task(
                    "t",
                    Qwen4ExpKernels::expertGateUpSiLUQ5_KWarp,
                    new KernelContext(),
                    x,
                    hb,
                    gate,
                    up,
                    selected,
                    n,
                    hidden,
                    used);
        }
        g.transferToHost(DataTransferMode.EVERY_EXECUTION, hb);
        try (TornadoExecutionPlan plan = new TornadoExecutionPlan(g.snapshot())) {
            plan.withGridScheduler(warpRows(name + ".t", used * hidden)).execute();
        }

        float[] gw = decode(kind, gateRaw, EXPERTS * hidden * n);
        float[] uw = decode(kind, upRaw, EXPERTS * hidden * n);
        for (int slot = 0; slot < used; slot++) {
            for (int r = 0; r < hidden; r++) {
                int row = (CHOSEN[slot] * hidden + r) * n;
                double gd = 0;
                double ud = 0;
                for (int c = 0; c < n; c++) {
                    gd += gw[row + c] * x.get(c);
                    ud += uw[row + c] * x.get(c);
                }
                double expected = gd / (1 + Math.exp(-gd)) * ud;
                assertEquals(
                        kind + " slot " + slot + " row " + r,
                        expected,
                        hb.get(slot * hidden + r),
                        1e-4 * Math.max(1, Math.abs(expected)));
            }
        }
    }

    private static void down(Kind kind) throws Exception {
        int dim = 44;
        int hidden = 512;
        int used = CHOSEN.length;
        byte[] downRaw = weights(kind, EXPERTS * dim, hidden, 21);
        FloatArray hb = gaussian(used * hidden, 22);
        FloatArray x = gaussian(dim, 23);
        float[] x0 = x.toHeapArray();
        FloatArray routing = FloatArray.fromElements(0.5f, 0.3f, 0.2f);
        IntArray selected = IntArray.fromArray(CHOSEN);
        ByteArray down = device(downRaw);
        String name = "down" + kind;
        TaskGraph g =
                new TaskGraph(name)
                        .transferToDevice(
                                DataTransferMode.EVERY_EXECUTION, hb, x, down, selected, routing);
        switch (kind) {
            case Q4_K ->
                    g.task(
                            "t",
                            Qwen4ExpKernels::expertDownResidualQ4_KWarp,
                            new KernelContext(),
                            hb,
                            x,
                            down,
                            selected,
                            routing,
                            dim,
                            hidden,
                            used);
            case Q5_K ->
                    g.task(
                            "t",
                            Qwen4ExpKernels::expertDownResidualQ5_KWarp,
                            new KernelContext(),
                            hb,
                            x,
                            down,
                            selected,
                            routing,
                            dim,
                            hidden,
                            used);
            case Q6_K ->
                    g.task(
                            "t",
                            Qwen4ExpKernels::expertDownResidualQ6_KWarp,
                            new KernelContext(),
                            hb,
                            x,
                            down,
                            selected,
                            routing,
                            dim,
                            hidden,
                            used);
        }
        g.transferToHost(DataTransferMode.EVERY_EXECUTION, x);
        try (TornadoExecutionPlan plan = new TornadoExecutionPlan(g.snapshot())) {
            plan.withGridScheduler(warpRows(name + ".t", dim)).execute();
        }

        float[] dw = decode(kind, downRaw, EXPERTS * dim * hidden);
        for (int r = 0; r < dim; r++) {
            double expected = x0[r];
            for (int s = 0; s < used; s++) {
                int row = (CHOSEN[s] * dim + r) * hidden;
                double dot = 0;
                for (int c = 0; c < hidden; c++) {
                    dot += dw[row + c] * hb.get(s * hidden + c);
                }
                expected += routing.get(s) * dot;
            }
            assertEquals(
                    kind + " row " + r, expected, x.get(r), 1e-4 * Math.max(1, Math.abs(expected)));
        }
    }

    @Test
    public void q4KGateUpMatchesTheHostDecode() throws Exception {
        gateUp(Kind.Q4_K);
    }

    @Test
    public void q5KGateUpMatchesTheHostDecode() throws Exception {
        gateUp(Kind.Q5_K);
    }

    @Test
    public void q4KDownMatchesTheHostDecode() throws Exception {
        down(Kind.Q4_K);
    }

    @Test
    public void q5KDownMatchesTheHostDecode() throws Exception {
        down(Kind.Q5_K);
    }

    @Test
    public void q6KDownMatchesTheHostDecode() throws Exception {
        down(Kind.Q6_K);
    }
}

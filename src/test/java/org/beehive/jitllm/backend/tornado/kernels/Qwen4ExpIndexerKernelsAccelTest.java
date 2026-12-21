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

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assume.assumeTrue;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import org.beehive.jitllm.golden.TupleInfo;
import org.junit.Before;
import org.junit.Test;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.WorkerGrid1D;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.types.HalfFloat;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

/** The qwen4exp indexer's kernels against a host reference in position order. */
public class Qwen4ExpIndexerKernelsAccelTest {

    private static final int HEADS = 4;
    private static final int DIM = 128;
    private static final int RATIO = 4;
    private static final int ROTARY = 64;
    private static final int KV_DIM = 512;
    private static final int KV_BLOCK = 16;
    private static final int KV_LAYERS = 3;
    private static final float EPS = 1e-6f;

    private final Random random = new Random(7);

    @Before
    public void device() {
        assumeTrue("no TornadoVM device", TupleInfo.acceleratorPresent());
    }

    private FloatArray floats(int n, float scale) {
        FloatArray a = new FloatArray(n);
        for (int i = 0; i < n; i++) {
            a.set(i, (float) random.nextGaussian() * scale);
        }
        return a;
    }

    private static WorkerGrid1D grid(int global, int local) {
        WorkerGrid1D g = new WorkerGrid1D(global);
        g.setLocalWork(local, 1, 1);
        return g;
    }

    /** The table and position holder the selection must write for a token at {@code position}. */
    private static int[] expected(
            FloatArray scores, int position, int budget, int layer, IntArray pages) {
        int complete = (position + 1) / RATIO;
        List<Integer> blocks = new ArrayList<>();
        for (int b = 0; b < complete; b++) {
            blocks.add(b);
        }
        if (complete > budget) {
            // Stable: a tie keeps the earlier block.
            blocks.sort((x, y) -> Float.compare(scores.get(y), scores.get(x)));
            blocks = new ArrayList<>(blocks.subList(0, budget));
            blocks.sort(null);
        }
        int tail = (position + 1) % RATIO;
        int count = blocks.size() * RATIO + tail;
        if (tail > 0) {
            blocks.add(complete);
        }
        int per = KV_BLOCK / RATIO;
        return java.util.stream.IntStream.concat(
                        blocks.stream()
                                .mapToInt(
                                        b ->
                                                pages.get(b / per) * KV_LAYERS * per
                                                        + layer * per
                                                        + b % per),
                        java.util.stream.IntStream.of(count - 1))
                .toArray();
    }

    private void checkSelection(int position, int budget, boolean ties) throws Exception {
        int maxBlocks = position / RATIO + 2;
        FloatArray scores = new FloatArray(maxBlocks);
        for (int b = 0; b < maxBlocks; b++) {
            float s = Math.max(0f, (float) random.nextGaussian() * 40);
            scores.set(b, ties ? (float) Math.floor(s / 10) : s);
        }
        int pages = position / KV_BLOCK + 1;
        IntArray blockTable = new IntArray(pages);
        List<Integer> order = new ArrayList<>();
        for (int i = 0; i < pages; i++) {
            order.add(i);
        }
        java.util.Collections.shuffle(order, random);
        for (int i = 0; i < pages; i++) {
            blockTable.set(i, order.get(i));
        }
        IntArray holder = IntArray.fromElements(position, 0);
        IntArray table = new IntArray(budget + 1);
        IntArray selected = new IntArray(2);
        int layer = 2;
        TaskGraph graph =
                new TaskGraph("index")
                        .transferToDevice(
                                DataTransferMode.EVERY_EXECUTION,
                                scores,
                                holder,
                                blockTable,
                                table,
                                selected)
                        .task(
                                "select",
                                Qwen4ExpIndexerKernels::select,
                                new KernelContext(),
                                scores,
                                holder,
                                blockTable,
                                table,
                                selected,
                                RATIO,
                                budget,
                                layer,
                                KV_DIM,
                                KV_BLOCK | (pages << 16),
                                KV_LAYERS * KV_BLOCK * KV_DIM)
                        .transferToHost(DataTransferMode.EVERY_EXECUTION, table, selected);
        GridScheduler scheduler = new GridScheduler();
        scheduler.addWorkerGrid(
                "index.select", grid(Qwen4ExpIndexerKernels.LOCAL, Qwen4ExpIndexerKernels.LOCAL));
        try (TornadoExecutionPlan plan = new TornadoExecutionPlan(graph.snapshot())) {
            plan.withGridScheduler(scheduler).execute();
        }
        int[] want = expected(scores, position, budget, layer, blockTable);
        int[] got = new int[want.length];
        for (int i = 0; i < want.length - 1; i++) {
            got[i] = table.get(i);
        }
        got[want.length - 1] = selected.get(0);
        assertArrayEquals("position " + position + " budget " + budget, want, got);
        assertEquals(0, selected.get(1));
    }

    @Test
    public void selectionIsTheHostsBelowAtAndAboveTheBudget() throws Exception {
        for (int position : new int[] {0, 2, 3, 100, 2046, 2047, 2048, 2050, 2051, 2052, 9001}) {
            checkSelection(position, 512, false);
        }
    }

    @Test
    public void tiesKeepTheEarlierBlocks() throws Exception {
        for (int position : new int[] {2051, 2303, 5000, 32766}) {
            checkSelection(position, 512, true);
            checkSelection(position, 16, true);
        }
    }

    private static double[] normalizedAndRotated(
            double[] x, FloatArray norm, int position, FloatArray re, FloatArray im) {
        double square = 0;
        for (double v : x) {
            square += v * v;
        }
        double inv = 1 / Math.sqrt(square / DIM + EPS);
        double[] y = new double[DIM];
        for (int i = 0; i < DIM; i++) {
            y[i] = x[i] * inv * norm.get(i);
        }
        int half = ROTARY / 2;
        for (int i = 0; i < half; i++) {
            double a = y[i];
            double b = y[i + half];
            double c = re.get(position * half + i);
            double s = im.get(position * half + i);
            y[i] = a * c - b * s;
            y[i + half] = a * s + b * c;
        }
        return y;
    }

    /** Nine tokens: two blocks complete, then the query scores them. */
    @Test
    public void keysQueriesAndScoresMatchTheHost() throws Exception {
        int half = ROTARY / 2;
        int tokens = 9;
        FloatArray re = new FloatArray(tokens * half);
        FloatArray im = new FloatArray(tokens * half);
        for (int p = 0; p < tokens; p++) {
            for (int i = 0; i < half; i++) {
                double angle = p / Math.pow(1e7, i / (double) half);
                re.set(p * half + i, (float) Math.cos(angle));
                im.set(p * half + i, (float) Math.sin(angle));
            }
        }
        FloatArray raw = new FloatArray(DIM);
        FloatArray ring = floats(2 * RATIO * DIM, 1);
        FloatArray keyNorm = floats(DIM, 1);
        FloatArray queryNorm = floats(DIM, 1);
        FloatArray keys = new FloatArray(6 * DIM);
        keys.init(0f);
        FloatArray query = new FloatArray(HEADS * DIM);
        FloatArray scores = new FloatArray(3);
        IntArray holder = IntArray.fromElements(0, 0);
        int ringOffset = RATIO * DIM;
        int keyOffset = 3 * DIM;
        TaskGraph graph =
                new TaskGraph("index")
                        .transferToDevice(
                                DataTransferMode.FIRST_EXECUTION,
                                ring,
                                keyNorm,
                                queryNorm,
                                re,
                                im,
                                keys,
                                scores)
                        .transferToDevice(DataTransferMode.EVERY_EXECUTION, raw, query, holder)
                        .task(
                                "key",
                                Qwen4ExpIndexerKernels::blockKey,
                                new KernelContext(),
                                raw,
                                ring,
                                keyNorm,
                                re,
                                im,
                                keys,
                                holder,
                                DIM,
                                RATIO,
                                ROTARY,
                                ringOffset,
                                keyOffset,
                                EPS)
                        .task(
                                "query",
                                Qwen4ExpIndexerKernels::query,
                                new KernelContext(),
                                query,
                                queryNorm,
                                re,
                                im,
                                holder,
                                HEADS,
                                DIM,
                                ROTARY,
                                EPS)
                        .task(
                                "scores",
                                Qwen4ExpIndexerKernels::scores,
                                new KernelContext(),
                                query,
                                keys,
                                scores,
                                holder,
                                HEADS,
                                DIM,
                                RATIO,
                                1,
                                keyOffset)
                        .transferToHost(DataTransferMode.EVERY_EXECUTION, keys, query, scores);
        int local = Qwen4ExpIndexerKernels.LOCAL;
        GridScheduler scheduler = new GridScheduler();
        scheduler.addWorkerGrid("index.key", grid(local, local));
        scheduler.addWorkerGrid("index.query", grid(HEADS * local, local));
        scheduler.addWorkerGrid("index.scores", grid(128, 128));
        double[][] raws = new double[tokens][DIM];
        double[][] queries = new double[HEADS][DIM];
        try (TornadoExecutionPlan plan = new TornadoExecutionPlan(graph.snapshot())) {
            plan.withGridScheduler(scheduler);
            for (int p = 0; p < tokens; p++) {
                for (int i = 0; i < DIM; i++) {
                    raw.set(i, (float) random.nextGaussian());
                    raws[p][i] = raw.get(i);
                }
                for (int h = 0; h < HEADS; h++) {
                    for (int i = 0; i < DIM; i++) {
                        query.set(h * DIM + i, (float) random.nextGaussian());
                        queries[h][i] = query.get(h * DIM + i);
                    }
                }
                holder.set(0, p);
                plan.execute();
            }
        }
        double[][] blocks = new double[2][];
        for (int b = 0; b < 2; b++) {
            double[] mean = new double[DIM];
            for (int i = 0; i < DIM; i++) {
                for (int j = 0; j < RATIO; j++) {
                    mean[i] += raws[b * RATIO + j][i] / RATIO;
                }
            }
            blocks[b] = normalizedAndRotated(mean, keyNorm, b * RATIO, re, im);
            for (int i = 0; i < DIM; i++) {
                assertEquals(
                        "block " + b + " " + i,
                        blocks[b][i],
                        keys.get(keyOffset + b * DIM + i),
                        1e-5);
            }
        }
        for (int i = 0; i < keyOffset; i++) {
            assertEquals("another layer's keys", 0f, keys.get(i), 0f);
        }
        double[] want = new double[2];
        for (int h = 0; h < HEADS; h++) {
            double[] q = normalizedAndRotated(queries[h], queryNorm, tokens - 1, re, im);
            for (int b = 0; b < 2; b++) {
                double dot = 0;
                for (int i = 0; i < DIM; i++) {
                    assertEquals("query", q[i], query.get(h * DIM + i), 1e-5);
                    dot += q[i] * blocks[b][i];
                }
                want[b] += Math.max(dot, 0);
            }
        }
        assertEquals(want[0], scores.get(0), 1e-3);
        assertEquals(want[1], scores.get(1), 1e-3);
    }

    /**
     * A chunk whose first rows attend densely: each later row's table is the one its own position
     * selects, and its attention is the softmax over exactly those positions.
     */
    @Test
    public void aChunkSelectsAndAttendsRowByRow() throws Exception {
        int rows = 24;
        int dense = 5;
        int start = 59;
        int budget = 8;
        int heads = 4;
        int kvMul = 2;
        int kvDim = 2 * 256;
        int layer = 1;
        int blocks = 24;
        int pages = 6;
        FloatArray scores = new FloatArray(rows * blocks);
        for (int i = 0; i < scores.getSize(); i++) {
            scores.set(i, Math.max(0f, (float) Math.floor(random.nextGaussian() * 6)));
        }
        IntArray blockTable = IntArray.fromElements(3, 0, 5, 1, 4, 2);
        // The last two rows are padding.
        IntArray chunk = IntArray.fromElements(start, rows - 2, 0);
        IntArray denseInfo = IntArray.fromElements(start, dense, 0);
        IntArray table = new IntArray(rows * (budget + 1));
        IntArray selected = new IntArray(rows);
        int stride = KV_LAYERS * KV_BLOCK * kvDim;
        HalfFloatArray keys = new HalfFloatArray(pages * stride);
        HalfFloatArray values = new HalfFloatArray(pages * stride);
        for (int i = 0; i < keys.getSize(); i++) {
            keys.set(i, new HalfFloat((float) random.nextGaussian()));
            values.set(i, new HalfFloat((float) random.nextGaussian()));
        }
        FloatArray q = floats(rows * heads * 256, 1);
        FloatArray out = new FloatArray(rows * heads * 256);
        out.init(-7f);
        TaskGraph graph =
                new TaskGraph("index")
                        .transferToDevice(
                                DataTransferMode.EVERY_EXECUTION,
                                scores,
                                chunk,
                                denseInfo,
                                blockTable,
                                table,
                                selected,
                                q,
                                keys,
                                values,
                                out)
                        .task(
                                "select",
                                Qwen4ExpIndexerKernels::selectBatch,
                                new KernelContext(),
                                scores,
                                chunk,
                                denseInfo,
                                blockTable,
                                table,
                                selected,
                                RATIO,
                                budget,
                                blocks,
                                layer,
                                kvDim,
                                KV_BLOCK | (pages << 16),
                                stride)
                        .task(
                                "attention",
                                Qwen4ExpIndexerKernels::attentionBatch,
                                new KernelContext(),
                                chunk,
                                denseInfo,
                                q,
                                keys,
                                values,
                                table,
                                selected,
                                out,
                                heads,
                                256,
                                kvDim,
                                kvMul,
                                RATIO,
                                budget)
                        .transferToHost(DataTransferMode.EVERY_EXECUTION, table, selected, out);
        int local = Qwen4ExpIndexerKernels.LOCAL;
        GridScheduler scheduler = new GridScheduler();
        scheduler.addWorkerGrid("index.select", grid(rows * local, local));
        scheduler.addWorkerGrid("index.attention", grid(rows * heads * 32, 32));
        try (TornadoExecutionPlan plan = new TornadoExecutionPlan(graph.snapshot())) {
            plan.withGridScheduler(scheduler).execute();
        }
        for (int b = 0; b < rows; b++) {
            if (b < dense || b >= rows - 2) {
                assertEquals(
                        "row " + b + " is not this kernel's", -7f, out.get(b * heads * 256), 0f);
                continue;
            }
            FloatArray own = new FloatArray(blocks);
            for (int i = 0; i < blocks; i++) {
                own.set(i, scores.get(b * blocks + i));
            }
            int[] want = expected(own, start + b, budget, layer, blockTable);
            for (int i = 0; i < want.length - 1; i++) {
                assertEquals("row " + b + " block " + i, want[i], table.get(b * (budget + 1) + i));
            }
            int positions = want[want.length - 1] + 1;
            assertEquals(positions - 1, selected.get(b));
            for (int h = 0; h < heads; h++) {
                int qAt = (b * heads + h) * 256;
                double[] score = new double[positions];
                double max = Double.NEGATIVE_INFINITY;
                for (int p = 0; p < positions; p++) {
                    int at = (want[p / RATIO] * RATIO + p % RATIO) * kvDim + h / kvMul * 256;
                    for (int i = 0; i < 256; i++) {
                        score[p] += q.get(qAt + i) * (double) keys.get(at + i).getFloat32() / 16;
                    }
                    max = Math.max(max, score[p]);
                }
                double total = 0;
                double[] sum = new double[256];
                for (int p = 0; p < positions; p++) {
                    int at = (want[p / RATIO] * RATIO + p % RATIO) * kvDim + h / kvMul * 256;
                    double e = Math.exp(score[p] - max);
                    total += e;
                    for (int i = 0; i < 256; i++) {
                        sum[i] += e * values.get(at + i).getFloat32();
                    }
                }
                for (int i = 0; i < 256; i++) {
                    assertEquals("row " + b + " head " + h, sum[i] / total, out.get(qAt + i), 1e-4);
                }
            }
        }
    }
}

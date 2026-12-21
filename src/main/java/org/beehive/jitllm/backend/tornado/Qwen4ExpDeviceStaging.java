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
package org.beehive.jitllm.backend.tornado;

import java.lang.foreign.MemorySegment;
import org.beehive.jitllm.auxiliary.Parallel;
import org.beehive.jitllm.backend.tornado.plan.UnifiedMemoryWeights;
import org.beehive.jitllm.inference.state.Qwen4ExpState;
import org.beehive.jitllm.inference.weights.tornado.Qwen4ExpTornadoWeights;
import org.beehive.jitllm.model.qwen4exp.Qwen4ExpHyperparameters;
import org.beehive.jitllm.model.qwen4exp.Qwen4ExpNgrams;
import org.beehive.jitllm.runtime.memory.MappedWeightFiles;
import org.beehive.jitllm.runtime.memory.UncachedFiles;
import org.beehive.jitllm.runtime.tensor.LongIndexedTensor;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;

// @formatter:off
/**
 * What the {@code qwen4exp} graphs read that the host stages: the token's position, which tells the
 * PLE convolution where a sequence starts, and its n-gram embedding.
 *
 * <p>The n-gram table is 160 million rows (10.7 GiB as IQ4_NL) and stays on the host: each token
 * gathers its rows here, as Gemma 4 gathers its per-layer embedding, and the graphs receive one row
 * per token. The sequence's tokens are recorded as they are staged, because a row hashes the token
 * with its predecessors.
 */
// @formatter:on
public final class Qwen4ExpDeviceStaging {

    private Qwen4ExpDeviceStaging() {}

    /** One token at {@code position}, for the single-token and decode graphs. */
    public static void token(
            Qwen4ExpState state,
            Qwen4ExpTornadoWeights weights,
            Qwen4ExpHyperparameters hp,
            int token,
            int position) {
        state.tokenHistory[position] = token;
        state.workspace.wrapQwen4TokenInfo.set(0, position);
        state.workspace.wrapQwen4TokenInfo.set(1, 1);
        if (hp.hasPle()) {
            Qwen4ExpNgrams.rows(hp, state.tokenHistory, token, position, state.pleRows);
            MappedWeightFiles.Range file = uncachedFile(weights.ple, hp);
            FloatArray out = state.workspace.wrapPleEmbedding;
            if (file == null) {
                gather(weights.ple, hp, state.pleRows, out, 0);
            } else {
                // A read per row, at once: 0.4 ms a token, where one after the other, or through
                // the mapping for rows not in memory, takes about 2 (M4 Pro).
                Parallel.parallelFor(
                        0,
                        state.pleRows.length,
                        h ->
                                gatherUncached(
                                        weights.ple,
                                        hp,
                                        file,
                                        new int[] {state.pleRows[h]},
                                        out,
                                        h * hp.pleHeadDim()));
            }
        }
    }

    /**
     * A chunk starting at {@code startPos}; its position and width travel in the chunk's own {@code
     * batchStartPosHolder}.
     */
    public static void chunk(
            Qwen4ExpState state,
            Qwen4ExpTornadoWeights weights,
            Qwen4ExpHyperparameters hp,
            int[] tokens,
            int startPos,
            int chunkSize) {
        for (int b = 0; b < chunkSize; b++) {
            state.tokenHistory[startPos + b] = tokens[b];
        }
        if (state.workspace.wrapIndexDenseRows != null) {
            // Positions 0 to topK - 1 see at most topK keys, which dense attention covers.
            int dense = Math.max(0, Math.min(chunkSize, hp.indexerTopK() - startPos));
            state.workspace.wrapIndexDenseRows.set(0, startPos);
            state.workspace.wrapIndexDenseRows.set(1, dense);
            state.workspace.wrapIndexDenseRows.set(2, state.kvSlot);
        }
        if (!hp.hasPle()) {
            return;
        }
        int width = hp.pleEmbeddingDim();
        MappedWeightFiles.Range file = uncachedFile(weights.ple, hp);
        FloatArray out = state.workspace.wrapPleEmbeddingBatch;
        // Rows are independent: each reads the history, complete for the chunk by now, and writes
        // its own slice.
        Parallel.parallelFor(
                0,
                chunkSize,
                b -> {
                    int[] rows = new int[hp.pleHeads()];
                    Qwen4ExpNgrams.rows(hp, state.tokenHistory, tokens[b], startPos + b, rows);
                    if (file == null) {
                        gather(weights.ple, hp, rows, out, b * width);
                    } else {
                        gatherUncached(weights.ple, hp, file, rows, out, b * width);
                    }
                });
    }

    static void gather(
            Qwen4ExpTornadoWeights.Ple ple,
            Qwen4ExpHyperparameters hp,
            int[] rows,
            FloatArray out,
            int offset) {
        LongIndexedTensor table = ple.table();
        float scale = ple.tableScale();
        int headDim = hp.pleHeadDim();
        for (int h = 0; h < rows.length; h++) {
            long start = (long) rows[h] * headDim;
            for (int i = 0; i < headDim; i++) {
                out.set(offset + h * headDim + i, table.valueAt(start + i) * scale);
            }
        }
    }

    /**
     * {@link #gather} with each row read from the table's file rather than through its mapping,
     * which would keep a page of the file in memory for every row ({@link UncachedFiles}).
     */
    static void gatherUncached(
            Qwen4ExpTornadoWeights.Ple ple,
            Qwen4ExpHyperparameters hp,
            MappedWeightFiles.Range file,
            int[] rows,
            FloatArray out,
            int offset) {
        float scale = ple.tableScale();
        int headDim = hp.pleHeadDim();
        int rowBytes = (int) ple.table().byteSize(headDim);
        MemorySegment bytes = MemorySegment.ofArray(new byte[rowBytes]);
        LongIndexedTensor row = new LongIndexedTensor(bytes, ple.table().dataType());
        for (int h = 0; h < rows.length; h++) {
            UncachedFiles.read(
                    file.path(), file.offset() + (long) rows[h] * rowBytes, bytes, 0, rowBytes);
            for (int i = 0; i < headDim; i++) {
                out.set(offset + h * headDim + i, row.valueAt(i) * scale);
            }
        }
    }

    /**
     * The table's file, where its rows are read uncached: on a device whose memory is the host's,
     * which the weights nearly fill. {@code null} elsewhere, and for a table whose rows are not
     * whole blocks or that is not mapped from a file.
     */
    static MappedWeightFiles.Range uncachedFile(
            Qwen4ExpTornadoWeights.Ple ple, Qwen4ExpHyperparameters hp) {
        return UnifiedMemoryWeights.deviceSupports() && ple.table().byteSize(hp.pleHeadDim()) > 0
                ? MappedWeightFiles.of(ple.table().address())
                : null;
    }
}

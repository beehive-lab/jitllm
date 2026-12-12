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
import java.util.stream.IntStream;
import org.beehive.jitllm.inference.Logits;
import org.beehive.jitllm.inference.state.Qwen2MoEState;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.inference.weights.tornado.TornadoWeights;
import org.beehive.jitllm.model.Configuration;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.beehive.jitllm.tensor.standard.FloatTensor;
import org.beehive.jitllm.tensor.standard.Q4_1FloatTensor;
import org.beehive.jitllm.tensor.standard.Q4_KFloatTensor;
import org.beehive.jitllm.tensor.standard.Q5_0FloatTensor;
import org.beehive.jitllm.tensor.standard.Q5_KFloatTensor;
import org.beehive.jitllm.tensor.standard.Q6_KFloatTensor;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;

/** The accelerated <b>batched prefill</b> pass and its decode step. */
public final class TornadoBatchPrefillPass {

    private static final int Q8_0_BLOCK_SIZE = 32;
    private static final int Q8_0_BLOCK_BYTES = 34;

    private static final int Q4_0_BLOCK_SIZE = 32;
    private static final int Q4_0_BLOCK_BYTES = 18;

    private static final int Q6_K_BLOCK_SIZE = 256;
    private static final int Q6_K_BLOCK_BYTES = 210;

    // @formatter:off
    /**
     * Opt-in timing for the per-chunk host staging, which no kernel profiler counts.
     *
     * <p>A measurement tool with no assertion attached, kept because this cost is invisible
     * otherwise and turned out to matter: a per-task profile showed Gemma 4's Q4_0 prefill spending
     * 230 ms of kernel time per four chunks while the wall clock said 98 ms per chunk, and the
     * difference was entirely here. A static final read of a system property, so the branch is gone
     * when it is off.
     */
    // @formatter:on
    private static final boolean TIME_STAGING = Boolean.getBoolean("jitllm.bench.timeStaging");

    /** Rule 16: library code routes its output through the platform logger. */
    private static final System.Logger LOGGER =
            System.getLogger(TornadoBatchPrefillPass.class.getName());

    private TornadoBatchPrefillPass() {}

    /**
     * Stages {@code chunkSize} token embeddings into the session's device batch carrier, then runs
     * the batch activation and layer graphs. The logits graph is skipped: no token in a prefill
     * batch needs its logits.
     *
     * @param model the model
     * @param state the session's state
     * @param tokens token ids for this chunk
     * @param startPos sequence position of {@code tokens[0]}
     * @param chunkSize number of tokens in this chunk
     * @param plan the batched prefill/decode GPU plan
     */
    public static void batchPrefill(
            Model model,
            State state,
            int[] tokens,
            int startPos,
            int chunkSize,
            BatchPrefillDecodePlan plan) {
        // Which prefill family takes this chunk.
        //
        // cuDNN's causal mask aligns query i to key i, which is the right mask only when the
        // query block IS the whole prefix. A chunk starting past zero has its queries at an
        // offset into a longer key range, and the library binding exposes no bottom-right
        // alignment to express that. A PARTIAL first chunk is fine: its queries still start at
        // zero and the padded rows are defined.
        //
        // So a chunk past position 0 goes to the fallback family instead: the same layer
        // pipeline, the same native projections over the same weight copies, with the batched
        // JIT paged attention that takes an arbitrary start position. It binds every buffer from
        // the primary family, so it costs graphs and no memory, and it stays batched -- one graph
        // set per chunk, not per token.
        //
        // The plan only builds that family when the primary uses cuDNN attention; where it does
        // not, the primary already handles every chunk itself.
        boolean useFallbackFamily = startPos != 0 && plan.hasBatchPrefillFallback();
        // A chunk with no more tokens than the narrow family's rows -- a short prompt, or what is
        // left of a long one -- takes that family instead, whatever its start position: the same
        // layers on fewer padded rows. Its attention takes any start position, so it needs no
        // fallback of its own.
        boolean useNarrowFamily = chunkSize <= plan.narrowPrefillRows();
        stage(model, state, tokens, startPos, chunkSize);
        if (useNarrowFamily) {
            plan.tornadoVMForwardBatchPrefillNarrow();
        } else if (useFallbackFamily) {
            plan.tornadoVMForwardBatchPrefillFallback();
        } else {
            plan.tornadoVMForwardBatchPrefill();
        }
    }

    /**
     * Speculative verification: stages {@code count} rows, the last accepted token then the drafted
     * ones, at positions {@code startPos} on, runs them through the plan's verify graphs, and
     * returns each row's argmax ({@link BatchPrefillDecodePlan#tornadoVMForwardVerify}).
     *
     * <p>Row {@code r}'s token is the target's choice for position {@code startPos + r + 1}. The
     * rows' keys and values are written at their positions whether or not the caller accepts them;
     * a rejected position lies past the one the caller continues from, so nothing reads it before
     * it is written again.
     *
     * @param count the rows to verify, at most {@link BatchPrefillDecodePlan#verifyRows}; the plan
     *     launches that many, the rest as padding that writes no key or value
     */
    public static int[] verify(
            Model model,
            State state,
            int[] tokens,
            int startPos,
            int count,
            BatchPrefillDecodePlan plan) {
        if (count < 1 || count > plan.verifyRows()) {
            throw new IllegalArgumentException(
                    "verify takes 1 to " + plan.verifyRows() + " rows, got " + count);
        }
        stage(model, state, tokens, startPos, count);
        return plan.tornadoVMForwardVerify();
    }

    /**
     * Prefills {@code count} tokens from position {@code startPos} in chunks of {@code batch}. A
     * plan that overlaps chunks ({@link BatchPrefillDecodePlan#overlapsPrefillChunks}) is handed
     * them all at once and stages each through {@link #stage} as it gets to it; any other plan
     * takes them one {@link #batchPrefill} at a time.
     */
    public static void batchPrefillAll(
            Model model,
            State state,
            int[] tokens,
            int startPos,
            int count,
            int batch,
            BatchPrefillDecodePlan plan) {
        int chunks = (count + batch - 1) / batch;
        if (chunks > 1 && plan.overlapsPrefillChunks() && !plan.hasBatchPrefillFallback()) {
            plan.tornadoVMForwardBatchPrefillChunks(
                    chunks,
                    c -> {
                        int off = c * batch;
                        int size = Math.min(batch, count - off);
                        stage(
                                model,
                                state,
                                java.util.Arrays.copyOfRange(tokens, off, off + size),
                                startPos + off,
                                size);
                    });
            return;
        }
        for (int off = 0; off < count; off += batch) {
            int size = Math.min(batch, count - off);
            batchPrefill(
                    model,
                    state,
                    java.util.Arrays.copyOfRange(tokens, off, off + size),
                    startPos + off,
                    size,
                    plan);
        }
    }

    /**
     * Stages one chunk in the session state: its start position, active rows and KV slot in {@code
     * batchStartPosHolder}, and its token embeddings in the device batch carrier.
     */
    private static void stage(Model model, State state, int[] tokens, int startPos, int chunkSize) {
        final Configuration config = model.configuration();
        final TornadoWeights weights = (TornadoWeights) model.weights();

        state.workspace.batchStartPosHolder.set(0, startPos);
        // The kernels launch a fixed batchSize rows; this tells them how many are real, so the
        // padding rows do not rotate, do not write KV, and cannot run past this layer's KV slice.
        state.workspace.batchStartPosHolder.set(1, chunkSize);
        // The KV slot travels with the chunk, the way it travels with the position on the
        // single-token path. Forgetting it would address slot 0 — another session's KV.
        if (state.workspace.batchStartPosHolder.getSize() > 2) {
            state.workspace.batchStartPosHolder.set(2, state.kvSlot);
        }
        if (state instanceof Qwen2MoEState moeState
                && moeState.workspace.activeBatchSizeHolder != null) {
            moeState.workspace.activeBatchSizeHolder.set(0, chunkSize);
        }

        long embStart = TIME_STAGING ? System.nanoTime() : 0L;
        // The embedding tensor's own representation, not the model-wide one: a mixed model holds
        // them apart, and reading 18-byte blocks as 34-byte ones is a plausible activation and
        // wrong output.
        switch (weights.getTokenEmbeddingTable().dataType()) {
            case F16 -> {
                if (!"FP16".equals(config.quantization())) {
                    // F16 embeddings beside Q8_0 layers (a UD-Q8_K_XL file): the Q8_0 activation
                    // reads the FP32 carrier the host fills, as for the kept types below.
                    HalfFloatArray table = weights.getTokenEmbeddingTable().asHalfFloatArray();
                    int dim = config.dim();
                    IntStream.range(0, chunkSize)
                            .parallel()
                            .forEach(
                                    b -> {
                                        int row = tokens[b] * dim;
                                        for (int j = 0; j < dim; j++) {
                                            state.workspace.wrapXBatch.set(
                                                    b * dim + j, table.get(row + j).getFloat32());
                                        }
                                    });
                    break;
                }
                MemorySegment embTable =
                        weights.getTokenEmbeddingTable().asHalfFloatArray().getSegment();
                long dimBytes = (long) config.dim() * Short.BYTES;
                for (int b = 0; b < chunkSize; b++) {
                    MemorySegment.copy(
                            embTable,
                            (long) tokens[b] * dimBytes,
                            state.workspace.embeddingXBatch.getSegment(),
                            (long) b * dimBytes,
                            dimBytes);
                }
            }
            case Q8_0 -> {
                var embTable = weights.getTokenEmbeddingTable().asByteArray();
                int dim = config.dim();
                int blocksPerRow = (dim + Q8_0_BLOCK_SIZE - 1) / Q8_0_BLOCK_SIZE;
                if (state.workspace.embeddingQ8Batch != null) {
                    // The activation decodes on the device: copy each token's raw row, which is
                    // a bulk copy even before the JIT has compiled anything here.
                    long rowBytes = (long) blocksPerRow * Q8_0_BLOCK_BYTES;
                    MemorySegment table = embTable.getSegment();
                    MemorySegment rows = state.workspace.embeddingQ8Batch.getSegment();
                    for (int b = 0; b < chunkSize; b++) {
                        MemorySegment.copy(
                                table, tokens[b] * rowBytes, rows, b * rowBytes, rowBytes);
                    }
                    break;
                }
                // Rows in parallel: each row decodes its own token into its own span of the
                // batch carrier, element by element as before.
                IntStream.range(0, chunkSize)
                        .parallel()
                        .forEach(
                                b -> {
                                    int tokenId = tokens[b];
                                    for (int j = 0; j < dim; j++) {
                                        int blockByteOffset =
                                                (tokenId * blocksPerRow + j / Q8_0_BLOCK_SIZE)
                                                        * Q8_0_BLOCK_BYTES;
                                        float scale =
                                                embTable.getHalfFloat(blockByteOffset).getFloat32();
                                        float quant =
                                                embTable.get(
                                                        blockByteOffset + 2 + j % Q8_0_BLOCK_SIZE);
                                        state.workspace.wrapXBatch.set(b * dim + j, quant * scale);
                                    }
                                });
            }
            case Q4_0 -> {
                if (state.workspace.embeddingQ8Batch != null) {
                    // The activation decodes on the device: copy each token's raw Q4_0 row.
                    long rowBytes =
                            (long) ((config.dim() + Q4_0_BLOCK_SIZE - 1) / Q4_0_BLOCK_SIZE)
                                    * Q4_0_BLOCK_BYTES;
                    MemorySegment table =
                            weights.getTokenEmbeddingTable().asByteArray().getSegment();
                    MemorySegment rows = state.workspace.embeddingQ8Batch.getSegment();
                    for (int b = 0; b < chunkSize; b++) {
                        MemorySegment.copy(
                                table, tokens[b] * rowBytes, rows, b * rowBytes, rowBytes);
                    }
                    break;
                }
                // Retained: 18 bytes per 32 weights, an unsigned nibble recentred by eight. Decoded
                // here into the FP32 batch carrier, as the Q8_0 branch above decodes its own — the
                // batch activation graph then passes it through rather than converting. Rows in
                // parallel, each its own span, the same expression per element: a chunk of 2,048
                // rows decoded one element at a time took longer than several of the layer
                // graphs it precedes.
                var embTable = weights.getTokenEmbeddingTable().asByteArray();
                int dim = config.dim();
                int blocksPerRow = (dim + Q4_0_BLOCK_SIZE - 1) / Q4_0_BLOCK_SIZE;
                IntStream.range(0, chunkSize)
                        .parallel()
                        .forEach(
                                b -> {
                                    int tokenId = tokens[b];
                                    for (int j = 0; j < dim; j++) {
                                        int blockByteOffset =
                                                (tokenId * blocksPerRow + j / Q4_0_BLOCK_SIZE)
                                                        * Q4_0_BLOCK_BYTES;
                                        float scale =
                                                embTable.getHalfFloat(blockByteOffset).getFloat32();
                                        int within = j % Q4_0_BLOCK_SIZE;
                                        int half = within / 16;
                                        int packed =
                                                embTable.get(
                                                                blockByteOffset
                                                                        + 2
                                                                        + (within - half * 16))
                                                        & 0xFF;
                                        int quant =
                                                half == 0 ? (packed & 0xF) : ((packed >> 4) & 0xF);
                                        state.workspace.wrapXBatch.set(
                                                b * dim + j, scale * (quant - 8));
                                    }
                                });
            }
            case Q4_1, Q5_0, Q4_K, Q5_K, Q6_K -> {
                // Kept as the file stores it: decoded here into the FP32 batch carrier through the
                // CPU tensor for that format, rows in parallel, as the branches above decode
                // theirs.
                var embTable = weights.getTokenEmbeddingTable();
                MemorySegment rows = embTable.asByteArray().getSegment();
                if (embTable.dataType() == DataType.Q6_K
                        && state.workspace.embeddingQ8Batch != null) {
                    // The activation decodes on the device: copy each token's raw Q6_K row.
                    long rowBytes = (long) (config.dim() / Q6_K_BLOCK_SIZE) * Q6_K_BLOCK_BYTES;
                    MemorySegment batchRows = state.workspace.embeddingQ8Batch.getSegment();
                    for (int b = 0; b < chunkSize; b++) {
                        MemorySegment.copy(
                                rows, tokens[b] * rowBytes, batchRows, b * rowBytes, rowBytes);
                    }
                    break;
                }
                FloatTensor table =
                        switch (embTable.dataType()) {
                            case Q4_1 ->
                                    new Q4_1FloatTensor((int) (rows.byteSize() / 20 * 32), rows);
                            case Q5_0 ->
                                    new Q5_0FloatTensor((int) (rows.byteSize() / 22 * 32), rows);
                            case Q4_K ->
                                    new Q4_KFloatTensor((int) (rows.byteSize() / 144 * 256), rows);
                            case Q5_K ->
                                    new Q5_KFloatTensor((int) (rows.byteSize() / 176 * 256), rows);
                            default ->
                                    new Q6_KFloatTensor((int) (rows.byteSize() / 210 * 256), rows);
                        };
                int dim = config.dim();
                IntStream.range(0, chunkSize)
                        .parallel()
                        .forEach(
                                b -> {
                                    int rowStart = tokens[b] * dim;
                                    for (int j = 0; j < dim; j++) {
                                        state.workspace.wrapXBatch.set(
                                                b * dim + j, table.getFloat(rowStart + j));
                                    }
                                });
            }
            default ->
                    throw new IllegalArgumentException(
                            "Unsupported embedding weight type: "
                                    + weights.getTokenEmbeddingTable().dataType());
        }

        // Whatever this family stages per prompt token that is not the token embedding — Gemma 4's
        // per-layer embedding rows are the only case today — for the whole chunk, before the graphs
        // that read it run.
        if (TIME_STAGING) {
            LOGGER.log(
                    System.Logger.Level.INFO,
                    "staging: token embeddings for {0} tokens in {1} ms",
                    chunkSize,
                    (System.nanoTime() - embStart) / 1e6);
        }
        long stageStart = TIME_STAGING ? System.nanoTime() : 0L;
        model.stageBatchDeviceInputs(state, tokens, startPos, chunkSize);
        if (TIME_STAGING) {
            LOGGER.log(
                    System.Logger.Level.INFO,
                    "staging: per-layer rows for {0} tokens in {1} ms",
                    chunkSize,
                    (System.nanoTime() - stageStart) / 1e6);
        }
    }

    /**
     * The decode step of the batched path: stage one token's embedding, then run the decode
     * activation, layer and logits graphs.
     *
     * <p>Returns the neutral {@link Logits} view over the array the plan produced. The logits stay
     * <b>device-resident</b> exactly as before — the view reads the same {@code FloatArray} in
     * place, and no readback, copy or synchronization is added or removed.
     *
     * @param model the model
     * @param state the session's state
     * @param token current token id
     * @param position sequence position
     * @param plan the batched prefill/decode GPU plan
     * @return the logits this invocation produced, for sampling
     */
    public static Logits decode(
            Model model, State state, int token, int position, BatchPrefillDecodePlan plan) {
        final Configuration config = model.configuration();
        final TornadoWeights weights = (TornadoWeights) model.weights();

        // The same per-token staging the single-token pass does first: a family with a device input
        // besides the token embedding needs it on every decode step, batched plan or not.
        model.stagePerTokenDeviceInputs(state, token, position);

        switch (weights.getTokenEmbeddingTable().dataType()) {
            case F16 -> {
                MemorySegment embTable =
                        weights.getTokenEmbeddingTable().asHalfFloatArray().getSegment();
                MemorySegment.copy(
                        embTable,
                        (long) token * config.dim() * Short.BYTES,
                        state.workspace.embeddingX.getSegment(),
                        0L,
                        (long) config.dim() * Short.BYTES);
            }
            case Q8_0 -> {
                MemorySegment embTable =
                        weights.getTokenEmbeddingTable().asByteArray().getSegment();
                int blocksPerToken = (config.dim() + Q8_0_BLOCK_SIZE - 1) / Q8_0_BLOCK_SIZE;
                long bytesPerToken = (long) blocksPerToken * Q8_0_BLOCK_BYTES;
                MemorySegment.copy(
                        embTable,
                        (long) token * bytesPerToken,
                        state.workspace.embeddingX.getSegment(),
                        0L,
                        bytesPerToken);
            }
            case Q4_0 -> {
                MemorySegment embTable =
                        weights.getTokenEmbeddingTable().asByteArray().getSegment();
                int blocksPerToken = (config.dim() + Q4_0_BLOCK_SIZE - 1) / Q4_0_BLOCK_SIZE;
                long bytesPerToken = (long) blocksPerToken * Q4_0_BLOCK_BYTES;
                MemorySegment.copy(
                        embTable,
                        (long) token * bytesPerToken,
                        state.workspace.embeddingX.getSegment(),
                        0L,
                        bytesPerToken);
            }
            case Q4_1, Q5_0, Q4_K, Q5_K, Q6_K -> {
                // Kept as the file stores it, decoded on the device: 20 bytes per 32 weights
                // (Q4_1), 22 (Q5_0), or 144, 176 or 210 per 256 (Q4_K, Q5_K, Q6_K).
                MemorySegment tokenEmbeddings =
                        weights.getTokenEmbeddingTable().asByteArray().getSegment();
                long bytesPerToken =
                        switch (weights.getTokenEmbeddingTable().dataType()) {
                            case Q4_1 -> (long) (config.dim() / 32) * 20;
                            case Q5_0 -> (long) (config.dim() / 32) * 22;
                            case Q4_K -> (long) (config.dim() / 256) * 144;
                            case Q5_K -> (long) (config.dim() / 256) * 176;
                            default -> (long) (config.dim() / 256) * 210;
                        };
                MemorySegment.copy(
                        tokenEmbeddings,
                        (long) token * bytesPerToken,
                        state.workspace.embeddingX.getSegment(),
                        0L,
                        bytesPerToken);
            }
            default ->
                    throw new IllegalArgumentException(
                            "Unsupported embedding weight type: "
                                    + weights.getTokenEmbeddingTable().dataType());
        }

        return state.workspace.logitsView(plan.tornadoVMForwardDecode(position));
    }
}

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
package org.beehive.jitllm.inference.state;

import java.util.Arrays;
import org.beehive.jitllm.backend.tornado.workspace.TornadoWorkspace;
import org.beehive.jitllm.backend.tornado.workspace.TornadoWorkspaces;
import org.beehive.jitllm.model.Configuration;
import org.beehive.jitllm.model.qwen35.Qwen35Configuration;
import org.beehive.jitllm.model.qwen35moe.Qwen35Experts;
import org.beehive.jitllm.model.qwen4exp.Qwen4ExpHyperparameters;
import org.beehive.jitllm.tensor.standard.ArrayFloatTensor;
import org.beehive.jitllm.tensor.standard.FloatTensor;

// @formatter:off
/**
 * Host state of {@code qwen4exp}: the {@code qwen35moe} state, plus the hyper-connection residual,
 * the per-position history the PLE n-gram hash and the block-sparse indexer read, and their
 * scratch.
 *
 * <p>Everything is sized at construction from the configuration and the hyperparameters, so a
 * decode step allocates nothing.
 */
// @formatter:on
public final class Qwen4ExpState extends Qwen35MoeState {

    // ---- hyper-connections --------------------------------------------------

    /** The {@code hc} residual streams, {@code hc * dim}, stream-major. */
    public final FloatTensor hcResidual;

    /** The grouped-normalized streams the mixer projects. */
    public final FloatTensor hcNormed;

    public final FloatTensor hcLow;
    public final FloatTensor hcGate;

    /** The injection logits, one per stream. */
    public final FloatTensor hcInject;

    // ---- PLE ------------------------------------------------------------------

    /** The token at each position, which the n-gram hash reads back. */
    public final int[] tokenHistory;

    public final int[] pleRows;
    public final FloatTensor pleEmbedding;
    public final FloatTensor pleKey;
    public final FloatTensor pleValue;
    public final FloatTensor pleQuery;
    public final FloatTensor pleGated;
    public final FloatTensor pleNormalized;

    /** The last {@code pleConvHistory()} normalized inputs, oldest first, {@code hcDim} each. */
    public final float[] pleConvState;

    // ---- block-sparse attention ----------------------------------------------

    /** Per sparse layer, the raw indexer key at every position, {@code indexerHeadDim} each. */
    public final float[][] indexerKeys;

    /**
     * Per sparse layer, every complete block's pooled, normalized and rotated key, {@code
     * indexerHeadDim} each. A block is pooled once, at the step that completes it.
     */
    public final float[][] indexerBlockKeys;

    public final FloatTensor indexerQuery;
    public final FloatTensor indexerPooled;
    public final float[] indexerBlockScores;

    /** Which positions the current query may attend to. */
    public final boolean[] attendable;

    /** The model's hyper-connection, indexer and PLE shape, which the device graphs read too. */
    public final Qwen4ExpHyperparameters hyperparameters;

    public Qwen4ExpState(
            Configuration config,
            Qwen35Experts experts,
            Qwen4ExpHyperparameters hp,
            int batchsize) {
        super(config, experts, batchsize);
        this.hyperparameters = hp;
        int dim = config.dim();
        int hcDim = hp.hcDim(dim);
        int context = config.contextLength();

        this.hcResidual = ArrayFloatTensor.allocate(hcDim);
        this.hcNormed = ArrayFloatTensor.allocate(hcDim);
        this.hcLow = ArrayFloatTensor.allocate(hp.hcLowRank());
        this.hcGate = ArrayFloatTensor.allocate(hcDim);
        this.hcInject = ArrayFloatTensor.allocate(hp.hcCount());

        this.tokenHistory = new int[context];
        this.pleRows = new int[Math.max(1, hp.pleHeads())];
        this.pleEmbedding = ArrayFloatTensor.allocate(Math.max(1, hp.pleEmbeddingDim()));
        this.pleKey = ArrayFloatTensor.allocate(hcDim);
        this.pleValue = ArrayFloatTensor.allocate(dim);
        this.pleQuery = ArrayFloatTensor.allocate(hcDim);
        this.pleGated = ArrayFloatTensor.allocate(hcDim);
        this.pleNormalized = ArrayFloatTensor.allocate(hcDim);
        this.pleConvState = new float[hp.pleConvHistory() * hcDim];

        int layers = hp.compressRatios().length;
        this.indexerKeys = new float[layers][];
        this.indexerBlockKeys = new float[layers][];
        int maxBlocks = 1;
        for (int l = 0; l < layers; l++) {
            // The device keeps its own (allocateIndexer).
            if (hp.isSparseAttention(l) && workspace.wrapX == null) {
                int blocks = context / hp.compressRatio(l) + 1;
                indexerKeys[l] = new float[context * hp.indexerHeadDim()];
                indexerBlockKeys[l] = new float[blocks * hp.indexerHeadDim()];
                maxBlocks = Math.max(maxBlocks, blocks);
            }
        }
        this.indexerQuery = ArrayFloatTensor.allocate(hp.indexerHeads() * hp.indexerHeadDim());
        this.indexerPooled = ArrayFloatTensor.allocate(hp.indexerHeadDim());
        this.indexerBlockScores = new float[maxBlocks];
        this.attendable = new boolean[context];

        if (workspace.wrapX != null) {
            allocateDevice(workspace, dim, experts, hp);
            allocateIndexer(workspace, config, hp);
            if (prefillBatchWidth > 1) {
                allocateDeviceBatch(workspace, config, hp, prefillBatchWidth);
            }
        }
    }

    /** One token's hyper-connection and PLE scratch, and the session's PLE history. */
    private static void allocateDevice(
            TornadoWorkspace ws, int dim, Qwen35Experts experts, Qwen4ExpHyperparameters hp) {
        int hcDim = hp.hcDim(dim);
        ws.wrapHcResidual = TornadoWorkspaces.floats(hcDim);
        ws.wrapHcNormed = TornadoWorkspaces.floats(hcDim);
        ws.wrapHcLow = TornadoWorkspaces.floats(hp.hcLowRank());
        ws.wrapHcGate = TornadoWorkspaces.floats(hcDim);
        ws.wrapHcInject = TornadoWorkspaces.floats(hp.hcCount());
        int embDim = Math.max(1, hp.pleEmbeddingDim());
        ws.wrapPleEmbedding = TornadoWorkspaces.floats(embDim);
        ws.wrapPleKey = TornadoWorkspaces.floats(hcDim);
        ws.wrapPleValue = TornadoWorkspaces.floats(dim);
        ws.wrapPleQuery = TornadoWorkspaces.floats(hcDim);
        ws.wrapPleGated = TornadoWorkspaces.floats(hcDim);
        ws.wrapPleNormalized = TornadoWorkspaces.floats(hcDim);
        ws.wrapPleHistory = TornadoWorkspaces.floats(Math.max(1, hp.pleConvHistory()) * hcDim);
        ws.wrapQwen4SharedHidden = TornadoWorkspaces.floats(Math.max(1, experts.sharedHiddenDim()));
        ws.wrapQwen4SharedSlot = TornadoWorkspaces.ints(1);
        ws.wrapQwen4SharedWeight = TornadoWorkspaces.floats(1);
        // [position, 1], staged with every token by Qwen4ExpDeviceStaging.
        ws.wrapQwen4TokenInfo = TornadoWorkspaces.ints(2);
    }

    /** The sparse attention's device arrays, where the context is long enough to need them. */
    private static void allocateIndexer(
            TornadoWorkspace ws, Configuration config, Qwen4ExpHyperparameters hp) {
        int context = config.contextLength();
        int sparse = 0;
        int ratio = 0;
        int blocks = 0;
        for (int l = 0; l < config.numberOfLayers(); l++) {
            if (hp.isSparseAttention(l)) {
                sparse++;
                ratio = Math.max(ratio, hp.compressRatio(l));
                blocks = Math.max(blocks, context / hp.compressRatio(l));
            }
        }
        if (sparse == 0 || context <= hp.indexerTopK()) {
            return;
        }
        int headDim = hp.indexerHeadDim();
        ws.wrapIndexQuery = TornadoWorkspaces.floats(hp.indexerHeads() * headDim);
        ws.wrapIndexKey = TornadoWorkspaces.floats(headDim);
        ws.wrapIndexRing = TornadoWorkspaces.floats(sparse * ratio * headDim);
        ws.wrapIndexBlockKeys =
                TornadoWorkspaces.floats(
                        Math.toIntExact((long) sparse * (blocks + 1) * headDim));
        ws.wrapIndexScores = TornadoWorkspaces.floats(blocks + 1);
        ws.wrapIndexTable = TornadoWorkspaces.ints(hp.indexerTopK() / 2 + 1);
        ws.wrapIndexSelected = TornadoWorkspaces.ints(2);
    }

    /** The same scratch a chunk wide, row-major. */
    private static void allocateDeviceBatch(
            TornadoWorkspace ws, Configuration config, Qwen4ExpHyperparameters hp, int batch) {
        int dim = config.dim();
        int hcDim = hp.hcDim(dim);
        // The tensor-core projections' scratch, sized by Qwen35State for the trunk's widest
        // input (hiddenDim), grown to the hyper-connections': the down and inject projections read
        // the wide residual (hcDim), the up projection's decoded weight is hcDim x lowRank.
        if (hcDim > config.hiddenDim()) {
            int padded = ((batch + 15) / 16) * 16;
            ws.wrapHbFP16BatchMMA = TornadoWorkspaces.halfFloats(padded * hcDim);
            if (Qwen35Configuration.dequantGemmWidth(batch)) {
                ws.wrapQ8ActBatch = TornadoWorkspaces.bytes(batch * hcDim);
                ws.wrapQ8ActScales = TornadoWorkspaces.floats(batch * hcDim / 32);
            }
        }
        if (Qwen35Configuration.dequantGemmWidth(batch)
                && (long) hcDim * hp.hcLowRank() > (long) config.hiddenDim() * dim) {
            ws.wrapDequantScratchFP16 = TornadoWorkspaces.halfFloats(hcDim * hp.hcLowRank());
        }
        ws.wrapHcResidualBatch = TornadoWorkspaces.floats(batch * hcDim);
        ws.wrapHcNormedBatch = TornadoWorkspaces.floats(batch * hcDim);
        ws.wrapHcLowBatch = TornadoWorkspaces.floats(batch * hp.hcLowRank());
        ws.wrapHcGateBatch = TornadoWorkspaces.floats(batch * hcDim);
        ws.wrapHcInjectBatch = TornadoWorkspaces.floats(batch * hp.hcCount());
        ws.wrapPleEmbeddingBatch =
                TornadoWorkspaces.floats(batch * Math.max(1, hp.pleEmbeddingDim()));
        ws.wrapPleKeyBatch = TornadoWorkspaces.floats(batch * hcDim);
        ws.wrapPleValueBatch = TornadoWorkspaces.floats(batch * dim);
        ws.wrapPleQueryBatch = TornadoWorkspaces.floats(batch * hcDim);
        ws.wrapPleGatedBatch = TornadoWorkspaces.floats(batch * hcDim);
        ws.wrapPleNormalizedBatch = TornadoWorkspaces.floats(batch * hcDim);
        if (ws.wrapIndexScores != null) {
            int headDim = hp.indexerHeadDim();
            ws.wrapIndexQueryBatch =
                    TornadoWorkspaces.floats(batch * hp.indexerHeads() * headDim);
            ws.wrapIndexKeyBatch = TornadoWorkspaces.floats(batch * headDim);
            ws.wrapIndexScoresBatch =
                    TornadoWorkspaces.floats(
                            Math.toIntExact((long) batch * ws.wrapIndexScores.getSize()));
            ws.wrapIndexTableBatch =
                    TornadoWorkspaces.ints(batch * ws.wrapIndexTable.getSize());
            ws.wrapIndexSelectedBatch = TornadoWorkspaces.ints(batch);
            ws.wrapIndexDenseRows = TornadoWorkspaces.ints(3);
        }
    }

    @Override
    public void resetSequenceState() {
        super.resetSequenceState();
        Arrays.fill(pleConvState, 0f);
    }
}

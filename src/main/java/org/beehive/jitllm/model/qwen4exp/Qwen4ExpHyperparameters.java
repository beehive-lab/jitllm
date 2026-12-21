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
package org.beehive.jitllm.model.qwen4exp;

// @formatter:off
/**
 * What {@code qwen4exp} states beyond the {@code qwen35moe} trunk configuration.
 *
 * <p>Three mechanisms, each read from its own key group:
 *
 * <ul>
 *   <li><b>Hyper-connections</b> ({@code hyper_connection.*}): the residual is {@code hcCount}
 *       parallel streams of {@code dim}. Before each mixer and each feed-forward a low-rank mixer
 *       collapses them to one input and emits per-stream injection weights for the block's output.
 *       They replace every RMSNorm of the trunk, including {@code output_norm}.
 *   <li><b>Block-sparse attention</b> ({@code attention.indexer.*}, {@code
 *       attention.compress_ratios}): each full-attention layer scores mean-pooled blocks of {@code
 *       compressRatio} keys with a small multi-head indexer and attends only to the top {@code
 *       indexerTopK} positions, plus the incomplete tail block. A ratio of zero means dense.
 *   <li><b>PLE n-gram embeddings</b> ({@code ple.*}): one linear-attention layer adds a gated,
 *       causally convolved embedding gathered from a hashed n-gram table. {@code pleLayer} is
 *       {@code -1} when the file carries none.
 * </ul>
 *
 * <p>Mirrors llama.cpp's {@code llama_model_qwen4exp::load_arch_hparams}.
 */
// @formatter:on
public record Qwen4ExpHyperparameters(
        int hcCount,
        int hcLowRank,
        int indexerHeads,
        int indexerHeadDim,
        int indexerTopK,
        int[] compressRatios,
        int pleLayer,
        int pleNgramSize,
        int pleHeadsPerNgram,
        int pleConvKernel,
        int pleEosTokenId,
        int pleHeadDim,
        long[] pleLayerMultipliers,
        long[] pleHeadOffsets,
        long[] pleHeadVocabSizes) {

    /** The width of the hyper-connection residual: {@code hcCount} streams of {@code dim}. */
    public int hcDim(int dim) {
        return hcCount * dim;
    }

    /** Whether layer {@code l} attends to a selected subset of positions rather than to all. */
    public boolean isSparseAttention(int l) {
        return l < compressRatios.length && compressRatios[l] > 0;
    }

    public int compressRatio(int l) {
        return l < compressRatios.length ? compressRatios[l] : 0;
    }

    /** How many of the first {@code layers} layers choose the positions they attend to. */
    public int sparseLayers(int layers) {
        int count = 0;
        for (int l = 0; l < layers; l++) {
            count += isSparseAttention(l) ? 1 : 0;
        }
        return count;
    }

    public int largestCompressRatio(int layers) {
        int ratio = 0;
        for (int l = 0; l < layers; l++) {
            ratio = Math.max(ratio, compressRatio(l));
        }
        return ratio;
    }

    /**
     * Blocks each sparse layer's index holds for {@code context} positions, or 0 when dense
     * attention is exact over all of them. Example: 8192 positions in blocks of 4, 2049.
     */
    public int indexBlocks(int layers, int context) {
        if (context <= indexerTopK) {
            return 0;
        }
        int blocks = 0;
        for (int l = 0; l < layers; l++) {
            if (isSparseAttention(l)) {
                blocks = Math.max(blocks, context / compressRatio(l) + 1);
            }
        }
        return blocks;
    }

    public boolean hasPle() {
        return pleLayer >= 0;
    }

    /** How many table rows each token gathers: one per head, {@code (ngram - 1) * perNgram}. */
    public int pleHeads() {
        return hasPle() ? (pleNgramSize - 1) * pleHeadsPerNgram : 0;
    }

    /** The gathered embedding's width, {@code pleHeads() * pleHeadDim}. */
    public int pleEmbeddingDim() {
        return pleHeads() * pleHeadDim;
    }

    /** How many past normalized inputs the PLE convolution reads: {@code (kernel - 1) * ngram}. */
    public int pleConvHistory() {
        return hasPle() ? (pleConvKernel - 1) * pleNgramSize : 0;
    }
}

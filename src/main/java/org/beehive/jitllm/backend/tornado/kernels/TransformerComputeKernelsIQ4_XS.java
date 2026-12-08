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

import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.types.HalfFloat;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;
import uk.ac.manchester.tornado.api.types.vectors.Float4;
import uk.ac.manchester.tornado.api.utils.QuantizationUtils;

/**
 * Device kernels that read {@code IQ4_XS} weights in the file's own representation, shaped like the
 * {@code Q5_0} kernels beside them: same signatures, same workgroups, same reductions.
 *
 * <h2>The block</h2>
 *
 * <p>256 weights in 136 bytes, in eight groups of 32: {@code d} (fp16) at 0, the high two bits of
 * each group's 6-bit scale at 2 (group {@code g} at bit {@code 2g}), the low four bits at 4 (group
 * {@code g} in byte {@code g / 2}), then 16 bytes of nibbles per group at 8 (weights 0..15 in the
 * low nibbles, 16..31 in the high ones). Weight {@code j} of group {@code g} is {@code d * (ls -
 * 32) * kvalue(q)}. {@code IQ4_XSDecodeTest} holds the decode against {@code IQ4_XSFloatTensor} on
 * the same bytes.
 */
public final class TransformerComputeKernelsIQ4_XS {

    /** Weights per block. */
    private static final int QK = 256;

    /** Weights per group, one scale each. */
    private static final int GROUP = 32;

    /** Bytes per block: 2 (d) + 2 (high scale bits) + 4 (low scale bits) + 128 (nibbles). */
    private static final int BLOCK_BYTES = 136;

    /** Byte offset of the nibbles within a block. */
    private static final int QS_OFFSET = 8;

    /** Prompt rows a tiled batch workgroup covers, as in {@code TransformerComputeKernelsQ5_0}. */
    private static final int ROW_TILE = 8;

    /** Output rows a tiled batch workgroup covers, as in {@code TransformerComputeKernelsQ5_0}. */
    private static final int COL_TILE = 2;

    private TransformerComputeKernelsIQ4_XS() {}

    /** Output rows a tiled batch workgroup covers. */
    public static int colTile() {
        return COL_TILE;
    }

    /** Prompt rows a tiled batch workgroup covers. */
    public static int rowTile() {
        return ROW_TILE;
    }

    /**
     * ggml's {@code kvalues_iq4nl[q]}: {@code -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25,
     * 38, 53, 69, 89, 113}, held as four little-endian words of four signed bytes, so that a kernel
     * needs no table.
     */
    public static int kvalue(int q) {
        int word = q < 8 ? (q < 4 ? 0xBFAD9881 : 0xF6EADDCF) : (q < 12 ? 0x26190D01 : 0x71594535);
        return (word << (24 - ((q & 3) << 3))) >> 24;
    }

    /** The four bytes' {@code kvalue}s of the nibbles at bits 0..3 of each byte of {@code q4}. */
    private static int kvalues4(int q4) {
        return (kvalue(q4 & 0xF) & 0xFF)
                | ((kvalue((q4 >>> 8) & 0xF) & 0xFF) << 8)
                | ((kvalue((q4 >>> 16) & 0xF) & 0xFF) << 16)
                | ((kvalue((q4 >>> 24) & 0xF) & 0xFF) << 24);
    }

    /** Group {@code g}'s scale {@code d * (ls - 32)} in the block at {@code blockByteOffset}. */
    static float groupScale(ByteArray w, int blockByteOffset, int g) {
        int scalesH = w.getHalfFloat(blockByteOffset + 2).getHalfFloatValue() & 0xFFFF;
        int low = w.get(blockByteOffset + 4 + (g >> 1)) & 0xFF;
        int ls = ((low >> ((g & 1) << 2)) & 0xF) | (((scalesH >> (g << 1)) & 3) << 4);
        return w.getHalfFloat(blockByteOffset).getFloat32() * (ls - 32);
    }

    /**
     * One weight, decoded from its block.
     *
     * @param w the whole weight matrix, as the file stores it
     * @param blockByteOffset byte offset of this element's block
     * @param withinBlock the element's index inside the block, 0..255
     */
    static float decode(ByteArray w, int blockByteOffset, int withinBlock) {
        int g = withinBlock >> 5;
        int within = withinBlock & 31;
        int half = within >> 4;
        int packed = w.get(blockByteOffset + QS_OFFSET + (g << 4) + (within & 15)) & 0xFF;
        return groupScale(w, blockByteOffset, g) * kvalue((packed >> (half << 2)) & 0xF);
    }

    /**
     * One row's dot product against {@code x}, reduced through shared memory. A thread takes eight
     * weights per step: four consecutive bytes of one group, both nibbles. {@code n} is a multiple
     * of 256.
     */
    static float rowDotShared(
            KernelContext context,
            int localSize,
            FloatArray x,
            int xOffset,
            ByteArray w,
            int n,
            int rowId) {
        int localId = context.localIdx;
        float[] localSums = context.allocateFloatLocalArray(localSize);
        int rowByteOffset = rowId * (n / QK) * BLOCK_BYTES;
        float partialSum = 0.0f;
        for (int unit = localId; unit < n / 8; unit += localSize) {
            int group = unit >> 2; // 32-weight groups across the row
            int j = (unit & 3) << 2;
            int block = group >> 3;
            int g = group & 7;
            int blockByteOffset = rowByteOffset + block * BLOCK_BYTES;
            float dl = groupScale(w, blockByteOffset, g);
            int qAt = blockByteOffset + QS_OFFSET + (g << 4) + j;
            int xAt = xOffset + group * GROUP + j;
            float sum = 0.0f;
            for (int k = 0; k < 4; k++) {
                int qByte = w.get(qAt + k) & 0xFF;
                sum += kvalue(qByte & 0xF) * x.get(xAt + k);
                sum += kvalue(qByte >> 4) * x.get(xAt + 16 + k);
            }
            partialSum += dl * sum;
        }
        localSums[localId] = partialSum;
        context.localBarrier();
        for (int stride = localSize / 2; stride > 0; stride >>= 1) {
            if (localId < stride) {
                localSums[localId] += localSums[localId + stride];
            }
            context.localBarrier();
        }
        return localSums[0];
    }

    /**
     * One row's packed-integer dot product, reduced across the workgroup, the activation quantized
     * by {@link TransformerComputeKernelsQ4_0#quantizeActivationQ8Blocks} in blocks of 32: a group
     * contributes {@code xScale * d * (ls - 32) * dot(kvalue(q), xq)}. The table values are signed
     * bytes, so no recentring term. Lanes walk groups, warps reduce by shuffle; {@code
     * localWorkGroupSize} is a multiple of 32.
     */
    private static float rowDotDP4A(
            KernelContext context,
            IntArray xQuants,
            FloatArray xScales,
            ByteArray w,
            int n,
            int rowId,
            int localWorkGroupSize) {
        int localId = context.localIdx;
        int warpCount = localWorkGroupSize / 32;
        float[] warpSums = context.allocateFloatLocalArray(warpCount);
        int groupsPerRow = n / GROUP;
        int rowByteOffset = rowId * (n / QK) * BLOCK_BYTES;
        float partialSum = 0.0f;
        for (int group = localId; group < groupsPerRow; group += localWorkGroupSize) {
            int blockByteOffset = rowByteOffset + (group >> 3) * BLOCK_BYTES;
            int g = group & 7;
            float scale = groupScale(w, blockByteOffset, g);
            int quantBase = group * (GROUP / 4);
            int dot = 0;
            for (int q = 0; q < 4; q++) {
                int quantOffset = blockByteOffset + QS_OFFSET + (g << 4) + q * 4;
                int packed =
                        (w.getHalfFloat(quantOffset).getHalfFloatValue() & 0xFFFF)
                                | ((w.getHalfFloat(quantOffset + 2).getHalfFloatValue() & 0xFFFF)
                                        << 16);
                dot =
                        QuantizationUtils.dp4a_packed(
                                kvalues4(packed & 0x0F0F0F0F), xQuants.get(quantBase + q), dot);
                dot =
                        QuantizationUtils.dp4a_packed(
                                kvalues4((packed >>> 4) & 0x0F0F0F0F),
                                xQuants.get(quantBase + 4 + q),
                                dot);
            }
            partialSum += scale * xScales.get(group) * dot;
        }
        partialSum += context.simdShuffleDown(partialSum, 16);
        partialSum += context.simdShuffleDown(partialSum, 8);
        partialSum += context.simdShuffleDown(partialSum, 4);
        partialSum += context.simdShuffleDown(partialSum, 2);
        partialSum += context.simdShuffleDown(partialSum, 1);
        if ((localId & 31) == 0) {
            warpSums[localId >> 5] = partialSum;
        }
        context.localBarrier();
        float total = 0.0f;
        for (int warp = 0; warp < warpCount; warp++) {
            total += warpSums[warp];
        }
        return total;
    }

    /**
     * {@code output[row] = w[row]·x} as packed integer dot products ({@link #rowDotDP4A}). {@code
     * xSums} is unused: the signature is the other types' one.
     */
    public static void matrixVectorGenericIQ4_XSDP4A(
            KernelContext context,
            IntArray xQuants,
            FloatArray xScales,
            IntArray xSums,
            FloatArray output,
            ByteArray w,
            int n,
            int d,
            int localWorkGroupSize) {
        int rowId = context.groupIdx;
        if (rowId >= d) {
            return;
        }
        float total = rowDotDP4A(context, xQuants, xScales, w, n, rowId, localWorkGroupSize);
        if (context.localIdx == 0) {
            output.set(rowId, total);
        }
    }

    /** {@code hb[row] += w[row]·x} as packed integer dot products ({@link #rowDotDP4A}). */
    public static void matrixVectorGenericWithResidualIQ4_XSDP4A(
            KernelContext context,
            IntArray xQuants,
            FloatArray xScales,
            IntArray xSums,
            FloatArray hb,
            ByteArray w,
            int n,
            int d,
            int localWorkGroupSize) {
        int rowId = context.groupIdx;
        if (rowId >= d) {
            return;
        }
        float total = rowDotDP4A(context, xQuants, xScales, w, n, rowId, localWorkGroupSize);
        if (context.localIdx == 0) {
            hb.set(rowId, hb.get(rowId) + total);
        }
    }

    /** {@code output[row] = w[row]·x}. */
    public static void matrixVectorGenericIQ4_XS(
            KernelContext context,
            FloatArray x,
            FloatArray output,
            ByteArray w,
            int n,
            int d,
            int localWorkGroupSize) {
        int rowId = context.groupIdx;
        if (rowId >= d) {
            return;
        }
        float sum = rowDotShared(context, localWorkGroupSize, x, 0, w, n, rowId);
        if (context.localIdx == 0) {
            output.set(rowId, sum);
        }
    }

    /** {@code hb[row] += w[row]·x}. */
    public static void matrixVectorGenericWithResidualIQ4_XS(
            KernelContext context,
            FloatArray x,
            FloatArray hb,
            ByteArray w,
            int n,
            int d,
            int localWorkGroupSize) {
        int rowId = context.groupIdx;
        if (rowId >= d) {
            return;
        }
        float sum = rowDotShared(context, localWorkGroupSize, x, 0, w, n, rowId);
        if (context.localIdx == 0) {
            hb.set(rowId, hb.get(rowId) + sum);
        }
    }

    /**
     * {@code out[b][row] = w[row]·x[b]} for a tile of up to {@link #ROW_TILE} prompt rows, one
     * workgroup per (row tile, output row pair): {@code TransformerComputeKernelsQ5_0}'s tiled
     * kernel with IQ4_XS's decode.
     */
    public static void matrixVectorTiledBatchIQ4_XS(
            KernelContext context,
            FloatArray xBatch,
            FloatArray outBatch,
            ByteArray w,
            int n,
            int d,
            int activeRows,
            int localWorkGroupSize) {
        tiledBatch(context, xBatch, outBatch, w, n, d, activeRows, localWorkGroupSize, false);
    }

    /**
     * {@code out[b][row] += w[row]·x[b]} for a tile of rows. See {@link
     * #matrixVectorTiledBatchIQ4_XS}.
     */
    public static void matrixVectorTiledBatchWithResidualIQ4_XS(
            KernelContext context,
            FloatArray xBatch,
            FloatArray outBatch,
            ByteArray w,
            int n,
            int d,
            int activeRows,
            int localWorkGroupSize) {
        tiledBatch(context, xBatch, outBatch, w, n, d, activeRows, localWorkGroupSize, true);
    }

    private static void tiledBatch(
            KernelContext context,
            FloatArray xBatch,
            FloatArray outBatch,
            ByteArray w,
            int n,
            int d,
            int activeRows,
            int localWorkGroupSize,
            boolean residual) {
        int colGroups = (d + COL_TILE - 1) / COL_TILE;
        int groupId = context.groupIdx;
        int tile = groupId / colGroups;
        int colGroup = groupId - tile * colGroups;
        int firstRow = tile * ROW_TILE;
        int firstCol = colGroup * COL_TILE;
        if (firstRow >= activeRows) {
            return;
        }
        int localId = context.localIdx;

        float[] localSums =
                context.allocateFloatLocalArray(localWorkGroupSize * ROW_TILE * COL_TILE);
        int blocksPerRow = n / QK;

        // Zeroed explicitly: a private array in generated device code is uninitialized stack.
        float[] acc = new float[ROW_TILE * COL_TILE];
        for (int t = 0; t < ROW_TILE * COL_TILE; t++) {
            acc[t] = 0.0f;
        }
        float[] xs = new float[ROW_TILE];

        for (int j = localId; j < n; j += localWorkGroupSize) {
            int blockIdx = j / QK;
            int withinBlock = j - blockIdx * QK;
            for (int r = 0; r < ROW_TILE; r++) {
                int row = firstRow + r;
                float value = 0.0f;
                if (row < activeRows) {
                    value = xBatch.get(row * n + j);
                }
                xs[r] = value;
            }
            for (int c = 0; c < COL_TILE; c++) {
                int outRow = firstCol + c;
                if (outRow < d) {
                    int blockByteOffset = (outRow * blocksPerRow + blockIdx) * BLOCK_BYTES;
                    float weight = decode(w, blockByteOffset, withinBlock);
                    for (int r = 0; r < ROW_TILE; r++) {
                        acc[c * ROW_TILE + r] += weight * xs[r];
                    }
                }
            }
        }

        for (int t = 0; t < ROW_TILE * COL_TILE; t++) {
            localSums[t * localWorkGroupSize + localId] = acc[t];
        }
        context.localBarrier();
        for (int stride = localWorkGroupSize / 2; stride > 0; stride >>= 1) {
            if (localId < stride) {
                for (int t = 0; t < ROW_TILE * COL_TILE; t++) {
                    localSums[t * localWorkGroupSize + localId] +=
                            localSums[t * localWorkGroupSize + localId + stride];
                }
            }
            context.localBarrier();
        }

        if (localId == 0) {
            for (int c = 0; c < COL_TILE; c++) {
                int outRow = firstCol + c;
                for (int r = 0; r < ROW_TILE; r++) {
                    int row = firstRow + r;
                    int slot = c * ROW_TILE + r;
                    if (outRow < d && row < activeRows) {
                        int index = row * d + outRow;
                        float value = localSums[slot * localWorkGroupSize];
                        if (residual) {
                            value += outBatch.get(index);
                        }
                        outBatch.set(index, value);
                    }
                }
            }
        }
    }

    /**
     * {@code IQ4_XS} weights decoded into FP16 at {@code destOffset} of {@code out}, in row-major
     * order, every call: one lane per quant byte, which holds the weight at its position in the
     * group and the one sixteen after it. {@code n} weights, so {@code n / 2} lanes.
     */
    public static void dequantizeIQ4_XSToFP16(
            KernelContext context, ByteArray w, HalfFloatArray out, int destOffset, int n) {
        int gid = context.globalIdx;
        if (gid < n >>> 1) {
            int block = gid >>> 7;
            int b = gid & 127;
            int g = b >>> 4;
            int j = b & 15;
            int blockByteOffset = block * BLOCK_BYTES;
            float scale = groupScale(w, blockByteOffset, g);
            int packed = w.get(blockByteOffset + QS_OFFSET + b) & 0xFF;
            int first = destOffset + block * QK + (g << 5) + j;
            out.set(first, new HalfFloat(scale * kvalue(packed & 0xF)));
            out.set(first + 16, new HalfFloat(scale * kvalue(packed >>> 4)));
        }
    }

    /**
     * {@code IQ4_XS} weights decoded into FP16 at {@code destOffset} of {@code out}, for a GEMM
     * that reads FP16 operands, skipped once {@code done[flag]} is set, on {@code
     * TransformerBatchPrefillKernels.dequantizeQ8_0ToFP16Once}'s fixed striding grid. A per-chunk
     * caller passes a flag that is never set.
     */
    public static void dequantizeIQ4_XSToFP16Once(
            KernelContext context,
            ByteArray w,
            HalfFloatArray out,
            int destOffset,
            int n,
            IntArray done,
            int flag) {
        int gid = context.globalIdx;
        if (gid < TransformerBatchPrefillKernels.DECODE_ONCE_LANES && done.get(flag) == 0) {
            for (int i = gid; i < n; i += TransformerBatchPrefillKernels.DECODE_ONCE_LANES) {
                int block = i / QK;
                float value = decode(w, block * BLOCK_BYTES, i - block * QK);
                out.set(destOffset + i, new HalfFloat(value));
            }
        }
    }

    /** Output rows per SIMD group of {@link #matrixVectorIQ4_XSSimdgroup}. */
    public static final int SIMDGROUP_ROWS = 4;

    /** SIMD groups per workgroup of {@link #matrixVectorIQ4_XSSimdgroup}. */
    public static final int SIMDGROUPS = 2;

    /** Output rows per workgroup of {@link #matrixVectorIQ4_XSSimdgroup}. */
    public static final int SIMDGROUP_GROUP_ROWS = SIMDGROUP_ROWS * SIMDGROUPS;

    /**
     * {@code output[row] (+)= w[row]·x}, one 32-lane SIMD group per four rows, as {@code
     * TransformerComputeKernelsQ4_K.matrixVectorQ4_KSimdgroup}: eight lanes cover a super-block,
     * one group of 32 weights each (four 32-bit words of nibbles), so a SIMD group walks four
     * super-blocks at a time, and the activation a lane loads serves all four rows. {@code
     * residual} 1 adds into {@code out}. Launch {@link #SIMDGROUP_GROUP_ROWS} rows per workgroup of
     * {@code 32 * SIMDGROUPS} threads.
     */
    public static void matrixVectorIQ4_XSSimdgroup(
            KernelContext context,
            FloatArray x,
            FloatArray out,
            ByteArray w,
            int n,
            int d,
            int residual) {
        int lane = context.localIdx & 31;
        int row0 = (context.groupIdx * SIMDGROUPS + (context.localIdx >> 5)) * SIMDGROUP_ROWS;
        int blocks = n / QK;
        int rowBytes = blocks * BLOCK_BYTES;
        int ix = lane >> 3;
        int g = lane & 7;
        // The sixteen table values in local memory: a lookup is cheaper than computing one.
        float[] lut = context.allocateFloatLocalArray(16);
        if (context.localIdx < 16) {
            lut[context.localIdx] = kvalue(context.localIdx);
        }
        context.localBarrier();
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        float sum2 = 0.0f;
        float sum3 = 0.0f;
        for (int ib = ix; ib < blocks; ib += 4) {
            int xb = ib * QK + (g << 5);
            Float4 l0 = x.getFloat4(xb + 0);
            Float4 l1 = x.getFloat4(xb + 4);
            Float4 l2 = x.getFloat4(xb + 8);
            Float4 l3 = x.getFloat4(xb + 12);
            Float4 h0 = x.getFloat4(xb + 16);
            Float4 h1 = x.getFloat4(xb + 20);
            Float4 h2 = x.getFloat4(xb + 24);
            Float4 h3 = x.getFloat4(xb + 28);
            float xl0 = l0.getX();
            float xl1 = l0.getY();
            float xl2 = l0.getZ();
            float xl3 = l0.getW();
            float xl4 = l1.getX();
            float xl5 = l1.getY();
            float xl6 = l1.getZ();
            float xl7 = l1.getW();
            float xl8 = l2.getX();
            float xl9 = l2.getY();
            float xl10 = l2.getZ();
            float xl11 = l2.getW();
            float xl12 = l3.getX();
            float xl13 = l3.getY();
            float xl14 = l3.getZ();
            float xl15 = l3.getW();
            float xh0 = h0.getX();
            float xh1 = h0.getY();
            float xh2 = h0.getZ();
            float xh3 = h0.getW();
            float xh4 = h1.getX();
            float xh5 = h1.getY();
            float xh6 = h1.getZ();
            float xh7 = h1.getW();
            float xh8 = h2.getX();
            float xh9 = h2.getY();
            float xh10 = h2.getZ();
            float xh11 = h2.getW();
            float xh12 = h3.getX();
            float xh13 = h3.getY();
            float xh14 = h3.getZ();
            float xh15 = h3.getW();
            for (int r = 0; r < SIMDGROUP_ROWS; r++) {
                int row = row0 + r;
                if (row < d) {
                    int base = row * rowBytes + ib * BLOCK_BYTES;
                    int qa = base + QS_OFFSET + (g << 4);
                    int q0 = w.getInt(qa);
                    int q1 = w.getInt(qa + 4);
                    int q2 = w.getInt(qa + 8);
                    int q3 = w.getInt(qa + 12);
                    float part =
                            groupScale(w, base, g)
                                    * (lut[(q0 >>> 0) & 0xF] * xl0
                                            + lut[(q0 >>> 4) & 0xF] * xh0
                                            + lut[(q0 >>> 8) & 0xF] * xl1
                                            + lut[(q0 >>> 12) & 0xF] * xh1
                                            + lut[(q0 >>> 16) & 0xF] * xl2
                                            + lut[(q0 >>> 20) & 0xF] * xh2
                                            + lut[(q0 >>> 24) & 0xF] * xl3
                                            + lut[(q0 >>> 28) & 0xF] * xh3
                                            + lut[(q1 >>> 0) & 0xF] * xl4
                                            + lut[(q1 >>> 4) & 0xF] * xh4
                                            + lut[(q1 >>> 8) & 0xF] * xl5
                                            + lut[(q1 >>> 12) & 0xF] * xh5
                                            + lut[(q1 >>> 16) & 0xF] * xl6
                                            + lut[(q1 >>> 20) & 0xF] * xh6
                                            + lut[(q1 >>> 24) & 0xF] * xl7
                                            + lut[(q1 >>> 28) & 0xF] * xh7
                                            + lut[(q2 >>> 0) & 0xF] * xl8
                                            + lut[(q2 >>> 4) & 0xF] * xh8
                                            + lut[(q2 >>> 8) & 0xF] * xl9
                                            + lut[(q2 >>> 12) & 0xF] * xh9
                                            + lut[(q2 >>> 16) & 0xF] * xl10
                                            + lut[(q2 >>> 20) & 0xF] * xh10
                                            + lut[(q2 >>> 24) & 0xF] * xl11
                                            + lut[(q2 >>> 28) & 0xF] * xh11
                                            + lut[(q3 >>> 0) & 0xF] * xl12
                                            + lut[(q3 >>> 4) & 0xF] * xh12
                                            + lut[(q3 >>> 8) & 0xF] * xl13
                                            + lut[(q3 >>> 12) & 0xF] * xh13
                                            + lut[(q3 >>> 16) & 0xF] * xl14
                                            + lut[(q3 >>> 20) & 0xF] * xh14
                                            + lut[(q3 >>> 24) & 0xF] * xl15
                                            + lut[(q3 >>> 28) & 0xF] * xh15);
                    if (r == 0) {
                        sum0 += part;
                    } else if (r == 1) {
                        sum1 += part;
                    } else if (r == 2) {
                        sum2 += part;
                    } else {
                        sum3 += part;
                    }
                }
            }
        }
        sum0 = simdSum(context, sum0);
        sum1 = simdSum(context, sum1);
        sum2 = simdSum(context, sum2);
        sum3 = simdSum(context, sum3);
        if (lane == 0) {
            storeRow(out, row0, d, sum0, residual);
            storeRow(out, row0 + 1, d, sum1, residual);
            storeRow(out, row0 + 2, d, sum2, residual);
            storeRow(out, row0 + 3, d, sum3, residual);
        }
    }

    private static float simdSum(KernelContext context, float v) {
        v += context.simdShuffleDown(v, 16);
        v += context.simdShuffleDown(v, 8);
        v += context.simdShuffleDown(v, 4);
        v += context.simdShuffleDown(v, 2);
        v += context.simdShuffleDown(v, 1);
        return v;
    }

    private static void storeRow(FloatArray out, int row, int d, float v, int residual) {
        if (row < d) {
            out.set(row, residual == 1 ? out.get(row) + v : v);
        }
    }
}

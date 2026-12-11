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
import uk.ac.manchester.tornado.api.math.TornadoMath;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;
import uk.ac.manchester.tornado.api.utils.QuantizationUtils;

// @formatter:off
/**
 * Decode projections over Q8_0 weights as packed integer dot products ({@code dp4a}).
 *
 * <p>The activation is the one {@link TransformerComputeKernelsQ4_0#quantizeActivationQ8Blocks}
 * prepares for the Q4_0 projections: 32-element blocks of signed bytes, four to an int, with an
 * FP32 scale per block. A Q8_0 weight block has the same shape — an FP16 scale and 32 signed bytes
 * — so a block's dot product is eight {@code dp4a} instructions on the raw bytes, times the two
 * scales. Unlike Q4_0 nothing is recentred, so the activation's block sums are not read.
 *
 * <p>One workgroup per output row, as in the Q4_0 kernels: each lane walks blocks, each warp
 * reduces with shuffles, and lane 0 combines the warps. {@code localWorkGroupSize} must be a
 * multiple of 32. A block's quants are read as nine aligned 32-bit words ({@link #blockDot}), and a
 * weight must hold an even number of blocks.
 */
// @formatter:on
public final class TransformerComputeKernelsQ8_0DP4A {

    private static final int QK = 32;
    private static final int BLOCK_BYTES = 34;

    private TransformerComputeKernelsQ8_0DP4A() {}

    /**
     * The integer dot product of weight block {@code blockIndex} with the activation block it
     * multiplies, from nine aligned 32-bit reads.
     *
     * <p>A block is 34 bytes, so an even block starts on a 4-byte boundary and its quants two bytes
     * later, and an odd block starts two bytes past one and its quants on it. Both read the nine
     * words from the boundary at or before the block: an odd block's eight quant words are words 1
     * to 8, and an even block's quant word {@code g} is the high half of word {@code g} and the low
     * half of word {@code g + 1}. An even block's last word reaches two bytes into the next block,
     * which exists because a weight holds an even number of blocks.
     */
    private static int blockDot(ByteArray w, int blockIndex, IntArray xQuants, int quantBase) {
        int odd = blockIndex & 1;
        int base = blockIndex * BLOCK_BYTES - (odd << 1);
        int dot = 0;
        int word = w.getInt(base);
        for (int g = 0; g < QK / 4; g++) {
            int next = w.getInt(base + 4 + g * 4);
            int packed = odd != 0 ? next : (word >>> 16) | (next << 16);
            dot = QuantizationUtils.dp4a_packed(packed, xQuants.get(quantBase + g), dot);
            word = next;
        }
        return dot;
    }

    /** One weight block's contribution: both scales times its integer dot product. */
    private static float blockPartial(
            ByteArray w, int rowBlockOffset, int block, IntArray xQuants, FloatArray xScales) {
        int blockByteOffset = (rowBlockOffset + block) * BLOCK_BYTES;
        return w.getHalfFloat(blockByteOffset).getFloat32()
                * xScales.get(block)
                * blockDot(w, blockByteOffset, xQuants, block * (QK / 4));
    }

    /** This lane's share of row {@code rowId}'s dot product. */
    private static float rowPartial(
            KernelContext context,
            IntArray xQuants,
            FloatArray xScales,
            ByteArray w,
            int n,
            int rowId,
            int localWorkGroupSize) {
        int blocksPerRow = n / QK;
        int rowBlockOffset = rowId * blocksPerRow;
        float partial = 0.0f;
        for (int block = context.localIdx; block < blocksPerRow; block += localWorkGroupSize) {
            int blockIndex = rowBlockOffset + block;
            float weightScale = w.getHalfFloat(blockIndex * BLOCK_BYTES).getFloat32();
            partial +=
                    weightScale
                            * xScales.get(block)
                            * blockDot(w, blockIndex, xQuants, block * (QK / 4));
        }
        return partial;
    }

    /**
     * {@link #rowPartial} of two weights of the same shape at once (gate and up): each step reads
     * both weights' blocks, so twice the loads are in flight. Each sum takes its blocks in the
     * order {@link #rowPartial} does, so the results are the same.
     */
    private static void rowPartialPair(
            KernelContext context,
            IntArray xQuants,
            FloatArray xScales,
            ByteArray w1,
            ByteArray w3,
            int n,
            int rowId,
            int localWorkGroupSize,
            float[] partials) {
        int blocksPerRow = n / QK;
        int rowBlockOffset = rowId * blocksPerRow;
        float first = 0.0f;
        float second = 0.0f;
        for (int block = context.localIdx; block < blocksPerRow; block += localWorkGroupSize) {
            int blockIndex = rowBlockOffset + block;
            int quantBase = block * (QK / 4);
            float xScale = xScales.get(block);
            int dot1 = blockDot(w1, blockIndex, xQuants, quantBase);
            int dot3 = blockDot(w3, blockIndex, xQuants, quantBase);
            first += w1.getHalfFloat(blockIndex * BLOCK_BYTES).getFloat32() * xScale * dot1;
            second += w3.getHalfFloat(blockIndex * BLOCK_BYTES).getFloat32() * xScale * dot3;
        }
        partials[0] = first;
        partials[1] = second;
    }

    /** {@code output[row] = w[row]·x}, the activation quantized. */
    public static void matrixVectorGenericQ8_0DP4A(
            KernelContext context,
            IntArray xQuants,
            FloatArray xScales,
            FloatArray output,
            ByteArray w,
            int n,
            int d,
            int localWorkGroupSize) {
        int rowId = context.groupIdx;
        float[] warpSums = context.allocateFloatLocalArray(localWorkGroupSize / 32);
        if (rowId < d) {
            float total =
                    rowDot(context, xQuants, xScales, w, n, rowId, localWorkGroupSize, warpSums);
            if (context.localIdx == 0) {
                output.set(rowId, total);
            }
        }
    }

    /** Row {@code rowId} of {@code w}·x reduced across the group; the total is valid in lane 0. */
    private static float rowDot(
            KernelContext context,
            IntArray xQuants,
            FloatArray xScales,
            ByteArray w,
            int n,
            int rowId,
            int localWorkGroupSize,
            float[] warpSums) {
        int localId = context.localIdx;
        int warpCount = localWorkGroupSize / 32;
        float partial = rowPartial(context, xQuants, xScales, w, n, rowId, localWorkGroupSize);
        partial += context.simdShuffleDown(partial, 16);
        partial += context.simdShuffleDown(partial, 8);
        partial += context.simdShuffleDown(partial, 4);
        partial += context.simdShuffleDown(partial, 2);
        partial += context.simdShuffleDown(partial, 1);
        if ((localId & 31) == 0) {
            warpSums[localId >> 5] = partial;
        }
        context.localBarrier();
        float total = 0.0f;
        for (int warp = 0; warp < warpCount; warp++) {
            total += warpSums[warp];
        }
        return total;
    }

    /**
     * The Q, K and V projections of one quantized activation in one launch: groups {@code [0,
     * qDim)} produce Q from {@code wq}, the next {@code kvDim} K from {@code wk}, the last {@code
     * kvDim} V from {@code wv}. Each branch is a whole row computation, so no weight array is
     * selected at run time.
     *
     * <p>Worker: {@code (qDim + 2 kvDim) * localWorkGroupSize} lanes, local {@code
     * localWorkGroupSize}, a multiple of 32.
     */
    public static void fusedQKVMatmulQ8_0DP4A(
            KernelContext context,
            IntArray xQuants,
            FloatArray xScales,
            FloatArray q,
            FloatArray k,
            FloatArray v,
            ByteArray wq,
            ByteArray wk,
            ByteArray wv,
            int n,
            int qDim,
            int kvDim,
            int localWorkGroupSize) {
        int rowId = context.groupIdx;
        int localId = context.localIdx;
        float[] warpSums = context.allocateFloatLocalArray(localWorkGroupSize / 32);
        // Each condition is uniform across the group, so the barrier inside is reached by all.
        if (rowId < qDim) {
            float total =
                    rowDot(context, xQuants, xScales, wq, n, rowId, localWorkGroupSize, warpSums);
            if (localId == 0) {
                q.set(rowId, total);
            }
        } else if (rowId < qDim + kvDim) {
            int row = rowId - qDim;
            float total =
                    rowDot(context, xQuants, xScales, wk, n, row, localWorkGroupSize, warpSums);
            if (localId == 0) {
                k.set(row, total);
            }
        } else if (rowId < qDim + 2 * kvDim) {
            int row = rowId - qDim - kvDim;
            float total =
                    rowDot(context, xQuants, xScales, wv, n, row, localWorkGroupSize, warpSums);
            if (localId == 0) {
                v.set(row, total);
            }
        }
    }

    /**
     * The Q, K and V projections of one quantized activation from a single combined weight, rows
     * {@code [0, qDim)} Q, the next {@code kvDim} K and the last {@code kvDim} V (Phi-3's {@code
     * wqkv}).
     *
     * <p>Worker: {@code (qDim + 2 kvDim) * localWorkGroupSize} lanes, local {@code
     * localWorkGroupSize}, a multiple of 32.
     */
    public static void combinedQKVMatmulQ8_0DP4A(
            KernelContext context,
            IntArray xQuants,
            FloatArray xScales,
            FloatArray q,
            FloatArray k,
            FloatArray v,
            ByteArray wqkv,
            int n,
            int qDim,
            int kvDim,
            int localWorkGroupSize) {
        int rowId = context.groupIdx;
        float[] warpSums = context.allocateFloatLocalArray(localWorkGroupSize / 32);
        if (rowId < qDim + 2 * kvDim) {
            float total =
                    rowDot(context, xQuants, xScales, wqkv, n, rowId, localWorkGroupSize, warpSums);
            if (context.localIdx == 0) {
                if (rowId < qDim) {
                    q.set(rowId, total);
                } else if (rowId < qDim + kvDim) {
                    k.set(rowId - qDim, total);
                } else {
                    v.set(rowId - qDim - kvDim, total);
                }
            }
        }
    }

    /**
     * {@code hb[row] = silu(wUp[row]·x) * (wUp[d + row]·x)} from a single combined gate/up weight,
     * gate rows first (Phi-3's {@code w_up}). The two reductions use separate scratch, so neither
     * overwrites the other's partials while they are read.
     */
    public static void combinedFFNGateUpSiLUQ8_0DP4A(
            KernelContext context,
            IntArray xQuants,
            FloatArray xScales,
            FloatArray hb,
            ByteArray wUp,
            int n,
            int d,
            int localWorkGroupSize) {
        int rowId = context.groupIdx;
        float[] gateSums = context.allocateFloatLocalArray(localWorkGroupSize / 32);
        float[] upSums = context.allocateFloatLocalArray(localWorkGroupSize / 32);
        if (rowId < d) {
            float gate =
                    rowDot(context, xQuants, xScales, wUp, n, rowId, localWorkGroupSize, gateSums);
            float up =
                    rowDot(
                            context,
                            xQuants,
                            xScales,
                            wUp,
                            n,
                            d + rowId,
                            localWorkGroupSize,
                            upSums);
            if (context.localIdx == 0) {
                float silu = gate / (1.0f + TornadoMath.exp(-gate));
                hb.set(rowId, silu * up);
            }
        }
    }

    /** {@code hb[row] += w[row]·x}, the activation quantized. */
    public static void matrixVectorGenericWithResidualQ8_0DP4A(
            KernelContext context,
            IntArray xQuants,
            FloatArray xScales,
            FloatArray hb,
            ByteArray w,
            int n,
            int d,
            int localWorkGroupSize) {
        int rowId = context.groupIdx;
        float[] warpSums = context.allocateFloatLocalArray(localWorkGroupSize / 32);
        if (rowId < d) {
            float total =
                    rowDot(context, xQuants, xScales, w, n, rowId, localWorkGroupSize, warpSums);
            if (context.localIdx == 0) {
                hb.set(rowId, hb.get(rowId) + total);
            }
        }
    }

    /**
     * {@code hb[row] += residualScale * (w[row]·x)}, the activation quantized: the residual
     * connection of a family that scales the branch before adding it (Granite's residual
     * multiplier).
     */
    public static void matrixVectorGenericWithScaledResidualQ8_0DP4A(
            KernelContext context,
            IntArray xQuants,
            FloatArray xScales,
            FloatArray hb,
            ByteArray w,
            int n,
            int d,
            int localWorkGroupSize,
            float residualScale) {
        int rowId = context.groupIdx;
        float[] warpSums = context.allocateFloatLocalArray(localWorkGroupSize / 32);
        if (rowId < d) {
            float total =
                    rowDot(context, xQuants, xScales, w, n, rowId, localWorkGroupSize, warpSums);
            if (context.localIdx == 0) {
                hb.set(rowId, hb.get(rowId) + residualScale * total);
            }
        }
    }

    /**
     * {@code hb[row] = silu(w1[row]·x) * (w3[row]·x)}, both projections against the same quantized
     * activation. SiLU is applied to the gate reduced across every warp, never per warp.
     */
    public static void fusedFFNGateUpSiLUQ8_0DP4A(
            KernelContext context,
            IntArray xQuants,
            FloatArray xScales,
            FloatArray hb,
            ByteArray w1,
            ByteArray w3,
            int n,
            int d,
            int localWorkGroupSize) {
        int rowId = context.groupIdx;
        if (rowId >= d) {
            return;
        }
        int localId = context.localIdx;
        int warpCount = localWorkGroupSize / 32;
        // Gate in the first warpCount entries, up in the second.
        float[] warpSums = context.allocateFloatLocalArray(warpCount * 2);

        float[] partials = new float[2];
        rowPartialPair(context, xQuants, xScales, w1, w3, n, rowId, localWorkGroupSize, partials);
        float gate = partials[0];
        float up = partials[1];
        gate += context.simdShuffleDown(gate, 16);
        gate += context.simdShuffleDown(gate, 8);
        gate += context.simdShuffleDown(gate, 4);
        gate += context.simdShuffleDown(gate, 2);
        gate += context.simdShuffleDown(gate, 1);
        up += context.simdShuffleDown(up, 16);
        up += context.simdShuffleDown(up, 8);
        up += context.simdShuffleDown(up, 4);
        up += context.simdShuffleDown(up, 2);
        up += context.simdShuffleDown(up, 1);
        if ((localId & 31) == 0) {
            warpSums[localId >> 5] = gate;
            warpSums[warpCount + (localId >> 5)] = up;
        }
        context.localBarrier();

        if (localId == 0) {
            float gateSum = 0.0f;
            float upSum = 0.0f;
            for (int warp = 0; warp < warpCount; warp++) {
                gateSum += warpSums[warp];
                upSum += warpSums[warpCount + warp];
            }
            float silu = gateSum / (1.0f + TornadoMath.exp(-gateSum));
            hb.set(rowId, silu * upSum);
        }
    }

    /**
     * {@code hb[row] = gelu(w1[row]·x) * (w3[row]·x)}, both projections against the same quantized
     * activation. GELU is applied to the gate reduced across every warp, never per warp.
     */
    public static void fusedFFNGateUpGeGLUQ8_0DP4A(
            KernelContext context,
            IntArray xQuants,
            FloatArray xScales,
            FloatArray hb,
            ByteArray w1,
            ByteArray w3,
            int n,
            int d,
            int localWorkGroupSize) {
        int rowId = context.groupIdx;
        if (rowId >= d) {
            return;
        }
        int localId = context.localIdx;
        int warpCount = localWorkGroupSize / 32;
        // Gate in the first warpCount entries, up in the second.
        float[] warpSums = context.allocateFloatLocalArray(warpCount * 2);

        float[] partials = new float[2];
        rowPartialPair(context, xQuants, xScales, w1, w3, n, rowId, localWorkGroupSize, partials);
        float gate = partials[0];
        float up = partials[1];
        gate += context.simdShuffleDown(gate, 16);
        gate += context.simdShuffleDown(gate, 8);
        gate += context.simdShuffleDown(gate, 4);
        gate += context.simdShuffleDown(gate, 2);
        gate += context.simdShuffleDown(gate, 1);
        up += context.simdShuffleDown(up, 16);
        up += context.simdShuffleDown(up, 8);
        up += context.simdShuffleDown(up, 4);
        up += context.simdShuffleDown(up, 2);
        up += context.simdShuffleDown(up, 1);
        if ((localId & 31) == 0) {
            warpSums[localId >> 5] = gate;
            warpSums[warpCount + (localId >> 5)] = up;
        }
        context.localBarrier();

        if (localId == 0) {
            float gateSum = 0.0f;
            float upSum = 0.0f;
            for (int warp = 0; warp < warpCount; warp++) {
                gateSum += warpSums[warp];
                upSum += warpSums[warpCount + warp];
            }
            hb.set(rowId, TransformerComputeKernelsLayered.geluActivation(gateSum) * upSum);
        }
    }
}

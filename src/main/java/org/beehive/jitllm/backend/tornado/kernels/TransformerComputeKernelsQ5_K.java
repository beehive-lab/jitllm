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
import uk.ac.manchester.tornado.api.types.HalfFloat;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;
import uk.ac.manchester.tornado.api.types.vectors.Float4;
import uk.ac.manchester.tornado.api.utils.QuantizationUtils;

/**
 * Device kernels that read {@code Q5_K} weights in the file's own representation.
 *
 * <p>Shaped like the {@code Q4_K} kernels beside them, and sharing their scale/minimum unpacking
 * exactly — Q5_K's twelve scale bytes are packed identically. What Q5_K adds is a fifth bit per
 * weight, held in a separate 32-byte plane rather than beside its nibble.
 *
 * <h2>The super-block</h2>
 *
 * <pre>
 *   offset   0   d       (fp16)    super-block scale for the quantized scales
 *   offset   2   dmin    (fp16)    super-block scale for the quantized minima
 *   offset   4   scales  (12 B)    eight 6-bit scale/min pairs
 *   offset  16   qh      (32 B)    the fifth bit of each of the 256 weights
 *   offset  48   qs     (128 B)    the low four bits
 * </pre>
 *
 * <p>A weight is {@code d * scale(sub) * q - dmin * min(sub)}, {@code q} five bits wide. The 256
 * weights are four pairs of 64; within a pair the first 32 take the low nibble of a byte and the
 * next 32 the high nibble of the same byte, and the fifth bit comes from bit {@code 2*pair} or
 * {@code 2*pair + 1} of the {@code qh} byte for that position.
 *
 * <p><b>Two things here are wrong-but-plausible if mis-addressed.</b> Taking the fifth bit from the
 * wrong bit position shifts a weight by sixteen quantization steps, and the {@code subBlock >= 4}
 * branch of the scale unpacking straddles two bytes. Neither shows up as anything but slightly
 * worse output. {@code Q5_KDecodeTest} holds this against {@code Q5_KFloatTensor} on adversarial
 * blocks rather than on values that happen to avoid those paths.
 */
public final class TransformerComputeKernelsQ5_K {

    /** Weights per super-block. */
    private static final int QK_K = 256;

    /** Bytes per super-block. */
    private static final int BLOCK_BYTES = 176;

    /** Byte offset of the packed 6-bit scale/min pairs. */
    private static final int SCALES_OFFSET = 4;

    /** Byte offset of the fifth-bit plane. */
    private static final int QH_OFFSET = 16;

    /** Byte offset of the low four bits. */
    private static final int QS_OFFSET = 48;

    /** {@code 2^-8}, {@code 2^-16}, {@code 2^-24}: a byte's weight read in place, not shifted. */
    private static final float S1 = 1.0f / 256.0f;

    private static final float S2 = 1.0f / 65536.0f;
    private static final float S3 = 1.0f / 16777216.0f;

    /**
     * Prompt rows a tiled batch workgroup covers.
     *
     * <p>Eight, like Q4_0's. A K-quant decode is the expensive part of this kernel — three byte
     * loads, a packed 6-bit scale pair and a fifth-bit extraction per weight — so the tile is worth
     * more here than there: it is the number of times that decode is *not* repeated.
     */
    private static final int ROW_TILE = 8;

    /**
     * Output rows a tiled batch workgroup covers, as in {@code TransformerComputeKernelsQ4_0}: the
     * activation tile is read once and reused across them.
     */
    private static final int COL_TILE = 2;

    /** Output rows a tiled batch workgroup covers. */
    public static int colTile() {
        return COL_TILE;
    }

    private TransformerComputeKernelsQ5_K() {}

    /**
     * The fp16 at {@code index}, assembled from two plain byte loads.
     *
     * <p>Deliberately not {@code ByteArray.getHalfFloat}: that call is what TornadoVM 5.2.0's
     * sketcher chokes on in this decode ("Unable to build sketch for method: fillInStackTrace"),
     * while whole-byte loads compile. Reading the two bytes and widening the half here keeps the
     * kernel on constructs the sketcher handles.
     *
     * <p>Subnormals are handled explicitly; infinities and NaNs are not, because a quantized block
     * scale is neither.
     */
    private static float halfFromBytes(ByteArray w, int index) {
        int lo = w.get(index) & 0xFF;
        int hi = w.get(index + 1) & 0xFF;
        int h = (hi << 8) | lo;
        int mantissa = h & 0x3FF;
        int exponent = (h >>> 10) & 0x1F;
        float magnitude;
        if (exponent == 0) {
            magnitude = mantissa * 5.9604645E-8f; // 2^-24, the subnormal step
        } else {
            // 2^(exponent-15) without a bit-pattern reinterpret and without a data-dependent
            // loop. Float.intBitsToFloat reaches the Metal backend as a node its LIR builder does
            // not implement ("TornadoInternalError: unimplemented" in MetalNodeLIRBuilder.doBlock),
            // and a counted loop over the exponent compiled but took minutes and produced zero.
            // The exponent is 1.30, so |e| < 16 and four fixed tests cover every case.
            int e = exponent - 15;
            int magnitudeOfE = e;
            if (e < 0) {
                magnitudeOfE = -e;
            }
            float scale = 1.0f;
            if ((magnitudeOfE & 1) != 0) {
                scale *= 2.0f;
            }
            if ((magnitudeOfE & 2) != 0) {
                scale *= 4.0f;
            }
            if ((magnitudeOfE & 4) != 0) {
                scale *= 16.0f;
            }
            if ((magnitudeOfE & 8) != 0) {
                scale *= 256.0f;
            }
            if (e < 0) {
                scale = 1.0f / scale;
            }
            magnitude = (1.0f + mantissa * (1.0f / 1024.0f)) * scale;
        }
        if ((h & 0x8000) != 0) {
            return -magnitude;
        }
        return magnitude;
    }

    /**
     * One weight, decoded from its super-block.
     *
     * <p>Package-private so the decode test can hold it against the host tensor directly on the
     * same bytes. TornadoVM inlines it.
     *
     * @param w the whole weight matrix, as the file stores it
     * @param blockByteOffset byte offset of this element's super-block
     * @param withinBlock the element's index inside the super-block, 0..255
     */
    static float decode(ByteArray w, int blockByteOffset, int withinBlock) {
        // Byte-assembled, like the kernel: the parity test calls this, and a decode that read its
        // scale differently from the one the device runs would be testing something else.
        float d = halfFromBytes(w, blockByteOffset);
        float dmin = halfFromBytes(w, blockByteOffset + 2);

        int pairIndex = withinBlock / 64; // 0..3
        int posInPair = withinBlock - pairIndex * 64; // 0..63
        int highNibble = posInPair / 32; // 0 for the first 32, 1 for the next
        int subBlock = pairIndex * 2 + highNibble;
        int posInHalf = posInPair - highNibble * 32; // 0..31

        int qsByte = w.get(blockByteOffset + QS_OFFSET + pairIndex * 32 + posInHalf) & 0xFF;
        int q = (highNibble == 0) ? (qsByte & 0xF) : ((qsByte >> 4) & 0xF);

        // The fifth bit is indexed by position within the pair's half, and by which nibble the
        // element came from — not by the element's index in the super-block. Its bit position is
        // `pairIndex * 2 + highNibble`.
        //
        // Written as three index-derived branches with constant shift amounts, which is neither
        // the obvious formulation nor an arbitrary one. Two shorter versions do not survive
        // TornadoVM's CUDA backend:
        //
        //   (qh >>> shift) & 1            a variable shift amount, which makes it emit
        //                                 deoptimization scaffolding it cannot declare —
        //                                 "identifier 'context' is undefined", "identifier
        //                                 'slots' is undefined"
        //   (qh & mask) == 0 ? 0 : 16     a conditional move, which asserts inside
        //                                 CUDALIRGenerator.emitIntegerTestMove
        //
        // Branching on a *loaded* value fails the same way as the variable shift. Branching on an
        // index does not — Q4_K's own `subBlock < 4` does exactly that and compiles. So the shift
        // is decomposed against the index: 4 for the high pair, 2 for an odd pair, 1 for the high
        // nibble, summing to the same amount, with the value's dataflow branch-free.
        int qhByte = w.get(blockByteOffset + QH_OFFSET + posInHalf) & 0xFF;
        int bits = qhByte;
        if (pairIndex >= 2) {
            bits = bits >> 4;
        }
        if ((pairIndex & 1) == 1) {
            bits = bits >> 2;
        }
        if (highNibble == 1) {
            bits = bits >> 1;
        }
        q += (bits & 1) * 16;

        int packed = scaleAndMin(w, blockByteOffset + SCALES_OFFSET, subBlock);
        return d * (packed >> 8) * q - dmin * (packed & 0xFF);
    }

    /**
     * A sub-block's 6-bit scale and minimum, packed as {@code (scale << 8) | min}.
     *
     * <p>Its own method rather than eight lines inside {@link #decode}, and that is a code
     * generation constraint rather than a style choice. Inlined, the whole decode was large enough
     * that TornadoVM's CUDA backend emitted a kernel referring to an undeclared {@code context} and
     * an undeclared local array — {@code identifier "context" is undefined}, {@code identifier
     * "slots" is undefined} — for the shared-memory reduction that calls it. The decode compiles
     * perfectly well on its own; it is the combination with the reduction that broke, and keeping
     * this branch in a separate method is what fixes it.
     *
     * <p>Both values are six bits, so they pack into one int with room to spare and no information
     * is lost. The {@code subBlock >= 4} case is the one where a 6-bit value straddles two bytes.
     */
    private static int scaleAndMin(ByteArray w, int scalesBase, int subBlock) {
        if (subBlock < 4) {
            return ((w.get(scalesBase + subBlock) & 63) << 8)
                    | (w.get(scalesBase + subBlock + 4) & 63);
        }
        int lowScale = w.get(scalesBase + subBlock + 4) & 0xFF;
        int highScale = w.get(scalesBase + subBlock - 4) & 0xFF;
        int sc = (lowScale & 0xF) | ((highScale >> 6) << 4);
        int m = ((lowScale >> 4) & 0xF) | (((w.get(scalesBase + subBlock) & 0xFF) >> 6) << 4);
        return (sc << 8) | m;
    }

    /**
     * {@link #scaleAndMin} of sub-block {@code subBlock} from the twelve scale bytes held as three
     * little-endian words: byte {@code i} is byte {@code i & 3} of word {@code i >> 2}.
     */
    private static int scaleAndMinFromWords(int s0, int s1, int s2, int subBlock) {
        int shift = (subBlock & 3) << 3;
        int low = subBlock < 4 ? 1 : 0;
        int a = ((low == 1 ? s0 : s1) >>> shift) & 0xFF;
        int b = ((low == 1 ? s1 : s2) >>> shift) & 0xFF;
        int c = (s0 >>> shift) & 0xFF;
        int sc = low * (a & 63) + (1 - low) * ((b & 0xF) | ((c >> 6) << 4));
        int m = low * (b & 63) + (1 - low) * (((b >> 4) & 0xF) | ((a >> 6) << 4));
        return (sc << 8) | m;
    }

    /** One row's dot product against {@code x}, reduced across a 32-lane subgroup. */
    private static float rowDotSimd32(
            KernelContext context, FloatArray x, ByteArray w, int n, int rowId) {
        int localId = context.localIdx;
        int blocksPerRow = (n + QK_K - 1) / QK_K;
        int rowBlockOffset = rowId * blocksPerRow;

        int subBlocks = n / 32;
        float partialSum = 0.0f;
        for (int sb = localId; sb < subBlocks; sb += 32) {
            partialSum += laneSum(x, w, n, rowBlockOffset, sb);
        }

        partialSum += context.simdShuffleDown(partialSum, 16);
        partialSum += context.simdShuffleDown(partialSum, 8);
        partialSum += context.simdShuffleDown(partialSum, 4);
        partialSum += context.simdShuffleDown(partialSum, 2);
        partialSum += context.simdShuffleDown(partialSum, 1);
        return partialSum;
    }

    /**
     * One lane's contribution to a row, walking whole 32-element sub-blocks.
     *
     * <p>Not the element-strided loop its Q4_K sibling uses, and the reason is a code generation
     * one as much as an efficiency one. Q5_K's per-element decode is large enough that TornadoVM's
     * CUDA backend emitted deoptimization scaffolding it cannot declare when the decode was inlined
     * into a loop — {@code identifier "context" is undefined}, {@code identifier "slots" is
     * undefined} — with the same decode compiling perfectly well outside a loop, and with both the
     * shared-memory and the shuffle reduction affected, so it was never about local memory.
     *
     * <p>Walking sub-blocks makes the per-element body small: a sub-block's scale, minimum, nibble
     * plane and fifth-bit position are all constant across its 32 elements, so they are computed
     * once instead of thirty-two times. That is the shape a Q5_K kernel should have had anyway.
     */
    private static float laneSum(
            FloatArray x, ByteArray w, int n, int rowBlockOffset, int subBlockIndex) {
        return laneSum(x, 0, w, n, rowBlockOffset, subBlockIndex);
    }

    /** The same sub-block, over a batch of activations starting at {@code xOffset}. */
    private static float laneSum(
            FloatArray x, int xOffset, ByteArray w, int n, int rowBlockOffset, int subBlockIndex) {
        int block = subBlockIndex / 8;
        int subInBlock = subBlockIndex - block * 8;
        int blockByteOffset = (rowBlockOffset + block) * BLOCK_BYTES;

        float d = halfFromBytes(w, blockByteOffset);
        float dmin = halfFromBytes(w, blockByteOffset + 2);
        int packed = scaleAndMin(w, blockByteOffset + SCALES_OFFSET, subInBlock);
        float scale = d * (packed >> 8);
        float minimum = dmin * (packed & 0xFF);

        int pairIndex = subInBlock >> 1;
        int highNibble = subInBlock & 1;
        int qsBase = blockByteOffset + QS_OFFSET + pairIndex * 32;
        int qhBase = blockByteOffset + QH_OFFSET;
        // Loop-invariant: the fifth bit's position depends only on the sub-block.
        int bitShift = pairIndex * 2 + highNibble;
        int elementBase = subBlockIndex * 32;

        float sum = 0.0f;
        for (int t = 0; t < 32; t++) {
            int qsByte = w.get(qsBase + t) & 0xFF;
            int low = qsByte & 0xF;
            if (highNibble == 1) {
                low = (qsByte >> 4) & 0xF;
            }
            int qhByte = w.get(qhBase + t) & 0xFF;
            int high = (qhByte >> bitShift) & 1;
            sum += (scale * (low + high * 16) - minimum) * x.get(xOffset + elementBase + t);
        }
        return sum;
    }

    /**
     * The dot product of the eight weights in four consecutive bytes of one 32-byte nibble run with
     * {@code x}, from {@code posInRun}, a multiple of four below 32, of run {@code pairIndex}: the
     * low nibbles are four weights of sub-block {@code 2 * pairIndex}, the high nibbles the same
     * four of sub-block {@code 2 * pairIndex + 1}, and their fifth bits are bits {@code 2 *
     * pairIndex} and {@code 2 * pairIndex + 1} of the same four {@code qh} bytes. The bytes, {@code
     * d}, {@code dmin} and both sub-blocks' scales and minimums are read once rather than once per
     * weight; each weight is still {@code d * sc * q - dmin * m} as {@link #decode} computes it.
     *
     * <p>The fifth bits are brought down by shifts decided by the run index, constant amounts, as
     * {@link #decode} brings its own down: a variable shift of a loaded value is what TornadoVM's
     * CUDA backend cannot lower. The weight bytes and the twelve scale bytes are read as whole
     * words, not byte by byte: the matrix-vector kernels are bound by the number of load
     * instructions, not by bytes.
     */
    private static float dot8(
            ByteArray w, int blockByteOffset, int pairIndex, int posInRun, FloatArray x, int xAt) {
        float d = w.getHalfFloat(blockByteOffset).getFloat32();
        float dmin = w.getHalfFloat(blockByteOffset + 2).getFloat32();
        // The twelve scale bytes as three words, byte i of word i / 4: sub-blocks 2 * pairIndex
        // and 2 * pairIndex + 1 decoded from them as scaleAndMin decodes them from the bytes.
        int s0 = w.getInt(blockByteOffset + SCALES_OFFSET);
        int s1 = w.getInt(blockByteOffset + SCALES_OFFSET + 4);
        int s2 = w.getInt(blockByteOffset + SCALES_OFFSET + 8);
        int lowPacked = scaleAndMinFromWords(s0, s1, s2, pairIndex * 2);
        int highPacked = scaleAndMinFromWords(s0, s1, s2, pairIndex * 2 + 1);
        float lowScale = d * (lowPacked >> 8);
        float lowMinimum = dmin * (lowPacked & 0xFF);
        float highScale = d * (highPacked >> 8);
        float highMinimum = dmin * (highPacked & 0xFF);

        int qsAt = blockByteOffset + QS_OFFSET + pairIndex * 32 + posInRun;
        int qhAt = blockByteOffset + QH_OFFSET + posInRun;
        float sum = 0.0f;
        for (int g = 0; g < 8; g += 4) {
            // Four bytes at a time, as one word: the block is 176 bytes and both offsets add
            // multiples of four.
            int qsWord = w.getInt(qsAt + g);
            int qhWord = w.getInt(qhAt + g);
            if (pairIndex >= 2) {
                qhWord = qhWord >>> 4;
            }
            if ((pairIndex & 1) == 1) {
                qhWord = qhWord >>> 2;
            }
            int low = (qsWord & 0x0F0F0F0F) | ((qhWord & 0x01010101) << 4);
            int high = ((qsWord >>> 4) & 0x0F0F0F0F) | (((qhWord >>> 1) & 0x01010101) << 4);
            // Four activations a load: xAt + g is a multiple of four.
            Float4 lo = x.getFloat4(xAt + g);
            Float4 hi = x.getFloat4(xAt + 32 + g);
            sum += (lowScale * (low & 0xFF) - lowMinimum) * lo.getX();
            sum += (highScale * (high & 0xFF) - highMinimum) * hi.getX();
            sum += (lowScale * ((low >>> 8) & 0xFF) - lowMinimum) * lo.getY();
            sum += (highScale * ((high >>> 8) & 0xFF) - highMinimum) * hi.getY();
            sum += (lowScale * ((low >>> 16) & 0xFF) - lowMinimum) * lo.getZ();
            sum += (highScale * ((high >>> 16) & 0xFF) - highMinimum) * hi.getZ();
            sum += (lowScale * ((low >>> 24) & 0xFF) - lowMinimum) * lo.getW();
            sum += (highScale * ((high >>> 24) & 0xFF) - highMinimum) * hi.getW();
        }
        return sum;
    }

    /** One row's dot product against {@code x}, reduced through shared memory. */
    private static float rowDotShared(
            KernelContext context, int localSize, FloatArray x, ByteArray w, int n, int rowId) {
        return rowDotShared(context, localSize, x, 0, w, n, rowId);
    }

    /** The same reduction over one row of a batch of activations. */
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

        int rowByteOffset = rowId * (n / QK_K) * BLOCK_BYTES;

        // Eight weights per step through dot8: four consecutive bytes of a nibble run, both
        // nibbles, so a simdgroup's loads cover whole runs rather than one byte of each.
        float partialSum = 0.0f;
        for (int unit = localId; unit < n / 16; unit += localSize) {
            int blockIdx = unit / 16;
            int unitInBlock = unit - blockIdx * 16;
            int pairIndex = unitInBlock / 4;
            int posInRun = (unitInBlock - pairIndex * 4) * 8;
            partialSum +=
                    dot8(
                            w,
                            rowByteOffset + blockIdx * BLOCK_BYTES,
                            pairIndex,
                            posInRun,
                            x,
                            xOffset + blockIdx * QK_K + pairIndex * 64 + posInRun);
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

    /** {@code output[row] = w[row]·x}. */
    public static void matrixVectorGenericQ5_K(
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
        float sum = rowDotShared(context, localWorkGroupSize, x, w, n, rowId);
        if (context.localIdx == 0) {
            output.set(rowId, sum);
        }
    }

    // @formatter:off
    /**
     * {@code output[row] = w[row]·x}, one warp per row and {@code
     * Gemma4Kernels.WARP_ROWS_PER_GROUP} rows per workgroup. Lane {@code l} takes the 16-weight
     * units {@code l, l + 32, ...} of its row — eight positions of one 32-byte nibble run, both its
     * sub-blocks — through {@link #dot8}, so neighbouring lanes read neighbouring bytes of a block;
     * a shuffle tree sums the lanes. The generic kernel gives every row a workgroup and a
     * shared-memory tree. Same products; the sum is reassociated across lanes. Example:
     * Qwen4-35B-A3B's delta-net qkv and gate projections, 8192 and 4096 rows over {@code n = 2048}:
     * four units a lane. Worker: {@code ceil(d / 8) * 256} lanes, local 256.
     */
    // @formatter:on
    public static void matrixVectorQ5_KWarp(
            KernelContext context, FloatArray x, FloatArray output, ByteArray w, int n, int d) {
        int warp = context.localIdx >> 5;
        int lane = context.localIdx & 31;
        int rowId = context.groupIdx * Gemma4Kernels.WARP_ROWS_PER_GROUP + warp;
        if (rowId >= d) {
            return;
        }
        int blocks = n / QK_K;
        int rowByteOffset = rowId * blocks * BLOCK_BYTES;
        float sum = 0.0f;
        for (int unit = lane; unit < blocks * 16; unit += 32) {
            int block = unit >> 4;
            int pair = (unit >> 2) & 3;
            int pos = (unit & 3) * 8;
            sum +=
                    dot8(
                            w,
                            rowByteOffset + block * BLOCK_BYTES,
                            pair,
                            pos,
                            x,
                            block * QK_K + pair * 64 + pos);
        }
        sum += context.simdShuffleDown(sum, 16);
        sum += context.simdShuffleDown(sum, 8);
        sum += context.simdShuffleDown(sum, 4);
        sum += context.simdShuffleDown(sum, 2);
        sum += context.simdShuffleDown(sum, 1);
        if (lane == 0) {
            output.set(rowId, sum);
        }
    }

    /** Subgroup-shuffle variant of {@link #matrixVectorGenericQ5_K}. */
    public static void matrixVectorGenericQ5_KSimd32(
            KernelContext context, FloatArray x, FloatArray output, ByteArray w, int n, int d) {
        int rowId = context.groupIdx;
        if (rowId >= d) {
            return;
        }
        float sum = rowDotSimd32(context, x, w, n, rowId);
        if (context.localIdx == 0) {
            output.set(rowId, sum);
        }
    }

    /** {@code hb[row] += w[row]·x}. */
    public static void matrixVectorGenericWithResidualQ5_K(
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
        float sum = rowDotShared(context, localWorkGroupSize, x, w, n, rowId);
        if (context.localIdx == 0) {
            hb.set(rowId, hb.get(rowId) + sum);
        }
    }

    /**
     * {@code output[row] = w[row]·x}: {@link #matrixVectorGenericWithResidualQ5_KDP4A}'s product,
     * stored rather than added to a residual. The same scratch, lanes and reduction.
     */
    public static void matrixVectorGenericQ5_KDP4A(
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
        int localId = context.localIdx;
        int warpCount = localWorkGroupSize / 32;
        float[] warpSums = context.allocateFloatLocalArray(warpCount);

        int blocksPerRow = (n + QK_K - 1) / QK_K;
        int rowBlockOffset = rowId * blocksPerRow;
        int subBlocks = n / 32;

        float partialSum = 0.0f;
        for (int sb = localId; sb < subBlocks; sb += localWorkGroupSize) {
            partialSum += laneSumPacked(xQuants, xScales, xSums, w, rowBlockOffset, sb);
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

        if (localId == 0) {
            float total = 0.0f;
            for (int warp = 0; warp < warpCount; warp++) {
                total += warpSums[warp];
            }
            output.set(rowId, total);
        }
    }

    /**
     * {@code hb[row] = silu(w1[row]·x) * (w3[row]·x)}, both Q5_K projections against the same
     * quantized activation in one launch: the packed counterpart of {@link #fusedFFNGateUpSiLUQ5_K}
     * and the Q5_K one of {@code TransformerComputeKernelsQ4_K.fusedFFNGateUpSiLUQ4_KDP4A}. Each
     * lane takes a sub-block of both rows per step, as {@link #matrixVectorGenericQ5_KDP4A} takes
     * one; SiLU is applied to the gate reduced across every warp, never per warp. Worker: one
     * workgroup of {@code localWorkGroupSize} lanes (a multiple of 32) per row; {@code n} a
     * multiple of 256.
     */
    public static void fusedFFNGateUpSiLUQ5_KDP4A(
            KernelContext context,
            IntArray xQuants,
            FloatArray xScales,
            IntArray xSums,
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

        int blocksPerRow = (n + QK_K - 1) / QK_K;
        int rowBlockOffset = rowId * blocksPerRow;
        int subBlocks = n / 32;

        float gate = 0.0f;
        float up = 0.0f;
        for (int sb = localId; sb < subBlocks; sb += localWorkGroupSize) {
            gate += laneSumPacked(xQuants, xScales, xSums, w1, rowBlockOffset, sb);
            up += laneSumPacked(xQuants, xScales, xSums, w3, rowBlockOffset, sb);
        }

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

    // @formatter:off
    /**
     * {@code hb[row] += w[row]·x} with the weights read as {@code Q5_K} and the dot product done in
     * packed integers.
     *
     * <p>Same shape as {@link #matrixVectorGenericWithResidualQ5_K} — one workgroup per output row,
     * a lane per 32-element sub-block — and a different inner loop. That one decodes each weight to
     * a float and multiplies it by a float activation; this one keeps the five-bit integer and
     * issues eight {@code dp4a} instructions per sub-block against an activation quantized to
     * eight-bit blocks of the same 32.
     *
     * <h2>The algebra, which is not Q4_0's</h2>
     *
     * <p>A Q5_K weight is {@code d * sc(sub) * q - dmin * m(sub)}, so a sub-block's contribution
     * splits into a term over the quantized weights and a term over the activation alone:
     *
     * <pre>  sum (d*sc*q_w - dmin*m) * x  =  d*sc * sum q_w*q_x * dx  -  dmin*m * sum q_x * dx
     * </pre>
     *
     * <p>The first sum is what {@code dp4a} computes; the second is the plain <b>sum of the
     * activation's quants</b>, which {@code quantizeActivationQ8Blocks} already stores. This is the
     * same three-array scratch the Q4_0 path fills and a different use of it: there the sum is
     * multiplied by the constant 8, Q4_0's recentring; here it is multiplied by the sub-block's own
     * six-bit minimum. llama.cpp's {@code vec_dot_q5_K_q8_1} computes that sum on the fly with a
     * {@code dp4a} against {@code 0x01010101}; ours is precomputed, so the inner loop is eight
     * instructions rather than sixteen.
     *
     * <p>The five-bit quants are 0..31 — unsigned, and never recentred — so every packed byte is a
     * valid signed byte and nothing here can reach the unsigned-recentring defect recorded in the
     * TornadoVM backend. There is no activation-side correction constant at all.
     *
     * <p>Four consecutive weights of a sub-block come from four consecutive {@code qs} bytes and
     * four consecutive {@code qh} bytes, which is why the loop packs in groups of four: the same
     * grouping the activation's quants already have.
     *
     * <p>The reduction is the warp-shuffle butterfly every packed kernel uses, and this kernel is
     * therefore gated on {@code DeviceCapability.PACKED_INTEGER_DOT} for both of the reasons that
     * capability names. Devices without it keep {@link #matrixVectorGenericWithResidualQ5_K}.
     *
     * <p>The residual is applied once, by the thread that owns the row, after the combine.
     */
    // @formatter:on
    public static void matrixVectorGenericWithResidualQ5_KDP4A(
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
        int localId = context.localIdx;
        int warpCount = localWorkGroupSize / 32;
        float[] warpSums = context.allocateFloatLocalArray(warpCount);

        int blocksPerRow = (n + QK_K - 1) / QK_K;
        int rowBlockOffset = rowId * blocksPerRow;
        int subBlocks = n / 32;

        float partialSum = 0.0f;
        for (int sb = localId; sb < subBlocks; sb += localWorkGroupSize) {
            partialSum += laneSumPacked(xQuants, xScales, xSums, w, rowBlockOffset, sb);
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

        if (localId == 0) {
            float total = 0.0f;
            for (int warp = 0; warp < warpCount; warp++) {
                total += warpSums[warp];
            }
            hb.set(rowId, hb.get(rowId) + total);
        }
    }

    /**
     * One sub-block's contribution, in packed integers.
     *
     * <p>Its own method for the same code generation reason {@link #laneSum} is: this decode
     * inlined into the reduction is what made TornadoVM's CUDA backend emit references to an
     * undeclared {@code context}. Everything a sub-block shares — its scale, its minimum, which
     * nibble it takes and which bit of {@code qh} — is computed once here, outside the loop over
     * its 32 weights.
     */
    private static float laneSumPacked(
            IntArray xQuants,
            FloatArray xScales,
            IntArray xSums,
            ByteArray w,
            int rowBlockOffset,
            int subBlockIndex) {
        int block = subBlockIndex / 8;
        int subInBlock = subBlockIndex - block * 8;
        int blockByteOffset = (rowBlockOffset + block) * BLOCK_BYTES;

        float d = halfFromBytes(w, blockByteOffset);
        float dmin = halfFromBytes(w, blockByteOffset + 2);
        int packedScale = scaleAndMin(w, blockByteOffset + SCALES_OFFSET, subInBlock);
        float scale = d * (packedScale >> 8);
        float minimum = dmin * (packedScale & 0xFF);

        int pairIndex = subInBlock >> 1;
        int highNibble = subInBlock & 1;
        int qsBase = blockByteOffset + QS_OFFSET + pairIndex * 32;
        int qhBase = blockByteOffset + QH_OFFSET;
        int bitShift = pairIndex * 2 + highNibble;
        int quantBase = subBlockIndex * 8;

        int dot = 0;
        for (int g = 0; g < 8; g++) {
            int t = g * 4;
            // Both planes two bytes at a time, as TransformerComputeKernelsQ4_0 documents. Q5_K
            // needs no alignment argument beyond its layout: a super-block is 176 bytes, qs starts
            // at 48 and steps by 32, qh starts at 16, and t is a multiple of four, so every one of
            // these addresses is four-byte aligned.
            int lowBits = w.getHalfFloat(qsBase + t).getHalfFloatValue() & 0xFFFF;
            int highBits = w.getHalfFloat(qsBase + t + 2).getHalfFloatValue() & 0xFFFF;
            int qs = lowBits | (highBits << 16);
            // The same nibble for all four weights, taken across the word instead of per byte.
            int packedWeights = qs & 0x0F0F0F0F;
            if (highNibble == 1) {
                packedWeights = (qs >>> 4) & 0x0F0F0F0F;
            }
            int hLowBits = w.getHalfFloat(qhBase + t).getHalfFloatValue() & 0xFFFF;
            int hHighBits = w.getHalfFloat(qhBase + t + 2).getHalfFloatValue() & 0xFFFF;
            int qh = hLowBits | (hHighBits << 16);
            // bitShift is at most seven, so shifting the whole word moves each byte's selected
            // bit to that byte's bit zero; the mask discards what crosses in from the byte above.
            // The nibbles are at most fifteen, so setting bit four cannot carry and the or is the
            // add the byte-wise form wrote.
            packedWeights |= ((qh >>> bitShift) & 0x01010101) << 4;
            dot = QuantizationUtils.dp4a_packed(packedWeights, xQuants.get(quantBase + g), dot);
        }

        return xScales.get(subBlockIndex) * (scale * dot - minimum * xSums.get(subBlockIndex));
    }

    /** Subgroup-shuffle variant of {@link #matrixVectorGenericWithResidualQ5_K}. */
    public static void matrixVectorGenericWithResidualQ5_KSimd32(
            KernelContext context, FloatArray x, FloatArray hb, ByteArray w, int n, int d) {
        int rowId = context.groupIdx;
        if (rowId >= d) {
            return;
        }
        float sum = rowDotSimd32(context, x, w, n, rowId);
        if (context.localIdx == 0) {
            hb.set(rowId, hb.get(rowId) + sum);
        }
    }

    /** Prompt rows a tiled batch workgroup covers. */
    public static int rowTile() {
        return ROW_TILE;
    }

    // @formatter:off
    /**
     * {@code out[b][row] = w[row]·x[b]} for a tile of up to {@link #ROW_TILE} prompt rows, one
     * workgroup per (row tile, output row).
     *
     * <p>The untiled batch kernel beside this one reads and decodes the whole weight row once per
     * prompt row; a chunk of thirty-two therefore decodes every weight thirty-two times. This one
     * decodes each sub-block once and dots it against every active row of the tile, so the same
     * chunk decodes it four times.
     *
     * <p>Rows past {@code activeRows} contribute nothing and are not written, which is what makes a
     * partially filled chunk produce the same numbers as a full one.
     */
    // @formatter:on
    public static void matrixVectorTiledBatchQ5_K(
            KernelContext context,
            FloatArray xBatch,
            FloatArray outBatch,
            ByteArray w,
            int n,
            int d,
            int activeRows,
            int localWorkGroupSize) {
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
        int blocksPerRow = (n + QK_K - 1) / QK_K;
        int subBlocks = n / 32;

        // Zeroed explicitly: a private array in generated device code is uninitialized stack.
        float[] acc = new float[ROW_TILE * COL_TILE];
        for (int t = 0; t < ROW_TILE * COL_TILE; t++) {
            acc[t] = 0.0f;
        }
        float[] xs = new float[ROW_TILE];

        // A lane owns one *element* of a sub-block, not a whole sub-block. Giving a lane the whole
        // sub-block makes it read 32 contiguous activations no other lane in the warp reads —
        // affordable at one activation row, eight times the uncoalesced traffic at a tile of
        // eight, and measurably slower than not tiling at all. With the warp on one sub-block the
        // tile's activation reads are contiguous across it, at the cost of all 32 lanes
        // recomputing a three-byte sub-block header.
        int lane = localId & 31;
        int warp = localId >> 5;
        int warps = localWorkGroupSize >> 5;

        for (int sb = warp; sb < subBlocks; sb += warps) {
            int block = sb / 8;
            int subInBlock = sb - block * 8;
            int pairIndex = subInBlock >> 1;
            int highNibble = subInBlock & 1;
            int bitShift = pairIndex * 2 + highNibble;
            int j = sb * 32 + lane;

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
                    int blockByteOffset = (outRow * blocksPerRow + block) * BLOCK_BYTES;
                    float dScale = halfFromBytes(w, blockByteOffset);
                    float dMin = halfFromBytes(w, blockByteOffset + 2);
                    int packed = scaleAndMin(w, blockByteOffset + SCALES_OFFSET, subInBlock);
                    float scale = dScale * (packed >> 8);
                    float minimum = dMin * (packed & 0xFF);
                    int qsByte = w.get(blockByteOffset + QS_OFFSET + pairIndex * 32 + lane) & 0xFF;
                    int low = qsByte & 0xF;
                    if (highNibble == 1) {
                        low = (qsByte >> 4) & 0xF;
                    }
                    int qhByte = w.get(blockByteOffset + QH_OFFSET + lane) & 0xFF;
                    int high = (qhByte >> bitShift) & 1;
                    float weight = scale * (low + high * 16) - minimum;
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
                        outBatch.set(row * d + outRow, localSums[slot * localWorkGroupSize]);
                    }
                }
            }
        }
    }

    /**
     * Sub-tiles of {@link #ROW_TILE} rows in one expert tile of {@link
     * #groupedExpertTiledBatchQ5_K}.
     */
    public static final int GROUPED_SUB_TILES = 64 / ROW_TILE;

    // @formatter:off
    /**
     * {@link #matrixVectorTiledBatchQ5_K} over one tile of expert rows, for a batched
     * mixture-of-experts prefill off Metal: {@code tiles} as {@code
     * Qwen35MoeBatchKernels.groupByExpert} writes it, {@code (expert, first sorted row, rows)},
     * each cut into {@link #GROUPED_SUB_TILES} sub-tiles of {@link #ROW_TILE} rows. The expert's
     * {@code d} weight rows are read in place from the stacked tensor; row {@code i} reads input
     * row {@code sortedToken[first + i]} when {@code gather} is 1, {@code first + i} otherwise, and
     * writes output row {@code first + i}. Grid: {@code maxTiles * GROUPED_SUB_TILES * ceil(d /
     * COL_TILE)} workgroups of {@code localWorkGroupSize} lanes.
     */
    // @formatter:on
    public static void groupedExpertTiledBatchQ5_K(
            KernelContext context,
            FloatArray xBatch,
            FloatArray outBatch,
            ByteArray w,
            IntArray tiles,
            IntArray sortedToken,
            int gather,
            int n,
            int d,
            int localWorkGroupSize) {
        int colGroups = (d + COL_TILE - 1) / COL_TILE;
        int groupId = context.groupIdx;
        int job = groupId / colGroups;
        int tile = job / GROUPED_SUB_TILES;
        if (tile >= tiles.get(0)) {
            return;
        }
        int expert = tiles.get(1 + 3 * tile);
        int sub = job - tile * GROUPED_SUB_TILES;
        int first = tiles.get(2 + 3 * tile) + sub * ROW_TILE;
        int activeRows = tiles.get(3 + 3 * tile) - sub * ROW_TILE;
        int colGroup = groupId - job * colGroups;
        int firstRow = 0;
        int firstCol = colGroup * COL_TILE;
        if (firstRow >= activeRows) {
            return;
        }
        int localId = context.localIdx;

        float[] localSums =
                context.allocateFloatLocalArray(localWorkGroupSize * ROW_TILE * COL_TILE);
        int blocksPerRow = (n + QK_K - 1) / QK_K;
        int subBlocks = n / 32;

        // Zeroed explicitly: a private array in generated device code is uninitialized stack.
        float[] acc = new float[ROW_TILE * COL_TILE];
        for (int t = 0; t < ROW_TILE * COL_TILE; t++) {
            acc[t] = 0.0f;
        }
        float[] xs = new float[ROW_TILE];

        // A lane owns one *element* of a sub-block, not a whole sub-block. Giving a lane the whole
        // sub-block makes it read 32 contiguous activations no other lane in the warp reads —
        // affordable at one activation row, eight times the uncoalesced traffic at a tile of
        // eight, and measurably slower than not tiling at all. With the warp on one sub-block the
        // tile's activation reads are contiguous across it, at the cost of all 32 lanes
        // recomputing a three-byte sub-block header.
        int lane = localId & 31;
        int warp = localId >> 5;
        int warps = localWorkGroupSize >> 5;

        for (int sb = warp; sb < subBlocks; sb += warps) {
            int block = sb / 8;
            int subInBlock = sb - block * 8;
            int pairIndex = subInBlock >> 1;
            int highNibble = subInBlock & 1;
            int bitShift = pairIndex * 2 + highNibble;
            int j = sb * 32 + lane;

            for (int r = 0; r < ROW_TILE; r++) {
                int row = firstRow + r;
                float value = 0.0f;
                if (row < activeRows) {
                    value =
                            xBatch.get(
                                    (gather != 0 ? sortedToken.get(first + row) : first + row) * n
                                            + j);
                }
                xs[r] = value;
            }

            for (int c = 0; c < COL_TILE; c++) {
                int outRow = firstCol + c;
                if (outRow < d) {
                    int blockByteOffset =
                            ((expert * d + outRow) * blocksPerRow + block) * BLOCK_BYTES;
                    float dScale = halfFromBytes(w, blockByteOffset);
                    float dMin = halfFromBytes(w, blockByteOffset + 2);
                    int packed = scaleAndMin(w, blockByteOffset + SCALES_OFFSET, subInBlock);
                    float scale = dScale * (packed >> 8);
                    float minimum = dMin * (packed & 0xFF);
                    int qsByte = w.get(blockByteOffset + QS_OFFSET + pairIndex * 32 + lane) & 0xFF;
                    int low = qsByte & 0xF;
                    if (highNibble == 1) {
                        low = (qsByte >> 4) & 0xF;
                    }
                    int qhByte = w.get(blockByteOffset + QH_OFFSET + lane) & 0xFF;
                    int high = (qhByte >> bitShift) & 1;
                    float weight = scale * (low + high * 16) - minimum;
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
                        outBatch.set(
                                (first + row) * d + outRow, localSums[slot * localWorkGroupSize]);
                    }
                }
            }
        }
    }

    /**
     * {@code out[b][row] += w[row]·x[b]} for a tile of rows. See {@link
     * #matrixVectorTiledBatchQ5_K}.
     */
    public static void matrixVectorTiledBatchWithResidualQ5_K(
            KernelContext context,
            FloatArray xBatch,
            FloatArray outBatch,
            ByteArray w,
            int n,
            int d,
            int activeRows,
            int localWorkGroupSize) {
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
        int blocksPerRow = (n + QK_K - 1) / QK_K;
        int subBlocks = n / 32;

        // Zeroed explicitly: a private array in generated device code is uninitialized stack.
        float[] acc = new float[ROW_TILE * COL_TILE];
        for (int t = 0; t < ROW_TILE * COL_TILE; t++) {
            acc[t] = 0.0f;
        }
        float[] xs = new float[ROW_TILE];

        // A lane owns one *element* of a sub-block, not a whole sub-block. Giving a lane the whole
        // sub-block makes it read 32 contiguous activations no other lane in the warp reads —
        // affordable at one activation row, eight times the uncoalesced traffic at a tile of
        // eight, and measurably slower than not tiling at all. With the warp on one sub-block the
        // tile's activation reads are contiguous across it, at the cost of all 32 lanes
        // recomputing a three-byte sub-block header.
        int lane = localId & 31;
        int warp = localId >> 5;
        int warps = localWorkGroupSize >> 5;

        for (int sb = warp; sb < subBlocks; sb += warps) {
            int block = sb / 8;
            int subInBlock = sb - block * 8;
            int pairIndex = subInBlock >> 1;
            int highNibble = subInBlock & 1;
            int bitShift = pairIndex * 2 + highNibble;
            int j = sb * 32 + lane;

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
                    int blockByteOffset = (outRow * blocksPerRow + block) * BLOCK_BYTES;
                    float dScale = halfFromBytes(w, blockByteOffset);
                    float dMin = halfFromBytes(w, blockByteOffset + 2);
                    int packed = scaleAndMin(w, blockByteOffset + SCALES_OFFSET, subInBlock);
                    float scale = dScale * (packed >> 8);
                    float minimum = dMin * (packed & 0xFF);
                    int qsByte = w.get(blockByteOffset + QS_OFFSET + pairIndex * 32 + lane) & 0xFF;
                    int low = qsByte & 0xF;
                    if (highNibble == 1) {
                        low = (qsByte >> 4) & 0xF;
                    }
                    int qhByte = w.get(blockByteOffset + QH_OFFSET + lane) & 0xFF;
                    int high = (qhByte >> bitShift) & 1;
                    float weight = scale * (low + high * 16) - minimum;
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
                        outBatch.set(
                                index, outBatch.get(index) + localSums[slot * localWorkGroupSize]);
                    }
                }
            }
        }
    }

    /**
     * Decodes a Q5_K weight into FP16 at {@code destOffset} of {@code out}, for a GEMM that reads
     * FP16 operands. One thread per element of the {@code n}; the row width a multiple of 256, so
     * element {@code i} lies in super-block {@code i / 256}.
     */
    public static void dequantizeQ5_KToFP16(
            KernelContext context, ByteArray w, HalfFloatArray out, int destOffset, int n) {
        int gid = context.globalIdx;
        if (gid < n) {
            // decode(...) copied in with every read unconditional: called through the helper, the
            // backends cannot lower the FP16 store's HalfFloat allocation (NewInstance).
            int block = gid / QK_K;
            int blockByteOffset = block * BLOCK_BYTES;
            int withinBlock = gid - block * QK_K;
            float d = w.getHalfFloat(blockByteOffset).getFloat32();
            float dmin = w.getHalfFloat(blockByteOffset + 2).getFloat32();
            int pairIndex = withinBlock / 64;
            int posInPair = withinBlock - pairIndex * 64;
            int highNibble = posInPair / 32;
            int posInHalf = posInPair - highNibble * 32;
            int subBlock = pairIndex * 2 + highNibble;
            int qsByte = w.get(blockByteOffset + QS_OFFSET + pairIndex * 32 + posInHalf) & 0xFF;
            int qhByte = w.get(blockByteOffset + QH_OFFSET + posInHalf) & 0xFF;
            int q = ((qsByte >> (highNibble * 4)) & 0xF) | (((qhByte >> subBlock) & 1) << 4);
            // Sub-blocks 0-3 read bytes [j] and [j+4]; 4-7 read [j+4], [j-4] and [j]. Reading all
            // three stays inside the block: [j-4] for j < 4 lands on d/dmin and is discarded.
            int scalesBase = blockByteOffset + SCALES_OFFSET;
            int a = w.get(scalesBase + subBlock) & 0xFF;
            int b = w.get(scalesBase + subBlock + 4) & 0xFF;
            int c = w.get(scalesBase + subBlock - 4) & 0xFF;
            int low = subBlock < 4 ? 1 : 0;
            int sc = low * (a & 63) + (1 - low) * ((b & 0xF) | ((c >> 6) << 4));
            int m = low * (b & 63) + (1 - low) * (((b >> 4) & 0xF) | ((a >> 6) << 4));
            out.set(destOffset + gid, new HalfFloat(d * sc * q - dmin * m));
        }
    }

    /**
     * {@code Q5_K} weights decoded into FP16 at {@code destOffset} of {@code out}, for a GEMM that
     * reads FP16 operands, skipped once {@code done[flag]} is set, on {@code
     * TransformerBatchPrefillKernels.dequantizeQ8_0ToFP16Once}'s fixed striding grid. A per-chunk
     * caller passes a flag that is never set.
     */
    public static void dequantizeQ5_KToFP16Once(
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
                // decode(...) copied in with every read unconditional: called through the helper,
                // the CUDA backend cannot lower the FP16 store's HalfFloat allocation.
                int block = i / QK_K;
                int blockByteOffset = block * BLOCK_BYTES;
                int withinBlock = i - block * QK_K;
                float d = w.getHalfFloat(blockByteOffset).getFloat32();
                float dmin = w.getHalfFloat(blockByteOffset + 2).getFloat32();
                int pairIndex = withinBlock / 64;
                int posInPair = withinBlock - pairIndex * 64;
                int highNibble = posInPair / 32;
                int posInHalf = posInPair - highNibble * 32;
                int subBlock = pairIndex * 2 + highNibble;
                int qsByte = w.get(blockByteOffset + QS_OFFSET + pairIndex * 32 + posInHalf) & 0xFF;
                int qhByte = w.get(blockByteOffset + QH_OFFSET + posInHalf) & 0xFF;
                int q = ((qsByte >> (highNibble * 4)) & 0xF) | (((qhByte >> subBlock) & 1) << 4);
                // Sub-blocks 0-3 read bytes [j] and [j+4]; 4-7 read [j+4], [j-4] and [j]. Reading
                // all three stays inside the block: [j-4] for j < 4 lands on d/dmin, discarded.
                int scalesBase = blockByteOffset + SCALES_OFFSET;
                int a = w.get(scalesBase + subBlock) & 0xFF;
                int b = w.get(scalesBase + subBlock + 4) & 0xFF;
                int c = w.get(scalesBase + subBlock - 4) & 0xFF;
                int low = subBlock < 4 ? 1 : 0;
                int sc = low * (a & 63) + (1 - low) * ((b & 0xF) | ((c >> 6) << 4));
                int m = low * (b & 63) + (1 - low) * (((b >> 4) & 0xF) | ((a >> 6) << 4));
                out.set(destOffset + i, new HalfFloat(d * sc * q - dmin * m));
            }
        }
    }

    /**
     * {@code hb = SiLU(w1·x) * (w3·x)}: the gate and up projections in one pass, both Q5_K, over
     * one local array. The Q5_K counterpart of {@code
     * TransformerComputeKernelsQ4_K.fusedFFNGateUpSiLUQ4_K}, sixteen weights of each per step as
     * {@link #rowDotShared} takes them.
     */
    public static void fusedFFNGateUpSiLUQ5_K(
            KernelContext context,
            FloatArray x,
            FloatArray hb,
            ByteArray w1,
            ByteArray w3,
            int n,
            int d,
            int localWorkGroupSize) {
        int rowId = context.groupIdx;
        int localId = context.localIdx;
        if (rowId >= d) {
            return;
        }
        // Gate occupies the first half of the local array, up the second, and one tree reduces
        // both.
        float[] localSums = context.allocateFloatLocalArray(localWorkGroupSize * 2);
        int rowByteOffset = rowId * (n / QK_K) * BLOCK_BYTES;

        float gate = 0.0f;
        float up = 0.0f;
        for (int unit = localId; unit < n / 16; unit += localWorkGroupSize) {
            int blockIdx = unit / 16;
            int unitInBlock = unit - blockIdx * 16;
            int pairIndex = unitInBlock / 4;
            int posInRun = (unitInBlock - pairIndex * 4) * 8;
            int blockByteOffset = rowByteOffset + blockIdx * BLOCK_BYTES;
            int xAt = blockIdx * QK_K + pairIndex * 64 + posInRun;
            gate += dot8(w1, blockByteOffset, pairIndex, posInRun, x, xAt);
            up += dot8(w3, blockByteOffset, pairIndex, posInRun, x, xAt);
        }
        localSums[localId] = gate;
        localSums[localWorkGroupSize + localId] = up;
        context.localBarrier();

        for (int stride = localWorkGroupSize / 2; stride > 0; stride >>= 1) {
            if (localId < stride) {
                localSums[localId] += localSums[localId + stride];
                localSums[localWorkGroupSize + localId] +=
                        localSums[localWorkGroupSize + localId + stride];
            }
            context.localBarrier();
        }

        if (localId == 0) {
            float gateSum = localSums[0];
            float silu = gateSum / (1.0f + TornadoMath.exp(-gateSum));
            hb.set(rowId, silu * localSums[localWorkGroupSize]);
        }
    }

    /** Expert rows per workgroup of the {@code expert...Simd32} kernels: one SIMD group each. */
    public static final int EXPERT_SIMD_ROWS = 4;

    /**
     * One lane's share of row {@code rowId}'s dot product with {@code x} from {@code xOffset}:
     * every 32nd unit of {@link #rowDotShared}, for a SIMD group to reduce.
     */
    private static float rowPartialSimd(
            int lane, FloatArray x, int xOffset, ByteArray w, int n, int rowId) {
        int rowByteOffset = rowId * (n / QK_K) * BLOCK_BYTES;

        float partialSum = 0.0f;
        for (int unit = lane; unit < n / 16; unit += 32) {
            int blockIdx = unit / 16;
            int unitInBlock = unit - blockIdx * 16;
            int pairIndex = unitInBlock / 4;
            int posInRun = (unitInBlock - pairIndex * 4) * 8;
            partialSum +=
                    dot8(
                            w,
                            rowByteOffset + blockIdx * BLOCK_BYTES,
                            pairIndex,
                            posInRun,
                            x,
                            xOffset + blockIdx * QK_K + pairIndex * 64 + posInRun);
        }

        return partialSum;
    }

    /** The sum over a SIMD group's 32 lanes, in lane 0. */
    private static float simdSum(KernelContext context, float v) {
        v += context.simdShuffleDown(v, 16);
        v += context.simdShuffleDown(v, 8);
        v += context.simdShuffleDown(v, 4);
        v += context.simdShuffleDown(v, 2);
        v += context.simdShuffleDown(v, 1);
        return v;
    }

    /**
     * {@code hb[s·H + r] = silu(gate_e[r]·x) · (up_e[r]·x)}, {@code e = selected[s]}, over stacked
     * {@code [experts·H, n]} gate and up tensors: one SIMD group per (slot, row), {@link
     * #EXPERT_SIMD_ROWS} per workgroup of {@code 32 * EXPERT_SIMD_ROWS} threads. Example:
     * LFM2.5-24B-A2B's first two expert layers, 4 slots × 1536 rows over {@code n = 2048}.
     */
    public static void expertGateUpSiLUQ5_KSimd32(
            KernelContext context,
            FloatArray x,
            FloatArray hb,
            ByteArray gate,
            ByteArray up,
            IntArray selected,
            int n,
            int expertHidden,
            int used) {
        int lane = context.localIdx & 31;
        int group = context.groupIdx * EXPERT_SIMD_ROWS + (context.localIdx >> 5);
        if (group >= used * expertHidden) {
            return;
        }
        int slot = group / expertHidden;
        int row = selected.get(slot) * expertHidden + (group - slot * expertHidden);
        float g = simdSum(context, rowPartialSimd(lane, x, 0, gate, n, row));
        float u = simdSum(context, rowPartialSimd(lane, x, 0, up, n, row));
        if (lane == 0) {
            hb.set(group, g / (1.0f + TornadoMath.exp(-g)) * u);
        }
    }

    /** SIMD groups per workgroup of {@link #expertGateUpSiLUQ5_KSimdgroup}. */
    public static final int SIMDGROUPS = 2;

    /**
     * {@code hb[s·H + r] = silu(gate_e[r]·x) · (up_e[r]·x)}, {@code e = selected[s]}, in {@link
     * #expertDownResidualQ5_KWarpPerSlot}'s scheme: a SIMD group takes {@link #SLOT_ROWS} rows of
     * one slot ({@code H} is a multiple of four), eight lanes a super-block, and the activations a
     * lane loads serve the four gate and four up rows. Example: LFM2.5-24B-A2B's layers 7 and 8, 4
     * slots × 1536 rows over {@code n = 2048}. Launch {@code used·H / (SLOT_ROWS · SIMDGROUPS)}
     * workgroups of {@code 32 * SIMDGROUPS} threads.
     */
    public static void expertGateUpSiLUQ5_KSimdgroup(
            KernelContext context,
            FloatArray x,
            FloatArray hb,
            ByteArray gate,
            ByteArray up,
            IntArray selected,
            int n,
            int expertHidden,
            int used) {
        int lane = context.localIdx & 31;
        int row0 = (context.groupIdx * SIMDGROUPS + (context.localIdx >> 5)) * SLOT_ROWS;
        int rows = used * expertHidden;
        if (row0 >= rows) {
            return;
        }
        int slot = row0 / expertHidden;
        int wrow0 = selected.get(slot) * expertHidden + (row0 - slot * expertHidden);
        int blocks = n / QK_K;
        int rowBytes = blocks * BLOCK_BYTES;
        int ix = lane >> 3;
        int iq = (lane & 7) >> 2;
        int ir = lane & 3;
        float g0 = 0.0f;
        float g1 = 0.0f;
        float g2 = 0.0f;
        float g3 = 0.0f;
        float u0 = 0.0f;
        float u1 = 0.0f;
        float u2 = 0.0f;
        float u3 = 0.0f;
        for (int ib = ix; ib < blocks; ib += 4) {
            int xb = ib * QK_K + 64 * iq + 8 * ir;
            Float4 xa0 = x.getFloat4(xb + 0);
            Float4 xa1 = x.getFloat4(xb + 4);
            Float4 xb0 = x.getFloat4(xb + 32);
            Float4 xb1 = x.getFloat4(xb + 36);
            Float4 xc0 = x.getFloat4(xb + 128);
            Float4 xc1 = x.getFloat4(xb + 132);
            Float4 xd0 = x.getFloat4(xb + 160);
            Float4 xd1 = x.getFloat4(xb + 164);
            float sa =
                    xa0.getX()
                            + xa0.getY()
                            + xa0.getZ()
                            + xa0.getW()
                            + xa1.getX()
                            + xa1.getY()
                            + xa1.getZ()
                            + xa1.getW();
            float sb =
                    xb0.getX()
                            + xb0.getY()
                            + xb0.getZ()
                            + xb0.getW()
                            + xb1.getX()
                            + xb1.getY()
                            + xb1.getZ()
                            + xb1.getW();
            float sc =
                    xc0.getX()
                            + xc0.getY()
                            + xc0.getZ()
                            + xc0.getW()
                            + xc1.getX()
                            + xc1.getY()
                            + xc1.getZ()
                            + xc1.getW();
            float sd =
                    xd0.getX()
                            + xd0.getY()
                            + xd0.getZ()
                            + xd0.getW()
                            + xd1.getX()
                            + xd1.getY()
                            + xd1.getZ()
                            + xd1.getW();
            int at = wrow0 * rowBytes + ib * BLOCK_BYTES;
            g0 +=
                    blockDot5(
                            gate, at, iq, ir, xa0, xa1, xb0, xb1, xc0, xc1, xd0, xd1, sa, sb, sc,
                            sd);
            u0 += blockDot5(up, at, iq, ir, xa0, xa1, xb0, xb1, xc0, xc1, xd0, xd1, sa, sb, sc, sd);
            g1 +=
                    blockDot5(
                            gate,
                            at + rowBytes,
                            iq,
                            ir,
                            xa0,
                            xa1,
                            xb0,
                            xb1,
                            xc0,
                            xc1,
                            xd0,
                            xd1,
                            sa,
                            sb,
                            sc,
                            sd);
            u1 +=
                    blockDot5(
                            up,
                            at + rowBytes,
                            iq,
                            ir,
                            xa0,
                            xa1,
                            xb0,
                            xb1,
                            xc0,
                            xc1,
                            xd0,
                            xd1,
                            sa,
                            sb,
                            sc,
                            sd);
            g2 +=
                    blockDot5(
                            gate,
                            at + 2 * rowBytes,
                            iq,
                            ir,
                            xa0,
                            xa1,
                            xb0,
                            xb1,
                            xc0,
                            xc1,
                            xd0,
                            xd1,
                            sa,
                            sb,
                            sc,
                            sd);
            u2 +=
                    blockDot5(
                            up,
                            at + 2 * rowBytes,
                            iq,
                            ir,
                            xa0,
                            xa1,
                            xb0,
                            xb1,
                            xc0,
                            xc1,
                            xd0,
                            xd1,
                            sa,
                            sb,
                            sc,
                            sd);
            g3 +=
                    blockDot5(
                            gate,
                            at + 3 * rowBytes,
                            iq,
                            ir,
                            xa0,
                            xa1,
                            xb0,
                            xb1,
                            xc0,
                            xc1,
                            xd0,
                            xd1,
                            sa,
                            sb,
                            sc,
                            sd);
            u3 +=
                    blockDot5(
                            up,
                            at + 3 * rowBytes,
                            iq,
                            ir,
                            xa0,
                            xa1,
                            xb0,
                            xb1,
                            xc0,
                            xc1,
                            xd0,
                            xd1,
                            sa,
                            sb,
                            sc,
                            sd);
        }
        g0 = simdSum(context, g0);
        g1 = simdSum(context, g1);
        g2 = simdSum(context, g2);
        g3 = simdSum(context, g3);
        u0 = simdSum(context, u0);
        u1 = simdSum(context, u1);
        u2 = simdSum(context, u2);
        u3 = simdSum(context, u3);
        if (lane == 0) {
            hb.set(row0, g0 / (1.0f + TornadoMath.exp(-g0)) * u0);
            hb.set(row0 + 1, g1 / (1.0f + TornadoMath.exp(-g1)) * u1);
            hb.set(row0 + 2, g2 / (1.0f + TornadoMath.exp(-g2)) * u2);
            hb.set(row0 + 3, g3 / (1.0f + TornadoMath.exp(-g3)) * u3);
        }
    }

    /**
     * {@link #expertGateUpSiLUQ5_KSimdgroup} that also selects the experts from the router logits,
     * one dispatch fewer, as {@code
     * TransformerComputeKernelsQ4_K.expertGateUpSiLUQ4_KSimdgroupSelect} does. Example:
     * LFM2.5-24B-A2B's layers 7 and 8, 64 experts. Launch as {@code expertGateUpSiLUQ5_KSimdgroup};
     * {@code experts <= 64}.
     */
    public static void expertGateUpSiLUQ5_KSimdgroupSelect(
            KernelContext context,
            FloatArray x,
            FloatArray hb,
            ByteArray gate,
            ByteArray up,
            FloatArray logits,
            FloatArray bias,
            IntArray selected,
            FloatArray weights,
            int experts,
            int n,
            int expertHidden,
            int used) {
        int lane = context.localIdx & 31;
        int row0 = (context.groupIdx * SIMDGROUPS + (context.localIdx >> 5)) * SLOT_ROWS;
        int rows = used * expertHidden;
        if (row0 >= rows) {
            return;
        }
        int slot = row0 / expertHidden;
        int expert =
                Lfm2Kernels.selectExpertSimdgroup(
                        context, logits, bias, selected, weights, experts, used, slot, row0 == 0);
        int wrow0 = expert * expertHidden + (row0 - slot * expertHidden);
        int blocks = n / QK_K;
        int rowBytes = blocks * BLOCK_BYTES;
        int ix = lane >> 3;
        int iq = (lane & 7) >> 2;
        int ir = lane & 3;
        float g0 = 0.0f;
        float g1 = 0.0f;
        float g2 = 0.0f;
        float g3 = 0.0f;
        float u0 = 0.0f;
        float u1 = 0.0f;
        float u2 = 0.0f;
        float u3 = 0.0f;
        for (int ib = ix; ib < blocks; ib += 4) {
            int xb = ib * QK_K + 64 * iq + 8 * ir;
            Float4 xa0 = x.getFloat4(xb + 0);
            Float4 xa1 = x.getFloat4(xb + 4);
            Float4 xb0 = x.getFloat4(xb + 32);
            Float4 xb1 = x.getFloat4(xb + 36);
            Float4 xc0 = x.getFloat4(xb + 128);
            Float4 xc1 = x.getFloat4(xb + 132);
            Float4 xd0 = x.getFloat4(xb + 160);
            Float4 xd1 = x.getFloat4(xb + 164);
            float sa =
                    xa0.getX()
                            + xa0.getY()
                            + xa0.getZ()
                            + xa0.getW()
                            + xa1.getX()
                            + xa1.getY()
                            + xa1.getZ()
                            + xa1.getW();
            float sb =
                    xb0.getX()
                            + xb0.getY()
                            + xb0.getZ()
                            + xb0.getW()
                            + xb1.getX()
                            + xb1.getY()
                            + xb1.getZ()
                            + xb1.getW();
            float sc =
                    xc0.getX()
                            + xc0.getY()
                            + xc0.getZ()
                            + xc0.getW()
                            + xc1.getX()
                            + xc1.getY()
                            + xc1.getZ()
                            + xc1.getW();
            float sd =
                    xd0.getX()
                            + xd0.getY()
                            + xd0.getZ()
                            + xd0.getW()
                            + xd1.getX()
                            + xd1.getY()
                            + xd1.getZ()
                            + xd1.getW();
            int at = wrow0 * rowBytes + ib * BLOCK_BYTES;
            g0 +=
                    blockDot5(
                            gate, at, iq, ir, xa0, xa1, xb0, xb1, xc0, xc1, xd0, xd1, sa, sb, sc,
                            sd);
            u0 += blockDot5(up, at, iq, ir, xa0, xa1, xb0, xb1, xc0, xc1, xd0, xd1, sa, sb, sc, sd);
            g1 +=
                    blockDot5(
                            gate,
                            at + rowBytes,
                            iq,
                            ir,
                            xa0,
                            xa1,
                            xb0,
                            xb1,
                            xc0,
                            xc1,
                            xd0,
                            xd1,
                            sa,
                            sb,
                            sc,
                            sd);
            u1 +=
                    blockDot5(
                            up,
                            at + rowBytes,
                            iq,
                            ir,
                            xa0,
                            xa1,
                            xb0,
                            xb1,
                            xc0,
                            xc1,
                            xd0,
                            xd1,
                            sa,
                            sb,
                            sc,
                            sd);
            g2 +=
                    blockDot5(
                            gate,
                            at + 2 * rowBytes,
                            iq,
                            ir,
                            xa0,
                            xa1,
                            xb0,
                            xb1,
                            xc0,
                            xc1,
                            xd0,
                            xd1,
                            sa,
                            sb,
                            sc,
                            sd);
            u2 +=
                    blockDot5(
                            up,
                            at + 2 * rowBytes,
                            iq,
                            ir,
                            xa0,
                            xa1,
                            xb0,
                            xb1,
                            xc0,
                            xc1,
                            xd0,
                            xd1,
                            sa,
                            sb,
                            sc,
                            sd);
            g3 +=
                    blockDot5(
                            gate,
                            at + 3 * rowBytes,
                            iq,
                            ir,
                            xa0,
                            xa1,
                            xb0,
                            xb1,
                            xc0,
                            xc1,
                            xd0,
                            xd1,
                            sa,
                            sb,
                            sc,
                            sd);
            u3 +=
                    blockDot5(
                            up,
                            at + 3 * rowBytes,
                            iq,
                            ir,
                            xa0,
                            xa1,
                            xb0,
                            xb1,
                            xc0,
                            xc1,
                            xd0,
                            xd1,
                            sa,
                            sb,
                            sc,
                            sd);
        }
        g0 = simdSum(context, g0);
        g1 = simdSum(context, g1);
        g2 = simdSum(context, g2);
        g3 = simdSum(context, g3);
        u0 = simdSum(context, u0);
        u1 = simdSum(context, u1);
        u2 = simdSum(context, u2);
        u3 = simdSum(context, u3);
        if (lane == 0) {
            hb.set(row0, g0 / (1.0f + TornadoMath.exp(-g0)) * u0);
            hb.set(row0 + 1, g1 / (1.0f + TornadoMath.exp(-g1)) * u1);
            hb.set(row0 + 2, g2 / (1.0f + TornadoMath.exp(-g2)) * u2);
            hb.set(row0 + 3, g3 / (1.0f + TornadoMath.exp(-g3)) * u3);
        }
    }

    /** Expert slots a workgroup of {@link #expertDownResidualQ5_KWarpPerSlot} can hold. */
    public static final int MAX_SLOTS = 8;

    /** Output rows of a {@link #expertDownResidualQ5_KWarpPerSlot} workgroup. */
    public static final int SLOT_ROWS = 4;

    /**
     * {@code out[r] += Σ_s weights[s] · (down_e[r] · x[s·H ..])}, {@code e = selected[s]}: a
     * workgroup of {@code used} warps for {@link #SLOT_ROWS} rows, warp {@code s} taking slot
     * {@code s}. In a warp, eight lanes cover a super-block, four at a time, each reading 32
     * weights as words and their fifth bits beside them; the four rows share the activations a lane
     * loads. The weighted slots are added in selection order. Example: LFM2.5-24B-A2B, 512
     * workgroups of 4 warps, 2048 rows over {@code H = 1536}. Launch {@code d / SLOT_ROWS}
     * workgroups of {@code 32 * used} threads, {@code used <= MAX_SLOTS}.
     */
    public static void expertDownResidualQ5_KWarpPerSlot(
            KernelContext context,
            FloatArray x,
            FloatArray out,
            ByteArray down,
            IntArray selected,
            FloatArray weights,
            int d,
            int expertHidden,
            int used) {
        float[] partial = context.allocateFloatLocalArray(MAX_SLOTS * SLOT_ROWS);
        int lane = context.localIdx & 31;
        int s = context.localIdx >> 5;
        int row0 = context.groupIdx * SLOT_ROWS;
        int blocks = expertHidden / QK_K;
        int rowBytes = blocks * BLOCK_BYTES;
        int ix = lane >> 3;
        int iq = (lane & 7) >> 2;
        int ir = lane & 3;
        int wrow0 = selected.get(s) * d + row0;
        int xo = s * expertHidden;
        float p0 = 0.0f;
        float p1 = 0.0f;
        float p2 = 0.0f;
        float p3 = 0.0f;
        for (int ib = ix; ib < blocks; ib += 4) {
            int xb = xo + ib * QK_K + 64 * iq + 8 * ir;
            Float4 xa0 = x.getFloat4(xb + 0);
            Float4 xa1 = x.getFloat4(xb + 4);
            Float4 xb0 = x.getFloat4(xb + 32);
            Float4 xb1 = x.getFloat4(xb + 36);
            Float4 xc0 = x.getFloat4(xb + 128);
            Float4 xc1 = x.getFloat4(xb + 132);
            Float4 xd0 = x.getFloat4(xb + 160);
            Float4 xd1 = x.getFloat4(xb + 164);
            float sa =
                    xa0.getX()
                            + xa0.getY()
                            + xa0.getZ()
                            + xa0.getW()
                            + xa1.getX()
                            + xa1.getY()
                            + xa1.getZ()
                            + xa1.getW();
            float sb =
                    xb0.getX()
                            + xb0.getY()
                            + xb0.getZ()
                            + xb0.getW()
                            + xb1.getX()
                            + xb1.getY()
                            + xb1.getZ()
                            + xb1.getW();
            float sc =
                    xc0.getX()
                            + xc0.getY()
                            + xc0.getZ()
                            + xc0.getW()
                            + xc1.getX()
                            + xc1.getY()
                            + xc1.getZ()
                            + xc1.getW();
            float sd =
                    xd0.getX()
                            + xd0.getY()
                            + xd0.getZ()
                            + xd0.getW()
                            + xd1.getX()
                            + xd1.getY()
                            + xd1.getZ()
                            + xd1.getW();
            int at = wrow0 * rowBytes + ib * BLOCK_BYTES;
            p0 +=
                    blockDot5(
                            down, at, iq, ir, xa0, xa1, xb0, xb1, xc0, xc1, xd0, xd1, sa, sb, sc,
                            sd);
            p1 +=
                    blockDot5(
                            down,
                            at + rowBytes,
                            iq,
                            ir,
                            xa0,
                            xa1,
                            xb0,
                            xb1,
                            xc0,
                            xc1,
                            xd0,
                            xd1,
                            sa,
                            sb,
                            sc,
                            sd);
            p2 +=
                    blockDot5(
                            down,
                            at + 2 * rowBytes,
                            iq,
                            ir,
                            xa0,
                            xa1,
                            xb0,
                            xb1,
                            xc0,
                            xc1,
                            xd0,
                            xd1,
                            sa,
                            sb,
                            sc,
                            sd);
            p3 +=
                    blockDot5(
                            down,
                            at + 3 * rowBytes,
                            iq,
                            ir,
                            xa0,
                            xa1,
                            xb0,
                            xb1,
                            xc0,
                            xc1,
                            xd0,
                            xd1,
                            sa,
                            sb,
                            sc,
                            sd);
        }
        p0 = simdSum(context, p0);
        p1 = simdSum(context, p1);
        p2 = simdSum(context, p2);
        p3 = simdSum(context, p3);
        if (lane == 0) {
            float weight = weights.get(s);
            partial[s * SLOT_ROWS] = weight * p0;
            partial[s * SLOT_ROWS + 1] = weight * p1;
            partial[s * SLOT_ROWS + 2] = weight * p2;
            partial[s * SLOT_ROWS + 3] = weight * p3;
        }
        context.localBarrier();
        int t = context.localIdx;
        if (t < SLOT_ROWS && row0 + t < d) {
            float sum = 0.0f;
            for (int i = 0; i < used; i++) {
                sum += partial[i * SLOT_ROWS + t];
            }
            out.set(row0 + t, out.get(row0 + t) + sum);
        }
    }

    /**
     * One lane's part of a super-block at {@code base}: weights {@code 8 * ir} to {@code 8 * ir +
     * 7} of sub-blocks {@code 2iq}, {@code 2iq + 1}, {@code 2iq + 4} and {@code 2iq + 5}, against
     * activations {@code xa..xd} and their sums {@code sa..sd} (for the minima).
     */
    private static float blockDot5(
            ByteArray w,
            int base,
            int iq,
            int ir,
            Float4 xa0,
            Float4 xa1,
            Float4 xb0,
            Float4 xb1,
            Float4 xc0,
            Float4 xc1,
            Float4 xd0,
            Float4 xd1,
            float sa,
            float sb,
            float sc,
            float sd) {
        int shift = 16 * iq;
        float dd = w.getHalfFloat(base).getFloat32();
        float dmin = w.getHalfFloat(base + 2).getFloat32();
        int a = (w.getInt(base + SCALES_OFFSET) >>> shift) & 0xFFFF;
        int b = (w.getInt(base + SCALES_OFFSET + 4) >>> shift) & 0xFFFF;
        int c = (w.getInt(base + SCALES_OFFSET + 8) >>> shift) & 0xFFFF;
        int qa = base + QS_OFFSET + 32 * iq + 8 * ir;
        int q0 = w.getInt(qa);
        int q1 = w.getInt(qa + 4);
        int q2 = w.getInt(qa + 64);
        int q3 = w.getInt(qa + 68);
        int ha = base + QH_OFFSET + 8 * ir;
        int h0 = w.getInt(ha);
        int h1 = w.getInt(ha + 4);
        // Bit k of each qh byte moved to bit 4, beside the nibble: one 5-bit weight per byte.
        int bit = 2 * iq;
        int a0 = (q0 & 0x0F0F0F0F) | (((h0 >>> bit) << 4) & 0x10101010);
        int a1 = (q1 & 0x0F0F0F0F) | (((h1 >>> bit) << 4) & 0x10101010);
        int b0 = ((q0 >>> 4) & 0x0F0F0F0F) | (((h0 >>> (bit + 1)) << 4) & 0x10101010);
        int b1 = ((q1 >>> 4) & 0x0F0F0F0F) | (((h1 >>> (bit + 1)) << 4) & 0x10101010);
        int c0 = (q2 & 0x0F0F0F0F) | (((h0 >>> (bit + 4)) << 4) & 0x10101010);
        int c1 = (q3 & 0x0F0F0F0F) | (((h1 >>> (bit + 4)) << 4) & 0x10101010);
        int e0 = ((q2 >>> 4) & 0x0F0F0F0F) | (((h0 >>> (bit + 5)) << 4) & 0x10101010);
        int e1 = ((q3 >>> 4) & 0x0F0F0F0F) | (((h1 >>> (bit + 5)) << 4) & 0x10101010);
        float da = bytesDot(a0, xa0) + bytesDot(a1, xa1);
        float db = bytesDot(b0, xb0) + bytesDot(b1, xb1);
        float dc = bytesDot(c0, xc0) + bytesDot(c1, xc1);
        float de = bytesDot(e0, xd0) + bytesDot(e1, xd1);
        // Sub-blocks 2iq and 2iq+1 take the plain 6-bit pairs; 2iq+4 and 2iq+5 take four bits
        // from c and two from the top of a (scale) and b (min).
        int sc0 = a & 63;
        int sc1 = (a >>> 8) & 63;
        int m0 = b & 63;
        int m1 = (b >>> 8) & 63;
        int sc4 = (c & 0xF) | (((a >>> 6) & 3) << 4);
        int sc5 = ((c >>> 8) & 0xF) | (((a >>> 14) & 3) << 4);
        int m4 = ((c >>> 4) & 0xF) | (((b >>> 6) & 3) << 4);
        int m5 = ((c >>> 12) & 0xF) | (((b >>> 14) & 3) << 4);
        return dd * (sc0 * da + sc1 * db + sc4 * dc + sc5 * de)
                - dmin * (m0 * sa + m1 * sb + m4 * sc + m5 * sd);
    }

    /** The four bytes of {@code q}, each an unsigned weight, against {@code x}: read in place. */
    private static float bytesDot(int q, Float4 x) {
        return x.getX() * (q & 0xFF)
                + x.getY() * S1 * (q & 0xFF00)
                + x.getZ() * S2 * (q & 0xFF0000)
                + x.getW() * S3 * (q & 0xFF000000);
    }

    /** Output rows per SIMD group of {@link #matrixVectorQ5_KSimdgroup}. */
    public static final int SIMDGROUP_ROWS = 4;

    /** Output rows per workgroup of {@link #matrixVectorQ5_KSimdgroup}. */
    public static final int SIMDGROUP_GROUP_ROWS = SIMDGROUP_ROWS * SIMDGROUPS;

    /**
     * {@code output[row] (+)= w[row]·x} for Q5_K, one 32-lane SIMD group per four rows: {@code
     * TransformerComputeKernelsQ4_K.matrixVectorQ4_KSimdgroup} with each weight's fifth bit added
     * from the bit plane. {@code residual} 1 adds into {@code out}. Launch {@link
     * #SIMDGROUP_GROUP_ROWS} rows per workgroup of {@code 32 * SIMDGROUPS} threads.
     */
    public static void matrixVectorQ5_KSimdgroup(
            KernelContext context,
            FloatArray x,
            FloatArray out,
            ByteArray w,
            int n,
            int d,
            int residual) {
        // The body is here, not in a shared helper: TornadoVM 7.3 refuses to inline a callee of
        // more than 600 nodes, and the kernel root has no such limit.
        int lane = context.localIdx & 31;
        int row0 = (context.groupIdx * SIMDGROUPS + (context.localIdx >> 5)) * SIMDGROUP_ROWS;
        int blocks = n / QK_K;
        int rowBytes = blocks * BLOCK_BYTES;
        int ix = lane >> 3;
        int iq = (lane & 7) >> 2;
        int ir = lane & 3;
        int shift = 16 * iq;
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        float sum2 = 0.0f;
        float sum3 = 0.0f;
        for (int ib = ix; ib < blocks; ib += 4) {
            int xb = ib * QK_K + 64 * iq + 8 * ir;
            Float4 xa0 = x.getFloat4(xb + 0);
            Float4 xa1 = x.getFloat4(xb + 4);
            Float4 xb0 = x.getFloat4(xb + 32);
            Float4 xb1 = x.getFloat4(xb + 36);
            Float4 xc0 = x.getFloat4(xb + 128);
            Float4 xc1 = x.getFloat4(xb + 132);
            Float4 xd0 = x.getFloat4(xb + 160);
            Float4 xd1 = x.getFloat4(xb + 164);
            float sa =
                    xa0.getX()
                            + xa0.getY()
                            + xa0.getZ()
                            + xa0.getW()
                            + xa1.getX()
                            + xa1.getY()
                            + xa1.getZ()
                            + xa1.getW();
            float sb =
                    xb0.getX()
                            + xb0.getY()
                            + xb0.getZ()
                            + xb0.getW()
                            + xb1.getX()
                            + xb1.getY()
                            + xb1.getZ()
                            + xb1.getW();
            float sc =
                    xc0.getX()
                            + xc0.getY()
                            + xc0.getZ()
                            + xc0.getW()
                            + xc1.getX()
                            + xc1.getY()
                            + xc1.getZ()
                            + xc1.getW();
            float sd =
                    xd0.getX()
                            + xd0.getY()
                            + xd0.getZ()
                            + xd0.getW()
                            + xd1.getX()
                            + xd1.getY()
                            + xd1.getZ()
                            + xd1.getW();
            float ya0 = xa0.getX();
            float ya1 = xa0.getY() * S1;
            float ya2 = xa0.getZ() * S2;
            float ya3 = xa0.getW() * S3;
            float ya4 = xa1.getX();
            float ya5 = xa1.getY() * S1;
            float ya6 = xa1.getZ() * S2;
            float ya7 = xa1.getW() * S3;
            float yb0 = xb0.getX();
            float yb1 = xb0.getY() * S1;
            float yb2 = xb0.getZ() * S2;
            float yb3 = xb0.getW() * S3;
            float yb4 = xb1.getX();
            float yb5 = xb1.getY() * S1;
            float yb6 = xb1.getZ() * S2;
            float yb7 = xb1.getW() * S3;
            float yc0 = xc0.getX();
            float yc1 = xc0.getY() * S1;
            float yc2 = xc0.getZ() * S2;
            float yc3 = xc0.getW() * S3;
            float yc4 = xc1.getX();
            float yc5 = xc1.getY() * S1;
            float yc6 = xc1.getZ() * S2;
            float yc7 = xc1.getW() * S3;
            float yd0 = xd0.getX();
            float yd1 = xd0.getY() * S1;
            float yd2 = xd0.getZ() * S2;
            float yd3 = xd0.getW() * S3;
            float yd4 = xd1.getX();
            float yd5 = xd1.getY() * S1;
            float yd6 = xd1.getZ() * S2;
            float yd7 = xd1.getW() * S3;
            for (int r = 0; r < SIMDGROUP_ROWS; r++) {
                int row = row0 + r;
                if (row < d) {
                    float part =
                            blockDotSimdgroup(
                                    w,
                                    row * rowBytes + ib * BLOCK_BYTES,
                                    shift,
                                    32 * iq + 8 * ir,
                                    ya0,
                                    ya1,
                                    ya2,
                                    ya3,
                                    ya4,
                                    ya5,
                                    ya6,
                                    ya7,
                                    yb0,
                                    yb1,
                                    yb2,
                                    yb3,
                                    yb4,
                                    yb5,
                                    yb6,
                                    yb7,
                                    yc0,
                                    yc1,
                                    yc2,
                                    yc3,
                                    yc4,
                                    yc5,
                                    yc6,
                                    yc7,
                                    yd0,
                                    yd1,
                                    yd2,
                                    yd3,
                                    yd4,
                                    yd5,
                                    yd6,
                                    yd7,
                                    sa,
                                    sb,
                                    sc,
                                    sd);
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

    private static float blockDotSimdgroup(
            ByteArray w,
            int base,
            int shift,
            int qOffset,
            float ya0,
            float ya1,
            float ya2,
            float ya3,
            float ya4,
            float ya5,
            float ya6,
            float ya7,
            float yb0,
            float yb1,
            float yb2,
            float yb3,
            float yb4,
            float yb5,
            float yb6,
            float yb7,
            float yc0,
            float yc1,
            float yc2,
            float yc3,
            float yc4,
            float yc5,
            float yc6,
            float yc7,
            float yd0,
            float yd1,
            float yd2,
            float yd3,
            float yd4,
            float yd5,
            float yd6,
            float yd7,
            float sa,
            float sb,
            float sc,
            float sd) {
        float dd = w.getHalfFloat(base).getFloat32();
        float dmin = w.getHalfFloat(base + 2).getFloat32();
        int a = (w.getInt(base + SCALES_OFFSET) >>> shift) & 0xFFFF;
        int b = (w.getInt(base + SCALES_OFFSET + 4) >>> shift) & 0xFFFF;
        int c = (w.getInt(base + SCALES_OFFSET + 8) >>> shift) & 0xFFFF;
        int qa = base + QS_OFFSET + qOffset;
        int q0 = w.getInt(qa);
        int q1 = w.getInt(qa + 4);
        int q2 = w.getInt(qa + 64);
        int q3 = w.getInt(qa + 68);
        // The fifth bits of this lane's eight positions, one bit per sub-block, read in place as
        // the nibbles are: bit 2iq + j of each byte, for sub-blocks 2iq + j (j = 0, 1, 4, 5).
        int qhA = w.getInt(base + QH_OFFSET + qOffset % 32);
        int qhB = w.getInt(base + QH_OFFSET + qOffset % 32 + 4);
        int iq2 = shift >>> 3;
        int ha0 = (qhA >>> iq2) & 0x01010101;
        int ha1 = (qhB >>> iq2) & 0x01010101;
        int hb0 = (qhA >>> (iq2 + 1)) & 0x01010101;
        int hb1 = (qhB >>> (iq2 + 1)) & 0x01010101;
        int hc0 = (qhA >>> (iq2 + 4)) & 0x01010101;
        int hc1 = (qhB >>> (iq2 + 4)) & 0x01010101;
        int hd0 = (qhA >>> (iq2 + 5)) & 0x01010101;
        int hd1 = (qhB >>> (iq2 + 5)) & 0x01010101;
        int h0 = q0 >>> 4;
        int h1 = q1 >>> 4;
        int h2 = q2 >>> 4;
        int h3 = q3 >>> 4;
        float da =
                ya0 * (q0 & 0xF)
                        + ya1 * (q0 & 0xF00)
                        + ya2 * (q0 & 0xF0000)
                        + ya3 * (q0 & 0xF000000)
                        + ya4 * (q1 & 0xF)
                        + ya5 * (q1 & 0xF00)
                        + ya6 * (q1 & 0xF0000)
                        + ya7 * (q1 & 0xF000000);
        da +=
                16.0f
                        * (ya0 * (ha0 & 0x1)
                                + ya1 * (ha0 & 0x100)
                                + ya2 * (ha0 & 0x10000)
                                + ya3 * (ha0 & 0x1000000)
                                + ya4 * (ha1 & 0x1)
                                + ya5 * (ha1 & 0x100)
                                + ya6 * (ha1 & 0x10000)
                                + ya7 * (ha1 & 0x1000000));
        float db =
                yb0 * (h0 & 0xF)
                        + yb1 * (h0 & 0xF00)
                        + yb2 * (h0 & 0xF0000)
                        + yb3 * (h0 & 0xF000000)
                        + yb4 * (h1 & 0xF)
                        + yb5 * (h1 & 0xF00)
                        + yb6 * (h1 & 0xF0000)
                        + yb7 * (h1 & 0xF000000);
        db +=
                16.0f
                        * (yb0 * (hb0 & 0x1)
                                + yb1 * (hb0 & 0x100)
                                + yb2 * (hb0 & 0x10000)
                                + yb3 * (hb0 & 0x1000000)
                                + yb4 * (hb1 & 0x1)
                                + yb5 * (hb1 & 0x100)
                                + yb6 * (hb1 & 0x10000)
                                + yb7 * (hb1 & 0x1000000));
        float dc =
                yc0 * (q2 & 0xF)
                        + yc1 * (q2 & 0xF00)
                        + yc2 * (q2 & 0xF0000)
                        + yc3 * (q2 & 0xF000000)
                        + yc4 * (q3 & 0xF)
                        + yc5 * (q3 & 0xF00)
                        + yc6 * (q3 & 0xF0000)
                        + yc7 * (q3 & 0xF000000);
        dc +=
                16.0f
                        * (yc0 * (hc0 & 0x1)
                                + yc1 * (hc0 & 0x100)
                                + yc2 * (hc0 & 0x10000)
                                + yc3 * (hc0 & 0x1000000)
                                + yc4 * (hc1 & 0x1)
                                + yc5 * (hc1 & 0x100)
                                + yc6 * (hc1 & 0x10000)
                                + yc7 * (hc1 & 0x1000000));
        float de =
                yd0 * (h2 & 0xF)
                        + yd1 * (h2 & 0xF00)
                        + yd2 * (h2 & 0xF0000)
                        + yd3 * (h2 & 0xF000000)
                        + yd4 * (h3 & 0xF)
                        + yd5 * (h3 & 0xF00)
                        + yd6 * (h3 & 0xF0000)
                        + yd7 * (h3 & 0xF000000);
        de +=
                16.0f
                        * (yd0 * (hd0 & 0x1)
                                + yd1 * (hd0 & 0x100)
                                + yd2 * (hd0 & 0x10000)
                                + yd3 * (hd0 & 0x1000000)
                                + yd4 * (hd1 & 0x1)
                                + yd5 * (hd1 & 0x100)
                                + yd6 * (hd1 & 0x10000)
                                + yd7 * (hd1 & 0x1000000));
        // Sub-blocks 2iq and 2iq+1 take the plain 6-bit pairs; 2iq+4 and 2iq+5 take four bits
        // from c and two from the top of a (scale) and b (min).
        int sc0 = a & 63;
        int sc1 = (a >>> 8) & 63;
        int m0 = b & 63;
        int m1 = (b >>> 8) & 63;
        int sc4 = (c & 0xF) | (((a >>> 6) & 3) << 4);
        int sc5 = ((c >>> 8) & 0xF) | (((a >>> 14) & 3) << 4);
        int m4 = ((c >>> 4) & 0xF) | (((b >>> 6) & 3) << 4);
        int m5 = ((c >>> 12) & 0xF) | (((b >>> 14) & 3) << 4);
        return dd * (sc0 * da + sc1 * db + sc4 * dc + sc5 * de)
                - dmin * (m0 * sa + m1 * sb + m4 * sc + m5 * sd);
    }

    private static void storeRow(FloatArray out, int row, int d, float v, int residual) {
        if (row < d) {
            out.set(row, residual == 1 ? out.get(row) + v : v);
        }
    }
}

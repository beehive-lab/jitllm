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
import uk.ac.manchester.tornado.api.types.vectors.Half2;
import uk.ac.manchester.tornado.api.utils.QuantizationUtils;

/**
 * Device kernels that read {@code Q4_K} weights <b>in the file's own representation</b>.
 *
 * <p>They are deliberately shaped like their Q8_0 siblings in {@link
 * TransformerComputeKernelsLayered} — same signatures, same workgroup-per-row structure, same
 * reduction — so the layer classes differ only in which method reference they name. What changes is
 * the decode in the inner loop.
 *
 * <h2>The super-block</h2>
 *
 * <p>256 weights in 144 bytes: {@code d} (fp16) at 0, {@code dmin} (fp16) at 2, twelve bytes of
 * packed 6-bit scale/min pairs at 4, and 128 bytes of 4-bit weights at 16. A weight is {@code d *
 * scale(sub) * q - dmin * min(sub)}, where the 256 weights are covered by eight sub-blocks of 32.
 * Within a 64-weight pair the first 32 take the low nibble and the next 32 the high nibble of the
 * same byte.
 *
 * <p>The unpacking below is the same arithmetic as the host's {@code Q4_KFloatTensor}, which is the
 * reference this was written against — the two must agree, and {@code Q4_KDeviceDecodeAccelTest}
 * asserts exactly that on real weights rather than trusting the restatement.
 */
public final class TransformerComputeKernelsQ4_K {

    /** Weights per super-block. */
    private static final int QK_K = 256;

    /** Bytes per super-block: 2 (d) + 2 (dmin) + 12 (scales) + 128 (qs). */
    private static final int BLOCK_BYTES = 144;

    /** Byte offset of the packed 6-bit scale/min pairs within a super-block. */
    private static final int SCALES_OFFSET = 4;

    /** Byte offset of the 4-bit weights within a super-block. */
    private static final int QS_OFFSET = 16;

    /**
     * The activation's scale-downs that let a 4-bit quant be masked where it lies in its word, not
     * shifted down: 256, 65536 and 2^24 for its second, third and fourth byte (exact).
     */
    private static final float S1 = 1.0f / 256.0f;

    private static final float S2 = 1.0f / 65536.0f;
    private static final float S3 = 1.0f / 16777216.0f;

    /**
     * Prompt rows a tiled batch workgroup covers: eight, as for Q5_K, whose decode is as costly.
     */
    private static final int ROW_TILE = 8;

    /** Output rows a tiled batch workgroup covers, as for Q5_K. */
    private static final int COL_TILE = 2;

    private TransformerComputeKernelsQ4_K() {}

    /**
     * One weight, decoded from its super-block.
     *
     * <p>Kept as a static helper so every kernel below decodes identically; TornadoVM inlines it.
     * Package-private rather than private so {@code Q4_KDecodeTest} can hold it against the host's
     * {@code Q4_KFloatTensor} directly, on the same bytes.
     *
     * @param w the whole weight matrix, as the file stores it
     * @param blockByteOffset byte offset of this element's super-block
     * @param withinBlock the element's index inside the super-block, 0.255
     */
    static float decode(ByteArray w, int blockByteOffset, int withinBlock) {
        float d = w.getHalfFloat(blockByteOffset).getFloat32();
        float dmin = w.getHalfFloat(blockByteOffset + 2).getFloat32();

        int pairIndex = withinBlock / 64; // 0..3
        int posInPair = withinBlock - pairIndex * 64; // 0..63
        int highNibble = posInPair / 32; // 0 for the first 32, 1 for the next
        int subBlock = pairIndex * 2 + highNibble;

        int qByte =
                w.get(blockByteOffset + QS_OFFSET + pairIndex * 32 + (posInPair - highNibble * 32))
                        & 0xFF;
        int q = (highNibble == 0) ? (qByte & 0xF) : ((qByte >> 4) & 0xF);

        int scalesBase = blockByteOffset + SCALES_OFFSET;
        int sc;
        int m;
        if (subBlock < 4) {
            sc = w.get(scalesBase + subBlock) & 63;
            m = w.get(scalesBase + subBlock + 4) & 63;
        } else {
            int lowScale = w.get(scalesBase + subBlock + 4) & 0xFF;
            int highScale = w.get(scalesBase + subBlock - 4) & 0xFF;
            sc = (lowScale & 0xF) | ((highScale >> 6) << 4);
            m = ((lowScale >> 4) & 0xF) | (((w.get(scalesBase + subBlock) & 0xFF) >> 6) << 4);
        }
        return d * sc * q - dmin * m;
    }

    /**
     * The six-bit scale (low byte) and minimum (next byte) of one sub-block, from the header's
     * three words shifted so that the sub-block's bytes are lowest: sub-blocks 0 to 3 have them
     * whole in {@code a} and {@code b}, 4 to 7 four bits in {@code c} and two at the top of each.
     */
    private static int scaleAndMinimum(int a, int b, int c, int low) {
        int scale = low * (a & 63) + (1 - low) * ((c & 0xF) | (((a >>> 6) & 3) << 4));
        int minimum = low * (b & 63) + (1 - low) * (((c >>> 4) & 0xF) | (((b >>> 6) & 3) << 4));
        return scale | (minimum << 8);
    }

    /**
     * Decodes a Q4_K weight into FP16 at {@code destOffset} of {@code out}, for a GEMM that reads
     * FP16 operands. Lane {@code g} decodes one 32-bit word of nibbles: the four low ones are four
     * weights of sub-block {@code 2p}, the four high ones the same four of sub-block {@code 2p +
     * 1}. The block's header is read as words too, so a lane loads five words for eight weights.
     * The row width is a multiple of 256, so element {@code i} lies in super-block {@code i / 256}.
     * Any grid of at least {@code n / 8} lanes; the rest do nothing.
     */
    public static void dequantizeQ4_KToFP16(
            KernelContext context, ByteArray w, HalfFloatArray out, int destOffset, int n) {
        int gid = context.globalIdx;
        if (gid < n >>> 3) {
            int word = gid & 31;
            int pair = word >>> 3;
            int base = (gid >>> 5) * BLOCK_BYTES;
            int shift = 16 * (pair & 1);
            int low = pair < 2 ? 1 : 0;
            float d = w.getHalfFloat(base).getFloat32();
            float dmin = w.getHalfFloat(base + 2).getFloat32();
            int a = w.getInt(base + SCALES_OFFSET) >>> shift;
            int b = w.getInt(base + SCALES_OFFSET + 4) >>> shift;
            int c = w.getInt(base + SCALES_OFFSET + 8) >>> shift;
            int q = w.getInt(base + QS_OFFSET + 4 * word);
            int h0 = scaleAndMinimum(a, b, c, low);
            int h1 = scaleAndMinimum(a >>> 8, b >>> 8, c >>> 8, low);
            float s0 = d * (h0 & 0xFF);
            float s1 = d * (h1 & 0xFF);
            float o0 = dmin * (h0 >>> 8);
            float o1 = dmin * (h1 >>> 8);
            int at = destOffset + (gid >>> 5) * QK_K + 64 * pair + 4 * (word & 7);
            out.setHalf2(at, Half2.fromFloats(s0 * (q & 0xF) - o0, s0 * ((q >>> 8) & 0xF) - o0));
            out.setHalf2(
                    at + 2,
                    Half2.fromFloats(s0 * ((q >>> 16) & 0xF) - o0, s0 * ((q >>> 24) & 0xF) - o0));
            out.setHalf2(
                    at + 32,
                    Half2.fromFloats(s1 * ((q >>> 4) & 0xF) - o1, s1 * ((q >>> 12) & 0xF) - o1));
            out.setHalf2(
                    at + 34,
                    Half2.fromFloats(s1 * ((q >>> 20) & 0xF) - o1, s1 * ((q >>> 28) & 0xF) - o1));
        }
    }

    /** Rows and depth of one tile of the order {@link #dequantizeQ4_KToFP16TiledPairs} writes. */
    private static final int TILE_ROWS = 128;

    private static final int TILE_DEPTH = 16;

    // @formatter:off
    /**
     * {@link #dequantizeQ4_KToFP16} in the tile order of {@code Qwen35MMAKernels.gemmMMATiledB}:
     * tiles of 128 rows by 16 of depth, each pair of rows interleaved. A lane decodes one byte, two
     * nibbles, from each of four words of two neighbouring rows, and stores whole 32-bit pairs.
     * Sixteen lanes' stores are 64 bytes in a row, so that no store leaves a memory sector part
     * written; 256 lanes decode one super-block of sixteen rows.
     *
     * <p>Example: lane 5 takes rows 2 and 3 of the first tile and their weights 1, 5, 9 and 13,
     * which go to the tile at depth 0, and 33, 37, 41 and 45, to the one at depth 32. {@code
     * destOffset} and {@code n} are whole multiples of {@code 128 * k}, {@code k} of 256. Any grid
     * of at least {@code n / 16} lanes.
     */
    // @formatter:on
    public static void dequantizeQ4_KToFP16TiledPairs(
            KernelContext context, ByteArray w, HalfFloatArray out, int destOffset, int n, int k) {
        int gid = context.globalIdx;
        if (gid < n >>> 4) {
            int blocks = k / QK_K;
            int group = gid >>> 8;
            int band = group / blocks;
            int superBlock = group - band * blocks;
            int rowPair = ((band & 7) << 3) | (((gid >>> 4) & 1) << 2) | (gid & 3);
            int rowBlock = band >>> 3;
            int bits = 8 * ((gid >>> 2) & 3);
            int run = (gid >>> 5) & 7;
            int pair = run >>> 1;
            int rowBytes = blocks * BLOCK_BYTES;
            int base = (rowBlock * TILE_ROWS + 2 * rowPair) * rowBytes + superBlock * BLOCK_BYTES;
            int next = base + rowBytes;
            int shift = 16 * (pair & 1);
            int low = pair < 2 ? 1 : 0;
            float d = w.getHalfFloat(base).getFloat32();
            float dmin = w.getHalfFloat(base + 2).getFloat32();
            int a = w.getInt(base + SCALES_OFFSET) >>> shift;
            int b = w.getInt(base + SCALES_OFFSET + 4) >>> shift;
            int c = w.getInt(base + SCALES_OFFSET + 8) >>> shift;
            float e = w.getHalfFloat(next).getFloat32();
            float emin = w.getHalfFloat(next + 2).getFloat32();
            int f = w.getInt(next + SCALES_OFFSET) >>> shift;
            int g = w.getInt(next + SCALES_OFFSET + 4) >>> shift;
            int h = w.getInt(next + SCALES_OFFSET + 8) >>> shift;
            int h0 = scaleAndMinimum(a, b, c, low);
            int h1 = scaleAndMinimum(a >>> 8, b >>> 8, c >>> 8, low);
            int h2 = scaleAndMinimum(f, g, h, low);
            int h3 = scaleAndMinimum(f >>> 8, g >>> 8, h >>> 8, low);
            float s0 = d * (h0 & 0xFF);
            float o0 = dmin * (h0 >>> 8);
            float s1 = d * (h1 & 0xFF);
            float o1 = dmin * (h1 >>> 8);
            float s2 = e * (h2 & 0xFF);
            float o2 = emin * (h2 >>> 8);
            float s3 = e * (h3 & 0xFF);
            float o3 = emin * (h3 >>> 8);
            int words = QS_OFFSET + 16 * run;
            int q0 = w.getInt(base + words) >>> bits;
            int q1 = w.getInt(base + words + 4) >>> bits;
            int q2 = w.getInt(base + words + 8) >>> bits;
            int q3 = w.getInt(base + words + 12) >>> bits;
            int r0 = w.getInt(next + words) >>> bits;
            int r1 = w.getInt(next + words + 4) >>> bits;
            int r2 = w.getInt(next + words + 8) >>> bits;
            int r3 = w.getInt(next + words + 12) >>> bits;
            // Runs 2p and 2p + 1 are sixteen of depth each, a tile; the high nibbles are two
            // tiles on.
            int tile = rowBlock * (k / TILE_DEPTH) + superBlock * 16 + 4 * pair + (run & 1);
            int near =
                    destOffset
                            + 2
                                    * (tile * (TILE_ROWS * TILE_DEPTH / 2)
                                            + (rowPair >>> 2) * 64
                                            + (gid & 15));
            int far = near + 2 * TILE_ROWS * TILE_DEPTH;
            out.setHalf2(near, Half2.fromFloats(s0 * (q0 & 0xF) - o0, s2 * (r0 & 0xF) - o2));
            out.setHalf2(near + 32, Half2.fromFloats(s0 * (q1 & 0xF) - o0, s2 * (r1 & 0xF) - o2));
            out.setHalf2(near + 64, Half2.fromFloats(s0 * (q2 & 0xF) - o0, s2 * (r2 & 0xF) - o2));
            out.setHalf2(near + 96, Half2.fromFloats(s0 * (q3 & 0xF) - o0, s2 * (r3 & 0xF) - o2));
            out.setHalf2(
                    far,
                    Half2.fromFloats(s1 * ((q0 >>> 4) & 0xF) - o1, s3 * ((r0 >>> 4) & 0xF) - o3));
            out.setHalf2(
                    far + 32,
                    Half2.fromFloats(s1 * ((q1 >>> 4) & 0xF) - o1, s3 * ((r1 >>> 4) & 0xF) - o3));
            out.setHalf2(
                    far + 64,
                    Half2.fromFloats(s1 * ((q2 >>> 4) & 0xF) - o1, s3 * ((r2 >>> 4) & 0xF) - o3));
            out.setHalf2(
                    far + 96,
                    Half2.fromFloats(s1 * ((q3 >>> 4) & 0xF) - o1, s3 * ((r3 >>> 4) & 0xF) - o3));
        }
    }

    /**
     * {@link #dequantizeQ4_KToFP16} into a weight's resident FP16 copy, skipped once {@code
     * done[flag]} is set, on {@code TransformerBatchPrefillKernels.dequantizeQ8_0ToFP16Once}'s
     * fixed striding grid.
     */
    public static void dequantizeQ4_KToFP16Once(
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
                // the
                // CUDA backend cannot lower the FP16 store's HalfFloat allocation (NewInstance).
                int block = i / QK_K;
                int blockByteOffset = block * BLOCK_BYTES;
                int withinBlock = i - block * QK_K;
                float d = w.getHalfFloat(blockByteOffset).getFloat32();
                float dmin = w.getHalfFloat(blockByteOffset + 2).getFloat32();
                int pairIndex = withinBlock / 64;
                int posInPair = withinBlock - pairIndex * 64;
                int highNibble = posInPair / 32;
                int subBlock = pairIndex * 2 + highNibble;
                int qByte =
                        w.get(
                                        blockByteOffset
                                                + QS_OFFSET
                                                + pairIndex * 32
                                                + (posInPair - highNibble * 32))
                                & 0xFF;
                int q = (qByte >> (highNibble * 4)) & 0xF;
                // Sub-blocks 0-3 read bytes [j] and [j+4]; 4-7 read [j+4], [j-4] and [j]. Reading
                // all
                // three stays inside the block: [j-4] for j < 4 lands on d/dmin and is discarded.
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
     * The dot product of the eight weights in four consecutive bytes of one 32-byte nibble run with
     * {@code x}. The bytes start at {@code posInRun}, a multiple of four below 32, of run {@code
     * pairIndex}: their low nibbles are four weights of sub-block {@code 2 * pairIndex} and their
     * high nibbles the same four of sub-block {@code 2 * pairIndex + 1}, 32 weights later. The
     * bytes, {@code d}, {@code dmin} and both sub-blocks' scales and minimums are read once rather
     * than once per weight. Each weight is still {@code d * sc * q - dmin * m} as {@link #decode}
     * computes it.
     */
    private static float dot8(
            ByteArray w, int blockByteOffset, int pairIndex, int posInRun, FloatArray x, int xAt) {
        float d = w.getHalfFloat(blockByteOffset).getFloat32();
        float dmin = w.getHalfFloat(blockByteOffset + 2).getFloat32();

        int scalesBase = blockByteOffset + SCALES_OFFSET;
        int lowPacked = scaleAndMin(w, scalesBase, pairIndex * 2);
        int highPacked = scaleAndMin(w, scalesBase, pairIndex * 2 + 1);
        float dScLow = d * (lowPacked >> 8);
        float dminMLow = dmin * (lowPacked & 0xFF);
        float dScHigh = d * (highPacked >> 8);
        float dminMHigh = dmin * (highPacked & 0xFF);

        int qAt = blockByteOffset + QS_OFFSET + pairIndex * 32 + posInRun;
        float sum = 0.0f;
        for (int k = 0; k < 4; k++) {
            int qByte = w.get(qAt + k) & 0xFF;
            sum += (dScLow * (qByte & 0xF) - dminMLow) * x.get(xAt + k);
            sum += (dScHigh * (qByte >> 4) - dminMHigh) * x.get(xAt + 32 + k);
        }
        return sum;
    }

    /**
     * One row's dot product against {@code x}, reduced across a 32-lane subgroup.
     *
     * <p>The Q4_K counterpart of {@code matrixVectorRowMajorOptimizedQ8_0Byte}'s reduction, in the
     * shuffle form — used where {@code DeviceCapability.SUBGROUP_SHUFFLE_32} holds.
     */
    private static float rowDotSimd32(
            KernelContext context, FloatArray x, ByteArray w, int n, int rowId) {
        int localId = context.localIdx;
        int blocksPerRow = (n + QK_K - 1) / QK_K;
        int rowBlockOffset = rowId * blocksPerRow;

        float partialSum = 0.0f;
        for (int j = localId; j < n; j += 32) {
            int blockIdx = j / QK_K;
            int withinBlock = j - blockIdx * QK_K;
            int blockByteOffset = (rowBlockOffset + blockIdx) * BLOCK_BYTES;
            partialSum += decode(w, blockByteOffset, withinBlock) * x.get(j);
        }

        partialSum += context.simdShuffleDown(partialSum, 16);
        partialSum += context.simdShuffleDown(partialSum, 8);
        partialSum += context.simdShuffleDown(partialSum, 4);
        partialSum += context.simdShuffleDown(partialSum, 2);
        partialSum += context.simdShuffleDown(partialSum, 1);
        return partialSum;
    }

    // @formatter:off
    /**
     * One lane's share of one row's super-block at {@code base}: 32 weights, in four runs of eight
     * (sub-blocks {@code 2iq}, {@code 2iq+1}, {@code 2iq+4} and {@code 2iq+5}). {@code qOffset} is
     * where the lane's quants start in {@code qs}; {@code shift} picks its two scale bytes of each
     * word. {@code ya1}, {@code ya2}, {@code ya3} (and so on) arrive divided by 256, 65536 and 2^24
     * so that the quants are masked where they lie; {@code sa..sd} are each run's plain sum, for
     * the mins.
     */
    // @formatter:on
    private static float blockDot(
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
        float db =
                yb0 * (h0 & 0xF)
                        + yb1 * (h0 & 0xF00)
                        + yb2 * (h0 & 0xF0000)
                        + yb3 * (h0 & 0xF000000)
                        + yb4 * (h1 & 0xF)
                        + yb5 * (h1 & 0xF00)
                        + yb6 * (h1 & 0xF0000)
                        + yb7 * (h1 & 0xF000000);
        float dc =
                yc0 * (q2 & 0xF)
                        + yc1 * (q2 & 0xF00)
                        + yc2 * (q2 & 0xF0000)
                        + yc3 * (q2 & 0xF000000)
                        + yc4 * (q3 & 0xF)
                        + yc5 * (q3 & 0xF00)
                        + yc6 * (q3 & 0xF0000)
                        + yc7 * (q3 & 0xF000000);
        float de =
                yd0 * (h2 & 0xF)
                        + yd1 * (h2 & 0xF00)
                        + yd2 * (h2 & 0xF0000)
                        + yd3 * (h2 & 0xF000000)
                        + yd4 * (h3 & 0xF)
                        + yd5 * (h3 & 0xF00)
                        + yd6 * (h3 & 0xF0000)
                        + yd7 * (h3 & 0xF000000);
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

    /**
     * One row's dot product against {@code x}, reduced through shared memory.
     *
     * <p>The portable form, for devices without a verified 32-lane shuffle — the same choice {@code
     * matrixVectorRowMajorOptimizedQ8_0Byte} makes. A thread takes eight weights per step, the two
     * nibbles of four consecutive bytes, through {@link #dot8}. {@code n} is a multiple of 256.
     */
    private static float rowDotShared(
            KernelContext context, int localSize, FloatArray x, ByteArray w, int n, int rowId) {
        return rowDotShared(context, localSize, x, 0, w, n, rowId);
    }

    /**
     * The same reduction against the activation that starts at {@code xOffset}: one row of a batch,
     * or one expert slot's hidden activation.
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

        int rowByteOffset = rowId * (n / QK_K) * BLOCK_BYTES;

        float partialSum = 0.0f;
        for (int unit = localId; unit < n / 8; unit += localSize) {
            int blockIdx = unit / 32;
            int unitInBlock = unit - blockIdx * 32;
            int pairIndex = unitInBlock / 8;
            int posInRun = (unitInBlock - pairIndex * 8) * 4;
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

    // @formatter:off
    /**
     * {@code output[row] = w[row]·x} reading Q4_K super-blocks where they lie, the dot products
     * done in packed integers against activations quantized by {@code
     * TransformerComputeKernelsQ4_0.quantizeActivationQ8Blocks}.
     *
     * <p>A lane takes sixteen weights per step: eight bytes of one 32-byte nibble run, whose low
     * nibbles are eight weights of sub-block {@code 2p} and whose high nibbles are the same eight
     * of sub-block {@code 2p + 1}. Each sub-block's six-bit scale multiplies its dot product; its
     * six-bit minimum multiplies the activation block's sum, which covers all 32 weights, so it is
     * applied once, by the lane holding the first eight. The scales are read by arithmetic select
     * rather than a branch on the sub-block. Worker: one workgroup of {@code localWorkGroupSize}
     * lanes (a multiple of 32) per row; {@code n} a multiple of 256.
     */
    // @formatter:on
    public static void matrixVectorGenericQ4_KDP4A(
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
        float[] warpSums = context.allocateFloatLocalArray(localWorkGroupSize / 32);
        if (rowId < d) {
            int localId = context.localIdx;
            float partial =
                    warpPartialDP4A(
                            context, xQuants, xScales, xSums, w, n, rowId, localWorkGroupSize);
            if ((localId & 31) == 0) {
                warpSums[localId >> 5] = partial;
            }
            context.localBarrier();
            if (localId == 0) {
                float total = 0.0f;
                for (int warp = 0; warp < localWorkGroupSize / 32; warp++) {
                    total += warpSums[warp];
                }
                output.set(rowId, total);
            }
        }
    }

    /**
     * {@code hb[row] += w[row]·x}, the packed-integer form of {@link
     * #matrixVectorGenericWithResidualQ4_K}: the residual projections of a decode layer (attention
     * output, FFN down) over the activation quantized by {@code quantizeActivationQ8Blocks}. Same
     * lane mapping and reduction as {@link #matrixVectorGenericQ4_KDP4A}.
     */
    public static void matrixVectorGenericWithResidualQ4_KDP4A(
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
        float[] warpSums = context.allocateFloatLocalArray(localWorkGroupSize / 32);
        if (rowId < d) {
            int localId = context.localIdx;
            float partial =
                    warpPartialDP4A(
                            context, xQuants, xScales, xSums, w, n, rowId, localWorkGroupSize);
            if ((localId & 31) == 0) {
                warpSums[localId >> 5] = partial;
            }
            context.localBarrier();
            if (localId == 0) {
                float total = 0.0f;
                for (int warp = 0; warp < localWorkGroupSize / 32; warp++) {
                    total += warpSums[warp];
                }
                hb.set(rowId, hb.get(rowId) + total);
            }
        }
    }

    /**
     * {@code hb[row] = silu(w1[row]·x) * (w3[row]·x)}, both Q4_K projections against the same
     * quantized activation in one launch. SiLU is applied to the gate reduced across every warp,
     * never per warp. Worker: one workgroup of {@code localWorkGroupSize} lanes (a multiple of 32)
     * per row; {@code n} a multiple of 256.
     */
    public static void fusedFFNGateUpSiLUQ4_KDP4A(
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
        int warpCount = localWorkGroupSize / 32;
        // Gate in the first warpCount entries, up in the second.
        float[] warpSums = context.allocateFloatLocalArray(warpCount * 2);
        if (rowId < d) {
            int localId = context.localIdx;
            float gate =
                    rowPartialDP4A(
                            context, xQuants, xScales, xSums, w1, n, rowId, localWorkGroupSize);
            float up =
                    rowPartialDP4A(
                            context, xQuants, xScales, xSums, w3, n, rowId, localWorkGroupSize);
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
    }

    /**
     * This lane's share of row {@code rowId}'s dot product, folded across its warp with shuffles:
     * valid in the warp's lane 0. The cross-warp combine stays in the kernel, which owns the local
     * array it goes through.
     */
    private static float warpPartialDP4A(
            KernelContext context,
            IntArray xQuants,
            FloatArray xScales,
            IntArray xSums,
            ByteArray w,
            int n,
            int rowId,
            int localWorkGroupSize) {
        float partialSum =
                rowPartialDP4A(context, xQuants, xScales, xSums, w, n, rowId, localWorkGroupSize);
        partialSum += context.simdShuffleDown(partialSum, 16);
        partialSum += context.simdShuffleDown(partialSum, 8);
        partialSum += context.simdShuffleDown(partialSum, 4);
        partialSum += context.simdShuffleDown(partialSum, 2);
        partialSum += context.simdShuffleDown(partialSum, 1);
        return partialSum;
    }

    /**
     * This lane's share of row {@code rowId}'s dot product, sixteen weights per step as {@link
     * #matrixVectorGenericQ4_KDP4A} describes.
     */
    private static float rowPartialDP4A(
            KernelContext context,
            IntArray xQuants,
            FloatArray xScales,
            IntArray xSums,
            ByteArray w,
            int n,
            int rowId,
            int localWorkGroupSize) {
        int localId = context.localIdx;
        int superBlocksPerRow = n / QK_K;
        int rowByteOffset = rowId * superBlocksPerRow * BLOCK_BYTES;

        float partialSum = 0.0f;
        int unitsPerRow = n / 16;
        for (int unit = localId; unit < unitsPerRow; unit += localWorkGroupSize) {
            int superBlock = unit >> 4;
            int inBlock = unit & 15;
            int pair = inBlock >> 2;
            int quarter = inBlock & 3;
            int base = rowByteOffset + superBlock * BLOCK_BYTES;
            float dAll = w.getHalfFloat(base).getFloat32();
            float dMin = w.getHalfFloat(base + 2).getFloat32();

            // Scales and minimums of sub-blocks 2p and 2p+1. Sub-blocks 0-3 keep six bits in
            // bytes j and j+4; 4-7 take four bits from byte j+4 and their top two from the top
            // bits of bytes j-4 and j.
            int high = pair >> 1;
            int j0 = (pair << 1) & 3;
            int sc = base + SCALES_OFFSET;
            int lo = w.getHalfFloat(sc + j0).getHalfFloatValue();
            int mid = w.getHalfFloat(sc + j0 + 4).getHalfFloatValue();
            int hi = w.getHalfFloat(sc + j0 + 8).getHalfFloatValue();
            int lo0 = lo & 0xFF;
            int mid0 = mid & 0xFF;
            int hi0 = hi & 0xFF;
            int lo1 = (lo >>> 8) & 0xFF;
            int mid1 = (mid >>> 8) & 0xFF;
            int hi1 = (hi >>> 8) & 0xFF;
            int scale0 = (lo0 & 63) + high * (((hi0 & 15) | ((lo0 >> 6) << 4)) - (lo0 & 63));
            int min0 = (mid0 & 63) + high * (((hi0 >> 4) | ((mid0 >> 6) << 4)) - (mid0 & 63));
            int scale1 = (lo1 & 63) + high * (((hi1 & 15) | ((lo1 >> 6) << 4)) - (lo1 & 63));
            int min1 = (mid1 & 63) + high * (((hi1 >> 4) | ((mid1 >> 6) << 4)) - (mid1 & 63));

            int qs = base + QS_OFFSET + pair * 32 + quarter * 8;
            int word0 = w.getInt(qs);
            int word1 = w.getInt(qs + 4);
            int block0 = superBlock * 8 + pair * 2;
            int block1 = block0 + 1;
            int a0 = block0 * 8 + quarter * 2;
            int a1 = block1 * 8 + quarter * 2;
            int dot0 = QuantizationUtils.dp4a_packed(word0 & 0x0F0F0F0F, xQuants.get(a0), 0);
            dot0 = QuantizationUtils.dp4a_packed(word1 & 0x0F0F0F0F, xQuants.get(a0 + 1), dot0);
            int dot1 =
                    QuantizationUtils.dp4a_packed((word0 >>> 4) & 0x0F0F0F0F, xQuants.get(a1), 0);
            dot1 =
                    QuantizationUtils.dp4a_packed(
                            (word1 >>> 4) & 0x0F0F0F0F, xQuants.get(a1 + 1), dot1);
            float xs0 = xScales.get(block0);
            float xs1 = xScales.get(block1);
            float first = 1 - Math.min(quarter, 1);
            partialSum +=
                    dAll * (scale0 * xs0 * dot0 + scale1 * xs1 * dot1)
                            - first
                                    * dMin
                                    * (min0 * xs0 * xSums.get(block0)
                                            + min1 * xs1 * xSums.get(block1));
        }

        return partialSum;
    }

    /** {@code output[row] = w[row]·x}. Q4_K counterpart of {@code matrixVectorGenericQ8Byte}. */
    public static void matrixVectorGenericQ4_K(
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

    /** Subgroup-shuffle variant of {@link #matrixVectorGenericQ4_K}. */
    public static void matrixVectorGenericQ4_KSimd32(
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

    /**
     * {@code hb[row] += w[row]·x}. Q4_K counterpart of {@code
     * matrixVectorGenericWithResidualQ8_0Byte}.
     */
    public static void matrixVectorGenericWithResidualQ4_K(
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

    /** Subgroup-shuffle variant of {@link #matrixVectorGenericWithResidualQ4_K}. */
    public static void matrixVectorGenericWithResidualQ4_KSimd32(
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

    /**
     * Fused Q/K/V projection for a model whose head dimension is independent of {@code dim /
     * numberOfHeads} — Devstral's shape. Q4_K counterpart of {@code fusedQKVMatmulQ8NonSquare}: one
     * workgroup per output row, with the row's identity selecting which of the three projections it
     * belongs to.
     */
    public static void fusedQKVMatmulQ4_KNonSquare(
            KernelContext context,
            FloatArray x,
            FloatArray q,
            FloatArray k,
            FloatArray v,
            ByteArray wq,
            ByteArray wk,
            ByteArray wv,
            int dim,
            int qDim,
            int kvDim,
            int localWorkGroupSize) {
        int rowId = context.groupIdx;
        int totalRows = qDim + 2 * kvDim;
        if (rowId >= totalRows) {
            return;
        }

        if (rowId < qDim) {
            float sum = rowDotShared(context, localWorkGroupSize, x, wq, dim, rowId);
            if (context.localIdx == 0) {
                q.set(rowId, sum);
            }
        } else if (rowId < qDim + kvDim) {
            int row = rowId - qDim;
            float sum = rowDotShared(context, localWorkGroupSize, x, wk, dim, row);
            if (context.localIdx == 0) {
                k.set(row, sum);
            }
        } else {
            int row = rowId - qDim - kvDim;
            float sum = rowDotShared(context, localWorkGroupSize, x, wv, dim, row);
            if (context.localIdx == 0) {
                v.set(row, sum);
            }
        }
    }

    /**
     * Fused FFN gate/up projection with SwiGLU. Q4_K counterpart of the gate/up half of {@code
     * fullyFusedRmsNormFFNGateUpQ8}, taking the already-normalized activation rather than folding
     * the RMS norm in: the norm is dtype-independent and its existing task is reused.
     */
    public static void fusedFFNGateUpSiLUQ4_K(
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

        // Both projections in one pass over one local array: two calls to a helper that allocates
        // local memory and barriers would allocate twice and reduce twice, and the two reductions
        // would have to interleave their barriers correctly to be safe. Gate occupies the first
        // half, up the second, and one tree reduces both.
        float[] localSums = context.allocateFloatLocalArray(localWorkGroupSize * 2);
        int rowByteOffset = rowId * (n / QK_K) * BLOCK_BYTES;

        // Eight weights per step, as rowDotShared takes them.
        float gate = 0.0f;
        float up = 0.0f;
        for (int unit = localId; unit < n / 8; unit += localWorkGroupSize) {
            int blockIdx = unit / 32;
            int unitInBlock = unit - blockIdx * 32;
            int pairIndex = unitInBlock / 8;
            int posInRun = (unitInBlock - pairIndex * 8) * 4;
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

    /**
     * {@code hb[row] = SiLU(w1[row]·x) * (w3[row]·x)} for four rows per SIMD group (Metal): the
     * activation a lane loads serves the four gate rows and the four up rows. Launch {@link
     * #SIMDGROUP_GROUP_ROWS} rows per workgroup of {@code 32 * SIMDGROUPS} threads, as {@link
     * #matrixVectorQ4_KSimdgroup}.
     */
    public static void fusedFFNGateUpSiLUQ4_KSimdgroup(
            KernelContext context,
            FloatArray x,
            FloatArray hb,
            ByteArray w1,
            ByteArray w3,
            int n,
            int d) {
        int lane = context.localIdx & 31;
        int row0 = (context.groupIdx * SIMDGROUPS + (context.localIdx >> 5)) * SIMDGROUP_ROWS;
        int blocks = n / QK_K;
        int rowBytes = blocks * BLOCK_BYTES;
        int ix = lane >> 3;
        int iq = (lane & 7) >> 2;
        int ir = lane & 3;
        int shift = 16 * iq;
        float gate0 = 0.0f;
        float gate1 = 0.0f;
        float gate2 = 0.0f;
        float gate3 = 0.0f;
        float up0 = 0.0f;
        float up1 = 0.0f;
        float up2 = 0.0f;
        float up3 = 0.0f;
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
                    int base = row * rowBytes + ib * BLOCK_BYTES;
                    float g =
                            blockDot(
                                    w1,
                                    base,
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
                    ;
                    float u =
                            blockDot(
                                    w3,
                                    base,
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
                    ;
                    if (r == 0) {
                        gate0 += g;
                        up0 += u;
                    } else if (r == 1) {
                        gate1 += g;
                        up1 += u;
                    } else if (r == 2) {
                        gate2 += g;
                        up2 += u;
                    } else {
                        gate3 += g;
                        up3 += u;
                    }
                }
            }
        }
        gate0 = simdSum(context, gate0);
        gate1 = simdSum(context, gate1);
        gate2 = simdSum(context, gate2);
        gate3 = simdSum(context, gate3);
        up0 = simdSum(context, up0);
        up1 = simdSum(context, up1);
        up2 = simdSum(context, up2);
        up3 = simdSum(context, up3);
        if (lane == 0) {
            storeSwiGlu(hb, row0, d, gate0, up0);
            storeSwiGlu(hb, row0 + 1, d, gate1, up1);
            storeSwiGlu(hb, row0 + 2, d, gate2, up2);
            storeSwiGlu(hb, row0 + 3, d, gate3, up3);
        }
    }

    /** {@code hb[row] = SiLU(gate) * up} where the row exists. */
    private static void storeSwiGlu(FloatArray hb, int row, int d, float gate, float up) {
        if (row < d) {
            hb.set(row, gate / (1.0f + TornadoMath.exp(-gate)) * up);
        }
    }

    /** Prompt rows a tiled batch workgroup covers. */
    public static int rowTile() {
        return ROW_TILE;
    }

    /** Output rows a tiled batch workgroup covers. */
    public static int colTile() {
        return COL_TILE;
    }

    /**
     * The six-bit scale and minimum of {@code subBlock}, packed as {@code (scale << 8) | min}: the
     * same unpacking as {@code TransformerComputeKernelsQ5_K.scaleAndMin}, kept in its own method
     * for the same reason, the tiled kernels' shared-memory reduction.
     */
    static int scaleAndMin(ByteArray w, int scalesBase, int subBlock) {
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

    // @formatter:off
    /**
     * {@code out[b][row] = w[row]·x[b]} for a tile of up to {@link #ROW_TILE} prompt rows, one
     * workgroup per (row tile, output row tile), shaped like {@code
     * TransformerComputeKernelsQ5_K.matrixVectorTiledBatchQ5_K}: a warp takes one 32-weight
     * sub-block, a lane one weight of it, and each weight is decoded once for every row of the
     * tile.
     *
     * <p>Rows past {@code activeRows} contribute nothing and are not written, which is what makes a
     * partially filled chunk produce the same numbers as a full one.
     */
    // @formatter:on
    public static void matrixVectorTiledBatchQ4_K(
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

        int lane = localId & 31;
        int warp = localId >> 5;
        int warps = localWorkGroupSize >> 5;

        for (int sb = warp; sb < subBlocks; sb += warps) {
            int block = sb / 8;
            int subInBlock = sb - block * 8;
            int pairIndex = subInBlock >> 1;
            int highNibble = subInBlock & 1;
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
                    float dScale = w.getHalfFloat(blockByteOffset).getFloat32();
                    float dMin = w.getHalfFloat(blockByteOffset + 2).getFloat32();
                    int packed = scaleAndMin(w, blockByteOffset + SCALES_OFFSET, subInBlock);
                    float scale = dScale * (packed >> 8);
                    float minimum = dMin * (packed & 0xFF);
                    int qsByte = w.get(blockByteOffset + QS_OFFSET + pairIndex * 32 + lane) & 0xFF;
                    int q = qsByte & 0xF;
                    if (highNibble == 1) {
                        q = (qsByte >> 4) & 0xF;
                    }
                    float weight = scale * q - minimum;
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
     * #groupedExpertTiledBatchQ4_K}.
     */
    public static final int GROUPED_SUB_TILES = 64 / ROW_TILE;

    // @formatter:off
    /**
     * {@link #matrixVectorTiledBatchQ4_K} over one tile of expert rows, for a batched
     * mixture-of-experts prefill off Metal: {@code tiles} as {@code
     * Qwen35MoeBatchKernels.groupByExpert} writes it, {@code (expert, first sorted row, rows)},
     * each cut into {@link #GROUPED_SUB_TILES} sub-tiles of {@link #ROW_TILE} rows. The expert's
     * {@code d} weight rows are read in place from the stacked tensor; row {@code i} reads input
     * row {@code sortedToken[first + i]} when {@code gather} is 1, {@code first + i} otherwise, and
     * writes output row {@code first + i}. Grid: {@code maxTiles * GROUPED_SUB_TILES * ceil(d /
     * COL_TILE)} workgroups of {@code localWorkGroupSize} lanes.
     */
    // @formatter:on
    public static void groupedExpertTiledBatchQ4_K(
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

        int lane = localId & 31;
        int warp = localId >> 5;
        int warps = localWorkGroupSize >> 5;

        for (int sb = warp; sb < subBlocks; sb += warps) {
            int block = sb / 8;
            int subInBlock = sb - block * 8;
            int pairIndex = subInBlock >> 1;
            int highNibble = subInBlock & 1;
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
                    float dScale = w.getHalfFloat(blockByteOffset).getFloat32();
                    float dMin = w.getHalfFloat(blockByteOffset + 2).getFloat32();
                    int packed = scaleAndMin(w, blockByteOffset + SCALES_OFFSET, subInBlock);
                    float scale = dScale * (packed >> 8);
                    float minimum = dMin * (packed & 0xFF);
                    int qsByte = w.get(blockByteOffset + QS_OFFSET + pairIndex * 32 + lane) & 0xFF;
                    int q = qsByte & 0xF;
                    if (highNibble == 1) {
                        q = (qsByte >> 4) & 0xF;
                    }
                    float weight = scale * q - minimum;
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
     * #matrixVectorTiledBatchQ4_K}.
     */
    public static void matrixVectorTiledBatchWithResidualQ4_K(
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

        int lane = localId & 31;
        int warp = localId >> 5;
        int warps = localWorkGroupSize >> 5;

        for (int sb = warp; sb < subBlocks; sb += warps) {
            int block = sb / 8;
            int subInBlock = sb - block * 8;
            int pairIndex = subInBlock >> 1;
            int highNibble = subInBlock & 1;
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
                    float dScale = w.getHalfFloat(blockByteOffset).getFloat32();
                    float dMin = w.getHalfFloat(blockByteOffset + 2).getFloat32();
                    int packed = scaleAndMin(w, blockByteOffset + SCALES_OFFSET, subInBlock);
                    float scale = dScale * (packed >> 8);
                    float minimum = dMin * (packed & 0xFF);
                    int qsByte = w.get(blockByteOffset + QS_OFFSET + pairIndex * 32 + lane) & 0xFF;
                    int q = qsByte & 0xF;
                    if (highNibble == 1) {
                        q = (qsByte >> 4) & 0xF;
                    }
                    float weight = scale * q - minimum;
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

    // @formatter:off
    /**
     * The fused gate/up feed-forward with SwiGLU over a tile of up to {@link #ROW_TILE} prompt
     * rows, {@code hb[b][row] = SiLU(w1[row]·x[b]) * (w3[row]·x[b])}, decoding each weight once for
     * the tile: the {@link #matrixVectorTiledBatchQ4_K} tiling with a gate and an up accumulator
     * per slot, as {@code TransformerComputeKernelsQ4_0.fusedFFNGateUpSiLUTiledBatchQ4_0} does.
     */
    // @formatter:on
    public static void fusedFFNGateUpSiLUTiledBatchQ4_K(
            KernelContext context,
            FloatArray xBatch,
            FloatArray hbBatch,
            ByteArray w1,
            ByteArray w3,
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

        int slots = ROW_TILE * COL_TILE * 2;
        float[] localSums = context.allocateFloatLocalArray(localWorkGroupSize * slots);
        int blocksPerRow = (n + QK_K - 1) / QK_K;
        int subBlocks = n / 32;

        // Zeroed explicitly: a private array in generated device code is uninitialized stack.
        float[] acc = new float[ROW_TILE * COL_TILE * 2];
        for (int t = 0; t < ROW_TILE * COL_TILE * 2; t++) {
            acc[t] = 0.0f;
        }
        float[] xs = new float[ROW_TILE];

        int lane = localId & 31;
        int warp = localId >> 5;
        int warps = localWorkGroupSize >> 5;

        for (int sb = warp; sb < subBlocks; sb += warps) {
            int block = sb / 8;
            int subInBlock = sb - block * 8;
            int pairIndex = subInBlock >> 1;
            int highNibble = subInBlock & 1;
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
                    int qsOffset = blockByteOffset + QS_OFFSET + pairIndex * 32 + lane;
                    int packedGate = scaleAndMin(w1, blockByteOffset + SCALES_OFFSET, subInBlock);
                    int gateByte = w1.get(qsOffset) & 0xFF;
                    int gateQ = gateByte & 0xF;
                    if (highNibble == 1) {
                        gateQ = (gateByte >> 4) & 0xF;
                    }
                    float gateWeight =
                            w1.getHalfFloat(blockByteOffset).getFloat32()
                                            * (packedGate >> 8)
                                            * gateQ
                                    - w1.getHalfFloat(blockByteOffset + 2).getFloat32()
                                            * (packedGate & 0xFF);
                    int packedUp = scaleAndMin(w3, blockByteOffset + SCALES_OFFSET, subInBlock);
                    int upByte = w3.get(qsOffset) & 0xFF;
                    int upQ = upByte & 0xF;
                    if (highNibble == 1) {
                        upQ = (upByte >> 4) & 0xF;
                    }
                    float upWeight =
                            w3.getHalfFloat(blockByteOffset).getFloat32() * (packedUp >> 8) * upQ
                                    - w3.getHalfFloat(blockByteOffset + 2).getFloat32()
                                            * (packedUp & 0xFF);
                    for (int r = 0; r < ROW_TILE; r++) {
                        int slot = (c * ROW_TILE + r) * 2;
                        acc[slot] += gateWeight * xs[r];
                        acc[slot + 1] += upWeight * xs[r];
                    }
                }
            }
        }

        for (int t = 0; t < slots; t++) {
            localSums[t * localWorkGroupSize + localId] = acc[t];
        }
        context.localBarrier();

        for (int stride = localWorkGroupSize / 2; stride > 0; stride >>= 1) {
            if (localId < stride) {
                for (int t = 0; t < slots; t++) {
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
                    if (outRow < d && row < activeRows) {
                        int slot = (c * ROW_TILE + r) * 2;
                        float gateSum = localSums[slot * localWorkGroupSize];
                        float upSum = localSums[(slot + 1) * localWorkGroupSize];
                        float silu = gateSum / (1.0f + TornadoMath.exp(-gateSum));
                        hbBatch.set(row * d + outRow, silu * upSum);
                    }
                }
            }
        }
    }

    /**
     * Output rows per SIMD group of {@link #matrixVectorQ4_KSimdgroup}: the activation a lane loads
     * serves all four.
     */
    public static final int SIMDGROUP_ROWS = 4;

    /** SIMD groups per workgroup of {@link #matrixVectorQ4_KSimdgroup}. */
    public static final int SIMDGROUPS = 2;

    /** Output rows per workgroup of {@link #matrixVectorQ4_KSimdgroup}. */
    public static final int SIMDGROUP_GROUP_ROWS = SIMDGROUP_ROWS * SIMDGROUPS;

    /** Output rows per workgroup of {@link #matrixVectorQ4_KSimdgroupPair}. */
    public static final int PAIR_GROUP_ROWS = 2 * SIMDGROUPS;

    /** Output rows per workgroup of {@link #fusedFFNGateUpSiLUQ4_KSimdgroupPair}. */
    public static final int PAIR_GATE_UP_GROUP_ROWS = SIMDGROUPS;

    // @formatter:off
    /**
     * {@link #blockDot} with the activations as they are: each run of eight weights is summed in
     * two parts, the even weights in the low bits of their nibble's place and the odd ones 256
     * times too large, and the powers of two are divided out of the sums. {@code halves} is where
     * the lane's pair of header bytes starts, {@code qa} its nibbles.
     */
    // @formatter:on
    private static float blockDotHalves(
            ByteArray w,
            int base,
            int halves,
            int qa,
            float a0,
            float a1,
            float a2,
            float a3,
            float a4,
            float a5,
            float a6,
            float a7,
            float b0,
            float b1,
            float b2,
            float b3,
            float b4,
            float b5,
            float b6,
            float b7,
            float c0,
            float c1,
            float c2,
            float c3,
            float c4,
            float c5,
            float c6,
            float c7,
            float d0,
            float d1,
            float d2,
            float d3,
            float d4,
            float d5,
            float d6,
            float d7,
            float sa,
            float sb,
            float sc,
            float sd) {
        float dd = w.getHalfFloat(base).getFloat32();
        float dmin = w.getHalfFloat(base + 2).getFloat32();
        int a = w.getHalfFloat(halves).getHalfFloatValue() & 0xFFFF;
        int b = w.getHalfFloat(halves + 4).getHalfFloatValue() & 0xFFFF;
        int c = w.getHalfFloat(halves + 8).getHalfFloatValue() & 0xFFFF;
        int w0 = w.getInt(qa);
        int w1 = w.getInt(qa + 4);
        int w2 = w.getInt(qa + 64);
        int w3 = w.getInt(qa + 68);
        int q0 = w0 & 0xFFFF;
        int q1 = w0 >>> 16;
        int q2 = w1 & 0xFFFF;
        int q3 = w1 >>> 16;
        int r0 = w2 & 0xFFFF;
        int r1 = w2 >>> 16;
        int r2 = w3 & 0xFFFF;
        int r3 = w3 >>> 16;
        float ae = a0 * (q0 & 0xF) + a2 * (q1 & 0xF) + a4 * (q2 & 0xF) + a6 * (q3 & 0xF);
        float ao = a1 * (q0 & 0xF00) + a3 * (q1 & 0xF00) + a5 * (q2 & 0xF00) + a7 * (q3 & 0xF00);
        float be = b0 * (q0 & 0xF0) + b2 * (q1 & 0xF0) + b4 * (q2 & 0xF0) + b6 * (q3 & 0xF0);
        float bo =
                b1 * (q0 & 0xF000) + b3 * (q1 & 0xF000) + b5 * (q2 & 0xF000) + b7 * (q3 & 0xF000);
        float ce = c0 * (r0 & 0xF) + c2 * (r1 & 0xF) + c4 * (r2 & 0xF) + c6 * (r3 & 0xF);
        float co = c1 * (r0 & 0xF00) + c3 * (r1 & 0xF00) + c5 * (r2 & 0xF00) + c7 * (r3 & 0xF00);
        float de = d0 * (r0 & 0xF0) + d2 * (r1 & 0xF0) + d4 * (r2 & 0xF0) + d6 * (r3 & 0xF0);
        float dodd =
                d1 * (r0 & 0xF000) + d3 * (r1 & 0xF000) + d5 * (r2 & 0xF000) + d7 * (r3 & 0xF000);
        int s0 = a & 63;
        int s1 = (a >>> 8) & 63;
        int m0 = b & 63;
        int m1 = (b >>> 8) & 63;
        int s4 = (c & 0xF) | ((a >>> 2) & 48);
        int s5 = ((c >>> 8) & 0xF) | ((a >>> 10) & 48);
        int m4 = ((c >>> 4) & 0xF) | ((b >>> 2) & 48);
        int m5 = ((c >>> 12) & 0xF) | ((b >>> 10) & 48);
        return dd
                        * ((ae + ao * S1) * s0
                                + (be + bo * S1) * s1 * 0.0625f
                                + (ce + co * S1) * s4
                                + (de + dodd * S1) * s5 * 0.0625f)
                - dmin * (m0 * sa + m1 * sb + m4 * sc + m5 * sd);
    }

    /**
     * {@link #matrixVectorQ4_KSimdgroup} with two rows per SIMD group instead of four. On a wide
     * matrix it reads the weights faster: 6656 by 19968 on an M4 Pro, 296 against 351 us. Launch
     * {@link #PAIR_GROUP_ROWS} rows per workgroup of {@code 32 * SIMDGROUPS} threads; {@code d} is
     * even.
     */
    public static void matrixVectorQ4_KSimdgroupPair(
            KernelContext context, FloatArray x, FloatArray out, ByteArray w, int n, int d) {
        int lane = context.localIdx & 31;
        int simdgroup = context.groupIdx * SIMDGROUPS + (context.localIdx >> 5);
        int blocks = n / QK_K;
        int rowBytes = blocks * BLOCK_BYTES;
        int iq = (lane & 7) >> 2;
        int ir = lane & 3;
        int row = 2 * simdgroup;
        if (row < d) {
            int at0 = row * rowBytes;
            int at1 = at0 + rowBytes;
            float sum0 = 0.0f;
            float sum1 = 0.0f;
            for (int ib = lane >> 3; ib < blocks; ib += 4) {
                int xb = ib * QK_K + 64 * iq + 8 * ir;
                Float4 xa0 = x.getFloat4(xb + 0);
                Float4 xa1 = x.getFloat4(xb + 4);
                Float4 xb0 = x.getFloat4(xb + 32);
                Float4 xb1 = x.getFloat4(xb + 36);
                Float4 xc0 = x.getFloat4(xb + 128);
                Float4 xc1 = x.getFloat4(xb + 132);
                Float4 xd0 = x.getFloat4(xb + 160);
                Float4 xd1 = x.getFloat4(xb + 164);
                float a0 = xa0.getX();
                float a1 = xa0.getY();
                float a2 = xa0.getZ();
                float a3 = xa0.getW();
                float a4 = xa1.getX();
                float a5 = xa1.getY();
                float a6 = xa1.getZ();
                float a7 = xa1.getW();
                float b0 = xb0.getX();
                float b1 = xb0.getY();
                float b2 = xb0.getZ();
                float b3 = xb0.getW();
                float b4 = xb1.getX();
                float b5 = xb1.getY();
                float b6 = xb1.getZ();
                float b7 = xb1.getW();
                float c0 = xc0.getX();
                float c1 = xc0.getY();
                float c2 = xc0.getZ();
                float c3 = xc0.getW();
                float c4 = xc1.getX();
                float c5 = xc1.getY();
                float c6 = xc1.getZ();
                float c7 = xc1.getW();
                float d0 = xd0.getX();
                float d1 = xd0.getY();
                float d2 = xd0.getZ();
                float d3 = xd0.getW();
                float d4 = xd1.getX();
                float d5 = xd1.getY();
                float d6 = xd1.getZ();
                float d7 = xd1.getW();
                float sa = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
                float sb = b0 + b1 + b2 + b3 + b4 + b5 + b6 + b7;
                float sc = c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7;
                float sd = d0 + d1 + d2 + d3 + d4 + d5 + d6 + d7;
                sum0 +=
                        blockDotHalves(
                                w,
                                at0 + ib * BLOCK_BYTES,
                                at0 + ib * BLOCK_BYTES + SCALES_OFFSET + 2 * iq,
                                at0 + ib * BLOCK_BYTES + QS_OFFSET + 32 * iq + 8 * ir,
                                a0,
                                a1,
                                a2,
                                a3,
                                a4,
                                a5,
                                a6,
                                a7,
                                b0,
                                b1,
                                b2,
                                b3,
                                b4,
                                b5,
                                b6,
                                b7,
                                c0,
                                c1,
                                c2,
                                c3,
                                c4,
                                c5,
                                c6,
                                c7,
                                d0,
                                d1,
                                d2,
                                d3,
                                d4,
                                d5,
                                d6,
                                d7,
                                sa,
                                sb,
                                sc,
                                sd);
                sum1 +=
                        blockDotHalves(
                                w,
                                at1 + ib * BLOCK_BYTES,
                                at1 + ib * BLOCK_BYTES + SCALES_OFFSET + 2 * iq,
                                at1 + ib * BLOCK_BYTES + QS_OFFSET + 32 * iq + 8 * ir,
                                a0,
                                a1,
                                a2,
                                a3,
                                a4,
                                a5,
                                a6,
                                a7,
                                b0,
                                b1,
                                b2,
                                b3,
                                b4,
                                b5,
                                b6,
                                b7,
                                c0,
                                c1,
                                c2,
                                c3,
                                c4,
                                c5,
                                c6,
                                c7,
                                d0,
                                d1,
                                d2,
                                d3,
                                d4,
                                d5,
                                d6,
                                d7,
                                sa,
                                sb,
                                sc,
                                sd);
            }
            sum0 = simdSum(context, sum0);
            sum1 = simdSum(context, sum1);
            if (lane == 0) {
                out.set(row, sum0);
                out.set(row + 1, sum1);
            }
        }
    }

    /**
     * {@code hb[row] = SiLU(w1[row]·x) * (w3[row]·x)}, one row of each matrix per SIMD group: the
     * two rows of {@link #matrixVectorQ4_KSimdgroupPair} come one from the gate, one from the up
     * projection. Launch {@link #PAIR_GATE_UP_GROUP_ROWS} rows per workgroup of {@code 32 *
     * SIMDGROUPS} threads.
     */
    public static void fusedFFNGateUpSiLUQ4_KSimdgroupPair(
            KernelContext context,
            FloatArray x,
            FloatArray hb,
            ByteArray w1,
            ByteArray w3,
            int n,
            int d) {
        int lane = context.localIdx & 31;
        int simdgroup = context.groupIdx * SIMDGROUPS + (context.localIdx >> 5);
        int blocks = n / QK_K;
        int rowBytes = blocks * BLOCK_BYTES;
        int iq = (lane & 7) >> 2;
        int ir = lane & 3;
        int row = simdgroup;
        if (row < d) {
            int at = row * rowBytes;
            float gate = 0.0f;
            float up = 0.0f;
            for (int ib = lane >> 3; ib < blocks; ib += 4) {
                int xb = ib * QK_K + 64 * iq + 8 * ir;
                Float4 xa0 = x.getFloat4(xb + 0);
                Float4 xa1 = x.getFloat4(xb + 4);
                Float4 xb0 = x.getFloat4(xb + 32);
                Float4 xb1 = x.getFloat4(xb + 36);
                Float4 xc0 = x.getFloat4(xb + 128);
                Float4 xc1 = x.getFloat4(xb + 132);
                Float4 xd0 = x.getFloat4(xb + 160);
                Float4 xd1 = x.getFloat4(xb + 164);
                float a0 = xa0.getX();
                float a1 = xa0.getY();
                float a2 = xa0.getZ();
                float a3 = xa0.getW();
                float a4 = xa1.getX();
                float a5 = xa1.getY();
                float a6 = xa1.getZ();
                float a7 = xa1.getW();
                float b0 = xb0.getX();
                float b1 = xb0.getY();
                float b2 = xb0.getZ();
                float b3 = xb0.getW();
                float b4 = xb1.getX();
                float b5 = xb1.getY();
                float b6 = xb1.getZ();
                float b7 = xb1.getW();
                float c0 = xc0.getX();
                float c1 = xc0.getY();
                float c2 = xc0.getZ();
                float c3 = xc0.getW();
                float c4 = xc1.getX();
                float c5 = xc1.getY();
                float c6 = xc1.getZ();
                float c7 = xc1.getW();
                float d0 = xd0.getX();
                float d1 = xd0.getY();
                float d2 = xd0.getZ();
                float d3 = xd0.getW();
                float d4 = xd1.getX();
                float d5 = xd1.getY();
                float d6 = xd1.getZ();
                float d7 = xd1.getW();
                float sa = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
                float sb = b0 + b1 + b2 + b3 + b4 + b5 + b6 + b7;
                float sc = c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7;
                float sd = d0 + d1 + d2 + d3 + d4 + d5 + d6 + d7;
                gate +=
                        blockDotHalves(
                                w1,
                                at + ib * BLOCK_BYTES,
                                at + ib * BLOCK_BYTES + SCALES_OFFSET + 2 * iq,
                                at + ib * BLOCK_BYTES + QS_OFFSET + 32 * iq + 8 * ir,
                                a0,
                                a1,
                                a2,
                                a3,
                                a4,
                                a5,
                                a6,
                                a7,
                                b0,
                                b1,
                                b2,
                                b3,
                                b4,
                                b5,
                                b6,
                                b7,
                                c0,
                                c1,
                                c2,
                                c3,
                                c4,
                                c5,
                                c6,
                                c7,
                                d0,
                                d1,
                                d2,
                                d3,
                                d4,
                                d5,
                                d6,
                                d7,
                                sa,
                                sb,
                                sc,
                                sd);
                up +=
                        blockDotHalves(
                                w3,
                                at + ib * BLOCK_BYTES,
                                at + ib * BLOCK_BYTES + SCALES_OFFSET + 2 * iq,
                                at + ib * BLOCK_BYTES + QS_OFFSET + 32 * iq + 8 * ir,
                                a0,
                                a1,
                                a2,
                                a3,
                                a4,
                                a5,
                                a6,
                                a7,
                                b0,
                                b1,
                                b2,
                                b3,
                                b4,
                                b5,
                                b6,
                                b7,
                                c0,
                                c1,
                                c2,
                                c3,
                                c4,
                                c5,
                                c6,
                                c7,
                                d0,
                                d1,
                                d2,
                                d3,
                                d4,
                                d5,
                                d6,
                                d7,
                                sa,
                                sb,
                                sc,
                                sd);
            }
            gate = simdSum(context, gate);
            up = simdSum(context, up);
            if (lane == 0) {
                storeSwiGlu(hb, row, d, gate, up);
            }
        }
    }

    /**
     * {@code output[row] = w[row]·x}, one SIMD group per four rows (Metal).
     *
     * <p>Eight lanes cover a super-block, so a SIMD group walks four at a time. Each lane reads 32
     * weights of a super-block as four 32-bit words and the scales as three, instead of a byte per
     * weight. Example: lane 13 takes super-blocks 1, 5, 9, ... and, in each, weights 8..15 of
     * sub-blocks 2, 3, 6 and 7. A nibble is masked in place, not shifted down: the activation it
     * multiplies was divided by 256, 65536 or 2^24 instead (exact, powers of two). Launch {@link
     * #SIMDGROUP_GROUP_ROWS} rows per workgroup of {@code 32 * SIMDGROUPS} threads.
     */
    public static void matrixVectorQ4_KSimdgroup(
            KernelContext context, FloatArray x, FloatArray out, ByteArray w, int n, int d) {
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
                            blockDot(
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
            store(out, row0, d, sum0, false);
            store(out, row0 + 1, d, sum1, false);
            store(out, row0 + 2, d, sum2, false);
            store(out, row0 + 3, d, sum3, false);
        }
    }

    /**
     * {@link #matrixVectorQ4_KSimdgroup} of an RMS norm's output with the norm's finalize and scale
     * folded into the store: {@code x} holds {@code weight ⊙ x} without the scale, and lane 0 adds
     * the norm's partial sums of squares ({@code partials} from index 1) as the finalize kernel
     * does and multiplies each row's sum by the scale. Example: LFM2-8B-A1B {@code
     * shortconv.in_proj}, 6144 rows over the 2048-wide residual stream.
     */
    public static void matrixVectorQ4_KSimdgroupRmsScale(
            KernelContext context,
            FloatArray x,
            FloatArray partials,
            FloatArray out,
            ByteArray w,
            int n,
            int d,
            float eps) {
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
                            blockDot(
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
            float ss = 0.0f;
            for (int i = 1; i < partials.getSize(); i++) {
                ss += partials.get(i);
            }
            ss /= n;
            ss += eps;
            ss = 1.0f / TornadoMath.sqrt(ss);
            store(out, row0, d, ss * sum0, false);
            store(out, row0 + 1, d, ss * sum1, false);
            store(out, row0 + 2, d, ss * sum2, false);
            store(out, row0 + 3, d, ss * sum3, false);
        }
    }

    /** {@code hb[row] += w[row]·x}; see {@link #matrixVectorQ4_KSimdgroup}. */
    public static void matrixVectorWithResidualQ4_KSimdgroup(
            KernelContext context, FloatArray x, FloatArray hb, ByteArray w, int n, int d) {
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
                            blockDot(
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
            store(hb, row0, d, sum0, true);
            store(hb, row0 + 1, d, sum1, true);
            store(hb, row0 + 2, d, sum2, true);
            store(hb, row0 + 3, d, sum3, true);
        }
    }

    /** Rows per workgroup of {@link #matrixVectorQ4_KWarp}: one warp each. */
    public static final int WARP_GROUP_ROWS = 4;

    /**
     * {@code output[row] = w[row]·x}: {@link #matrixVectorQ4_KSimdgroup} with one row per warp
     * instead of four (CUDA), so four times the warps, for a narrow projection whose four-row grid
     * leaves most of the device idle. Example: LFM2-8B-A1B's 512-row key and value projections, 128
     * warps in the four-row form. The same lane work per row. Launch {@link #WARP_GROUP_ROWS} rows
     * per workgroup of {@code 32 * WARP_GROUP_ROWS} threads.
     */
    public static void matrixVectorQ4_KWarp(
            KernelContext context, FloatArray x, FloatArray out, ByteArray w, int n, int d) {
        int lane = context.localIdx & 31;
        int row = context.groupIdx * WARP_GROUP_ROWS + (context.localIdx >> 5);
        if (row >= d) {
            return;
        }
        int blocks = n / QK_K;
        int rowBytes = blocks * BLOCK_BYTES;
        int ix = lane >> 3;
        int iq = (lane & 7) >> 2;
        int ir = lane & 3;
        int shift = 16 * iq;
        float sum = 0.0f;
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
            sum +=
                    blockDot(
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
        }
        sum = simdSum(context, sum);
        if (lane == 0) {
            store(out, row, d, sum, false);
        }
    }

    /** {@code hb[row] += w[row]·x}; see {@link #matrixVectorQ4_KWarp}. */
    public static void matrixVectorWithResidualQ4_KWarp(
            KernelContext context, FloatArray x, FloatArray hb, ByteArray w, int n, int d) {
        int lane = context.localIdx & 31;
        int row = context.groupIdx * WARP_GROUP_ROWS + (context.localIdx >> 5);
        if (row >= d) {
            return;
        }
        int blocks = n / QK_K;
        int rowBytes = blocks * BLOCK_BYTES;
        int ix = lane >> 3;
        int iq = (lane & 7) >> 2;
        int ir = lane & 3;
        int shift = 16 * iq;
        float sum = 0.0f;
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
            sum +=
                    blockDot(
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
        }
        sum = simdSum(context, sum);
        if (lane == 0) {
            store(hb, row, d, sum, true);
        }
    }

    /**
     * {@code hb[s·H + r] = silu(gate_e[r]·x) · (up_e[r]·x)} for every selected slot {@code s} and
     * expert row {@code r}, {@code e = selected[s]}, over stacked {@code [experts·H, n]} gate and
     * up tensors: {@link #matrixVectorQ4_KSimdgroup}'s scheme, with each super-block's activation
     * loaded once for both tensors. {@code H} is a multiple of four, so a SIMD group's four rows
     * belong to one slot. Example: LFM2-8B-A1B, 4 slots × 1792 rows over {@code n = 2048}. Launch
     * {@link #SIMDGROUP_GROUP_ROWS} rows per workgroup of {@code 32 * SIMDGROUPS} threads.
     */
    public static void expertGateUpSiLUQ4_KSimdgroup(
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
        int row0 = (context.groupIdx * SIMDGROUPS + (context.localIdx >> 5)) * SIMDGROUP_ROWS;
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
        int shift = 16 * iq;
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
                int at = (wrow0 + r) * rowBytes + ib * BLOCK_BYTES;
                float pg =
                        blockDot(
                                gate,
                                at,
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
                float pu =
                        blockDot(
                                up,
                                at,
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
                    g0 += pg;
                    u0 += pu;
                } else if (r == 1) {
                    g1 += pg;
                    u1 += pu;
                } else if (r == 2) {
                    g2 += pg;
                    u2 += pu;
                } else {
                    g3 += pg;
                    u3 += pu;
                }
            }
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
            store(hb, row0, rows, g0 / (1.0f + TornadoMath.exp(-g0)) * u0, false);
            store(hb, row0 + 1, rows, g1 / (1.0f + TornadoMath.exp(-g1)) * u1, false);
            store(hb, row0 + 2, rows, g2 / (1.0f + TornadoMath.exp(-g2)) * u2, false);
            store(hb, row0 + 3, rows, g3 / (1.0f + TornadoMath.exp(-g3)) * u3, false);
        }
    }

    /**
     * {@link #expertGateUpSiLUQ4_KSimdgroup} that also selects the experts from the router logits,
     * one dispatch fewer: every SIMD group runs {@code Lfm2Kernels.selectExpertSimdgroup} up to its
     * slot, and the first writes {@code selected} and {@code weights} for the down projection.
     * Example: LFM2-8B-A1B, 32 experts, 4 slots × 1792 rows. Launch as {@code
     * expertGateUpSiLUQ4_KSimdgroup}; {@code experts <= 64}.
     */
    public static void expertGateUpSiLUQ4_KSimdgroupSelect(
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
        int row0 = (context.groupIdx * SIMDGROUPS + (context.localIdx >> 5)) * SIMDGROUP_ROWS;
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
        int shift = 16 * iq;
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
                int at = (wrow0 + r) * rowBytes + ib * BLOCK_BYTES;
                float pg =
                        blockDot(
                                gate,
                                at,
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
                float pu =
                        blockDot(
                                up,
                                at,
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
                    g0 += pg;
                    u0 += pu;
                } else if (r == 1) {
                    g1 += pg;
                    u1 += pu;
                } else if (r == 2) {
                    g2 += pg;
                    u2 += pu;
                } else {
                    g3 += pg;
                    u3 += pu;
                }
            }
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
            store(hb, row0, rows, g0 / (1.0f + TornadoMath.exp(-g0)) * u0, false);
            store(hb, row0 + 1, rows, g1 / (1.0f + TornadoMath.exp(-g1)) * u1, false);
            store(hb, row0 + 2, rows, g2 / (1.0f + TornadoMath.exp(-g2)) * u2, false);
            store(hb, row0 + 3, rows, g3 / (1.0f + TornadoMath.exp(-g3)) * u3, false);
        }
    }

    /** Expert slots a workgroup of {@link #expertDownResidualQ4_KWarpPerSlot} can hold. */
    public static final int MAX_SLOTS = 8;

    /**
     * {@code out[r] += Σ_s weights[s] · (down_e[r] · x[s·H ..])}, {@code e = selected[s]}, over a
     * stacked {@code [experts·d, H]} down tensor, in {@link #matrixVectorQ4_KSimdgroup}'s scheme: a
     * workgroup of {@code used} SIMD groups for {@link #SIMDGROUP_ROWS} rows, SIMD group {@code s}
     * taking slot {@code s}, and the weighted slots added in selection order. Example: LFM2-8B-A1B,
     * 512 workgroups of 4 SIMD groups, 2048 rows over {@code H = 1792}. Launch {@code d /
     * SIMDGROUP_ROWS} workgroups of {@code 32 * used} threads, {@code used <= MAX_SLOTS}.
     */
    public static void expertDownResidualQ4_KWarpPerSlot(
            KernelContext context,
            FloatArray x,
            FloatArray out,
            ByteArray down,
            IntArray selected,
            FloatArray weights,
            int d,
            int expertHidden,
            int used) {
        float[] partial = context.allocateFloatLocalArray(MAX_SLOTS * SIMDGROUP_ROWS);
        int lane = context.localIdx & 31;
        int slot = context.localIdx >> 5;
        int row0 = context.groupIdx * SIMDGROUP_ROWS;
        int blocks = expertHidden / QK_K;
        int rowBytes = blocks * BLOCK_BYTES;
        int ix = lane >> 3;
        int iq = (lane & 7) >> 2;
        int ir = lane & 3;
        int shift = 16 * iq;
        // Rows of fewer than four blocks leave lane groups without a block; those take other rows
        // of the four instead: group ix takes block ix % spread on, rows ix / spread on, every
        // (4 / spread)-th.
        int spread = blocks >= 4 ? 4 : (blocks >= 2 ? 2 : 1);
        int firstBlock = ix % spread;
        int firstRow = ix / spread;
        int rowStep = 4 / spread;
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        float sum2 = 0.0f;
        float sum3 = 0.0f;
        {
            int s = slot;
            int wrow0 = selected.get(s) * d + row0;
            int xo = s * expertHidden;
            float weight = weights.get(s);
            float p0 = 0.0f;
            float p1 = 0.0f;
            float p2 = 0.0f;
            float p3 = 0.0f;
            for (int ib = firstBlock; ib < blocks; ib += spread) {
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
                for (int r = firstRow; r < SIMDGROUP_ROWS; r += rowStep) {
                    if (row0 + r < d) {
                        float part =
                                blockDot(
                                        down,
                                        (wrow0 + r) * rowBytes + ib * BLOCK_BYTES,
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
                            p0 += part;
                        } else if (r == 1) {
                            p1 += part;
                        } else if (r == 2) {
                            p2 += part;
                        } else {
                            p3 += part;
                        }
                    }
                }
            }
            sum0 += weight * p0;
            sum1 += weight * p1;
            sum2 += weight * p2;
            sum3 += weight * p3;
        }
        sum0 = simdSum(context, sum0);
        sum1 = simdSum(context, sum1);
        sum2 = simdSum(context, sum2);
        sum3 = simdSum(context, sum3);
        if (lane == 0) {
            partial[slot * SIMDGROUP_ROWS] = sum0;
            partial[slot * SIMDGROUP_ROWS + 1] = sum1;
            partial[slot * SIMDGROUP_ROWS + 2] = sum2;
            partial[slot * SIMDGROUP_ROWS + 3] = sum3;
        }
        context.localBarrier();
        int t = context.localIdx;
        if (t < SIMDGROUP_ROWS && row0 + t < d) {
            float total = 0.0f;
            for (int i = 0; i < used; i++) {
                total += partial[i * SIMDGROUP_ROWS + t];
            }
            out.set(row0 + t, out.get(row0 + t) + total);
        }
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

    /** Writes, or adds to, {@code out[row]} where the row exists. */
    private static void store(FloatArray out, int row, int d, float v, boolean residual) {
        if (row < d) {
            out.set(row, residual ? out.get(row) + v : v);
        }
    }
}

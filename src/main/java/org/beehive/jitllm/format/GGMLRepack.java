/*
 * Copyright (c) 2024-2026, APT Group, Department of Computer Science,
 * The University of Manchester.
 *
 * Portions of this file are derived from Llama3.java
 * (https://github.com/mukel/llama3.java),
 * Copyright (c) 2024 Alfonso² Peterssen and Copyright (c) 2024 Andrej Karpathy.
 * Used under the MIT License; see the LICENSE file.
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
package org.beehive.jitllm.format;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;

/**
 * Rewrites the GGUF block types nothing here executes into ones that run, without changing a
 * single weight value.
 *
 * <ul>
 *   <li>{@code IQ4_NL} becomes {@code Q8_0} (except in qwen4exp, which reads IQ4_NL): both hold 32 values under one FP16 scale, and every
 *       IQ4_NL code is a table value in {@code -127..113}, so the Q8_0 block keeps the scale and
 *       stores the table value as its int8.
 *   <li>{@code Q3_K} becomes {@code Q6_K}: both hold 256 values under one FP16 scale with an int8
 *       scale per 16 values; a Q3_K value {@code (sc - 32) * q} with {@code sc} six bits and {@code
 *       q} in {@code -4..3} keeps {@code sc - 32} as the Q6_K scale and {@code q + 32} as the code.
 *   <li>{@code IQ3_S} becomes {@code Q6_K}: its values are {@code (1 + 2 s) * g} with {@code s}
 *       four bits per 32 values and {@code g} a signed grid value in {@code -15..15}, so {@code 1 +
 *       2 s} is the Q6_K scale of both halves of each 32 and {@code g + 32} the code.
 * </ul>
 *
 * <p>Mixed-precision files (llama.cpp's "UD" and imatrix K-quant mixes) carry a few such tensors
 * among K-quants. They are larger after the rewrite (IQ4_NL 4.5 to 8.5 bits, the 3-bit types to
 * 6.5 bits), which is a small cost for a handful of tensors.
 */
public final class GGMLRepack {

    private GGMLRepack() {}

    /** The type a tensor stored as {@code fileType} is loaded as. */
    public static GGMLType loadedType(GGMLType fileType) {
        return loadedType(fileType, null);
    }

    /**
     * The type a tensor stored as {@code fileType} is loaded as in a model of {@code architecture}.
     * qwen4exp reads IQ4_NL itself, including a host-resident table too large to widen to Q8_0.
     */
    public static GGMLType loadedType(GGMLType fileType, String architecture) {
        return switch (fileType) {
            case IQ4_NL -> "qwen4exp".equals(architecture) ? GGMLType.IQ4_NL : GGMLType.Q8_0;
            case Q3_K, IQ3_S -> GGMLType.Q6_K;
            default -> fileType;
        };
    }

    /** Whether a tensor stored as {@code fileType} is rewritten at load. */
    public static boolean repacked(GGMLType fileType) {
        return loadedType(fileType) != fileType;
    }

    /**
     * Rewrites {@code elements} values of {@code fileType} at {@code in} into {@link
     * #loadedType}'s layout at {@code out}, which must hold {@code byteSize(loadedType, elements)}
     * bytes.
     */
    public static void repack(GGMLType fileType, MemorySegment in, MemorySegment out, long elements) {
        switch (fileType) {
            case IQ4_NL -> iq4nlToQ8_0(in, out, elements / 32);
            case Q3_K -> q3kToQ6k(in, out, elements / 256);
            case IQ3_S -> iq3sToQ6k(in, out, elements / 256);
            default -> throw new IllegalArgumentException(fileType + " is not rewritten at load");
        }
    }

    /** Bytes of {@code elements} values of {@code type}. */
    public static long byteSize(GGMLType type, long elements) {
        return elements / type.getBlockSize() * type.getTypeSize();
    }

    static final int[] KVALUES_IQ4NL = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };

    private static final ValueLayout.OfShort SHORT = ValueLayout.JAVA_SHORT_UNALIGNED;

    private static int u8(MemorySegment s, long at) {
        return Byte.toUnsignedInt(s.get(ValueLayout.JAVA_BYTE, at));
    }

    private static void iq4nlToQ8_0(MemorySegment in, MemorySegment out, long blocks) {
        for (long b = 0; b < blocks; b++) {
            long src = b * 18;
            long dst = b * 34;
            out.set(SHORT, dst, in.get(SHORT, src));
            for (int j = 0; j < 16; j++) {
                int q = u8(in, src + 2 + j);
                out.set(ValueLayout.JAVA_BYTE, dst + 2 + j, (byte) KVALUES_IQ4NL[q & 15]);
                out.set(ValueLayout.JAVA_BYTE, dst + 2 + 16 + j, (byte) KVALUES_IQ4NL[q >>> 4]);
            }
        }
    }

    // Q6_K block (210 bytes): ql[128], qh[64], int8 scales[16], FP16 d. Value e of 256 is
    // d * scales[e / 16] * (code - 32); its code's low nibble is in ql and high two bits in qh.
    private static void putQ6k(MemorySegment out, long dst, int e, int code) {
        int h = e / 128;
        int g = (e % 128) / 32;
        int pos = e % 32;
        long ql = dst + h * 64 + (g & 1) * 32 + pos;
        int lo = code & 15;
        int old = u8(out, ql);
        out.set(ValueLayout.JAVA_BYTE, ql, (byte) (g < 2 ? (old & 0xF0) | lo : (old & 0x0F) | (lo << 4)));
        long qh = dst + 128 + h * 32 + pos;
        out.set(ValueLayout.JAVA_BYTE, qh, (byte) (u8(out, qh) | ((code >>> 4) << (2 * g))));
    }

    private static void clearQ6k(MemorySegment out, long dst) {
        out.asSlice(dst, 192).fill((byte) 0);
    }

    // Q3_K block (110 bytes): hmask[32], qs[64], packed 6-bit scales[12], FP16 d.
    private static void q3kToQ6k(MemorySegment in, MemorySegment out, long blocks) {
        int[] sc = new int[16];
        for (long b = 0; b < blocks; b++) {
            long src = b * 110;
            long dst = b * 210;
            clearQ6k(out, dst);
            for (int i = 0; i < 16; i++) {
                int low = i < 8 ? u8(in, src + 96 + i) & 15 : u8(in, src + 96 + i - 8) >>> 4;
                int high = (u8(in, src + 96 + 8 + (i % 4)) >>> (2 * (i / 4))) & 3;
                sc[i] = (low | (high << 4)) - 32;
                out.set(ValueLayout.JAVA_BYTE, dst + 192 + i, (byte) sc[i]);
            }
            out.set(SHORT, dst + 208, in.get(SHORT, src + 108));
            for (int e = 0; e < 256; e++) {
                int half = e / 128;
                int j = (e % 128) / 32;
                int l = e % 32;
                int q = (u8(in, src + 32 + half * 32 + l) >>> (2 * j)) & 3;
                boolean high = (u8(in, src + l) & (1 << (half * 4 + j))) != 0;
                putQ6k(out, dst, e, q - (high ? 0 : 4) + 32);
            }
        }
    }

    // IQ3_S block (110 bytes): FP16 d, qs[64], qh[8], signs[32], scales[4].
    private static void iq3sToQ6k(MemorySegment in, MemorySegment out, long blocks) {
        for (long b = 0; b < blocks; b++) {
            long src = b * 110;
            long dst = b * 210;
            clearQ6k(out, dst);
            out.set(SHORT, dst + 208, in.get(SHORT, src));
            for (int ib = 0; ib < 8; ib++) {
                int s = u8(in, src + 106 + ib / 2);
                int scale = 1 + 2 * ((ib & 1) == 0 ? s & 15 : s >>> 4);
                out.set(ValueLayout.JAVA_BYTE, dst + 192 + 2 * ib, (byte) scale);
                out.set(ValueLayout.JAVA_BYTE, dst + 192 + 2 * ib + 1, (byte) scale);
                int qh = u8(in, src + 66 + ib);
                for (int l = 0; l < 4; l++) {
                    int signs = u8(in, src + 74 + ib * 4 + l);
                    int g1 = IQ3S_GRID[u8(in, src + 2 + ib * 8 + 2 * l) | ((qh << (8 - 2 * l)) & 256)];
                    int g2 = IQ3S_GRID[u8(in, src + 2 + ib * 8 + 2 * l + 1) | ((qh << (7 - 2 * l)) & 256)];
                    for (int j = 0; j < 4; j++) {
                        int v1 = (g1 >>> (8 * j)) & 0xFF;
                        int v2 = (g2 >>> (8 * j)) & 0xFF;
                        int e = ib * 32 + l * 8 + j;
                        putQ6k(out, dst, e, ((signs & (1 << j)) != 0 ? -v1 : v1) + 32);
                        putQ6k(out, dst, e + 4, ((signs & (1 << (j + 4))) != 0 ? -v2 : v2) + 32);
                    }
                }
            }
        }
    }

    /** ggml's {@code iq3s_grid}: four grid values in {@code 1..15}, one per byte, low byte first. */
    static final int[] IQ3S_GRID = {
        0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301,
        0x01010303, 0x01010305, 0x01010309, 0x0101030d, 0x01010501, 0x01010503,
        0x0101050b, 0x01010707, 0x01010901, 0x01010905, 0x0101090b, 0x0101090f,
        0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
        0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301,
        0x01030303, 0x0103030b, 0x01030501, 0x01030507, 0x0103050f, 0x01030703,
        0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b, 0x01030f05, 0x01050101,
        0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
        0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b,
        0x0105090f, 0x01050b03, 0x01050b07, 0x01050f01, 0x01050f07, 0x01070107,
        0x01070303, 0x0107030b, 0x01070501, 0x01070505, 0x01070703, 0x01070707,
        0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
        0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509,
        0x01090705, 0x01090901, 0x01090907, 0x01090b03, 0x01090f01, 0x010b0105,
        0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d, 0x010b0707, 0x010b0903,
        0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
        0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105,
        0x010f0109, 0x010f0501, 0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01,
        0x010f0b09, 0x03010101, 0x03010103, 0x03010105, 0x03010109, 0x03010301,
        0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
        0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03,
        0x03010f05, 0x03030101, 0x03030103, 0x03030107, 0x0303010d, 0x03030301,
        0x03030309, 0x03030503, 0x03030701, 0x03030707, 0x03030903, 0x03030b01,
        0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
        0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907,
        0x03050b0b, 0x03050d01, 0x03050f05, 0x03070103, 0x03070109, 0x0307010f,
        0x03070301, 0x03070307, 0x03070503, 0x0307050f, 0x03070701, 0x03070709,
        0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
        0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01,
        0x03090b09, 0x030b0103, 0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701,
        0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509, 0x030d050f, 0x030d0909,
        0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
        0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103,
        0x05010107, 0x0501010b, 0x0501010f, 0x05010301, 0x05010305, 0x05010309,
        0x0501030d, 0x05010503, 0x05010507, 0x0501050f, 0x05010701, 0x05010705,
        0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
        0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301,
        0x05030307, 0x0503030f, 0x05030505, 0x0503050b, 0x05030703, 0x05030709,
        0x05030905, 0x05030b03, 0x05050103, 0x05050109, 0x0505010f, 0x05050503,
        0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
        0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303,
        0x05070505, 0x05070509, 0x05070703, 0x05070707, 0x05070905, 0x05070b01,
        0x05070d0d, 0x05090103, 0x0509010f, 0x05090501, 0x05090507, 0x05090705,
        0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
        0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101,
        0x050d0105, 0x050d010f, 0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b,
        0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907, 0x050f0b01, 0x07010105,
        0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
        0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03,
        0x07010d07, 0x07010f03, 0x07030103, 0x07030107, 0x0703010b, 0x07030309,
        0x07030503, 0x07030507, 0x07030901, 0x07030d01, 0x07030f05, 0x07030f0d,
        0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
        0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f,
        0x07070701, 0x07070903, 0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07,
        0x07090107, 0x07090303, 0x0709030d, 0x07090505, 0x07090703, 0x07090b05,
        0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
        0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903,
        0x070f0103, 0x070f0107, 0x070f0501, 0x070f0505, 0x070f070b, 0x09010101,
        0x09010109, 0x09010305, 0x09010501, 0x09010509, 0x0901050f, 0x09010705,
        0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
        0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03,
        0x09030b0b, 0x09050103, 0x09050107, 0x09050301, 0x0905030b, 0x09050503,
        0x09050707, 0x09050901, 0x09050b0f, 0x09050d05, 0x09050f01, 0x09070109,
        0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
        0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03,
        0x090b010b, 0x090b010f, 0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709,
        0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701, 0x090f0907, 0x090f0b03,
        0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
        0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107,
        0x0b03010b, 0x0b030305, 0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101,
        0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d, 0x0b050b07, 0x0b070105,
        0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
        0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d,
        0x0b0b0305, 0x0b0b050d, 0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105,
        0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307, 0x0d01030b, 0x0d010703,
        0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
        0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01,
        0x0d070101, 0x0d070309, 0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907,
        0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709, 0x0d0b0d01, 0x0d0d010b,
        0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
        0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05,
        0x0f030105, 0x0f030303, 0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103,
        0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503, 0x0f050701, 0x0f050b03,
        0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
        0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105,
        0x0f0d0703, 0x0f0f0101,
    };
}

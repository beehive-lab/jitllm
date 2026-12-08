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

public enum GGMLType {
    // Floating point types
    F32(Float.BYTES),
    F16(GGMLType.FLOAT16_BYTES),
    Q4_0(GGMLType.FLOAT16_BYTES + 16 * Byte.BYTES, 32),
    Q4_1(2 * GGMLType.FLOAT16_BYTES + 16 * Byte.BYTES, 32),
    UNSUPPORTED_Q4_2(Integer.MAX_VALUE), // support has been removed
    UNSUPPORTED_Q4_3(Integer.MAX_VALUE), // support has been removed
    Q5_0(GGMLType.FLOAT16_BYTES + 4 * Byte.BYTES + 16 * Byte.BYTES, 32),
    Q5_1(Integer.MAX_VALUE),
    Q8_0(GGMLType.FLOAT16_BYTES + 32 * Byte.BYTES, 32),
    Q8_1(32 * Byte.BYTES + 2 * Float.BYTES, 32),
    // k-quantizations
    Q2_K(Integer.MAX_VALUE),
    // Rewritten at load as Q6_K (GGMLRepack).
    Q3_K(GGMLType.QK_K / 8 + GGMLType.QK_K / 4 + 12 + GGMLType.FLOAT16_BYTES, GGMLType.QK_K),
    Q4_K(
            2 * GGMLType.FLOAT16_BYTES + ((GGMLType.QK_K / 16) / 8 * 6) + GGMLType.QK_K / 2,
            GGMLType.QK_K),
    Q5_K(
            2 * GGMLType.FLOAT16_BYTES
                    + ((GGMLType.QK_K / 16) / 8 * 6)
                    + GGMLType.QK_K / 8
                    + GGMLType.QK_K / 2,
            GGMLType.QK_K),
    Q6_K(
            GGMLType.QK_K / 2 + GGMLType.QK_K / 4 + GGMLType.QK_K / 16 + GGMLType.FLOAT16_BYTES,
            GGMLType.QK_K),
    Q8_K(Integer.MAX_VALUE),

    IQ2_XXS(Integer.MAX_VALUE),
    IQ2_XS(Integer.MAX_VALUE),
    IQ3_XXS(Integer.MAX_VALUE),
    IQ1_S(Integer.MAX_VALUE),
    // An FP16 scale, then 32 indices into kvalues_iq4nl as nibbles (low nibbles first).
    // Rewritten at load as Q8_0 (GGMLRepack) except where the architecture reads it itself.
    IQ4_NL(GGMLType.FLOAT16_BYTES + 16 * Byte.BYTES, 32),
    // Rewritten at load as Q6_K (GGMLRepack).
    IQ3_S(
            GGMLType.FLOAT16_BYTES
                    + GGMLType.QK_K / 4
                    + GGMLType.QK_K / 32
                    + GGMLType.QK_K / 8
                    + GGMLType.QK_K / 64,
            GGMLType.QK_K),
    IQ2_S(Integer.MAX_VALUE),
    IQ4_XS(
            GGMLType.FLOAT16_BYTES + Short.BYTES + GGMLType.QK_K / 64 + GGMLType.QK_K / 2,
            GGMLType.QK_K),

    I8(Byte.BYTES),
    I16(Short.BYTES),
    I32(Integer.BYTES),
    I64(Long.BYTES),
    F64(Double.BYTES),
    IQ1_M(Integer.MAX_VALUE),
    BF16(GGMLType.BFLOAT16_BYTES),
    Q4_0_4_4(GGMLType.FLOAT16_BYTES + 16 * Byte.BYTES, 32),
    Q4_0_4_8(GGMLType.FLOAT16_BYTES + 16 * Byte.BYTES, 32),
    Q4_0_8_8(GGMLType.FLOAT16_BYTES + 16 * Byte.BYTES, 32),
    TQ1_0(Integer.MAX_VALUE),
    TQ2_0(Integer.MAX_VALUE),
    UNSUPPORTED_IQ4_NL_4_4(Integer.MAX_VALUE), // support has been removed
    UNSUPPORTED_IQ4_NL_4_8(Integer.MAX_VALUE), // support has been removed
    UNSUPPORTED_IQ4_NL_8_8(Integer.MAX_VALUE), // support has been removed
    // One E8M0 shared exponent, then 32 E2M1 values as nibbles (low nibbles first).
    MXFP4(Byte.BYTES + 16 * Byte.BYTES, 32);

    public static final int BFLOAT16_BYTES = 2;
    public static final int FLOAT16_BYTES = 2;

    private static final GGMLType[] VALUES = values();

    private final int typeSize;

    private final int blockSize;

    public int getTypeSize() {
        return typeSize;
    }

    public int getBlockSize() {
        return blockSize;
    }

    public static GGMLType fromId(int id) {
        return VALUES[id];
    }

    GGMLType(int typeSize) {
        this(typeSize, 1);
    }

    public long byteSizeFor(int numberOfElements) {
        long t = numberOfElements * (long) getTypeSize();
        assert t % getBlockSize() == 0;
        return Math.toIntExact(t / getBlockSize());
    }

    public static final int QK_K = 256; // or 64?

    GGMLType(int typeSize, int blockSize) {
        assert blockSize > 0;
        assert typeSize > 0;
        assert isPowerOf2(blockSize);
        this.typeSize = typeSize;
        this.blockSize = blockSize;
    }

    private static boolean isPowerOf2(int n) {
        return n > 0 && (n & (n - 1)) == 0;
    }
}

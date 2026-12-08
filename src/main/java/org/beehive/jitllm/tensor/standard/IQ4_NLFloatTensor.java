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
package org.beehive.jitllm.tensor.standard;

import java.lang.foreign.MemorySegment;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorSpecies;
import org.beehive.jitllm.format.GGMLType;

/**
 * {@link FloatTensor} quantized in the {@link GGMLType#IQ4_NL} format: 32 values to a block in 18
 * bytes.
 *
 * <pre>
 *   offset 0   d    (fp16)   the block's scale
 *   offset 2   qs   (16 B)   values 0..15 in the low nibbles, 16..31 in the high nibbles
 * </pre>
 *
 * <p>A value is {@code d * KVALUES[q]}, with {@code q} its nibble and {@code KVALUES} ggml's
 * non-linear 4-bit table ({@code kvalues_iq4nl}), the one {@link IQ4_XSFloatTensor} also decodes
 * through. Matches ggml's {@code dequantize_row_iq4_nl}.
 */
public final class IQ4_NLFloatTensor extends FloatTensor {

    private static final int BLOCK_SIZE = GGMLType.IQ4_NL.getBlockSize();
    private static final int TYPE_SIZE = GGMLType.IQ4_NL.getTypeSize();
    private static final int QS_OFFSET = 2;
    private static final int HALF = BLOCK_SIZE / 2;

    final int size;
    final MemorySegment memorySegment;

    public IQ4_NLFloatTensor(int size, MemorySegment memorySegment) {
        this.size = size;
        this.memorySegment = memorySegment;
    }

    /** Element {@code within} (0..31) of the block at {@code blockOffset}, scaled by {@code d}. */
    static float decode(MemorySegment data, long blockOffset, float d, int within) {
        int half = within / HALF;
        int packed = readByte(data, blockOffset + QS_OFFSET + within - half * HALF) & 0xFF;
        return d * IQ4_XSFloatTensor.KVALUES[(packed >>> (half * 4)) & 0xF];
    }

    /** Element {@code index} of an IQ4_NL tensor too large for int indexing. */
    public static float valueAt(MemorySegment data, long index) {
        long blockOffset = (index / BLOCK_SIZE) * TYPE_SIZE;
        float d = Float.float16ToFloat(readShort(data, blockOffset));
        return decode(data, blockOffset, d, (int) (index % BLOCK_SIZE));
    }

    @Override
    public int size() {
        return size;
    }

    @Override
    public void setFloat(int index, float value) {
        throw new UnsupportedOperationException("setFloat");
    }

    @Override
    protected FloatVector getFloatVector(VectorSpecies<Float> species, int index) {
        throw new UnsupportedOperationException("getFloatVector");
    }

    @Override
    public GGMLType type() {
        return GGMLType.IQ4_NL;
    }

    @Override
    public MemorySegment asMemorySegment() {
        return memorySegment;
    }

    @Override
    public float getFloat(int index) {
        assert 0 <= index && index < size;
        return valueAt(memorySegment, index);
    }

    @Override
    public float dot(int thisOffset, FloatTensor that, int thatOffset, int size) {
        float result = 0f;
        int j = 0;
        int alignmentBound = Math.min(size, -thisOffset & (BLOCK_SIZE - 1));
        if (alignmentBound > 0) {
            result += FloatTensor.scalarDot(this, thisOffset, that, thatOffset, alignmentBound);
            j += alignmentBound;
        }
        long blockOffset = (long) (thisOffset + j) / BLOCK_SIZE * TYPE_SIZE;
        for (; j + BLOCK_SIZE <= size; j += BLOCK_SIZE, blockOffset += TYPE_SIZE) {
            float d = Float.float16ToFloat(readShort(memorySegment, blockOffset));
            float block = 0f;
            for (int i = 0; i < BLOCK_SIZE; i++) {
                block +=
                        decode(memorySegment, blockOffset, d, i)
                                * that.getFloat(thatOffset + j + i);
            }
            result += block;
        }
        if (j < size) {
            result += FloatTensor.scalarDot(this, thisOffset + j, that, thatOffset + j, size - j);
        }
        return result;
    }
}

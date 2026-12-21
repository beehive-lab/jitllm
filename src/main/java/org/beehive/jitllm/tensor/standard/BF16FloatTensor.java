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
package org.beehive.jitllm.tensor.standard;

import java.lang.foreign.MemorySegment;
import java.nio.ByteOrder;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.ShortVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;
import org.beehive.jitllm.format.GGMLType;

/**
 * {@link FloatTensor} backed by raw BF16 (bfloat16) data.
 *
 * <p>BF16 stores the upper 16 bits of an IEEE-754 binary32 value (same sign/exponent layout,
 * truncated mantissa), so widening to float32 is a plain left-shift by 16 bits -- no exponent
 * rebiasing is needed, unlike IEEE binary16 (F16).
 */
public final class BF16FloatTensor extends FloatTensor {

    final int size;
    final MemorySegment memorySegment;

    public BF16FloatTensor(int size, MemorySegment memorySegment) {
        this.size = size;
        this.memorySegment = memorySegment;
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
        return GGMLType.BF16;
    }

    @Override
    public MemorySegment asMemorySegment() {
        return null;
    }

    @Override
    public float getFloat(int index) {
        assert 0 <= index && index < size;
        short bits = readShort(memorySegment, index * (long) GGMLType.BFLOAT16_BYTES);
        return Float.intBitsToFloat(((int) bits) << 16);
    }

    @Override
    public float dot(int thisOffset, FloatTensor that, int thatOffset, int size) {
        if (USE_VECTOR_API && that instanceof ArrayFloatTensor array) {
            return vectorDot(this, thisOffset, array, thatOffset, size);
        }
        return FloatTensor.scalarDot(this, thisOffset, that, thatOffset, size);
    }

    /**
     * Widens each BF16 lane to 32 bits and shifts it into the upper half, which is exactly the
     * float32 it stands for, then accumulates with a fused multiply-add. The tail past the last
     * whole vector is scalar.
     */
    private static float vectorDot(
            BF16FloatTensor thiz, int thisOffset, ArrayFloatTensor that, int thatOffset, int size) {
        FloatVector val = FloatVector.zero(F_SPECIES);
        int upperBound = F_SPECIES.loopBound(size);
        for (int i = 0; i < upperBound; i += F_SPECIES.length()) {
            ShortVector bits16 =
                    ShortVector.fromMemorySegment(
                            S_SPECIES_HALF,
                            thiz.memorySegment,
                            (thisOffset + i) * (long) GGMLType.BFLOAT16_BYTES,
                            ByteOrder.LITTLE_ENDIAN);
            FloatVector weights =
                    bits16.castShape(I_SPECIES, 0)
                            .reinterpretAsInts()
                            .lanewise(VectorOperators.LSHL, 16)
                            .reinterpretAsFloats();
            val = that.getFloatVector(F_SPECIES, thatOffset + i).fma(weights, val);
        }
        float result = val.reduceLanes(VectorOperators.ADD);
        for (int i = upperBound; i < size; i++) {
            result += thiz.getFloat(thisOffset + i) * that.getFloat(thatOffset + i);
        }
        return result;
    }
}

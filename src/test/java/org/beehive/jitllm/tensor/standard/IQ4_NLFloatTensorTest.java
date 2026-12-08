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

import static org.junit.Assert.assertEquals;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.beehive.jitllm.runtime.tensor.LongIndexedTensor;
import org.junit.Test;

/**
 * IQ4_NL: 32 values per 18-byte block, an fp16 scale then 16 bytes whose low nibbles are values
 * 0..15 and high nibbles values 16..31, each an index into {@code kvalues_iq4nl}.
 */
public class IQ4_NLFloatTensorTest {

    /** Two blocks: scales 0.5 and -2, nibbles chosen so every table entry appears in each half. */
    private static MemorySegment twoBlocks() {
        MemorySegment data = Arena.ofAuto().allocate(2 * 18);
        short[] scales = {Float.floatToFloat16(0.5f), Float.floatToFloat16(-2f)};
        for (int b = 0; b < 2; b++) {
            long base = b * 18L;
            data.set(ValueLayout.JAVA_SHORT_UNALIGNED, base, scales[b]);
            for (int j = 0; j < 16; j++) {
                int low = (j + b) & 15;
                int high = (15 - j + 3 * b) & 15;
                data.set(ValueLayout.JAVA_BYTE, base + 2 + j, (byte) (low | high << 4));
            }
        }
        return data;
    }

    private static float expected(int index) {
        int b = index / 32;
        int i = index % 32;
        float d = b == 0 ? 0.5f : -2f;
        int nibble = i < 16 ? (i + b) & 15 : (15 - (i - 16) + 3 * b) & 15;
        return d * IQ4_XSFloatTensor.KVALUES[nibble];
    }

    @Test
    public void everyValueDecodesFromItsNibbleAndScale() {
        IQ4_NLFloatTensor tensor = new IQ4_NLFloatTensor(64, twoBlocks());
        for (int i = 0; i < 64; i++) {
            assertEquals("value " + i, expected(i), tensor.getFloat(i), 0f);
        }
    }

    @Test
    public void theLongIndexedDecoderAgreesWithTheHostTensor() {
        MemorySegment data = twoBlocks();
        LongIndexedTensor table = new LongIndexedTensor(data, DataType.IQ4_NL);
        for (int i = 0; i < 64; i++) {
            assertEquals("value " + i, expected(i), table.valueAt(i), 0f);
        }
    }

    @Test
    public void aDotProductMatchesTheDecodedValuesFromAnyBlockAlignedOffset() {
        IQ4_NLFloatTensor tensor = new IQ4_NLFloatTensor(64, twoBlocks());
        float[] other = new float[64];
        for (int i = 0; i < 64; i++) {
            other[i] = (i % 7) - 3;
        }
        ArrayFloatTensor that = new ArrayFloatTensor(other);
        for (int offset : new int[] {0, 32}) {
            for (int size : new int[] {32, 64 - offset}) {
                float want = 0f;
                for (int i = 0; i < size; i++) {
                    want += expected(offset + i) * other[i];
                }
                assertEquals(want, tensor.dot(offset, that, 0, size), 1e-3f);
            }
        }
    }
}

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
package org.beehive.jitllm.backend.tornado.tensor;

import static org.junit.Assert.assertEquals;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import org.junit.Test;
import uk.ac.manchester.tornado.api.types.arrays.TornadoNativeArray;

/** A wrapped array starts after the header, has the segment's values and shares its memory. */
public class NativeArraysTest {

    private static final int VALUE_BYTES = 32;

    private final MemorySegment segment =
            Arena.ofAuto().allocate(NativeArrays.HEADER_BYTES + VALUE_BYTES, 16);
    private final MemorySegment values = segment.asSlice(NativeArrays.HEADER_BYTES);

    private void assertWraps(TornadoNativeArray array, int size) {
        assertEquals(size, array.getSize());
        assertEquals(VALUE_BYTES, array.getNumBytesOfSegment());
        assertEquals(values.address(), array.getSegment().address());
    }

    @Test
    public void bytesShareTheSegment() {
        var array = NativeArrays.bytes(segment);
        assertWraps(array, 32);
        values.set(ValueLayout.JAVA_BYTE, 31, (byte) -7);
        assertEquals(-7, array.get(31));
    }

    @Test
    public void intsShareTheSegment() {
        var array = NativeArrays.ints(segment);
        assertWraps(array, 8);
        values.setAtIndex(ValueLayout.JAVA_INT, 7, 0x12345678);
        assertEquals(0x12345678, array.get(7));
    }

    @Test
    public void floatsShareTheSegment() {
        var array = NativeArrays.floats(segment);
        assertWraps(array, 8);
        values.setAtIndex(ValueLayout.JAVA_FLOAT, 7, 1.5f);
        assertEquals(1.5f, array.get(7), 0f);
    }

    @Test
    public void halfFloatsShareTheSegment() {
        var array = NativeArrays.halfFloats(segment);
        assertWraps(array, 16);
        values.setAtIndex(ValueLayout.JAVA_SHORT, 15, Float.floatToFloat16(1.5f));
        assertEquals(1.5f, array.get(15).getFloat32(), 0f);
    }
}

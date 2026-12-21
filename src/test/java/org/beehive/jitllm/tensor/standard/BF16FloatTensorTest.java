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
import java.util.Random;
import org.junit.Test;

/** BF16 widened to float32 by a shift, element by element and in a dot. */
public class BF16FloatTensorTest {

    private static BF16FloatTensor tensor(float[] values) {
        MemorySegment segment = Arena.ofAuto().allocate(values.length * 2L);
        for (int i = 0; i < values.length; i++) {
            short bits = (short) (Float.floatToRawIntBits(values[i]) >>> 16);
            segment.set(ValueLayout.JAVA_SHORT_UNALIGNED, i * 2L, bits);
        }
        return new BF16FloatTensor(values.length, segment);
    }

    private static float[] truncated(Random random, int n) {
        float[] values = new float[n];
        for (int i = 0; i < n; i++) {
            int bits = Float.floatToRawIntBits((random.nextFloat() - 0.5f) * 4f);
            values[i] = Float.intBitsToFloat(bits & 0xFFFF0000);
        }
        return values;
    }

    @Test
    public void widensEachElementExactly() {
        float[] values = {1f, -2.5f, 0f, -0f, 3.140625f, 65280f, -1.1754944e-38f};
        BF16FloatTensor t = tensor(values);
        for (int i = 0; i < values.length; i++) {
            assertEquals(
                    Float.floatToRawIntBits(values[i]), Float.floatToRawIntBits(t.getFloat(i)));
        }
    }

    @Test
    public void dotMatchesTheScalarDotAtAnyOffsetAndLength() {
        Random random = new Random(5);
        BF16FloatTensor t = tensor(truncated(random, 4099));
        FloatTensor x = ArrayFloatTensor.allocate(4099);
        for (int i = 0; i < x.size(); i++) {
            x.setFloat(i, random.nextFloat() - 0.5f);
        }
        int[][] cases = {{0, 0, 4096}, {3, 1, 4093}, {7, 2, 13}, {0, 0, 3}, {11, 5, 1027}};
        for (int[] c : cases) {
            double exact = 0;
            double magnitude = 0;
            for (int j = 0; j < c[2]; j++) {
                double product = (double) t.getFloat(c[0] + j) * x.getFloat(c[1] + j);
                exact += product;
                magnitude += Math.abs(product);
            }
            assertEquals(exact, t.dot(c[0], x, c[1], c[2]), magnitude * 1e-5 + 1e-7);
        }
    }
}

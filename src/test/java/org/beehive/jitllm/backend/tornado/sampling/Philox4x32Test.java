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
package org.beehive.jitllm.backend.tornado.sampling;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertTrue;

import org.junit.Test;

/** Philox4x32-10 against the Random123 known-answer vectors (also what cuRAND produces). */
public class Philox4x32Test {

    @Test
    public void zeroCounterZeroKey() {
        assertArrayEquals(
                new int[] {0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8},
                Philox4x32.block(0, 0, 0, 0, 0, 0));
    }

    @Test
    public void allOnes() {
        assertArrayEquals(
                new int[] {0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd},
                Philox4x32.block(-1, -1, -1, -1, -1, -1));
    }

    @Test
    public void piDigits() {
        assertArrayEquals(
                new int[] {0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1},
                Philox4x32.block(
                        0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344, 0xa4093822, 0x299f31d0));
    }

    @Test
    public void openUniformNeverReachesEitherEnd() {
        for (int word : new int[] {0, -1, 0xFF, 0xFFFFFF00, 0x80000000}) {
            float u = Philox4x32.openUniform(word);
            assertTrue(u + " for " + Integer.toHexString(word), u > 0f && u < 1f);
            assertTrue(Float.isFinite(Philox4x32.logExponential(word)));
        }
    }
}

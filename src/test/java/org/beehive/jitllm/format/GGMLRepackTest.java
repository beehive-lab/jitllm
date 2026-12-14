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
package org.beehive.jitllm.format;

import static org.junit.Assert.assertEquals;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Random;
import org.beehive.jitllm.tensor.standard.FloatTensor;
import org.beehive.jitllm.tensor.standard.Q6_KFloatTensor;
import org.beehive.jitllm.tensor.standard.Q8_0FloatTensor;
import org.junit.Test;

/** The rewritten blocks hold the values ggml's own decoders produce from the originals. */
public class GGMLRepackTest {

    private static final int BLOCKS = 64;

    @Test
    public void iq4nlKeepsEveryValue() {
        MemorySegment in = random(GGMLType.IQ4_NL, 1);
        float[] want = new float[BLOCKS * 32];
        for (int b = 0; b < BLOCKS; b++) {
            long o = b * 18L;
            float d = half(in, o);
            for (int j = 0; j < 16; j++) {
                int q = u8(in, o + 2 + j);
                want[b * 32 + j] = d * GGMLRepack.KVALUES_IQ4NL[q & 15];
                want[b * 32 + j + 16] = d * GGMLRepack.KVALUES_IQ4NL[q >>> 4];
            }
        }
        check(GGMLType.IQ4_NL, in, want);
    }

    @Test
    public void q3kKeepsEveryValue() {
        MemorySegment in = random(GGMLType.Q3_K, 2);
        float[] want = new float[BLOCKS * 256];
        for (int b = 0; b < BLOCKS; b++) {
            long o = b * 110L;
            float d = half(in, o + 108);
            int[] aux = new int[4];
            for (int i = 0; i < 3; i++) {
                aux[i] = in.get(ValueLayout.JAVA_INT_UNALIGNED, o + 96 + 4 * i);
            }
            int tmp = aux[2];
            int k1 = 0x03030303;
            int k2 = 0x0f0f0f0f;
            aux[2] = ((aux[0] >>> 4) & k2) | (((tmp >>> 4) & k1) << 4);
            aux[3] = ((aux[1] >>> 4) & k2) | (((tmp >>> 6) & k1) << 4);
            aux[0] = (aux[0] & k2) | ((tmp & k1) << 4);
            aux[1] = (aux[1] & k2) | (((tmp >>> 2) & k1) << 4);
            int y = b * 256;
            int is = 0;
            int m = 1;
            for (int n = 0; n < 256; n += 128) {
                int shift = 0;
                for (int j = 0; j < 4; j++) {
                    for (int half = 0; half < 2; half++) {
                        int sc = (byte) (aux[is / 4] >>> (8 * (is % 4)));
                        is++;
                        float dl = d * (sc - 32);
                        for (int l = 0; l < 16; l++) {
                            int idx = l + 16 * half;
                            int q = (u8(in, o + 32 + n / 4 + idx) >>> shift) & 3;
                            int h = (u8(in, o + idx) & m) != 0 ? 0 : 4;
                            want[y++] = dl * (q - h);
                        }
                    }
                    shift += 2;
                    m <<= 1;
                }
            }
        }
        check(GGMLType.Q3_K, in, want);
    }

    @Test
    public void iq3sKeepsEveryValue() {
        MemorySegment in = random(GGMLType.IQ3_S, 3);
        float[] want = new float[BLOCKS * 256];
        for (int b = 0; b < BLOCKS; b++) {
            long o = b * 110L;
            float d = half(in, o);
            long qs = o + 2;
            long qh = o + 66;
            long signs = o + 74;
            int y = b * 256;
            for (int ib32 = 0; ib32 < 8; ib32 += 2) {
                int s = u8(in, o + 106 + ib32 / 2);
                float[] db = {d * (1 + 2 * (s & 15)), d * (1 + 2 * (s >>> 4))};
                for (int k = 0; k < 2; k++) {
                    int h = u8(in, qh + k);
                    for (int l = 0; l < 4; l++) {
                        int g1 = GGMLRepack.IQ3S_GRID[u8(in, qs + 2 * l) | ((h << (8 - 2 * l)) & 256)];
                        int g2 = GGMLRepack.IQ3S_GRID[u8(in, qs + 2 * l + 1) | ((h << (7 - 2 * l)) & 256)];
                        int sg = u8(in, signs + l);
                        for (int j = 0; j < 4; j++) {
                            want[y + j] = db[k] * ((g1 >>> (8 * j)) & 255) * ((sg & (1 << j)) != 0 ? -1f : 1f);
                            want[y + j + 4] = db[k] * ((g2 >>> (8 * j)) & 255) * ((sg & (1 << (j + 4))) != 0 ? -1f : 1f);
                        }
                        y += 8;
                    }
                    qs += 8;
                    signs += 4;
                }
                qh += 2;
            }
        }
        check(GGMLType.IQ3_S, in, want);
    }

    private static void check(GGMLType type, MemorySegment in, float[] want) {
        GGMLType loaded = GGMLRepack.loadedType(type);
        MemorySegment out = Arena.ofAuto().allocate(GGMLRepack.byteSize(loaded, want.length));
        GGMLRepack.repack(type, in, out, want.length);
        FloatTensor t =
                loaded == GGMLType.Q8_0
                        ? new Q8_0FloatTensor(want.length, out)
                        : new Q6_KFloatTensor(want.length, out);
        for (int i = 0; i < want.length; i++) {
            assertEquals(type + " value " + i, want[i], t.getFloat(i), Math.abs(want[i]) * 1e-6f);
        }
    }

    /** Random blocks with finite, modest FP16 scales. */
    private static MemorySegment random(GGMLType type, long seed) {
        Random r = new Random(seed);
        int size = type.getTypeSize();
        MemorySegment s = Arena.ofAuto().allocate((long) BLOCKS * size);
        for (long i = 0; i < s.byteSize(); i++) {
            s.set(ValueLayout.JAVA_BYTE, i, (byte) r.nextInt(256));
        }
        long dOffset = type == GGMLType.Q3_K ? 108 : 0;
        for (int b = 0; b < BLOCKS; b++) {
            s.set(
                    ValueLayout.JAVA_SHORT_UNALIGNED,
                    (long) b * size + dOffset,
                    Float.floatToFloat16((r.nextFloat() - 0.5f) * 0.01f));
        }
        return s;
    }

    private static int u8(MemorySegment s, long at) {
        return Byte.toUnsignedInt(s.get(ValueLayout.JAVA_BYTE, at));
    }

    private static float half(MemorySegment s, long at) {
        return Float.float16ToFloat(s.get(ValueLayout.JAVA_SHORT_UNALIGNED, at));
    }
}

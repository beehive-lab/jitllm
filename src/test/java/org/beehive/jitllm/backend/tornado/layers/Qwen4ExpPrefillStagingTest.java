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
package org.beehive.jitllm.backend.tornado.layers;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotSame;
import static org.junit.Assert.assertTrue;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Arrays;
import java.util.Random;
import java.util.stream.IntStream;
import org.beehive.jitllm.backend.tornado.tensor.Q8_0TornadoTensor;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.inference.weights.Qwen35ExpertWeights;
import org.beehive.jitllm.runtime.memory.MappedWeightFiles;
import org.beehive.jitllm.runtime.tensor.Shape;
import org.junit.Test;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;

/** Which layers are staged, and that each finds its own experts when its graph is launched. */
public class Qwen4ExpPrefillStagingTest {

    private static int[] indices(boolean[] staged) {
        return IntStream.range(0, staged.length).filter(l -> staged[l]).toArray();
    }

    @Test
    public void stagedLayersAreSpreadOverTheModel() {
        assertArrayEquals(
                new int[] {3, 7, 12, 16, 21, 25, 30, 34, 39},
                indices(Qwen4ExpExpertStaging.spread(40, 9)));
        for (int count = 0; count <= 40; count++) {
            assertEquals(count, indices(Qwen4ExpExpertStaging.spread(40, count)).length);
        }
    }

    /** Three chunks over seven layers, for one staged layer up to all of them. */
    @Test
    public void everyStagedLayerFindsItsOwnExperts() throws Exception {
        int layers = 7;
        int bytes = 34 * 1000;
        byte[] content = new byte[4096 + 3 * layers * bytes];
        new Random(5).nextBytes(content);
        Path file = Files.createTempFile("staged-experts", ".bin");
        try {
            Files.write(file, content);
            TornadoTensor[][] tensors = new TornadoTensor[3][layers];
            try (FileChannel channel =
                    FileChannel.open(file, StandardOpenOption.READ, StandardOpenOption.WRITE)) {
                for (int t = 0; t < 3; t++) {
                    for (int l = 0; l < layers; l++) {
                        long at = offset(t, l, bytes);
                        MemorySegment mapped =
                                channel.map(FileChannel.MapMode.PRIVATE, at, bytes, Arena.ofAuto());
                        MappedWeightFiles.record(mapped.address(), file, at);
                        tensors[t][l] =
                                Q8_0TornadoTensor.fromTornadoMemorySegment(
                                        mapped, Shape.of(32, 1000));
                    }
                }
            }
            var weights =
                    new Qwen35ExpertWeights<TornadoTensor>(
                            null, tensors[0], tensors[1], tensors[2], null, null, null, null);
            for (int count = 1; count <= layers; count++) {
                var staging =
                        new Qwen4ExpPrefillStaging(
                                weights, Qwen4ExpExpertStaging.spread(layers, count));
                Object[] previous = null;
                for (int chunk = 0; chunk < 3; chunk++) {
                    for (int l = 0; l < layers; l++) {
                        staging.beforeLayer(l);
                        if (!staging.stages(l)) {
                            continue;
                        }
                        Object[] buffers = staging.arrays(l);
                        if (count > 1 && previous != null && chunk == 0) {
                            assertNotSame("two staged layers in a row", previous[0], buffers[0]);
                        }
                        previous = buffers;
                        for (int t = 0; t < 3; t++) {
                            int at = offset(t, l, bytes);
                            assertArrayEquals(
                                    count + " staged, chunk " + chunk + " layer " + l,
                                    Arrays.copyOfRange(content, at, at + bytes),
                                    ((ByteArray) buffers[t])
                                            .getSegment()
                                            .asSlice(0, bytes)
                                            .toArray(ValueLayout.JAVA_BYTE));
                        }
                    }
                }
            }
            assertTrue(Files.size(file) == content.length);
        } finally {
            Files.delete(file);
        }
    }

    private static int offset(int tensor, int layer, int bytes) {
        return 4096 + (tensor * 7 + layer) * bytes;
    }
}

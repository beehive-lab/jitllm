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
package org.beehive.jitllm.backend.tornado;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotEquals;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Random;
import org.beehive.jitllm.inference.weights.tornado.Qwen4ExpTornadoWeights;
import org.beehive.jitllm.model.qwen4exp.Qwen4ExpHyperparameters;
import org.beehive.jitllm.runtime.memory.MappedWeightFiles;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.beehive.jitllm.runtime.tensor.LongIndexedTensor;
import org.junit.Test;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;

/** The n-gram table's rows read from the file are the rows read through its mapping. */
public class Qwen4ExpDeviceStagingTest {

    @Test
    public void uncachedRowsAreTheMappedRows() throws Exception {
        int headDim = 128;
        int tableRows = 1000;
        Qwen4ExpHyperparameters hp =
                new Qwen4ExpHyperparameters(
                        4,
                        256,
                        4,
                        128,
                        2048,
                        new int[] {0},
                        0,
                        3,
                        8,
                        4,
                        0,
                        headDim,
                        null,
                        null,
                        null);
        // IQ4_NL as Qwen4-35B-A3B stores it, and Q8_0; the table starts off a block boundary.
        for (DataType type : new DataType[] {DataType.IQ4_NL, DataType.Q8_0}) {
            int rowBytes = headDim / 32 * (type == DataType.IQ4_NL ? 18 : 34);
            byte[] content = new byte[96 + tableRows * rowBytes];
            new Random(11).nextBytes(content);
            // Scales that are finite halves.
            for (int at = 96; at < content.length; at += rowBytes / 4) {
                content[at + 1] = 0x2c;
            }
            Path file = Files.createTempFile("ngrams", ".bin");
            try {
                Files.write(file, content);
                MemorySegment mapped;
                try (FileChannel channel = FileChannel.open(file, StandardOpenOption.READ)) {
                    mapped =
                            channel.map(
                                    FileChannel.MapMode.READ_ONLY,
                                    96,
                                    (long) tableRows * rowBytes,
                                    Arena.ofAuto());
                }
                var ple =
                        new Qwen4ExpTornadoWeights.Ple(
                                null,
                                null,
                                null,
                                null,
                                null,
                                null,
                                new LongIndexedTensor(mapped, type),
                                0.5f);
                int[] rows = {0, 999, 56, 57, 500, 113};
                FloatArray want = new FloatArray(3 + rows.length * headDim);
                FloatArray got = new FloatArray(3 + rows.length * headDim);
                Qwen4ExpDeviceStaging.gather(ple, hp, rows, want, 3);
                Qwen4ExpDeviceStaging.gatherUncached(
                        ple, hp, new MappedWeightFiles.Range(file, 96), rows, got, 3);
                for (int i = 3; i < want.getSize(); i++) {
                    assertEquals(type + " value " + i, want.get(i), got.get(i), 0f);
                }
                assertNotEquals(want.get(3), want.get(3 + headDim), 0f);
            } finally {
                Files.delete(file);
            }
        }
    }
}

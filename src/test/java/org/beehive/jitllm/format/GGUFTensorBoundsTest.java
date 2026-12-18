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

import static java.nio.file.StandardOpenOption.READ;
import static java.nio.file.StandardOpenOption.WRITE;
import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import java.io.IOException;
import java.lang.foreign.ValueLayout;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Map;
import org.beehive.jitllm.format.GGUF.GGUFTensorInfo;
import org.junit.Test;

/** Mapping a tensor for a device never writes the model file. */
public class GGUFTensorBoundsTest {

    @Test
    public void aTypeWithNoLayoutIsRefusedAndTheFileKeepsItsSize() throws IOException {
        assertRefused(
                new GGUFTensorInfo("blk.0.attn_q.weight", new int[] {256, 4}, GGMLType.IQ2_XXS, 0));
    }

    @Test
    public void aTensorPastTheEndIsRefusedAndTheFileKeepsItsSize() throws IOException {
        // 8 Q8_0 blocks of 34 bytes, in a file with 64 bytes of tensor data.
        assertRefused(new GGUFTensorInfo("blk.0.attn_q.weight", new int[] {256}, GGMLType.Q8_0, 0));
    }

    @Test
    public void aMappedTensorIsTheFilesBytesAndNothingElse() throws IOException {
        Path file = Files.createTempFile("mapped", ".gguf");
        try {
            byte[] bytes = new byte[128];
            for (int i = 0; i < bytes.length; i++) {
                bytes[i] = (byte) (i + 1);
            }
            Files.write(file, bytes);
            // One Q8_0 block of 34 bytes at the start of the tensor data.
            GGUFTensorInfo info =
                    new GGUFTensorInfo("blk.0.attn_q.weight", new int[] {32}, GGMLType.Q8_0, 0);
            try (FileChannel channel = FileChannel.open(file, READ, WRITE)) {
                var entry =
                        GGUF.loadTensorsTornado(channel, 64, Map.of(info.name(), info), false)
                                .get(info.name());
                var segment = entry.memorySegment();
                assertTrue(segment.isMapped());
                assertArrayEquals(
                        Arrays.copyOfRange(bytes, 64, 64 + 34),
                        segment.toArray(ValueLayout.JAVA_BYTE));
            }
            assertArrayEquals(bytes, Files.readAllBytes(file));
        } finally {
            Files.delete(file);
        }
    }

    @Test
    public void aReadOnlyMappingHoldsTheSameBytes() throws IOException {
        Path file = Files.createTempFile("readonly", ".gguf");
        try {
            byte[] bytes = new byte[128];
            for (int i = 0; i < bytes.length; i++) {
                bytes[i] = (byte) (i + 1);
            }
            Files.write(file, bytes);
            GGUFTensorInfo info =
                    new GGUFTensorInfo("blk.0.attn_q.weight", new int[] {32}, GGMLType.Q8_0, 0);
            try (FileChannel channel = FileChannel.open(file, READ)) {
                var segment =
                        GGUF.loadTensorsTornado(channel, 64, Map.of(info.name(), info), true)
                                .get(info.name())
                                .memorySegment();
                assertTrue(segment.isReadOnly());
                assertArrayEquals(
                        Arrays.copyOfRange(bytes, 64, 64 + 34),
                        segment.toArray(ValueLayout.JAVA_BYTE));
            }
        } finally {
            Files.delete(file);
        }
    }

    private static void assertRefused(GGUFTensorInfo info) throws IOException {
        Path file = Files.createTempFile("bounds", ".gguf");
        try {
            Files.write(file, new byte[128]);
            try (FileChannel channel = FileChannel.open(file, READ, WRITE)) {
                Exception e =
                        assertThrows(
                                Exception.class,
                                () ->
                                        GGUF.loadTensorsTornado(
                                                channel, 64, Map.of(info.name(), info), false));
                assertTrue(e.getMessage(), e.getMessage().contains(info.name()));
            }
            assertEquals(128, Files.size(file));
        } finally {
            Files.delete(file);
        }
    }
}

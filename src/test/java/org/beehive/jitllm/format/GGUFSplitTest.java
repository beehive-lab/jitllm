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
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertSame;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Comparator;
import java.util.Map;
import java.util.stream.Stream;
import org.beehive.jitllm.format.GGUF.GGUFTensorInfo;
import org.junit.Test;

/**
 * A model split by llama.cpp's gguf-split is loaded from its first part: the other parts are found
 * by name, checked against the first, and their tensors read from their own files.
 */
public class GGUFSplitTest {

    private static final int STRING = 8;
    private static final int UINT16 = 2;
    private static final int INT32 = 5;
    private static final int F32 = 0;

    /**
     * One part: its split keys, then one F32 tensor of four values starting at {@code first}. Only
     * the first part carries the architecture, as gguf-split writes it.
     */
    private static byte[] part(int no, int count, int tensors, String tensor, float first) {
        ByteArrayOutputStream kv = new ByteArrayOutputStream();
        int keys = 0;
        if (no == 0) {
            string(kv, "general.architecture");
            kv.writeBytes(le(4).putInt(STRING).array());
            string(kv, "llama");
            keys++;
        }
        string(kv, "split.no");
        kv.writeBytes(le(6).putInt(UINT16).putShort((short) no).array());
        string(kv, "split.count");
        kv.writeBytes(le(6).putInt(UINT16).putShort((short) count).array());
        string(kv, "split.tensors.count");
        kv.writeBytes(le(8).putInt(INT32).putInt(tensors).array());
        keys += 3;

        ByteArrayOutputStream out = new ByteArrayOutputStream();
        out.writeBytes(le(24).putInt(0x46554747).putInt(3).putLong(1).putLong(keys).array());
        out.writeBytes(kv.toByteArray());
        string(out, tensor);
        out.writeBytes(le(4 + 8 + 4 + 8).putInt(1).putLong(4).putInt(F32).putLong(0).array());
        while (out.size() % 32 != 0) {
            out.write(0);
        }
        ByteBuffer data = le(16);
        for (int i = 0; i < 4; i++) {
            data.putFloat(first + i);
        }
        out.writeBytes(data.array());
        return out.toByteArray();
    }

    private static ByteBuffer le(int size) {
        return ByteBuffer.allocate(size).order(ByteOrder.LITTLE_ENDIAN);
    }

    private static void string(ByteArrayOutputStream out, String s) {
        byte[] bytes = s.getBytes(StandardCharsets.UTF_8);
        out.writeBytes(le(8).putLong(bytes.length).array());
        out.writeBytes(bytes);
    }

    private static void deleteTree(Path directory) throws IOException {
        try (Stream<Path> files = Files.walk(directory)) {
            for (Path p : files.sorted(Comparator.reverseOrder()).toList()) {
                Files.delete(p);
            }
        }
    }

    @Test
    public void theFirstPartLoadsEveryTensorFromTheFileThatHoldsIt() throws IOException {
        Path dir = Files.createTempDirectory("split");
        try {
            Path first = dir.resolve("m-00001-of-00002.gguf");
            Path second = dir.resolve("m-00002-of-00002.gguf");
            Files.write(first, part(0, 2, 2, "a", 1f));
            Files.write(second, part(1, 2, 2, "b", 10f));
            long secondSize = Files.size(second);

            GGUF gguf = GGUF.loadGGUFMetadata(first);
            Map<String, GGUFTensorInfo> infos = gguf.getTensorInfos();
            assertEquals(2, infos.size());
            assertNull(infos.get("a").shard());
            assertEquals(second, infos.get("b").shard().path());

            Map<String, GGMLTensorEntry> entries =
                    GGUF.loadTensorsStandard(
                            gguf.getFileChannel(), gguf.getTensorDataOffset(), infos);
            for (int i = 0; i < 4; i++) {
                assertEquals(
                        1f + i,
                        entries.get("a")
                                .memorySegment()
                                .getAtIndex(ValueLayout.JAVA_FLOAT_UNALIGNED, i),
                        0f);
                assertEquals(
                        10f + i,
                        entries.get("b")
                                .memorySegment()
                                .getAtIndex(ValueLayout.JAVA_FLOAT_UNALIGNED, i),
                        0f);
            }
            // The part is opened read-write for PRIVATE mappings, but never written.
            assertEquals(secondSize, Files.size(second));
            assertSame(gguf, GGUF.loadGGUFMetadata(first));

            infos.get("b").shard().channel().close();
            gguf.getFileChannel().close();
        } finally {
            deleteTree(dir);
        }
    }

    @Test
    public void aLaterPartIsRefusedWithTheNameOfTheFirst() throws IOException {
        Path dir = Files.createTempDirectory("split");
        try {
            Path second = dir.resolve("m-00002-of-00002.gguf");
            Files.write(dir.resolve("m-00001-of-00002.gguf"), part(0, 2, 2, "a", 1f));
            Files.write(second, part(1, 2, 2, "b", 10f));
            Exception e = assertThrows(Exception.class, () -> GGUF.loadGGUFMetadata(second));
            String message = String.valueOf(e.getCause().getMessage());
            assertTrue(message, message.contains("m-00001-of-00002.gguf"));
        } finally {
            deleteTree(dir);
        }
    }

    @Test
    public void partsThatHoldFewerTensorsThanDeclaredAreRefused() throws IOException {
        Path dir = Files.createTempDirectory("split");
        try {
            Path first = dir.resolve("m-00001-of-00002.gguf");
            Files.write(first, part(0, 2, 3, "a", 1f));
            Files.write(dir.resolve("m-00002-of-00002.gguf"), part(1, 2, 3, "b", 10f));
            Exception e = assertThrows(Exception.class, () -> GGUF.loadGGUFMetadata(first));
            String message = String.valueOf(e.getCause().getMessage());
            assertTrue(message, message.contains("declares 3 tensors"));
        } finally {
            deleteTree(dir);
        }
    }

    @Test
    public void aMissingPartIsRefused() throws IOException {
        Path dir = Files.createTempDirectory("split");
        try {
            Path first = dir.resolve("m-00001-of-00002.gguf");
            Files.write(first, part(0, 2, 2, "a", 1f));
            Exception e = assertThrows(Exception.class, () -> GGUF.loadGGUFMetadata(first));
            String message = String.valueOf(e.getCause().getMessage());
            assertTrue(message, message.contains("Part 2 of 2 not found"));
        } finally {
            deleteTree(dir);
        }
    }
}

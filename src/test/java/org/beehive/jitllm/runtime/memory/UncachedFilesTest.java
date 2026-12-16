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
package org.beehive.jitllm.runtime.memory;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertThrows;

import java.io.UncheckedIOException;
import java.lang.foreign.MemorySegment;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Random;
import org.junit.Test;

/** Reads that bypass the file cache return the file's bytes, wherever they start and end. */
public class UncachedFilesTest {

    @Test
    public void everyOffsetAndLengthIncludingTheFilesEnd() throws Exception {
        byte[] content = new byte[3 * 4096 + 1234];
        new Random(3).nextBytes(content);
        Path file = Files.createTempFile("uncached", ".bin");
        try {
            Files.write(file, content);
            int[][] ranges = {
                {0, 72},
                {4095, 2},
                {4090, 72},
                {4096, 4096},
                {1, 8192},
                {12288, 1234},
                {content.length - 72, 72},
                {0, content.length}
            };
            for (int[] r : ranges) {
                byte[] got = new byte[r[1] + 8];
                UncachedFiles.read(file, r[0], MemorySegment.ofArray(got), 8, r[1]);
                assertArrayEquals(
                        r[0] + " + " + r[1],
                        Arrays.copyOfRange(content, r[0], r[0] + r[1]),
                        Arrays.copyOfRange(got, 8, got.length));
            }
            byte[] got = new byte[200];
            assertThrows(
                    UncheckedIOException.class,
                    () ->
                            UncachedFiles.read(
                                    file,
                                    content.length - 100,
                                    MemorySegment.ofArray(got),
                                    0,
                                    200));
        } finally {
            Files.delete(file);
        }
    }
}

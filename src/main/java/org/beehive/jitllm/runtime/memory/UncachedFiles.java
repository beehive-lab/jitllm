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

import com.sun.nio.file.ExtendedOpenOption;
import java.io.EOFException;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

// @formatter:off
/**
 * Reads of a model file that leave no pages in the system's file cache ({@code
 * ExtendedOpenOption.DIRECT}, {@code F_NOCACHE} on macOS).
 *
 * <p>For a device that shares memory with the host and that the weights nearly fill: every page a
 * read through the mapping brings in is taken from the weights. Example: on a 24 GiB M4 Pro, the
 * lookups of one 512-token chunk in Qwen4-35B-A3B's n-gram table bring in 130 MB, and macOS then
 * unwires the weights Metal holds, which halves the speed of the following chunks.
 *
 * <p>Such a read covers whole blocks, so it goes through a buffer of the calling thread's own.
 */
// @formatter:on
public final class UncachedFiles {

    /** The most bytes one call reads. */
    public static final int MAX_LENGTH = 8 << 20;

    private static final int BLOCK = 4096;

    private static final Map<Path, FileChannel> CHANNELS = new ConcurrentHashMap<>();

    private static final ThreadLocal<ByteBuffer> BUFFER =
            ThreadLocal.withInitial(() -> buffer(2 * BLOCK));

    private UncachedFiles() {}

    private static ByteBuffer buffer(int bytes) {
        return ByteBuffer.allocateDirect(bytes + BLOCK).alignedSlice(BLOCK);
    }

    /**
     * Bytes {@code [offset, offset + length)} of {@code file} to {@code targetOffset} of {@code
     * target}.
     */
    public static void read(
            Path file, long offset, MemorySegment target, long targetOffset, int length) {
        if (length > MAX_LENGTH) {
            throw new IllegalArgumentException(length + " bytes in one read");
        }
        int skip = (int) (offset % BLOCK);
        int span = (skip + length + BLOCK - 1) / BLOCK * BLOCK;
        ByteBuffer buffer = BUFFER.get();
        if (buffer.capacity() < span) {
            buffer = buffer(span);
            BUFFER.set(buffer);
        }
        buffer.clear().limit(span);
        try {
            FileChannel channel = CHANNELS.computeIfAbsent(file, UncachedFiles::open);
            // Not to the end of the span, which may lie past the end of the file: a read that
            // stops there cannot be resumed at a position that is not a whole block.
            int read = 0;
            while (read < skip + length) {
                int n = channel.read(buffer, offset - skip + read);
                if (n < 0) {
                    throw new EOFException(file + " ends before " + (offset + length));
                }
                read += n;
            }
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        MemorySegment.copy(
                MemorySegment.ofBuffer(buffer.clear()), skip, target, targetOffset, length);
    }

    private static FileChannel open(Path file) {
        try {
            return FileChannel.open(file, StandardOpenOption.READ, ExtendedOpenOption.DIRECT);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }
}

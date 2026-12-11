/*
 * Copyright (c) 2024-2026, APT Group, Department of Computer Science,
 * The University of Manchester.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *    http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.beehive.jitllm.backend.tornado.layers;

import com.sun.nio.file.ExtendedOpenOption;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import org.beehive.jitllm.auxiliary.Parallel;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.inference.weights.Qwen35ExpertWeights;
import org.beehive.jitllm.runtime.memory.MappedWeightFiles;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;
import uk.ac.manchester.tornado.api.types.arrays.TornadoNativeArray;

// @formatter:off
/**
 * The routed experts of the staged layers ({@link Qwen4ExpExpertStaging}) during batched prefill:
 * copied whole into one buffer before each staged layer's graph, which reads the buffer in place.
 * Prefill then never maps a staged layer's file pages, and decode keeps the resident layers of the
 * single-token plans.
 *
 * <p>Example: Qwen4-35B-A3B on a 24 GiB M4 Pro stages 7 of 40 layers; one 0.42 GiB buffer serves
 * all 7, one layer at a time.
 */
// @formatter:on
public final class Qwen4ExpPrefillStaging {

    private static final long PAGE = 16384;

    /** Bytes of a tensor read at once; reads without the page cache need whole blocks. */
    private static final long PIECE = 8L << 20;

    private static final long BLOCK = 4096;

    private final Qwen35ExpertWeights<TornadoTensor> tensors;
    private final boolean[] staged;
    private final ByteArray gate;
    private final ByteArray up;
    private final ByteArray down;

    /**
     * Read back after each staged layer, so the next copy waits for the device to finish with the
     * buffer.
     */
    private final IntArray fence = new IntArray(1);

    private final Map<Path, FileChannel> uncached = new ConcurrentHashMap<>();

    private final ThreadLocal<ByteBuffer> bounce =
            ThreadLocal.withInitial(
                    () ->
                            ByteBuffer.allocateDirect((int) (PIECE + 2 * BLOCK))
                                    .alignedSlice((int) BLOCK));

    public Qwen4ExpPrefillStaging(Qwen35ExpertWeights<TornadoTensor> tensors, boolean[] staged) {
        this.tensors = tensors;
        this.staged = staged;
        long g = 0;
        long u = 0;
        long d = 0;
        for (int l = 0; l < staged.length; l++) {
            if (staged[l]) {
                g = Math.max(g, bytes(tensors.gateExperts()[l]));
                u = Math.max(u, bytes(tensors.upExperts()[l]));
                d = Math.max(d, bytes(tensors.downExperts()[l]));
            }
        }
        this.gate = pool(g);
        this.up = pool(u);
        this.down = pool(d);
    }

    public boolean stages(int layer) {
        return layer >= 0 && layer < staged.length && staged[layer];
    }

    /** Points the batched experts of every staged layer at the buffers. */
    public void substituteInto(Qwen35MoeBatchFeedForward experts) {
        for (int l = 0; l < staged.length; l++) {
            if (staged[l]) {
                experts.substitute(tensors.gateExperts()[l], gate);
                experts.substitute(tensors.upExperts()[l], up);
                experts.substitute(tensors.downExperts()[l], down);
            }
        }
    }

    /** Whether {@code weight} is one of layer {@code layer}'s routed tensors, which it replaces. */
    public boolean replaces(Object weight, int layer) {
        return stages(layer)
                && (weight == tensors.gateExperts()[layer]
                        || weight == tensors.upExperts()[layer]
                        || weight == tensors.downExperts()[layer]);
    }

    /** The buffers, read in place. */
    public Object[] arrays() {
        return new Object[] {gate, up, down};
    }

    public IntArray fence() {
        return fence;
    }

    // @formatter:off
    /**
     * Copies layer {@code layer}'s experts into the buffers, when it is staged. They are read from
     * the file without the page cache ({@code ExtendedOpenOption.DIRECT}, {@code F_NOCACHE} on
     * macOS): read through the mapping, 0.42 GiB of file pages per staged layer and chunk push the
     * resident layers' pages out of memory, and decode then reads them back from disk.
     */
    // @formatter:on
    public void fill(int layer) {
        if (!stages(layer)) {
            return;
        }
        TornadoTensor[] sources = {
            tensors.gateExperts()[layer], tensors.upExperts()[layer], tensors.downExperts()[layer]
        };
        ByteArray[] targets = {gate, up, down};
        List<long[]> pieces = new ArrayList<>();
        for (int t = 0; t < 3; t++) {
            long size = bytes(sources[t]);
            for (long from = 0; from < size; from += PIECE) {
                pieces.add(new long[] {t, from, Math.min(PIECE, size - from)});
            }
        }
        Parallel.parallelFor(
                0,
                pieces.size(),
                i -> {
                    long[] p = pieces.get(i);
                    read(sources[(int) p[0]], targets[(int) p[0]], p[1], p[2]);
                });
    }

    /**
     * Bytes {@code [from, from + length)} of {@code source}'s data into the same place in {@code
     * target}.
     */
    private void read(TornadoTensor source, ByteArray target, long from, long length) {
        MappedWeightFiles.Range range =
                MappedWeightFiles.of(source.asByteArray().getSegment().address());
        if (range == null) {
            throw new IllegalStateException("no file range for a staged expert tensor");
        }
        try {
            FileChannel channel =
                    uncached.computeIfAbsent(range.path(), Qwen4ExpPrefillStaging::open);
            long start = range.offset() + from;
            long aligned = start - start % BLOCK;
            long skip = start - aligned;
            long span = (skip + length + BLOCK - 1) / BLOCK * BLOCK;
            ByteBuffer buffer = bounce.get().clear().limit((int) span);
            long read = 0;
            while (read < span) {
                int n = channel.read(buffer, aligned + read);
                if (n < 0) {
                    break;
                }
                read += n;
            }
            if (read < skip + length) {
                throw new IOException("short read of a staged expert tensor");
            }
            MemorySegment.copy(
                    MemorySegment.ofBuffer(buffer.clear()),
                    skip,
                    target.getSegment(),
                    from,
                    length);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    private static FileChannel open(Path path) {
        try {
            return FileChannel.open(path, StandardOpenOption.READ, ExtendedOpenOption.DIRECT);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    /** The fence's task: one thread bumps its counter after the layer's experts. */
    public static void bump(IntArray fence) {
        fence.set(0, fence.get(0) + 1);
    }

    private static long bytes(TornadoTensor t) {
        return t.asByteArray().getSegment().byteSize();
    }

    // @formatter:off
    /**
     * {@code bytes} on whole pages of a private mapping of a temporary file, deleted at once. Metal
     * maps memory in place only within one VM region, and macOS splits anonymous memory into
     * regions of at most 128 MiB, which one layer's gate experts (136 MiB) exceed. Writes stay in
     * the process's memory and never reach the file.
     */
    // @formatter:on
    private static ByteArray pool(long bytes) {
        long total = TornadoNativeArray.ARRAY_HEADER + bytes;
        long rounded = (total + PAGE - 1) / PAGE * PAGE;
        try {
            Path file = Files.createTempFile("jitllm-prefill-experts", ".bin");
            try (FileChannel channel =
                    FileChannel.open(
                            file,
                            StandardOpenOption.READ,
                            StandardOpenOption.WRITE,
                            StandardOpenOption.DELETE_ON_CLOSE)) {
                channel.truncate(rounded);
                channel.write(ByteBuffer.allocate(1), rounded - 1);
                return ByteArray.fromSegmentShallow(
                        channel.map(FileChannel.MapMode.PRIVATE, 0, rounded, Arena.ofAuto()));
            }
        } catch (IOException e) {
            throw new UncheckedIOException("cannot map the prefill expert buffer", e);
        }
    }
}

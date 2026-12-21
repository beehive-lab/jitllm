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

import java.io.IOException;
import java.io.UncheckedIOException;
import java.lang.foreign.Arena;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.stream.IntStream;
import org.beehive.jitllm.auxiliary.Parallel;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.inference.weights.Qwen35ExpertWeights;
import org.beehive.jitllm.runtime.memory.MappedWeightFiles;
import org.beehive.jitllm.runtime.memory.UncachedFiles;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

// @formatter:off
/**
 * The routed experts of the staged layers ({@link Qwen4ExpExpertStaging}) during batched prefill:
 * read whole into one of two buffers, which the staged layer's graph reads in place. Prefill then
 * never maps a staged layer's file pages, and decode keeps the resident layers of the single-token
 * plans.
 *
 * <p>The staged layers take the buffers in turn, and each read runs in the background: the first
 * two start with the chunk, and a later one when the device has finished with the layer that had
 * the buffer before it, two staged layers earlier. A read of 0.41 GiB takes about 100 ms, so the
 * device waits for none as long as that much work lies between two staged layers, which is why
 * {@link Qwen4ExpExpertStaging#spread} puts other layers between them.
 *
 * <p>Example: Qwen4-35B-A3B on a 24 GiB M4 Pro stages about 9 of 40 layers through two 0.41 GiB
 * buffers.
 */
// @formatter:on
public final class Qwen4ExpPrefillStaging {

    private static final long PAGE = 16384;

    /** Bytes of a tensor read at once. */
    private static final long PIECE = UncachedFiles.MAX_LENGTH;

    private final Qwen35ExpertWeights<TornadoTensor> tensors;
    private final boolean[] staged;

    /** Buffers the staged layers take in turn. */
    public static final int BUFFERS = 2;

    /** The staged layers in order; the {@code k}-th reads buffer {@code k % BUFFERS}. */
    private final int[] order;

    /** Per layer, its place in {@link #order}, or -1. */
    private final int[] placeOf;

    private final ByteArray[] gate = new ByteArray[BUFFERS];
    private final ByteArray[] up = new ByteArray[BUFFERS];
    private final ByteArray[] down = new ByteArray[BUFFERS];

    /** The last read started into each buffer. */
    private final Future<?>[] reads = new Future<?>[BUFFERS];

    /** One read at a time: each already reads its pieces in parallel. */
    private final ExecutorService reader =
            Executors.newSingleThreadExecutor(
                    task -> {
                        Thread thread = new Thread(task, "qwen4exp-prefill-experts");
                        thread.setDaemon(true);
                        return thread;
                    });

    /**
     * Read back after each staged layer, so that the host knows when the device has finished with
     * the layer's buffer.
     */
    private final IntArray fence = new IntArray(1);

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
        for (int b = 0; b < BUFFERS; b++) {
            gate[b] = pool(g);
            up[b] = pool(u);
            down[b] = pool(d);
        }
        this.order = IntStream.range(0, staged.length).filter(l -> staged[l]).toArray();
        this.placeOf = new int[staged.length];
        Arrays.fill(placeOf, -1);
        for (int k = 0; k < order.length; k++) {
            placeOf[order[k]] = k;
        }
    }

    public boolean stages(int layer) {
        return layer >= 0 && layer < staged.length && staged[layer];
    }

    private int bufferOf(int layer) {
        return placeOf[layer] % BUFFERS;
    }

    /** Points the batched experts of every staged layer at its buffer. */
    public void substituteInto(Qwen35MoeBatchFeedForward experts) {
        for (int l = 0; l < staged.length; l++) {
            if (staged[l]) {
                experts.substitute(tensors.gateExperts()[l], gate[bufferOf(l)]);
                experts.substitute(tensors.upExperts()[l], up[bufferOf(l)]);
                experts.substitute(tensors.downExperts()[l], down[bufferOf(l)]);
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

    /** Staged layer {@code layer}'s buffer, read in place. */
    public Object[] arrays(int layer) {
        int b = bufferOf(layer);
        return new Object[] {gate[b], up[b], down[b]};
    }

    public IntArray fence() {
        return fence;
    }

    // @formatter:off
    /**
     * Called before each layer's graph, in layer order, once the graphs before it were launched and
     * the staged ones among them have finished: starts the reads whose buffer is now free, and,
     * when {@code layer} is staged, waits for its own.
     *
     * <p>The experts are read from the file without the page cache ({@link UncachedFiles}): read
     * through the mapping, 0.42 GiB of file pages per staged layer and chunk push the resident
     * layers' pages out of memory, and decode then reads them back from disk.
     */
    // @formatter:on
    public void beforeLayer(int layer) {
        if (layer == 0) {
            // A chunk that failed midway may have left a read behind.
            for (Future<?> read : reads) {
                settle(read);
            }
            for (int k = 0; k < Math.min(BUFFERS, order.length); k++) {
                start(k);
            }
        } else if (stages(layer - 1) && placeOf[layer - 1] + BUFFERS < order.length) {
            start(placeOf[layer - 1] + BUFFERS);
        }
        if (stages(layer)) {
            await(reads[bufferOf(layer)]);
        }
    }

    private void start(int place) {
        reads[place % BUFFERS] = reader.submit(() -> read(order[place]));
    }

    private static void await(Future<?> read) {
        try {
            read.get();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException("interrupted while reading staged experts", e);
        } catch (ExecutionException e) {
            throw new IllegalStateException("cannot read staged experts", e.getCause());
        }
    }

    /** Waits for {@code read} to end, whatever came of it. */
    private static void settle(Future<?> read) {
        if (read != null) {
            try {
                read.get();
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            } catch (ExecutionException e) {
                // Reported to the chunk that waited for it.
            }
        }
    }

    /** Reads layer {@code layer}'s experts into its buffer. */
    private void read(int layer) {
        int b = bufferOf(layer);
        TornadoTensor[] sources = {
            tensors.gateExperts()[layer], tensors.upExperts()[layer], tensors.downExperts()[layer]
        };
        ByteArray[] targets = {gate[b], up[b], down[b]};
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
        UncachedFiles.read(
                range.path(), range.offset() + from, target.getSegment(), from, (int) length);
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
        long rounded = (bytes + PAGE - 1) / PAGE * PAGE;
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
                return ByteArray.wrap(
                        channel.map(FileChannel.MapMode.PRIVATE, 0, rounded, Arena.ofAuto()));
            }
        } catch (IOException e) {
            throw new UncheckedIOException("cannot map the prefill expert buffer", e);
        }
    }
}

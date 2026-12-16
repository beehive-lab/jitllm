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

import java.io.EOFException;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import org.beehive.jitllm.auxiliary.Parallel;
import org.beehive.jitllm.backend.tornado.plan.UnifiedMemoryWeights;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.inference.weights.Qwen35ExpertWeights;
import org.beehive.jitllm.model.qwen35moe.Qwen35Experts;
import org.beehive.jitllm.runtime.memory.MappedWeightFiles;
import uk.ac.manchester.tornado.api.runtime.TornadoRuntimeProvider;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

// @formatter:off
/**
 * The routed experts of one layer copied, after the router has chosen them, into a few slots the
 * device reads, so that the device never maps a layer's whole expert tensors.
 *
 * <p>Example: Qwen4-35B-A3B holds 16.8 GiB of routed experts and a token uses 8 of each layer's
 * 256. Bound whole, every layer's experts are made resident each token, which a 24 GiB Mac cannot
 * hold; staged, a layer copies 8 experts (13.6 MB) from the file's pages into the slots.
 *
 * <p>Slot {@code s} holds the expert the router put in slot {@code s}, at the offset expert {@code
 * s} has in the file's tensor, so the expert kernels read the slots as a tensor of {@code used}
 * experts, through the identity {@link #slots}. The slots are read in place: on a device that
 * shares memory with the host, the copy is the only one.
 */
// @formatter:on
public final class Qwen4ExpExpertStaging {

    /** Property that turns staging off: {@code -Djitllm.qwen4exp.stageExperts=false}. */
    public static final String PROPERTY = "jitllm.qwen4exp.stageExperts";

    /** Property that sets how many layers keep their experts resident, in place of the budget. */
    public static final String RESIDENT_LAYERS = "jitllm.qwen4exp.residentExpertLayers";

    /**
     * What the budget leaves free on the device besides the weights and what {@link #stagedLayers}
     * is told is reserved: the workspace and the system's own margin. llama.cpp's fit keeps 1 GiB
     * free.
     */
    private static final long MARGIN = 3L << 29;

    /**
     * Property that sets the slots each staged layer keeps: {@code
     * -Djitllm.qwen4exp.expertSlots=32}.
     */
    public static final String SLOTS = "jitllm.qwen4exp.expertSlots";

    /** Whether each layer's experts are staged; the others stay mapped whole. */
    private final boolean[] staged;

    private static final long PAGE = 16384;

    private final Qwen35ExpertWeights<TornadoTensor> tensors;
    private final int used;
    private final int count;
    private final int slots;

    /** Per staged layer: its experts' gate, up and down weights, slot after slot. */
    private final ByteArray[] gate;

    private final ByteArray[] up;
    private final ByteArray[] down;

    /**
     * Per staged layer: the slot of each of the token's selected experts, which the kernels read.
     */
    private final IntArray[] slotOfSelected;

    /** Per staged layer: expert to slot, least recently used first. */
    private final java.util.LinkedHashMap<Integer, Integer>[] cached;

    private final Map<Path, FileChannel> files = new ConcurrentHashMap<>();

    /**
     * Whether a plan stages its experts: on a device that shares memory with the host, unless
     * declined.
     */
    public static boolean applies() {
        return !"false".equals(System.getProperty(PROPERTY))
                && UnifiedMemoryWeights.deviceSupports();
    }

    /** The slots each staged layer keeps, at least the experts a token uses. */
    static int slots(int used) {
        return Math.max(used, Integer.getInteger(SLOTS, 32));
    }

    public Qwen4ExpExpertStaging(
            Qwen35ExpertWeights<TornadoTensor> tensors, Qwen35Experts experts, boolean[] staged) {
        this(tensors, experts, staged, slots(experts.used()));
    }

    /** With {@code slots} slots per staged layer. */
    @SuppressWarnings("unchecked")
    public Qwen4ExpExpertStaging(
            Qwen35ExpertWeights<TornadoTensor> tensors,
            Qwen35Experts experts,
            boolean[] staged,
            int slots) {
        this.tensors = tensors;
        this.used = experts.used();
        this.count = experts.count();
        this.slots = Math.min(count, Math.max(used, slots));
        this.staged = staged;
        int layers = staged.length;
        this.gate = new ByteArray[layers];
        this.up = new ByteArray[layers];
        this.down = new ByteArray[layers];
        this.slotOfSelected = new IntArray[layers];
        this.cached = new java.util.LinkedHashMap[layers];
        for (int l = 0; l < layers; l++) {
            if (!staged[l]) {
                continue;
            }
            gate[l] = pool(stride(tensors.gateExperts()[l]) * slots);
            up[l] = pool(stride(tensors.upExperts()[l]) * slots);
            down[l] = pool(stride(tensors.downExperts()[l]) * slots);
            // A whole page, as Metal maps memory in place; the kernels read its first used entries.
            slotOfSelected[l] = IntArray.wrap(Arena.ofAuto().allocate(PAGE, PAGE));
            cached[l] = new java.util.LinkedHashMap<>(slots, 0.75f, true);
        }
    }

    // @formatter:off
    /**
     * Points layer {@code layer}'s slot table at the experts {@code selected[0 .. used-1]}, copying
     * from the file's pages only those no slot holds, each into the least recently used slot the
     * token does not use.
     */
    // @formatter:on
    public void stage(int layer, IntArray selected) {
        var map = cached[layer];
        IntArray table = slotOfSelected[layer];
        int[] missing = new int[used];
        int misses = 0;
        java.util.Set<Integer> wanted = new java.util.HashSet<>();
        for (int s = 0; s < used; s++) {
            int expert = selected.get(s);
            if (expert < 0 || expert >= count) {
                throw new IllegalStateException(
                        "qwen4exp layer " + layer + " routed slot " + s + " to expert " + expert);
            }
            wanted.add(expert);
            Integer slot = map.get(expert); // a hit becomes the most recently used
            if (slot != null) {
                table.set(s, slot);
            } else {
                missing[misses++] = s;
            }
        }
        int[] copyExpert = new int[misses];
        int[] copySlot = new int[misses];
        int n = 0;
        for (int m = 0; m < misses; m++) {
            int s = missing[m];
            int expert = selected.get(s);
            Integer slot = map.get(expert); // the same expert twice in one token
            if (slot == null) {
                slot = map.size() < slots ? map.size() : evict(map, wanted);
                map.put(expert, slot);
                copyExpert[n] = expert;
                copySlot[n++] = slot;
            }
            table.set(s, slot);
        }
        int copies = n;
        if (copies == 0) {
            return;
        }
        TornadoTensor g = tensors.gateExperts()[layer];
        TornadoTensor u = tensors.upExperts()[layer];
        TornadoTensor d = tensors.downExperts()[layer];
        Parallel.parallelFor(
                0,
                3 * copies,
                i -> {
                    int c = i % copies;
                    switch (i / copies) {
                        case 0 -> copy(g, gate[layer], copyExpert[c], copySlot[c]);
                        case 1 -> copy(u, up[layer], copyExpert[c], copySlot[c]);
                        default -> copy(d, down[layer], copyExpert[c], copySlot[c]);
                    }
                });
    }

    /** Frees the least recently used slot whose expert the token does not want. */
    private static int evict(
            java.util.LinkedHashMap<Integer, Integer> map, java.util.Set<Integer> wanted) {
        var it = map.entrySet().iterator();
        while (it.hasNext()) {
            var e = it.next();
            if (!wanted.contains(e.getKey())) {
                it.remove();
                return e.getValue();
            }
        }
        throw new IllegalStateException("no slot to evict");
    }

    /**
     * Layer {@code layer}'s slots and slot table, which the host writes and the device reads in
     * place.
     */
    public Object[] arrays(int layer) {
        return new Object[] {gate[layer], up[layer], down[layer], slotOfSelected[layer]};
    }

    public ByteArray gate(int layer) {
        return gate[layer];
    }

    public ByteArray up(int layer) {
        return up[layer];
    }

    public ByteArray down(int layer) {
        return down[layer];
    }

    public IntArray slotTable(int layer) {
        return slotOfSelected[layer];
    }

    // @formatter:off
    /**
     * One expert of {@code source} into {@code slot}: copied from the mapping when its pages are in
     * memory, and otherwise read from the file. Measured on an M4 Pro with Qwen4-35B-A3B, an expert
     * in memory takes 0.05 ms to copy and 0.3 ms to read, and one that is not takes about 1 ms to
     * copy, a page fault at a time.
     */
    // @formatter:on
    private void copy(TornadoTensor source, ByteArray pool, int expert, int slot) {
        long stride = stride(source);
        MemorySegment experts = source.asByteArray().getSegment();
        MappedWeightFiles.Range range = MappedWeightFiles.of(experts.address());
        if (range == null || experts.asSlice(expert * stride, stride).isLoaded()) {
            MemorySegment.copy(experts, expert * stride, pool.getSegment(), slot * stride, stride);
            return;
        }
        ByteBuffer target = pool.getSegment().asSlice(slot * stride, stride).asByteBuffer();
        long start = range.offset() + expert * stride;
        try {
            FileChannel channel = files.computeIfAbsent(range.path(), Qwen4ExpExpertStaging::open);
            while (target.hasRemaining()) {
                if (channel.read(target, start + target.position()) < 0) {
                    throw new EOFException(range.path() + " ends inside an expert");
                }
            }
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    private static FileChannel open(Path path) {
        try {
            return FileChannel.open(path, StandardOpenOption.READ);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    private long stride(TornadoTensor perExperts) {
        return perExperts.asByteArray().getSegment().byteSize() / count;
    }

    public static long bytes(TornadoTensor t) {
        return t.asByteArray().getSegment().byteSize();
    }

    /** Whether layer {@code layer}'s experts are staged. */
    public boolean stages(int layer) {
        return staged[layer];
    }

    // @formatter:off
    /**
     * Which of {@code layers} layers stage their experts: as many as fit the device's memory with
     * the tensors that are always mapped ({@code residentBytes}) keep theirs mapped whole, and the
     * rest, spread over the model ({@link #spread}), are staged. {@code null} when every layer
     * fits.
     *
     * <p>{@code reservedBytes} is what else the plan keeps on the device and can size: the
     * key/value cache, the attention index and the prefill copy of a staged layer. One layer too
     * many does not fail, it makes Metal wire and unwire memory all the time: at a context of 8328,
     * 33 resident layers decode Qwen4-35B-A3B at 4 tok/s and 31 at 22.
     *
     * <p>Example: on a 24 GiB M4 Pro the device reports 17.8 GiB, the rest of Qwen4-35B-A3B takes
     * 2.3 GiB and a layer's experts 0.41 GiB, so 31 or 32 of 40 layers stay resident.
     */
    // @formatter:on
    public static boolean[] stagedLayers(
            Qwen35ExpertWeights<TornadoTensor> tensors,
            int layers,
            long residentBytes,
            long reservedBytes,
            int experts,
            int used) {
        int resident = 0;
        String fixed = System.getProperty(RESIDENT_LAYERS);
        if (fixed != null) {
            resident = Math.max(0, Math.min(layers, Integer.parseInt(fixed)));
        } else {
            long budget =
                    TornadoRuntimeProvider.getTornadoRuntime()
                                    .getDefaultDevice()
                                    .getMaxGlobalMemory()
                            - MARGIN
                            - residentBytes
                            - reservedBytes;
            // Every layer staged first, then layers made resident from the front while the budget
            // holds: a resident layer gives up its slots and maps its whole experts.
            long[] whole = new long[layers];
            long[] slotted = new long[layers];
            long spent = 0;
            for (int l = 0; l < layers; l++) {
                whole[l] =
                        bytes(tensors.gateExperts()[l])
                                + bytes(tensors.upExperts()[l])
                                + bytes(tensors.downExperts()[l]);
                slotted[l] = whole[l] / experts * Math.min(experts, slots(used));
                spent += slotted[l];
            }
            while (resident < layers && spent - slotted[resident] + whole[resident] <= budget) {
                spent += whole[resident] - slotted[resident];
                resident++;
            }
        }
        if (resident == layers) {
            return null;
        }
        return spread(layers, layers - resident);
    }

    // @formatter:off
    /**
     * {@code count} of {@code layers} layers, evenly spaced and ending with the last, so that the
     * device has other layers to run while the host reads a staged one's experts. Example: 9 of 40
     * are layers 3, 7, 12, 16, 21, 25, 30, 34 and 39.
     */
    // @formatter:on
    static boolean[] spread(int layers, int count) {
        boolean[] staged = new boolean[layers];
        for (int k = 1; k <= count; k++) {
            staged[k * layers / count - 1] = true;
        }
        return staged;
    }

    /** {@code bytes} of slots, on whole pages as Metal maps them in place. */
    private static ByteArray pool(long bytes) {
        long rounded = (bytes + PAGE - 1) / PAGE * PAGE;
        return ByteArray.wrap(Arena.ofAuto().allocate(rounded, PAGE));
    }
}

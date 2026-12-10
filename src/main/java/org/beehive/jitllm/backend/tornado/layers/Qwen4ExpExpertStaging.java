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

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import org.beehive.jitllm.auxiliary.Parallel;
import org.beehive.jitllm.backend.tornado.plan.UnifiedMemoryWeights;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.inference.weights.Qwen35ExpertWeights;
import org.beehive.jitllm.model.qwen35moe.Qwen35Experts;
import uk.ac.manchester.tornado.api.runtime.TornadoRuntimeProvider;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;
import uk.ac.manchester.tornado.api.types.arrays.TornadoNativeArray;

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
     * What the budget leaves free on the device besides the weights: the workspace, the key/value
     * cache and the system's own margin. llama.cpp's fit keeps 1 GiB free.
     */
    private static final long MARGIN = 3L << 29;

    /** Whether each layer's experts are staged; the others stay mapped whole. */
    private final boolean[] staged;

    private static final long PAGE = 16384;

    private final Qwen35ExpertWeights<TornadoTensor> tensors;
    private final int used;
    private final int count;

    /** The selected experts' gate, up and down weights, slot after slot. */
    public final ByteArray gate;

    public final ByteArray up;
    public final ByteArray down;

    /** {@code 0 .. used-1}: the slot each selected expert is in. */
    public final IntArray slots;

    /**
     * Whether a plan stages its experts: on a device that shares memory with the host, unless
     * declined.
     */
    public static boolean applies() {
        return !"false".equals(System.getProperty(PROPERTY))
                && UnifiedMemoryWeights.deviceSupports();
    }

    public Qwen4ExpExpertStaging(
            Qwen35ExpertWeights<TornadoTensor> tensors, Qwen35Experts experts, boolean[] staged) {
        this.tensors = tensors;
        this.used = experts.used();
        this.count = experts.count();
        this.staged = staged;
        this.gate = pool(maxStride(tensors.gateExperts()));
        this.up = pool(maxStride(tensors.upExperts()));
        this.down = pool(maxStride(tensors.downExperts()));
        this.slots = new IntArray(used);
        for (int s = 0; s < used; s++) {
            slots.set(s, s);
        }
    }

    /** Copies layer {@code layer}'s experts {@code selected[0 .. used-1]} into the slots. */
    public void stage(int layer, IntArray selected) {
        TornadoTensor g = tensors.gateExperts()[layer];
        TornadoTensor u = tensors.upExperts()[layer];
        TornadoTensor d = tensors.downExperts()[layer];
        Parallel.parallelFor(
                0,
                3 * used,
                i -> {
                    int slot = i % used;
                    int expert = selected.get(slot);
                    if (expert < 0 || expert >= count) {
                        throw new IllegalStateException(
                                "qwen4exp layer "
                                        + layer
                                        + " routed slot "
                                        + slot
                                        + " to expert "
                                        + expert
                                        + " of "
                                        + count);
                    }
                    switch (i / used) {
                        case 0 -> copy(g, gate, expert, slot);
                        case 1 -> copy(u, up, expert, slot);
                        default -> copy(d, down, expert, slot);
                    }
                });
    }

    /** The arrays the host writes before each expert graph, which the device reads in place. */
    public Object[] pools() {
        return new Object[] {gate, up, down};
    }

    private void copy(TornadoTensor source, ByteArray pool, int expert, int slot) {
        MemorySegment from = source.asByteArray().getSegment();
        long stride = from.byteSize() / count;
        MemorySegment.copy(from, expert * stride, pool.getSegment(), slot * stride, stride);
    }

    private long maxStride(TornadoTensor[] perLayer) {
        long max = 0;
        for (int l = 0; l < staged.length; l++) {
            if (staged[l]) {
                max = Math.max(max, perLayer[l].asByteArray().getSegment().byteSize() / count);
            }
        }
        return max;
    }

    /** Whether layer {@code layer}'s experts are staged. */
    public boolean stages(int layer) {
        return staged[layer];
    }

    // @formatter:off
    /**
     * Which of {@code layers} layers stage their experts: the first ones keep theirs mapped whole
     * while they fit the device's memory with the tensors that are always mapped ({@code
     * residentBytes}), and the rest are staged. {@code null} when every layer fits.
     *
     * <p>Example: on a 24 GiB M4 Pro the device reports 17.8 GB, the rest of Qwen4-35B-A3B takes
     * about 2.4 GiB and a layer's experts 0.42 GiB, so about 33 of 40 layers stay resident.
     */
    // @formatter:on
    public static boolean[] stagedLayers(
            Qwen35ExpertWeights<TornadoTensor> tensors, int layers, long residentBytes) {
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
                            - residentBytes;
            while (resident < layers) {
                long bytes =
                        tensors.gateExperts()[resident].asByteArray().getSegment().byteSize()
                                + tensors.upExperts()[resident]
                                        .asByteArray()
                                        .getSegment()
                                        .byteSize()
                                + tensors.downExperts()[resident]
                                        .asByteArray()
                                        .getSegment()
                                        .byteSize();
                if (bytes > budget) {
                    break;
                }
                budget -= bytes;
                resident++;
            }
        }
        if (resident == layers) {
            return null;
        }
        boolean[] staged = new boolean[layers];
        for (int l = resident; l < layers; l++) {
            staged[l] = true;
        }
        return staged;
    }

    /** {@code used} slots of {@code stride} bytes, on whole pages as Metal maps them in place. */
    private ByteArray pool(long stride) {
        long bytes = TornadoNativeArray.ARRAY_HEADER + stride * used;
        long rounded = (bytes + PAGE - 1) / PAGE * PAGE;
        return ByteArray.fromSegmentShallow(Arena.ofAuto().allocate(rounded, PAGE));
    }
}

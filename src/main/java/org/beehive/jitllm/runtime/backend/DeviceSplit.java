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
package org.beehive.jitllm.runtime.backend;

import java.util.Arrays;
import java.util.List;
import java.util.Optional;
import java.util.stream.IntStream;

// @formatter:off
/**
 * A model split across several devices: by layers, one pipeline stage per device, as llama.cpp's
 * {@code --split-mode layer} does it; or by tensor, every device holding a shard of every layer, as
 * {@code --split-mode tensor} does it.
 *
 * <p>Not {@code ExecutionPolicy}: which device holds which layers decides where every weight and
 * cache array is allocated, and a value that sizes or places device arrays belongs to whoever
 * allocates. It is resolved once, where the plan is built, from the properties the launcher and
 * {@code Options} set ({@code --devices}, {@code --split-mode}, {@code --tensor-split}, {@code
 * --split-transport}).
 *
 * @param devices one device per stage, as the backend's own {@code backend:device} indices
 * @param shares each stage's share of the layers, in proportion (when empty, balanced by bytes)
 * @param transport how the hidden state moves from one stage to the next
 * @param mode whether the devices hold whole layers or a shard of each
 */
// @formatter:on
public record DeviceSplit(
        List<String> devices, List<Double> shares, Transport transport, Mode mode) {

    /** How the model is shared out between the devices. */
    public enum Mode {
        /** Each device holds a run of whole layers and passes the hidden state on. */
        LAYER,
        /**
         * Each device holds a shard of every layer's weights, its own heads and columns, and the
         * devices sum their partial results with NCCL after every layer's attention and FFN.
         */
        TENSOR
    }

    /** How the hidden state crosses between devices. */
    public enum Transport {
        /** Device to device with NCCL; needs a build with the {@code nccl} profile. */
        NCCL,
        /** Through host memory, on the calling thread. */
        HOST
    }

    /** {@code --devices}: e.g. {@code 0:0,0:1}. */
    public static final String DEVICES_PROPERTY = "jitllm.pipeline.devices";

    /** {@code --tensor-split}: e.g. {@code 41,39}. */
    public static final String SHARES_PROPERTY = "jitllm.pipeline.split";

    /** {@code --split-transport}: {@code nccl} (the default) or {@code host}. */
    public static final String TRANSPORT_PROPERTY = "jitllm.pipeline.transport";

    /** {@code --split-mode}: {@code layer} (the default) or {@code tensor}. */
    public static final String MODE_PROPERTY = "jitllm.pipeline.mode";

    /** A split by layers. */
    public DeviceSplit(List<String> devices, List<Double> shares, Transport transport) {
        this(devices, shares, transport, Mode.LAYER);
    }

    public DeviceSplit {
        devices = List.copyOf(devices);
        shares = List.copyOf(shares);
        if (devices.isEmpty()) {
            throw new IllegalArgumentException("a device split needs at least one device");
        }
        if (!shares.isEmpty() && shares.size() != devices.size()) {
            throw new IllegalArgumentException(
                    "--tensor-split has "
                            + shares.size()
                            + " entries for "
                            + devices.size()
                            + " devices");
        }
        for (double share : shares) {
            if (!(share > 0)) {
                throw new IllegalArgumentException("--tensor-split entries must be > 0");
            }
        }
        for (String device : devices) {
            if (!device.matches("\\d+:\\d+")) {
                throw new IllegalArgumentException(
                        "--devices entries are backend:device indices, not " + device);
            }
        }
        if (mode == Mode.TENSOR) {
            if (!shares.isEmpty()) {
                throw new IllegalArgumentException(
                        "--tensor-split shares layers between devices; --split-mode tensor gives"
                                + " every device an equal shard of every layer");
            }
            if (transport != Transport.NCCL) {
                throw new IllegalArgumentException(
                        "--split-mode tensor sums partial results on the devices with NCCL;"
                                + " --split-transport host cannot");
            }
        }
    }

    /** The split the properties ask for, or empty when no devices are named. */
    public static Optional<DeviceSplit> fromSystemProperties() {
        String devices = System.getProperty(DEVICES_PROPERTY);
        if (devices == null || devices.isBlank()) {
            return Optional.empty();
        }
        String shares = System.getProperty(SHARES_PROPERTY);
        String transport = System.getProperty(TRANSPORT_PROPERTY, "nccl");
        String mode = System.getProperty(MODE_PROPERTY, "layer");
        return Optional.of(
                new DeviceSplit(
                        Arrays.stream(devices.split(",")).map(String::trim).toList(),
                        shares == null || shares.isBlank()
                                ? List.of()
                                : Arrays.stream(shares.split(","))
                                        .map(s -> Double.parseDouble(s.trim()))
                                        .toList(),
                        switch (transport) {
                            case "nccl" -> Transport.NCCL;
                            case "host" -> Transport.HOST;
                            default ->
                                    throw new IllegalArgumentException(
                                            "--split-transport must be nccl or host, not "
                                                    + transport);
                        },
                        switch (mode) {
                            case "layer" -> Mode.LAYER;
                            case "tensor" -> Mode.TENSOR;
                            default ->
                                    throw new IllegalArgumentException(
                                            "--split-mode must be layer or tensor, not " + mode);
                        }));
    }

    /** How many devices a split from the properties uses: 1 when none is asked for. */
    public static int requestedDeviceCount() {
        return fromSystemProperties().map(DeviceSplit::stages).orElse(1);
    }

    public int stages() {
        return devices.size();
    }

    /**
     * Stage boundaries for {@code layers} layers: stage {@code s} runs {@code [bounds[s], bounds[s
     * + 1])}. Layers are shared out in proportion to {@link #shares}, every stage keeping at least
     * one; inner boundaries then move to the nearest multiple of {@code alignment}, for a family
     * whose graphs group layers.
     */
    public int[] layerBounds(int layers, int alignment) {
        int stages = stages();
        if (layers < stages * alignment) {
            throw new IllegalArgumentException(
                    layers + " layers cannot be split across " + stages + " devices");
        }
        double[] share = new double[stages];
        for (int s = 0; s < stages; s++) {
            share[s] = shares.isEmpty() ? 1.0 : shares.get(s);
        }
        double total = Arrays.stream(share).sum();
        int[] bounds = new int[stages + 1];
        double cumulative = 0;
        for (int s = 0; s < stages; s++) {
            cumulative += share[s];
            int end = (int) Math.round(layers * cumulative / total);
            // At least one layer per stage, and room left for the stages after this one.
            end = Math.max(end, bounds[s] + 1);
            end = Math.min(end, layers - (stages - 1 - s));
            bounds[s + 1] = end;
        }
        bounds[stages] = layers;
        return alignment == 1 ? bounds : align(bounds, alignment);
    }

    /**
     * Stage boundaries for layers of {@code layerBytes} bytes each. With a {@code --tensor-split},
     * its shares decide, as {@link #layerBounds(int, int)} does. Without one, the boundaries are
     * the ones that leave the most heavily loaded device holding the fewest bytes, counting {@code
     * firstStageBytes} on the first stage (the embedding table) and {@code lastStageBytes} on the
     * last (the output projection): an equal number of layers per device is not an equal load when
     * the layers differ in size. Inner boundaries stay on multiples of {@code alignment}, every
     * stage keeping one group of layers or more.
     */
    public int[] layerBounds(
            long[] layerBytes, int alignment, long firstStageBytes, long lastStageBytes) {
        int layers = layerBytes.length;
        if (!shares.isEmpty()) {
            return layerBounds(layers, alignment);
        }
        int stages = stages();
        if (layers < stages * alignment) {
            throw new IllegalArgumentException(
                    layers + " layers cannot be split across " + stages + " devices");
        }
        long[] prefix = new long[layers + 1];
        for (int l = 0; l < layers; l++) {
            prefix[l + 1] = prefix[l] + layerBytes[l];
        }
        // Where a boundary may fall: on a multiple of the alignment, or at the end.
        int[] cut =
                IntStream.rangeClosed(0, layers)
                        .filter(b -> b % alignment == 0 || b == layers)
                        .toArray();
        int cuts = cut.length;
        // heaviest[s][i]: over stages 0..s covering layers [0, cut[i]), the lightest the heaviest
        // stage can be; from[s][i]: where stage s then starts.
        long[][] heaviest = new long[stages][cuts];
        int[][] from = new int[stages][cuts];
        for (long[] row : heaviest) {
            Arrays.fill(row, Long.MAX_VALUE);
        }
        for (int i = 1; i < cuts; i++) {
            heaviest[0][i] = prefix[cut[i]] + firstStageBytes + (stages == 1 ? lastStageBytes : 0);
        }
        for (int s = 1; s < stages; s++) {
            long extra = s == stages - 1 ? lastStageBytes : 0;
            for (int i = s + 1; i < cuts; i++) {
                for (int j = s; j < i; j++) {
                    if (heaviest[s - 1][j] == Long.MAX_VALUE) {
                        continue;
                    }
                    long stage = prefix[cut[i]] - prefix[cut[j]] + extra;
                    long load = Math.max(heaviest[s - 1][j], stage);
                    if (load < heaviest[s][i]) {
                        heaviest[s][i] = load;
                        from[s][i] = j;
                    }
                }
            }
        }
        int[] bounds = new int[stages + 1];
        bounds[stages] = layers;
        int i = cuts - 1;
        for (int s = stages - 1; s > 0; s--) {
            i = from[s][i];
            bounds[s] = cut[i];
        }
        return bounds;
    }

    /**
     * {@code bounds} with every inner boundary on a multiple of {@code group}, one group or more
     * each.
     */
    private static int[] align(int[] bounds, int group) {
        int stages = bounds.length - 1;
        int layers = bounds[stages];
        int[] aligned = bounds.clone();
        for (int s = 1; s < stages; s++) {
            int b = Math.round(bounds[s] / (float) group) * group;
            b = Math.max(b, aligned[s - 1] + group);
            b = Math.min(b, layers - (stages - s) * group);
            if (b <= aligned[s - 1] || b >= layers) {
                throw new IllegalArgumentException(
                        layers
                                + " layers cannot be split into "
                                + stages
                                + " stages on multiples of "
                                + group);
            }
            aligned[s] = b;
        }
        return aligned;
    }
}

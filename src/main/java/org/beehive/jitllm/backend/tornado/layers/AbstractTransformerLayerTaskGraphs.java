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

import java.util.ArrayList;
import java.util.List;
import java.util.function.IntPredicate;
import java.util.stream.IntStream;
import org.beehive.jitllm.backend.tornado.device.TornadoDevices;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsLayered;
import org.beehive.jitllm.backend.tornado.plan.UnifiedMemoryWeights;
import org.beehive.jitllm.backend.tornado.plan.WeightBindings;
import org.beehive.jitllm.backend.tornado.scheduling.LaneAttentionPolicy;
import org.beehive.jitllm.backend.tornado.scheduling.SchedulerType;
import org.beehive.jitllm.backend.tornado.scheduling.WorkerGridFactory;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.inference.weights.Weights;
import org.beehive.jitllm.model.Configuration;
import org.beehive.jitllm.runtime.backend.BackendId;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.ImmutableTaskGraph;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.WorkerGrid;
import uk.ac.manchester.tornado.api.common.TornadoFunctions;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;

/**
 * Abstract base class for all transformer-layer task graph implementations. Extended by model and
 * quantization-specific subclasses that provide specific implementations.
 */
public abstract class AbstractTransformerLayerTaskGraphs<W extends Weights, C extends Configuration>
        extends AbstractLayer implements TransformerLayerTaskGraphs {

    /**
     * List of TornadoVM {@link ImmutableTaskGraph}s, one per transformer layer. Built by {@link
     * #setupFFNLayers()}.
     */
    protected List<ImmutableTaskGraph> ffnLayerITGs;

    protected final W weights;
    protected final C config;

    protected String lastFFNLayerTaskGraphID;
    protected final SchedulerType schedulerType;

    /** Kernel variants selected by the session's policy, resolved once here. */
    protected final boolean packedHalf2Attention;

    /**
     * @see #packedHalf2Attention
     */
    protected final boolean scalarFp16KeyValueReads;

    protected AbstractTransformerLayerTaskGraphs(
            State state, W weights, C config, SchedulerType schedulerType) {
        super(state, weights, config);
        this.packedHalf2Attention = state.executionPolicy().packedHalf2Attention();
        this.scalarFp16KeyValueReads = state.executionPolicy().scalarFp16KeyValueReads();
        this.weights = weights;
        this.config = config;
        this.schedulerType = schedulerType;
        // the ffnLayerITGs is initialized on subclasses
        // due to some model-specific values (i.e. in Qwen3)
    }

    /** Creates the {@link ImmutableTaskGraph} list for each transformer layer. */
    protected void setupFFNLayers() {
        int numLayers = config.numberOfLayers();
        int perGraph = layersPerGraph();
        if (perGraph <= 1) {
            this.ffnLayerITGs =
                    IntStream.range(firstLayer, endLayer(numLayers))
                            .mapToObj(this::setupFFNLayer)
                            .toList();
            return;
        }
        int end = endLayer(numLayers);
        List<ImmutableTaskGraph> graphs =
                new ArrayList<>((end - firstLayer + perGraph - 1) / perGraph);
        for (int first = firstLayer; first < end; first += perGraph) {
            int last = Math.min(first + perGraph, end) - 1;
            TaskGraph graph = null;
            for (int layer = first; layer <= last; layer++) {
                graph = appendFFNLayer(graph, layer);
            }
            lastFFNLayerTaskGraphID = graph.getTaskGraphName();
            graphs.add(graph.snapshot());
        }
        this.ffnLayerITGs = List.copyOf(graphs);
    }

    // @formatter:off
    /**
     * How many adjacent transformer layers one layer graph holds.
     *
     * <p>One by default. A family that returns more gets the same tasks, in the same order, over
     * the same buffers, submitted in fewer graphs, and since every graph submission ends in a
     * device wait, fewer of them is the point. Such a family implements {@link #appendFFNLayer},
     * names its graphs and tasks through {@link #layerGraphName} and {@link #layerTaskPrefix}, and
     * binds the buffers shared with the previous graph only in the layer that opens a graph. Groups
     * start at the stack's first layer, so a pipeline stage's groups never cross into the next
     * stage. Not user-settable: the grouping is a property of a family's plan.
     */
    // @formatter:on
    protected int layersPerGraph() {
        return 1;
    }

    /** The graph holding {@code layerIndex}, named for the first layer in it. */
    protected String layerGraphName(int layerIndex) {
        return GraphNames.layer(layerIndex - (layerIndex - firstLayer) % layersPerGraph());
    }

    /**
     * What keeps the layers of one graph from claiming each other's task names. A grid key is
     * {@code graphName.taskName}; the first layer of a graph keeps the bare names, so an ungrouped
     * graph's keys are the ones it always had.
     */
    protected String layerTaskPrefix(int layerIndex) {
        int slot = (layerIndex - firstLayer) % layersPerGraph();
        return slot == 0 ? "" : "l" + slot + "_";
    }

    /** Whether {@code layerIndex} opens its graph, and so binds what the graph shares. */
    protected boolean opensGraph(int layerIndex) {
        return (layerIndex - firstLayer) % layersPerGraph() == 0;
    }

    /**
     * Layer {@code layerIndex}'s tasks, in a new graph when {@code existing} is null and appended
     * to {@code existing} otherwise. Implemented by the families whose {@link #layersPerGraph} is
     * more than one.
     */
    protected TaskGraph appendFFNLayer(TaskGraph existing, int layerIndex) {
        throw new UnsupportedOperationException(
                getClass().getSimpleName() + " builds one layer per graph");
    }

    /**
     * First layer this stack builds. Zero unless the stack is one stage of a pipeline split across
     * devices, in which case it builds layers {@code [firstLayer, endLayer)}.
     */
    protected int firstLayer = 0;

    /** One past the last layer this stack builds, or -1 for every remaining layer. */
    protected int endLayer = -1;

    /**
     * Restricts this stack to layers {@code [first, end)}. Called by a subclass constructor before
     * {@link #setupFFNLayers()}.
     */
    protected void restrictToLayers(int first, int end) {
        if (first < 0 || end > config.numberOfLayers() || first >= end) {
            throw new IllegalArgumentException(
                    "layer range ["
                            + first
                            + ", "
                            + end
                            + ") outside the model's "
                            + config.numberOfLayers()
                            + " layers");
        }
        this.firstLayer = first;
        this.endLayer = end;
    }

    protected int endLayer(int numLayers) {
        return endLayer < 0 ? numLayers : endLayer;
    }

    /**
     * The index a layer uses in the key/value cache. A stage's cache holds only its own layers, so
     * the index is relative to the first one.
     */
    protected int keyValueLayer(int layerIndex) {
        return layerIndex - firstLayer;
    }

    /**
     * Creates the task graph for a specific transformer layer and produces the {@link
     * ImmutableTaskGraph}. In addition, it stores the task graph ID of the last layer for use by
     * the {@link AbstractLogitsTaskGraph}.
     */
    private ImmutableTaskGraph setupFFNLayer(int layerIndex) {
        TaskGraph tg = createFFNLayerTaskGraph(layerIndex);

        if (layerIndex == endLayer(config.numberOfLayers()) - 1) {
            lastFFNLayerTaskGraphID = tg.getTaskGraphName();
        }

        return tg.snapshot();
    }

    /** Model and quantization-specific implementation of the transformer-layer task graph. */
    protected abstract TaskGraph createFFNLayerTaskGraph(int layerIndex);

    public List<ImmutableTaskGraph> getFFNLayerImmutableTaskGraphs() {
        return ffnLayerITGs;
    }

    /**
     * Returns the task graph ID of the last transformer layer. Used by the logits task graph to
     * chain its consumeFromDevice call.
     */
    public String getLastFFNLayerTaskGraphID() {
        return lastFFNLayerTaskGraphID;
    }

    /**
     * Configures the attention mechanism based on hardware scheduler type.
     *
     * <p>- NVIDIA hardware: Uses Flash Attention for optimized performance - NON_NVIDIA hardware:
     * Uses parallel head processing
     *
     * <p>This method should be called during task graph setup in subclasses.
     *
     * @return true if final normalization step should be used (NON_NVIDIA), false otherwise
     */
    protected boolean shouldUseFinalNormalization() {
        return schedulerType == SchedulerType.NON_NVIDIA;
    }

    /**
     * Gives the {@code attn_rms_finalize} and {@code ffn_rms_finalize} tasks of one layer, named
     * {@code prefix + "attn_rms_finalize"}, their one thread, when the layer has them. The kernel
     * works on thread 0 only.
     */
    protected void addRmsFinalizeWorkers(GridScheduler scheduler, String prefix) {
        if (shouldUseFinalNormalization()) {
            WorkerGrid single = WorkerGridFactory.createSingleWorker();
            scheduler.addWorkerGrid(prefix + "attn_rms_finalize", single);
            scheduler.addWorkerGrid(prefix + "ffn_rms_finalize", single);
        }
    }

    /**
     * RMS-reduction kernel for the {@code *_rms_reduce} tasks.
     *
     * <p>{@code reductionOneBlockWithLayer} splits the sum of squares across workgroups and then
     * has workgroup 0 combine the partial sums <em>inside the same kernel</em>, with no
     * inter-workgroup synchronization. That combine is only safe when a separate {@code
     * reductionFinalNormalization} task recomputes the scale afterwards, which the NON_NVIDIA path
     * does and the NVIDIA path does not. On the NVIDIA path the race made FP16 decode
     * non-deterministic in ~11% of otherwise identical executions (Q8_0 won the same race more
     * often, so it looked clean). Reducing in a single workgroup removes the cross-workgroup
     * dependency entirely.
     */
    protected TornadoFunctions.Task6<KernelContext, FloatArray, FloatArray, Integer, Float, Integer>
            rmsReduceKernel() {
        return shouldUseFinalNormalization()
                ? TransformerComputeKernelsLayered::reductionOneBlockWithLayer
                : TransformerComputeKernelsLayered::reductionOneBlockWithLayerSingleGroup;
    }

    /**
     * Worker grid matching {@link #rmsReduceKernel()}: the multi-workgroup grid on the NON_NVIDIA
     * path, one workgroup ({@code global == local == state.localSize}) on the NVIDIA path.
     */
    protected WorkerGrid rmsReduceWorker(WorkerGrid multiWorkgroupWorker) {
        return shouldUseFinalNormalization()
                ? multiWorkgroupWorker
                : WorkerGridFactory.createRmsNormWorker(state.localSize, state.localSize);
    }

    /**
     * Whether this layer stack should use the half-precision KV cache: requested via {@code
     * -Djitllm.kvcache.fp16=true}, allocated by the model state, and running on the NVIDIA path or
     * on Metal, where the FP16 kernels each family selects were checked against FP32 ({@code
     * GpuFp16Kv*AccelTest}). The packed accessors need even element indices, which holds for the
     * (even) headSize/kvDim of the supported models.
     */
    protected boolean useFp16KVCache() {
        return state.usesFp16KeyValueCache()
                && (schedulerType == SchedulerType.NVIDIA || metalBackend());
    }

    /** Whether the plan runs on the Metal backend. */
    protected static boolean metalBackend() {
        return TornadoDevices.current().backend().equals(BackendId.METAL);
    }

    /**
     * Whether split-KV decode attention runs the lane-cooperative kernel for {@code headSize}: an
     * FP16 cache, no request for the packed-half2 variant, and a head width {@link
     * LaneAttentionPolicy} has a kernel for. The policy also picks that kernel and its grid.
     */
    protected boolean laneAttention(int headSize) {
        return laneAttention(headSize, LaneAttentionPolicy::laneCooperativeAttention);
    }

    /**
     * {@link #laneAttention(int)} with the policy question a family needs answered, e.g. {@link
     * LaneAttentionPolicy#scaledLaneCooperativeAttention} for one whose scores are not scaled by
     * {@code 1/sqrt(headSize)}.
     */
    protected boolean laneAttention(int headSize, IntPredicate kernelFor) {
        return useFp16KVCache() && !packedHalf2Attention && kernelFor.test(headSize);
    }

    // ── Binding a layer's weights from the batched-prefill graph that uploaded them ──────────

    // @formatter:off
    /**
     * {@code layerWeights} split into the ones this graph binds from {@code source}, the graph that
     * already uploaded them, and the ones it uploads itself: {@code [consumed, uploaded]}.
     *
     * <p>{@code consumeFromDevice} only aliases a buffer the producer graph really has. TornadoVM
     * builds a graph out of its tasks' argument lists, so a weight the producer declares but passes
     * to no task is never allocated or uploaded there, and consuming it here yields a buffer
     * nothing ever wrote — silently, with no diagnostic. A weight the prefill graphs replaced with
     * their own copy ({@link WeightBindings#replaced}) is therefore uploaded here instead. Example:
     * under MLX, Q8_0 projections are read as FP16 copies, so this graph uploads {@code wq}. A
     * weight matches by identity, as a tensor or as its native array.
     *
     * @param source the producer graph, or {@code null} when this graph uploads every weight
     */
    // @formatter:on
    protected final Object[][] weightBinding(String source, int layerIndex, Object[] layerWeights) {
        if (source == null) {
            return new Object[][] {NO_WEIGHTS, layerWeights};
        }
        WeightBindings bindings = state.workspace.weightBindings;
        List<Object> consumed = new ArrayList<>(layerWeights.length);
        List<Object> uploaded = new ArrayList<>();
        for (Object w : layerWeights) {
            (bindings.replaced(w) ? uploaded : consumed).add(w);
        }
        return new Object[][] {consumed.toArray(), uploaded.toArray()};
    }

    /**
     * Binds {@code layerWeights} into {@code graph}: those {@code source} provides consumed from
     * it, the rest uploaded once ({@link #weightBinding}).
     */
    protected final void bindLayerWeights(
            TaskGraph graph, String source, int layerIndex, Object[] layerWeights) {
        layerWeights = UnifiedMemoryWeights.consume(graph, state.workspace, layerWeights);
        Object[][] binding = weightBinding(source, layerIndex, layerWeights);
        if (binding[0].length > 0) {
            graph.consumeFromDevice(source, binding[0]);
        }
        if (binding[1].length > 0) {
            graph.transferToDevice(
                    uk.ac.manchester.tornado.api.enums.DataTransferMode.FIRST_EXECUTION,
                    binding[1]);
        }
    }

    /**
     * Adds {@code layerWeights} to {@code graph}. A weight another graph already uploaded (see
     * {@link org.beehive.jitllm.backend.tornado.plan.WeightBindings}) is reused from that graph;
     * the others are uploaded here and recorded.
     *
     * <p>Example: with batched prefill, decode reuses the weights {@code batchPrefillLayer_<i>}
     * uploaded. Under MLX, prefill does not record the projections MLX replaces with its own
     * copies, so decode uploads those itself.
     */
    protected final void bindLayerWeights(TaskGraph graph, Object[] layerWeights) {
        layerWeights = UnifiedMemoryWeights.consume(graph, state.workspace, layerWeights);
        var bindings = state.workspace.weightBindings;
        java.util.Map<String, List<Object>> consumed = new java.util.LinkedHashMap<>();
        List<Object> uploaded = new ArrayList<>();
        for (Object w : layerWeights) {
            String owner = bindings.owner(w);
            if (owner == null) {
                uploaded.add(w);
            } else {
                consumed.computeIfAbsent(owner, o -> new ArrayList<>()).add(w);
            }
        }
        consumed.forEach((owner, weights) -> graph.consumeFromDevice(owner, weights.toArray()));
        if (!uploaded.isEmpty()) {
            graph.transferToDevice(
                    uk.ac.manchester.tornado.api.enums.DataTransferMode.FIRST_EXECUTION,
                    uploaded.toArray());
            uploaded.forEach(w -> bindings.record(w, graph.getTaskGraphName()));
        }
    }

    private static final Object[] NO_WEIGHTS = new Object[0];
}

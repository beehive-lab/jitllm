package org.beehive.jitllm.backend.tornado;

import java.util.ArrayList;
import java.util.List;
import java.util.stream.IntStream;
import org.beehive.jitllm.backend.tornado.device.TornadoDevices;
import org.beehive.jitllm.backend.tornado.layers.AbstractLogitsTaskGraph;
import org.beehive.jitllm.backend.tornado.layers.Activation;
import org.beehive.jitllm.backend.tornado.layers.Glm5NextTensorParallelLayers;
import org.beehive.jitllm.backend.tornado.layers.GraphNames;
import org.beehive.jitllm.backend.tornado.layers.PackedQ8_0LogitsLayer;
import org.beehive.jitllm.backend.tornado.layers.TransformerLayerTaskGraphs;
import org.beehive.jitllm.backend.tornado.layers.type.q8_0.LlamaQ8_0TensorParallelLayers;
import org.beehive.jitllm.backend.tornado.plan.ExecutionMode;
import org.beehive.jitllm.backend.tornado.plan.ForwardPlanFactory;
import org.beehive.jitllm.backend.tornado.plan.prepacking.WeightPrepackingTaskGraphs;
import org.beehive.jitllm.backend.tornado.scheduling.SchedulerDetectionService;
import org.beehive.jitllm.backend.tornado.scheduling.SchedulerType;
import org.beehive.jitllm.backend.tornado.tensorparallel.Glm5NextTensorShards;
import org.beehive.jitllm.backend.tornado.tensorparallel.LlamaTensorShards;
import org.beehive.jitllm.backend.tornado.tensorparallel.TensorParallelCollectives;
import org.beehive.jitllm.inference.state.Glm5NextState;
import org.beehive.jitllm.inference.state.LlamaState;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.inference.weights.tornado.Glm5NextTornadoWeights;
import org.beehive.jitllm.inference.weights.tornado.LlamaTornadoWeights;
import org.beehive.jitllm.inference.weights.tornado.TornadoWeights;
import org.beehive.jitllm.model.Configuration;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.model.glm5next.Glm5NextConfiguration;
import org.beehive.jitllm.model.llama.LlamaConfiguration;
import org.beehive.jitllm.runtime.backend.DeviceSplit;
import org.beehive.jitllm.runtime.backend.ExecutionInfo;
import org.beehive.jitllm.runtime.backend.TensorShard;
import org.beehive.jitllm.runtime.metrics.MetricsSink;
import org.beehive.jitllm.runtime.tensor.DataType;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.ImmutableTaskGraph;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.common.TornadoDevice;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;

// @formatter:off
/**
 * A model split by tensor across several devices ({@code --split-mode tensor}): every device holds
 * a shard of every layer and runs every layer, the devices summing their partial results with an
 * all-reduce after each layer's attention and FFN.
 *
 * <pre>
 *   device d:  embedding ── layers 0 .. n-1 on its own heads and hidden units ── [logits on device 0]
 *                                  ▲ all-reduce ▼  twice a layer, with every other device
 * </pre>
 *
 * <p>Every device keeps the whole residual stream and computes the embedding and the norms itself;
 * device 0 also computes the logits. The plans run together, one thread per device, since each
 * all-reduce waits on its device for the others ({@link TensorParallelCollectives}).
 *
 * <p>A prototype: Llama-architecture Q8_0 models, one token at a time (decode, and the prompt read
 * token by token). Each device holds a copy of its shard of the weights, made at load.
 */
// @formatter:on
public final class TornadoVMMasterPlanTensorParallel implements TornadoVMMasterPlan {

    private static final System.Logger LOGGER =
            System.getLogger(TornadoVMMasterPlanTensorParallel.class.getName());

    private final State state;
    private final TornadoDevice[] devices;
    private final TensorParallelCollectives collectives;
    private final State[] states;
    private final TornadoExecutionPlan[] plans;
    private final int[][] tokenGraphs;

    /** Each device's layer graph in its plan: the one that binds its recurrent state. */
    private final int[] layerGraphs;

    private final Runnable[] prepacking;
    private boolean released;

    public TornadoVMMasterPlanTensorParallel(
            State state, Model model, DeviceSplit split, MetricsSink sink) {
        this.state = state;
        boolean llama =
                model.configuration() instanceof LlamaConfiguration
                        && model.weights() instanceof LlamaTornadoWeights;
        boolean glm =
                model.configuration() instanceof Glm5NextConfiguration
                        && model.weights() instanceof Glm5NextTornadoWeights;
        if (!(llama || glm) || model.weights().dataType() != DataType.Q8_0) {
            throw new UnsupportedOperationException(
                    "--split-mode tensor runs Llama-architecture and GLM-5 Next Q8_0 models so far,"
                            + " not "
                            + model.configuration().getClass().getSimpleName()
                            + " / "
                            + model.weights().dataType());
        }
        if (ExecutionMode.of(state.executionPolicy()) != ExecutionMode.STANDARD) {
            throw new UnsupportedOperationException(
                    "--split-mode tensor reads the prompt one token at a time so far; drop"
                            + " --batch-prefill-size and --with-prefill-decode");
        }
        this.devices = TornadoVMMasterPlanPipeline.stageDevices(split);
        int ranks = devices.length;
        SchedulerType schedulerType = SchedulerDetectionService.determineSchedulerType(model);
        this.collectives = TensorParallelCollectives.create(devices);
        this.states = new State[ranks];
        this.plans = new TornadoExecutionPlan[ranks];
        this.tokenGraphs = new int[ranks][];
        this.prepacking = new Runnable[ranks];
        this.layerGraphs = new int[ranks];
        try {
            long shards = System.nanoTime();
            TornadoWeights[] shardWeights =
                    glm
                            ? Glm5NextTensorShards.weights(
                                    (Glm5NextTornadoWeights) model.weights(),
                                    (Glm5NextConfiguration) model.configuration(),
                                    ranks)
                            : LlamaTensorShards.weights(
                                    (LlamaTornadoWeights) model.weights(),
                                    (LlamaConfiguration) model.configuration(),
                                    ranks);
            startup("weight shards", shards);
            for (int r = 0; r < ranks; r++) {
                int rank = r;
                long built = System.nanoTime();
                TornadoDevices.building(
                        TornadoDevices.of(devices[r]),
                        () -> {
                            buildRank(rank, model, shardWeights[rank], schedulerType);
                            return null;
                        });
                startup("device " + rank + " plan", built);
            }
            long prepacked = System.nanoTime();
            for (Runnable p : prepacking) {
                if (p != null) {
                    p.run();
                }
            }
            startup("weight prepacking", prepacked);
            long first = System.nanoTime();
            forceCopyInReadOnlyData();
            startup("first step (uploads, compilation, graph capture)", first);
        } catch (RuntimeException | Error e) {
            try {
                freeTornadoExecutionPlan();
            } catch (RuntimeException | Error suppressed) {
                e.addSuppressed(suppressed);
            }
            throw e;
        }
    }

    private void buildRank(
            int rank, Model model, TornadoWeights shardWeights, SchedulerType schedulerType) {
        Configuration config = model.configuration();
        TensorShard shard = new TensorShard(rank, devices.length);
        State rankState =
                ForwardPlanFactory.stageState(
                        model, state, 0, model.configuration().numberOfLayers(), 1);
        // The token loop writes the embedding row into the session's state; every device reads it.
        rankState.workspace.embeddingX = state.workspace.embeddingX;
        states[rank] = rankState;

        GridScheduler scheduler = new GridScheduler();
        List<ImmutableTaskGraph> inference = new ArrayList<>();
        Activation activation =
                new Activation(GraphNames.ACTIVATION_UPDATE, rankState, shardWeights, config);
        inference.add(activation.getImmutableTaskGraph());
        activation.updateGridScheduler(scheduler);
        int layerGraph = inference.size();
        TransformerLayerTaskGraphs layers =
                shardLayers(rankState, shardWeights, config, schedulerType, shard);
        inference.addAll(layers.getFFNLayerImmutableTaskGraphs());
        layers.updateGridScheduler(scheduler);
        if (shard.leads()) {
            AbstractLogitsTaskGraph logits =
                    new PackedQ8_0LogitsLayer(
                            rankState,
                            shardWeights,
                            config,
                            layers.getLastFFNLayerTaskGraphID(),
                            schedulerType);
            inference.add(logits.getImmutableTaskGraph());
            logits.updateGridScheduler(scheduler);
        }

        // Prepacking graphs first, run once at load; the token program is the rest.
        WeightPrepackingTaskGraphs rankPrepacking = rankState.workspace.prepacker.buildTaskGraphs();
        rankPrepacking.updateGridScheduler(scheduler);
        List<ImmutableTaskGraph> graphs = new ArrayList<>(rankPrepacking.getImmutableTaskGraphs());
        int first = graphs.size();
        graphs.addAll(inference);
        tokenGraphs[rank] = IntStream.range(first, graphs.size()).toArray();
        layerGraphs[rank] = first + layerGraph;

        TornadoExecutionPlan plan =
                new TornadoExecutionPlan(graphs.toArray(new ImmutableTaskGraph[0]));
        plans[rank] = plan;
        if (rankPrepacking.graphCount() > 0) {
            prepacking[rank] = () -> rankPrepacking.run(plan, scheduler);
        }
        plan.withDevice(devices[rank]).withGridScheduler(scheduler);
        if (TornadoVMMasterPlan.CUDA_GRAPHS) {
            for (int graph : tokenGraphs[rank]) {
                plan.withGraph(graph).withCUDAGraph();
            }
            plan.withAllGraphs();
        }
        plan.withStagedTransfers();
        plan.withPreCompilation();
    }

    /** With {@code --verbose}, how long a step of building the split took. */
    private static void startup(String what, long since) {
        if (Boolean.getBoolean("jitllm.verbose")) {
            LOGGER.log(
                    System.Logger.Level.INFO,
                    () ->
                            String.format(
                                    "[tensor split] %s: %.1f s",
                                    what, (System.nanoTime() - since) / 1e9));
        }
    }

    /** Device {@code shard}'s layers: its own heads, hidden units and experts of every layer. */
    private TransformerLayerTaskGraphs shardLayers(
            State rankState,
            TornadoWeights shardWeights,
            Configuration config,
            SchedulerType schedulerType,
            TensorShard shard) {
        if (config instanceof Glm5NextConfiguration glm) {
            return new Glm5NextTensorParallelLayers(
                    (Glm5NextState) rankState,
                    (Glm5NextTornadoWeights) shardWeights,
                    Glm5NextTensorShards.configuration(glm, shard),
                    schedulerType,
                    shard,
                    collectives);
        }
        LlamaConfiguration llama = (LlamaConfiguration) config;
        return new LlamaQ8_0TensorParallelLayers(
                (LlamaState) rankState,
                (LlamaTornadoWeights) shardWeights,
                LlamaTensorShards.configuration(llama, shard.ranks()),
                llama,
                schedulerType,
                shard,
                collectives);
    }

    @Override
    public ExecutionInfo executionInfo() {
        StringBuilder description = new StringBuilder("tensor split (nccl):");
        for (TornadoDevice device : devices) {
            description.append(' ').append(device.getDeviceName());
        }
        return PlanDiagnostics.describe(
                state, description.toString(), 1, "JIT kernels", "JIT kernels");
    }

    @Override
    public TornadoExecutionPlan createExecutionPlan() {
        return plans[0];
    }

    @Override
    public void forceCopyInReadOnlyData() {
        // One full step uploads every FIRST_EXECUTION buffer, the weights among them.
        for (State rankState : states) {
            rankState.workspace.wrapX.clear();
            rankState.resetPositionHolder();
        }
        collectives.execute(plans, tokenGraphs, TornadoVMMasterPlan.CUDA_GRAPHS);
    }

    @Override
    public FloatArray tornadoVMForwardDecode(int position) {
        for (State rankState : states) {
            var workspace = rankState.workspace;
            rankState.setPosition(position);
            workspace.temp.clear();
            workspace.tempFFN.clear();
            workspace.tempLogits.clear();
        }
        collectives.execute(plans, tokenGraphs, TornadoVMMasterPlan.CUDA_GRAPHS);
        State lead = states[0];
        state.workspace.sampledToken.set(0, lead.workspace.sampledToken.get(0));
        return lead.workspace.wrapLogits;
    }

    @Override
    public void resetSequenceState() {
        // Zero each device's recurrent state (GLM's KDA convolution and delta states, its own
        // heads' part) on the host and on the device, through the layer graph that binds it. A
        // key/value or latent cache is overwritten position by position.
        for (int r = 0; r < states.length; r++) {
            if (states[r] != null) {
                TornadoVMMasterPlan.resetSequenceState(plans[r], states[r], layerGraphs[r]);
            }
        }
    }

    @Override
    public void freeTornadoExecutionPlan() {
        if (released) {
            return;
        }
        released = true;
        collectives.close(
                () -> {
                    for (TornadoExecutionPlan plan : plans) {
                        if (plan != null) {
                            plan.freeDeviceMemory();
                            try {
                                plan.close();
                            } catch (
                                    uk.ac.manchester.tornado.api.exceptions
                                                    .TornadoExecutionPlanException
                                            e) {
                                throw new IllegalStateException(e);
                            }
                        }
                    }
                });
    }
}

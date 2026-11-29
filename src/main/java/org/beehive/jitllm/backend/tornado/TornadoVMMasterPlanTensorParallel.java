package org.beehive.jitllm.backend.tornado;

import java.util.ArrayList;
import java.util.List;
import java.util.stream.IntStream;
import org.beehive.jitllm.backend.tornado.device.TornadoDevices;
import org.beehive.jitllm.backend.tornado.layers.AbstractLogitsTaskGraph;
import org.beehive.jitllm.backend.tornado.layers.Activation;
import org.beehive.jitllm.backend.tornado.layers.GraphNames;
import org.beehive.jitllm.backend.tornado.layers.PackedQ8_0LogitsLayer;
import org.beehive.jitllm.backend.tornado.layers.type.q8_0.LlamaQ8_0TensorParallelLayers;
import org.beehive.jitllm.backend.tornado.plan.ExecutionMode;
import org.beehive.jitllm.backend.tornado.plan.ForwardPlanFactory;
import org.beehive.jitllm.backend.tornado.plan.prepacking.WeightPrepackingTaskGraphs;
import org.beehive.jitllm.backend.tornado.scheduling.SchedulerDetectionService;
import org.beehive.jitllm.backend.tornado.scheduling.SchedulerType;
import org.beehive.jitllm.backend.tornado.tensorparallel.LlamaTensorShards;
import org.beehive.jitllm.backend.tornado.tensorparallel.TensorParallelCollectives;
import org.beehive.jitllm.inference.state.LlamaState;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.inference.weights.tornado.LlamaTornadoWeights;
import org.beehive.jitllm.model.Model;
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

    private final State state;
    private final TornadoDevice[] devices;
    private final TensorParallelCollectives collectives;
    private final State[] states;
    private final TornadoExecutionPlan[] plans;
    private final int[][] tokenGraphs;
    private final Runnable[] prepacking;
    private boolean released;

    public TornadoVMMasterPlanTensorParallel(
            State state, Model model, DeviceSplit split, MetricsSink sink) {
        this.state = state;
        if (!(model.configuration() instanceof LlamaConfiguration config)
                || !(model.weights() instanceof LlamaTornadoWeights weights)
                || model.weights().dataType() != DataType.Q8_0) {
            throw new UnsupportedOperationException(
                    "--split-mode tensor runs Llama-architecture Q8_0 models so far, not "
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
        LlamaConfiguration shardConfig = LlamaTensorShards.configuration(config, ranks);
        SchedulerType schedulerType = SchedulerDetectionService.determineSchedulerType(model);
        this.collectives = TensorParallelCollectives.create(devices);
        this.states = new State[ranks];
        this.plans = new TornadoExecutionPlan[ranks];
        this.tokenGraphs = new int[ranks][];
        this.prepacking = new Runnable[ranks];
        try {
            long shards = System.nanoTime();
            LlamaTornadoWeights[] shardWeights = LlamaTensorShards.weights(weights, config, ranks);
            startup("weight shards", shards);
            for (int r = 0; r < ranks; r++) {
                int rank = r;
                long built = System.nanoTime();
                TornadoDevices.building(
                        TornadoDevices.of(devices[r]),
                        () -> {
                            buildRank(
                                    rank,
                                    model,
                                    config,
                                    shardWeights[rank],
                                    shardConfig,
                                    schedulerType);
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
            int rank,
            Model model,
            LlamaConfiguration config,
            LlamaTornadoWeights shardWeights,
            LlamaConfiguration shardConfig,
            SchedulerType schedulerType) {
        TensorShard shard = new TensorShard(rank, devices.length);
        LlamaState rankState =
                (LlamaState)
                        ForwardPlanFactory.stageState(model, state, 0, config.numberOfLayers(), 1);
        // The token loop writes the embedding row into the session's state; every device reads it.
        rankState.workspace.embeddingX = state.workspace.embeddingX;
        states[rank] = rankState;

        GridScheduler scheduler = new GridScheduler();
        List<ImmutableTaskGraph> inference = new ArrayList<>();
        Activation activation =
                new Activation(GraphNames.ACTIVATION_UPDATE, rankState, shardWeights, config);
        inference.add(activation.getImmutableTaskGraph());
        activation.updateGridScheduler(scheduler);
        LlamaQ8_0TensorParallelLayers layers =
                new LlamaQ8_0TensorParallelLayers(
                        rankState,
                        shardWeights,
                        shardConfig,
                        config,
                        schedulerType,
                        shard,
                        collectives);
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
            System.err.printf(
                    "[tensor split] %s: %.1f s%n", what, (System.nanoTime() - since) / 1e9);
        }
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
        // A Llama layer keeps no recurrent state: its key/value cache is overwritten position by
        // position.
        for (State rankState : states) {
            if (rankState != null) {
                rankState.resetSequenceState();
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

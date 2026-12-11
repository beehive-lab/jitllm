package org.beehive.jitllm.backend.tornado.layers;

import org.beehive.jitllm.backend.tornado.kernels.TensorParallelKernels;
import org.beehive.jitllm.backend.tornado.scheduling.SchedulerType;
import org.beehive.jitllm.backend.tornado.tensorparallel.TensorParallelCollectives;
import org.beehive.jitllm.inference.state.Glm5NextState;
import org.beehive.jitllm.inference.weights.tornado.Glm5NextTornadoWeights;
import org.beehive.jitllm.model.glm5next.Glm5NextConfiguration;
import org.beehive.jitllm.runtime.backend.TensorShard;
import uk.ac.manchester.tornado.api.TaskGraph;

// @formatter:off
/**
 * One device's decode layers of a GLM-5 Next model split by tensor ({@code --split-mode tensor}).
 *
 * <p>Built on the shard's configuration ({@code Glm5NextTensorShards.configuration}): the KDA and
 * sparse-attention heads, the dense FFN's hidden units and so every task over them run on the
 * device's own part unchanged. What every device computes whole stays whole: the residual streams
 * and their mixing, the norms, the latent compression and its cache, the indexer and the router.
 * The device holds a run of the routed experts and runs only those it holds; the shared expert runs
 * on the first device.
 *
 * <p>A sublayer's output, {@code branch}, is then a partial sum on every device, and an all-reduce
 * makes it the whole sublayer's before it is mixed into the streams:
 *
 * <pre>
 *   streams ── mix, norm ── attention (own heads) ──────────── branch ── all-reduce ── expand ──
 *   streams ── mix, norm ── router ── own experts (+ shared on device 0) ── branch ── all-reduce ── expand ──
 * </pre>
 */
// @formatter:on
public final class Glm5NextTensorParallelLayers extends Glm5NextLayers {

    private final TensorShard shard;
    private final TensorParallelCollectives collectives;
    private final int expertCount;

    public Glm5NextTensorParallelLayers(
            Glm5NextState state,
            Glm5NextTornadoWeights shardWeights,
            Glm5NextConfiguration shardConfig,
            SchedulerType schedulerType,
            TensorShard shard,
            TensorParallelCollectives collectives) {
        this(
                state,
                shardWeights,
                shardConfig,
                schedulerType,
                shard,
                collectives,
                GraphNames.ACTIVATION_UPDATE,
                null);
    }

    /**
     * The decode layers of a plan that also prefills in batches: they take the embedding from
     * {@code activationGraphName} and the caches and weights from {@code prefill}'s graph.
     */
    public Glm5NextTensorParallelLayers(
            Glm5NextState state,
            Glm5NextTornadoWeights shardWeights,
            Glm5NextConfiguration shardConfig,
            SchedulerType schedulerType,
            TensorShard shard,
            TensorParallelCollectives collectives,
            String activationGraphName,
            Glm5NextBatchPrefillLayers prefill) {
        super(
                state,
                shardWeights,
                shardConfig,
                schedulerType,
                activationGraphName,
                prefill,
                0,
                shardConfig.numberOfLayers(),
                false);
        this.shard = shard;
        this.collectives = collectives;
        this.expertCount = shardConfig.expertCount();
        setupFFNLayers();
    }

    @Override
    protected void expertsChosen(TaskGraph g, int l) {
        TensorShard.Range own = shard.experts(expertCount);
        var ws = state.workspace;
        task(
                g,
                l,
                "experts_local",
                groups(1, 32),
                t ->
                        g.task(
                                t,
                                TensorParallelKernels::localExperts,
                                context,
                                ws.wrapSelectedExperts,
                                ws.wrapRoutingWeights,
                                own.start(),
                                own.count(),
                                config.expertsUsed()));
    }

    @Override
    protected void branchComputed(TaskGraph g, int l, String sublayer) {
        collectives.addAllReduce(
                g, "l" + l + "_" + sublayer + "_all_reduce", state.workspace.glm5next.branch);
    }
}

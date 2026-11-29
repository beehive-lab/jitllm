package org.beehive.jitllm.backend.tornado.layers;

import org.beehive.jitllm.backend.tornado.kernels.TensorParallelKernels;
import org.beehive.jitllm.backend.tornado.tensorparallel.TensorParallelCollectives;
import org.beehive.jitllm.inference.state.Glm5NextState;
import org.beehive.jitllm.inference.weights.tornado.Glm5NextTornadoWeights;
import org.beehive.jitllm.model.glm5next.Glm5NextConfiguration;
import org.beehive.jitllm.runtime.backend.TensorShard;
import uk.ac.manchester.tornado.api.TaskGraph;

// @formatter:off
/**
 * One device's batched prefill layers of a GLM-5 Next model split by tensor ({@code --split-mode
 * tensor}): the chunk's rows through the device's own heads, hidden units and experts, as {@link
 * Glm5NextTensorParallelLayers} does for one token.
 *
 * <p>Every row's experts are chosen on every device, the same; the device keeps the assignments to
 * the experts it holds, under their local ids, and moves the rest, weight 0, to an expert bucket
 * outside its stacks' ranges, which the grouped expert kernels skip; where the experts run every
 * slot instead (models too narrow for the grouped kernels), the rest go to an owned expert. The
 * shared expert runs on the first device. Each sublayer's chunk output, {@code branch}, is a
 * partial sum on every device, and an all-reduce makes it whole before it is mixed into the
 * streams.
 */
// @formatter:on
public final class Glm5NextTensorParallelBatchPrefillLayers extends Glm5NextBatchPrefillLayers {

    private final TensorShard shard;
    private final TensorParallelCollectives collectives;
    private final Glm5NextConfiguration shardConfig;

    public Glm5NextTensorParallelBatchPrefillLayers(
            Glm5NextState state,
            Glm5NextTornadoWeights shardWeights,
            Glm5NextConfiguration shardConfig,
            int batch,
            TensorShard shard,
            TensorParallelCollectives collectives) {
        super(state, shardWeights, shardConfig, batch, 0, shardConfig.numberOfLayers(), false);
        this.shard = shard;
        this.collectives = collectives;
        this.shardConfig = shardConfig;
        buildGraph();
    }

    @Override
    protected void expertsChosen(TaskGraph g, int l, boolean grouped) {
        TensorShard.Range own = shard.experts(shardConfig.expertCount());
        var b = ((Glm5NextState) state()).workspace.glm5nextBatch;
        int rows = batch();
        task(
                g,
                "l" + l + "_experts_local",
                lanes(rows, 128),
                t ->
                        g.task(
                                t,
                                TensorParallelKernels::localExpertsBatch,
                                context,
                                b.expertIds,
                                b.expertWeights,
                                own.start(),
                                own.count(),
                                shardConfig.expertsUsed(),
                                rows,
                                grouped ? own.count() : -1));
    }

    @Override
    protected void branchComputed(TaskGraph g, int l, String sublayer) {
        var b = ((Glm5NextState) state()).workspace.glm5nextBatch;
        collectives.addAllReduce(g, "l" + l + "_" + sublayer + "_all_reduce", b.branch);
    }
}

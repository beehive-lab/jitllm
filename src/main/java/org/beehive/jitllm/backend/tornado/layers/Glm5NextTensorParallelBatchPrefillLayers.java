package org.beehive.jitllm.backend.tornado.layers;

import org.beehive.jitllm.backend.tornado.kernels.TensorParallelKernels;
import org.beehive.jitllm.backend.tornado.tensorparallel.TensorParallelCollectives;
import org.beehive.jitllm.inference.state.Glm5NextState;
import org.beehive.jitllm.inference.weights.tornado.Glm5NextTornadoWeights;
import org.beehive.jitllm.model.glm5next.Glm5NextConfiguration;
import org.beehive.jitllm.runtime.backend.TensorShard;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;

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
 *
 * <p>The all-reduces carry a chunk's whole output twice a layer, the largest transfer of the split:
 * they run in FP16, the partial sums converted before and the sum after, which halves the bytes for
 * about three decimal digits of the sum ({@code -D}{@value #FP32_ALL_REDUCE}{@code =true} keeps
 * FP32).
 */
// @formatter:on
public final class Glm5NextTensorParallelBatchPrefillLayers extends Glm5NextBatchPrefillLayers {

    private final TensorShard shard;
    private final TensorParallelCollectives collectives;
    private final Glm5NextConfiguration shardConfig;

    /** Set to {@code true} to all-reduce the chunk outputs in FP32. */
    public static final String FP32_ALL_REDUCE = "jitllm.tensorSplit.fp32AllReduce";

    /** The chunk output in FP16 for the all-reduce; null when it runs in FP32. */
    private HalfFloatArray half;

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
        // One device sums nothing, and its outputs stay exactly the plan's without a split.
        if (shard.ranks() > 1 && !Boolean.getBoolean(FP32_ALL_REDUCE)) {
            this.half = new HalfFloatArray(batch * shardConfig.dim());
        }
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
        var b = state().workspace.glm5nextBatch;
        String p = "l" + l + "_" + sublayer;
        if (half == null) {
            collectives.addAllReduce(g, p + "_all_reduce", b.branch);
            return;
        }
        int n = half.getSize();
        if (!halfBound) {
            g.transferToDevice(DataTransferMode.FIRST_EXECUTION, half);
            halfBound = true;
        }
        task(
                g,
                p + "_to_half",
                lanes(n, 256),
                t -> g.task(t, TensorParallelKernels::toHalf, context, b.branch, half, n));
        collectives.addAllReduce(g, p + "_all_reduce", half);
        task(
                g,
                p + "_from_half",
                lanes(n, 256),
                t -> g.task(t, TensorParallelKernels::fromHalf, context, half, b.branch, n));
    }

    /** Whether the graph has bound {@link #half} yet. */
    private boolean halfBound;
}

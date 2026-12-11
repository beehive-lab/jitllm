package org.beehive.jitllm.backend.tornado.tensorparallel;

import org.beehive.jitllm.backend.tornado.pipeline.PipelineTransport;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.common.TornadoDevice;
import uk.ac.manchester.tornado.api.types.arrays.TornadoNativeArray;
import uk.ac.manchester.tornado.nccl.Nccl;
import uk.ac.manchester.tornado.nccl.NcclCommunicator;
import uk.ac.manchester.tornado.nccl.NcclPlanGroup;
import uk.ac.manchester.tornado.nccl.NcclRedOp;

/**
 * Sums partial results across the devices of a tensor split with an in-place NCCL all-reduce;
 * device {@code d} is NCCL rank {@code d}. The plans run through an {@link NcclPlanGroup}, one thread
 * per device, since each device's all-reduce waits on its GPU for every other device's.
 */
public final class NcclCollectives implements TensorParallelCollectives {

    private final NcclCommunicator communicator;
    private NcclPlanGroup group;

    public NcclCollectives(TornadoDevice[] devices) {
        this.communicator = NcclCommunicator.create(devices);
    }

    @Override
    public void addAllReduce(TaskGraph graph, String name, TornadoNativeArray x) {
        graph.libraryTask(name, Nccl::allReduceInPlace, communicator, x, NcclRedOp.SUM);
    }

    @Override
    public void execute(TornadoExecutionPlan[] plans, int[][] graphs, boolean cudaGraphs) {
        if (group == null) {
            group = new NcclPlanGroup(plans);
        }
        group.execute(
                (rank, plan) -> {
                    PipelineTransport.executeGraphs(plan, graphs[rank], cudaGraphs);
                    return null;
                });
    }

    @Override
    public void close(Runnable closePlans) {
        try {
            if (group != null) {
                group.close();
            }
        } finally {
            try {
                closePlans.run();
            } finally {
                communicator.close();
            }
        }
    }
}

package org.beehive.jitllm.backend.tornado.tensorparallel;

import org.beehive.jitllm.backend.tornado.pipeline.PipelineTransport;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.common.TornadoDevice;
import uk.ac.manchester.tornado.api.types.arrays.TornadoNativeArray;

// @formatter:off
/**
 * How the devices of a tensor split sum their partial results, and how their plans run together.
 *
 * <p>Every device runs the same layers on its own shard, and after each layer's attention and FFN
 * the devices add their partial outputs into the residual stream every one of them holds. With
 * several devices that sum is an NCCL all-reduce, a library task in each device's layer graph, and
 * the plans run together, one thread per device, since each all-reduce waits on the device for the
 * others. With one device there is nothing to sum.
 *
 * <p>The NCCL implementation lives in the {@code nccl} source set, which only a {@code -Pnccl}
 * build compiles, and is loaded by name, as the pipeline's NCCL transport is.
 */
// @formatter:on
public interface TensorParallelCollectives {

    /** The NCCL implementation, compiled only with {@code -Pnccl}. */
    String NCCL_COLLECTIVES = "org.beehive.jitllm.backend.tornado.tensorparallel.NcclCollectives";

    /**
     * Appends to {@code graph} a task named {@code name} that sums {@code x} (FP32 or FP16) over
     * the devices.
     */
    void addAllReduce(TaskGraph graph, String name, TornadoNativeArray x);

    /** Runs graphs {@code graphs[d]} of every device's plan {@code plans[d]}, together. */
    void execute(TornadoExecutionPlan[] plans, int[][] graphs, boolean cudaGraphs);

    /**
     * Releases the collectives around {@code closePlans}, which frees the devices' plans: what runs
     * the plans goes first, the communicator last, since one destroyed under plans that still use
     * it hangs.
     */
    void close(Runnable closePlans);

    /** The collectives for a split across {@code devices}. */
    static TensorParallelCollectives create(TornadoDevice[] devices) {
        if (devices.length == 1) {
            return new SingleDevice();
        }
        try {
            return (TensorParallelCollectives)
                    Class.forName(NCCL_COLLECTIVES)
                            .getConstructor(TornadoDevice[].class)
                            .newInstance((Object) devices);
        } catch (ClassNotFoundException | NoClassDefFoundError e) {
            throw new IllegalStateException(
                    "--split-mode tensor needs NCCL, which is not in this build (build with -Pnccl"
                            + " against a TornadoVM SDK that has tornado-nccl)",
                    e);
        } catch (ReflectiveOperationException e) {
            Throwable cause = e.getCause() != null ? e.getCause() : e;
            if (cause instanceof RuntimeException runtime) {
                throw runtime;
            }
            throw new IllegalStateException("could not create the NCCL communicator", cause);
        }
    }

    /** One device: nothing to sum, the plan runs on the calling thread. */
    final class SingleDevice implements TensorParallelCollectives {

        @Override
        public void addAllReduce(TaskGraph graph, String name, TornadoNativeArray x) {}

        @Override
        public void execute(TornadoExecutionPlan[] plans, int[][] graphs, boolean cudaGraphs) {
            PipelineTransport.executeGraphs(plans[0], graphs[0], cudaGraphs);
        }

        @Override
        public void close(Runnable closePlans) {
            closePlans.run();
        }
    }
}

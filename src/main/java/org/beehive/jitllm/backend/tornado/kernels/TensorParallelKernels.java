package org.beehive.jitllm.backend.tornado.kernels;

import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;

/** Kernels of a tensor split that the layers' own kernels do not cover. */
public final class TensorParallelKernels {

    private TensorParallelKernels() {}

    /**
     * Zeroes {@code x[0, n)}. Every device of a tensor split adds its partial projection into its
     * copy of the residual stream, and the devices then sum those copies: all but one zero theirs
     * first, so the stream itself is counted once.
     */
    public static void zero(KernelContext context, FloatArray x, int n) {
        int id = context.globalIdx;
        if (id < n) {
            x.set(id, 0f);
        }
    }
}

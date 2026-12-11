package org.beehive.jitllm.backend.tornado.kernels;

import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.math.TornadoMath;
import uk.ac.manchester.tornado.api.types.HalfFloat;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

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

    // @formatter:off
    /**
     * Turns the router's choice, {@code used} global expert ids and their weights, into this
     * device's part of it, the device holding experts {@code [first, first + count)}: an owned
     * expert becomes its index among them; one held elsewhere becomes the first owned choice (or
     * expert 0 when there is none) with weight 0, so the expert kernels, which run every slot, read
     * weights already in cache and add nothing for it. The devices' outputs then sum to the whole
     * layer's. One work item does it ({@code used} is a handful); worker: one group.
     */
    // @formatter:on
    public static void localExperts(
            KernelContext context,
            IntArray ids,
            FloatArray weights,
            int first,
            int count,
            int used) {
        if (context.globalIdx == 0) {
            int fallback = -1;
            for (int slot = 0; slot < used; slot++) {
                int local = ids.get(slot) - first;
                if (local >= 0 && local < count) {
                    ids.set(slot, local);
                    if (fallback < 0) {
                        fallback = local;
                    }
                } else {
                    ids.set(slot, -1);
                }
            }
            if (fallback < 0) {
                fallback = 0;
            }
            for (int slot = 0; slot < used; slot++) {
                if (ids.get(slot) < 0) {
                    ids.set(slot, fallback);
                    weights.set(slot, 0f);
                }
            }
        }
    }

    // @formatter:off
    /**
     * {@link #localExperts} for each of {@code rows} rows of a chunk, {@code used} slots apiece, a
     * work item per row. A slot whose expert is held elsewhere gets weight 0 and, when {@code
     * elsewhere} is not negative, that id: an expert bucket outside every stack's range, which the
     * grouped expert kernels skip, so the device computes only its own experts' rows. Otherwise it
     * gets the row's first owned choice (or expert 0), for the kernels that run every slot.
     */
    // @formatter:on
    public static void localExpertsBatch(
            KernelContext context,
            IntArray ids,
            FloatArray weights,
            int first,
            int count,
            int used,
            int rows,
            int elsewhere) {
        int row = context.globalIdx;
        if (row < rows) {
            int base = row * used;
            int fallback = -1;
            for (int slot = 0; slot < used; slot++) {
                int local = ids.get(base + slot) - first;
                if (local >= 0 && local < count) {
                    ids.set(base + slot, local);
                    if (fallback < 0) {
                        fallback = local;
                    }
                } else {
                    ids.set(base + slot, -1);
                }
            }
            int other = elsewhere >= 0 ? elsewhere : TornadoMath.max(fallback, 0);
            for (int slot = 0; slot < used; slot++) {
                if (ids.get(base + slot) < 0) {
                    ids.set(base + slot, other);
                    weights.set(base + slot, 0f);
                }
            }
        }
    }

    /**
     * {@code half[0, n) = x[0, n)} in FP16: a partial sum the devices then add in half the bytes.
     */
    public static void toHalf(KernelContext context, FloatArray x, HalfFloatArray half, int n) {
        int id = context.globalIdx;
        if (id < n) {
            half.set(id, new HalfFloat(x.get(id)));
        }
    }

    /** {@code x[0, n) = half[0, n)}: the devices' sum back in FP32. */
    public static void fromHalf(KernelContext context, HalfFloatArray half, FloatArray x, int n) {
        int id = context.globalIdx;
        if (id < n) {
            x.set(id, half.get(id).getFloat32());
        }
    }
}

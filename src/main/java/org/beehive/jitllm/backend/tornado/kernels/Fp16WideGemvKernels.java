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
package org.beehive.jitllm.backend.tornado.kernels;

import org.beehive.jitllm.backend.tornado.device.TornadoDevices;
import org.beehive.jitllm.runtime.backend.BackendId;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.math.TornadoMath;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.vectors.Half4;

// @formatter:off
/**
 * FP16 decode projections with several warps per output row and four weights per load.
 *
 * <p>The 32-lane kernels in {@link TransformerComputeKernelsLayered} read one 2-byte weight per lane
 * per step, so a warp asks for 64 bytes at a time. On an RDNA4 GPU that left an 8B model's decode
 * projections at 460-520 GB/s of a 640 GB/s device. Here each lane reads a {@link Half4} (8 bytes)
 * and keeps two such loads in flight, and {@code localWorkGroupSize / 32} warps share a row: each
 * warp reduces with shuffles, then lane 0 adds the warps' sums from local memory.
 *
 * <p>Every row length must be a multiple of 4, so that every {@link Half4} load is aligned and a
 * row never ends inside one. {@code localWorkGroupSize} must be a multiple of 32 and at most 256.
 */
// @formatter:on
public final class Fp16WideGemvKernels {

    /** Lanes per output row by default on HIP: four warps. */
    public static final int HIP_LOCAL = 128;

    private Fp16WideGemvKernels() {}

    /**
     * Lanes per output row for these kernels, or 0 where the 32-lane kernels stay: on HIP {@link
     * #HIP_LOCAL}, overridden by {@code jitllm.fp16.gemvLocal} (0 turns them off).
     */
    public static int localSize() {
        BackendId backend;
        try {
            backend = TornadoDevices.target().backend();
        } catch (RuntimeException | LinkageError e) {
            return 0;
        }
        if (!BackendId.of("hip").equals(backend)) {
            return 0;
        }
        int lanes = Integer.getInteger("jitllm.fp16.gemvLocal", HIP_LOCAL);
        if (lanes <= 0) {
            return 0;
        }
        return Math.max(32, Math.min(256, lanes)) & ~31;
    }

    /** Four weights from {@code w} at {@code wOffset} against {@code x} at {@code xOffset}. */
    private static float dot4(HalfFloatArray w, int wOffset, FloatArray x, int xOffset) {
        Half4 h = w.getHalf4(wOffset);
        return h.getX().getFloat32() * x.get(xOffset)
                + h.getY().getFloat32() * x.get(xOffset + 1)
                + h.getZ().getFloat32() * x.get(xOffset + 2)
                + h.getW().getFloat32() * x.get(xOffset + 3);
    }

    /** {@link #dot4} against the RMS-normalised input {@code rms[j] * scale * x[j]}. */
    private static float dot4Normalized(
            HalfFloatArray w, int wOffset, FloatArray x, FloatArray rms, float scale, int j) {
        Half4 h = w.getHalf4(wOffset);
        return h.getX().getFloat32() * (rms.get(j) * scale * x.get(j))
                + h.getY().getFloat32() * (rms.get(j + 1) * scale * x.get(j + 1))
                + h.getZ().getFloat32() * (rms.get(j + 2) * scale * x.get(j + 2))
                + h.getW().getFloat32() * (rms.get(j + 3) * scale * x.get(j + 3));
    }

    /** This lane's share of {@code w[row] · x}, two loads in flight. */
    private static float rowPartial(
            HalfFloatArray w, int rowOffset, FloatArray x, int n, int localId, int lanes) {
        int stride = lanes * 4;
        int j = localId * 4;
        float a0 = 0.0f;
        float a1 = 0.0f;
        for (; j + stride < n; j += 2 * stride) {
            a0 += dot4(w, rowOffset + j, x, j);
            a1 += dot4(w, rowOffset + j + stride, x, j + stride);
        }
        if (j < n) {
            a0 += dot4(w, rowOffset + j, x, j);
        }
        return a0 + a1;
    }

    /** This lane's share of {@code w[row] · rmsnorm(x)}, two loads in flight. */
    private static float rowPartialNormalized(
            HalfFloatArray w,
            int rowOffset,
            FloatArray x,
            FloatArray rms,
            float scale,
            int n,
            int localId,
            int lanes) {
        int stride = lanes * 4;
        int j = localId * 4;
        float a0 = 0.0f;
        float a1 = 0.0f;
        for (; j + stride < n; j += 2 * stride) {
            a0 += dot4Normalized(w, rowOffset + j, x, rms, scale, j);
            a1 += dot4Normalized(w, rowOffset + j + stride, x, rms, scale, j + stride);
        }
        if (j < n) {
            a0 += dot4Normalized(w, rowOffset + j, x, rms, scale, j);
        }
        return a0 + a1;
    }

    /** {@code hb[row] += w[row] · x} for {@code d} rows of {@code n} weights. */
    public static void matrixVectorWithResidual(
            KernelContext context,
            FloatArray x,
            FloatArray hb,
            HalfFloatArray w,
            int n,
            int d,
            int localWorkGroupSize) {
        int rowId = context.groupIdx;
        if (rowId >= d) {
            return;
        }
        int localId = context.localIdx;
        int warpCount = localWorkGroupSize / 32;
        float[] warpSums = context.allocateFloatLocalArray(warpCount);

        float sum = rowPartial(w, rowId * n, x, n, localId, localWorkGroupSize);
        sum += context.simdShuffleDown(sum, 16);
        sum += context.simdShuffleDown(sum, 8);
        sum += context.simdShuffleDown(sum, 4);
        sum += context.simdShuffleDown(sum, 2);
        sum += context.simdShuffleDown(sum, 1);
        if ((localId & 31) == 0) {
            warpSums[localId >> 5] = sum;
        }
        context.localBarrier();

        if (localId == 0) {
            float total = 0.0f;
            for (int warp = 0; warp < warpCount; warp++) {
                total += warpSums[warp];
            }
            hb.set(rowId, hb.get(rowId) + total);
        }
    }

    /**
     * {@code hb[row] = silu(w1[row] · rmsnorm(x)) * (w3[row] · rmsnorm(x))}. Gate and up are read in
     * one loop, so each lane has both rows' loads in flight; SiLU is applied to the gate reduced
     * across every warp.
     */
    public static void fusedRmsNormFFNGateUp(
            KernelContext context,
            FloatArray x,
            FloatArray hb,
            FloatArray rmsWeights,
            FloatArray rmsScale,
            HalfFloatArray w1,
            HalfFloatArray w3,
            int dim,
            int hiddenDim,
            int localWorkGroupSize) {
        int rowId = context.groupIdx;
        if (rowId >= hiddenDim) {
            return;
        }
        int localId = context.localIdx;
        int warpCount = localWorkGroupSize / 32;
        // Gate in the first warpCount entries, up in the second.
        float[] warpSums = context.allocateFloatLocalArray(warpCount * 2);

        float scale = rmsScale.get(0);
        int rowOffset = rowId * dim;
        int stride = localWorkGroupSize * 4;
        float gate = 0.0f;
        float up = 0.0f;
        for (int j = localId * 4; j < dim; j += stride) {
            float n0 = rmsWeights.get(j) * scale * x.get(j);
            float n1 = rmsWeights.get(j + 1) * scale * x.get(j + 1);
            float n2 = rmsWeights.get(j + 2) * scale * x.get(j + 2);
            float n3 = rmsWeights.get(j + 3) * scale * x.get(j + 3);
            Half4 g = w1.getHalf4(rowOffset + j);
            Half4 u = w3.getHalf4(rowOffset + j);
            gate +=
                    g.getX().getFloat32() * n0
                            + g.getY().getFloat32() * n1
                            + g.getZ().getFloat32() * n2
                            + g.getW().getFloat32() * n3;
            up +=
                    u.getX().getFloat32() * n0
                            + u.getY().getFloat32() * n1
                            + u.getZ().getFloat32() * n2
                            + u.getW().getFloat32() * n3;
        }
        gate += context.simdShuffleDown(gate, 16);
        gate += context.simdShuffleDown(gate, 8);
        gate += context.simdShuffleDown(gate, 4);
        gate += context.simdShuffleDown(gate, 2);
        gate += context.simdShuffleDown(gate, 1);
        up += context.simdShuffleDown(up, 16);
        up += context.simdShuffleDown(up, 8);
        up += context.simdShuffleDown(up, 4);
        up += context.simdShuffleDown(up, 2);
        up += context.simdShuffleDown(up, 1);
        if ((localId & 31) == 0) {
            warpSums[localId >> 5] = gate;
            warpSums[warpCount + (localId >> 5)] = up;
        }
        context.localBarrier();

        if (localId == 0) {
            float gateSum = 0.0f;
            float upSum = 0.0f;
            for (int warp = 0; warp < warpCount; warp++) {
                gateSum += warpSums[warp];
                upSum += warpSums[warpCount + warp];
            }
            float silu = gateSum / (1.0f + TornadoMath.exp(-gateSum));
            hb.set(rowId, silu * upSum);
        }
    }

    /**
     * Q, K and V rows against {@code rmsnorm(x)}: rows {@code [0, qDim)} of {@code wq}, then {@code
     * kvDim} rows of {@code wk}, then {@code kvDim} rows of {@code wv}. Each branch reduces its own
     * partial before control flow joins at the barrier.
     */
    public static void fusedRmsNormQKVMatmul(
            KernelContext context,
            FloatArray x,
            FloatArray q,
            FloatArray k,
            FloatArray v,
            FloatArray rmsWeights,
            FloatArray rmsScale,
            HalfFloatArray wq,
            HalfFloatArray wk,
            HalfFloatArray wv,
            int inputDim,
            int qDim,
            int kvDim,
            int localWorkGroupSize) {
        int rowId = context.groupIdx;
        if (rowId >= qDim + 2 * kvDim) {
            return;
        }
        int localId = context.localIdx;
        int warpCount = localWorkGroupSize / 32;
        float[] warpSums = context.allocateFloatLocalArray(warpCount);
        float scale = rmsScale.get(0);

        if (rowId < qDim) {
            float sum =
                    rowPartialNormalized(
                            wq,
                            rowId * inputDim,
                            x,
                            rmsWeights,
                            scale,
                            inputDim,
                            localId,
                            localWorkGroupSize);
            sum += context.simdShuffleDown(sum, 16);
            sum += context.simdShuffleDown(sum, 8);
            sum += context.simdShuffleDown(sum, 4);
            sum += context.simdShuffleDown(sum, 2);
            sum += context.simdShuffleDown(sum, 1);
            if ((localId & 31) == 0) {
                warpSums[localId >> 5] = sum;
            }
        } else if (rowId < qDim + kvDim) {
            float sum =
                    rowPartialNormalized(
                            wk,
                            (rowId - qDim) * inputDim,
                            x,
                            rmsWeights,
                            scale,
                            inputDim,
                            localId,
                            localWorkGroupSize);
            sum += context.simdShuffleDown(sum, 16);
            sum += context.simdShuffleDown(sum, 8);
            sum += context.simdShuffleDown(sum, 4);
            sum += context.simdShuffleDown(sum, 2);
            sum += context.simdShuffleDown(sum, 1);
            if ((localId & 31) == 0) {
                warpSums[localId >> 5] = sum;
            }
        } else {
            float sum =
                    rowPartialNormalized(
                            wv,
                            (rowId - qDim - kvDim) * inputDim,
                            x,
                            rmsWeights,
                            scale,
                            inputDim,
                            localId,
                            localWorkGroupSize);
            sum += context.simdShuffleDown(sum, 16);
            sum += context.simdShuffleDown(sum, 8);
            sum += context.simdShuffleDown(sum, 4);
            sum += context.simdShuffleDown(sum, 2);
            sum += context.simdShuffleDown(sum, 1);
            if ((localId & 31) == 0) {
                warpSums[localId >> 5] = sum;
            }
        }
        context.localBarrier();

        if (localId == 0) {
            float total = 0.0f;
            for (int warp = 0; warp < warpCount; warp++) {
                total += warpSums[warp];
            }
            if (rowId < qDim) {
                q.set(rowId, total);
            } else if (rowId < qDim + kvDim) {
                k.set(rowId - qDim, total);
            } else {
                v.set(rowId - qDim - kvDim, total);
            }
        }
    }
}

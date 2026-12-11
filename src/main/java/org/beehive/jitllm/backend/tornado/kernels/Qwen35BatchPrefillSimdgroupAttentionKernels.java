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

import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.math.TornadoMath;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;
import uk.ac.manchester.tornado.api.types.matrix.Matrix8x8Float;

// @formatter:off
/**
 * Batched-prefill causal attention of the Qwen 3.5 / Qwen 4 full-attention layers over the paged
 * FP16 key/value cache, on Apple SIMD-group matrices, for a 256-wide head.
 *
 * <p>The arguments are those of {@link Qwen35BatchKernels#attentionBatchFP16Paged} without its
 * workgroup width, and the result is the same up to the order of the FP32 sums: the scores are
 * scaled by {@code 1 / sqrt(256)}, the softmax is the online one, kept in threadgroup memory, and
 * the cache is read as {@code half} and accumulated in {@code float}.
 *
 * <p>A workgroup of four SIMD groups takes eight query tokens of one head. Each step covers 32
 * keys: SIMD group {@code sg} computes the 8 x 8 scores of keys {@code 8 * sg} onwards of the step
 * (query fragments from the batch, key fragments by transposed loads from the cache), the workgroup
 * turns the 8 x 32 scores into probabilities, and SIMD group {@code sg} then accumulates the
 * probabilities times the values into output columns {@code 64 * sg} onwards. A block of the paged
 * cache holds a multiple of 8 consecutive positions, so every 8-key fragment is contiguous.
 *
 * <p>Rows past the chunk and keys past a row's own position take probability zero through the mask,
 * never through the arithmetic, so neither unwritten cache memory nor garbage query rows can reach
 * a valid row. A value fragment that reaches past the last position written so far is read through
 * a zero-filled {@code float} buffer for the same reason.
 */
// @formatter:on
public final class Qwen35BatchPrefillSimdgroupAttentionKernels {

    /** Threads per workgroup: four SIMD groups. */
    public static final int THREADS = 128;

    /** Query tokens per workgroup. */
    public static final int QUERY_TILE = 8;

    /** The head width the kernel is written for. */
    public static final int HEAD_SIZE = 256;

    private Qwen35BatchPrefillSimdgroupAttentionKernels() {}

    /** Whether the kernel serves a head of this width over a cache block of this size. */
    public static boolean eligible(int headSize, int kvBlockSize) {
        return headSize == HEAD_SIZE && kvBlockSize > 0 && kvBlockSize % 8 == 0;
    }

    // @formatter:off
    /**
     * Causal attention of a chunk of query tokens over the paged FP16 cache for a 256-wide head.
     * Grid: {@code ceil(batch / 8) * heads} workgroups of {@value #THREADS} threads, workgroup
     * {@code g} taking tokens {@code 8 * (g / heads)} onwards of head {@code g % heads}.
     */
    // @formatter:on
    public static void attentionBatchFP16PagedHead256(
            KernelContext context,
            IntArray batchInfo,
            FloatArray queryBatch,
            HalfFloatArray keyCache,
            HalfFloatArray valueCache,
            FloatArray outBatch,
            int heads,
            int headSize,
            int kvDim,
            int kvMul,
            int layer,
            IntArray blockTable,
            int blockCfg,
            int blockStride) {
        float[] ss = context.allocateFloatLocalArray(256);
        float[] ds = context.allocateFloatLocalArray(64);
        float[] rmax = context.allocateFloatLocalArray(128);
        float[] rsum = context.allocateFloatLocalArray(128);
        float[] vt = context.allocateFloatLocalArray(2048);
        int tid = context.localIdx;
        int sg = tid >> 5;
        int lane = tid & 31;
        int grp = context.groupIdx;
        int tile = grp / heads;
        int h = grp - tile * heads;
        int active = batchInfo.get(1);
        int t0 = tile << 3;
        if (t0 < active) {
            int start = batchInfo.get(0);
            int slot = batchInfo.get(2);
            int layerOff = KvBlockAddress.layerOffset(layer, kvDim, blockCfg);
            int headOff = (h / kvMul) * 256;
            float scale = 1.0f / TornadoMath.sqrt(headSize);
            int qStride = heads * 256;
            int qBase = t0 * qStride + h * 256;
            int lastValid = start + active - 1;
            int maxPos = start + TornadoMath.min(t0 + 7, active - 1);
            int lastGroup = maxPos & ~7;
            for (int e = tid; e < 64; e += 128) {
                ds[e] = 0.0f;
            }
            // Softmax: 16 lanes to a query row, two scores each.
            int row = tid >> 4;
            int sub = tid & 15;
            boolean rowActive = t0 + row < active;
            int myPos = start + t0 + row;
            float m = Float.NEGATIVE_INFINITY;
            float l = 0.0f;
            int oc = sg << 6;
            Matrix8x8Float zero = context.simdgroupMatrixZero();
            Matrix8x8Float o0 = context.simdgroupMatrixZero();
            Matrix8x8Float o1 = context.simdgroupMatrixZero();
            Matrix8x8Float o2 = context.simdgroupMatrixZero();
            Matrix8x8Float o3 = context.simdgroupMatrixZero();
            Matrix8x8Float o4 = context.simdgroupMatrixZero();
            Matrix8x8Float o5 = context.simdgroupMatrixZero();
            Matrix8x8Float o6 = context.simdgroupMatrixZero();
            Matrix8x8Float o7 = context.simdgroupMatrixZero();
            context.localBarrier();
            for (int kb0 = 0; kb0 <= maxPos; kb0 += 32) {
                int kq = TornadoMath.min(kb0 + (sg << 3), lastGroup);
                int kAddr =
                        KvBlockAddress.offset(
                                        blockTable,
                                        slot,
                                        kq,
                                        layerOff,
                                        kvDim,
                                        blockCfg,
                                        blockStride)
                                + headOff;
                Matrix8x8Float s = context.simdgroupMatrixZero();
                for (int d = 0; d < 256; d += 8) {
                    s =
                            context.simdgroupMatrixMultiplyAccumulate(
                                    context.simdgroupMatrixLoad(queryBatch, qBase + d, qStride),
                                    context.simdgroupMatrixLoadTransposed(
                                            keyCache, kAddr + d, kvDim),
                                    s);
                }
                context.simdgroupMatrixStore(s, ss, sg << 3, 32);
                context.localBarrier();

                int rowOff = (row << 5) + (sub << 1);
                float pmx = Float.NEGATIVE_INFINITY;
                for (int j = 0; j < 2; j++) {
                    int kp = kb0 + (sub << 1) + j;
                    if (rowActive && kp <= myPos) {
                        pmx = TornadoMath.max(pmx, ss[rowOff + j] * scale);
                    }
                }
                rmax[tid] = pmx;
                context.localBarrier();
                float mx = m;
                for (int j = 0; j < 16; j++) {
                    mx = TornadoMath.max(mx, rmax[(row << 4) + j]);
                }
                float alpha = (m == Float.NEGATIVE_INFINITY) ? 0.0f : TornadoMath.exp(m - mx);
                float psum = 0.0f;
                for (int j = 0; j < 2; j++) {
                    int kp = kb0 + (sub << 1) + j;
                    float p = 0.0f;
                    if (rowActive && kp <= myPos) {
                        p = TornadoMath.exp(ss[rowOff + j] * scale - mx);
                    }
                    ss[rowOff + j] = p;
                    psum += p;
                }
                rsum[tid] = psum;
                if (sub == 0) {
                    ds[row * 9] = alpha;
                }
                context.localBarrier();
                float bsum = 0.0f;
                for (int j = 0; j < 16; j++) {
                    bsum += rsum[(row << 4) + j];
                }
                l = l * alpha + bsum;
                m = mx;

                Matrix8x8Float da = context.simdgroupMatrixLoad(ds, 0, 8);
                o0 = context.simdgroupMatrixMultiplyAccumulate(da, o0, zero);
                o1 = context.simdgroupMatrixMultiplyAccumulate(da, o1, zero);
                o2 = context.simdgroupMatrixMultiplyAccumulate(da, o2, zero);
                o3 = context.simdgroupMatrixMultiplyAccumulate(da, o3, zero);
                o4 = context.simdgroupMatrixMultiplyAccumulate(da, o4, zero);
                o5 = context.simdgroupMatrixMultiplyAccumulate(da, o5, zero);
                o6 = context.simdgroupMatrixMultiplyAccumulate(da, o6, zero);
                o7 = context.simdgroupMatrixMultiplyAccumulate(da, o7, zero);

                for (int g = 0; g < 4; g++) {
                    int kv = kb0 + (g << 3);
                    Matrix8x8Float p = context.simdgroupMatrixLoad(ss, g << 3, 32);
                    if (kv + 7 > lastValid) {
                        // The fragment reaches past the last written position: zero-filled copy.
                        for (int e = tid; e < 2048; e += 128) {
                            int kp = kv + (e >> 8);
                            float vv = 0.0f;
                            if (kp <= lastValid) {
                                vv =
                                        valueCache
                                                .get(
                                                        KvBlockAddress.offset(
                                                                        blockTable,
                                                                        slot,
                                                                        kp,
                                                                        layerOff,
                                                                        kvDim,
                                                                        blockCfg,
                                                                        blockStride)
                                                                + headOff
                                                                + (e & 255))
                                                .getFloat32();
                            }
                            vt[e] = vv;
                        }
                        context.localBarrier();
                        o0 =
                                context.simdgroupMatrixMultiplyAccumulate(
                                        p, context.simdgroupMatrixLoad(vt, oc, 256), o0);
                        o1 =
                                context.simdgroupMatrixMultiplyAccumulate(
                                        p, context.simdgroupMatrixLoad(vt, oc + 8, 256), o1);
                        o2 =
                                context.simdgroupMatrixMultiplyAccumulate(
                                        p, context.simdgroupMatrixLoad(vt, oc + 16, 256), o2);
                        o3 =
                                context.simdgroupMatrixMultiplyAccumulate(
                                        p, context.simdgroupMatrixLoad(vt, oc + 24, 256), o3);
                        o4 =
                                context.simdgroupMatrixMultiplyAccumulate(
                                        p, context.simdgroupMatrixLoad(vt, oc + 32, 256), o4);
                        o5 =
                                context.simdgroupMatrixMultiplyAccumulate(
                                        p, context.simdgroupMatrixLoad(vt, oc + 40, 256), o5);
                        o6 =
                                context.simdgroupMatrixMultiplyAccumulate(
                                        p, context.simdgroupMatrixLoad(vt, oc + 48, 256), o6);
                        o7 =
                                context.simdgroupMatrixMultiplyAccumulate(
                                        p, context.simdgroupMatrixLoad(vt, oc + 56, 256), o7);
                        context.localBarrier();
                    } else {
                        int vAddr =
                                KvBlockAddress.offset(
                                                blockTable,
                                                slot,
                                                kv,
                                                layerOff,
                                                kvDim,
                                                blockCfg,
                                                blockStride)
                                        + headOff
                                        + oc;
                        o0 =
                                context.simdgroupMatrixMultiplyAccumulate(
                                        p,
                                        context.simdgroupMatrixLoad(valueCache, vAddr, kvDim),
                                        o0);
                        o1 =
                                context.simdgroupMatrixMultiplyAccumulate(
                                        p,
                                        context.simdgroupMatrixLoad(valueCache, vAddr + 8, kvDim),
                                        o1);
                        o2 =
                                context.simdgroupMatrixMultiplyAccumulate(
                                        p,
                                        context.simdgroupMatrixLoad(valueCache, vAddr + 16, kvDim),
                                        o2);
                        o3 =
                                context.simdgroupMatrixMultiplyAccumulate(
                                        p,
                                        context.simdgroupMatrixLoad(valueCache, vAddr + 24, kvDim),
                                        o3);
                        o4 =
                                context.simdgroupMatrixMultiplyAccumulate(
                                        p,
                                        context.simdgroupMatrixLoad(valueCache, vAddr + 32, kvDim),
                                        o4);
                        o5 =
                                context.simdgroupMatrixMultiplyAccumulate(
                                        p,
                                        context.simdgroupMatrixLoad(valueCache, vAddr + 40, kvDim),
                                        o5);
                        o6 =
                                context.simdgroupMatrixMultiplyAccumulate(
                                        p,
                                        context.simdgroupMatrixLoad(valueCache, vAddr + 48, kvDim),
                                        o6);
                        o7 =
                                context.simdgroupMatrixMultiplyAccumulate(
                                        p,
                                        context.simdgroupMatrixLoad(valueCache, vAddr + 56, kvDim),
                                        o7);
                    }
                }
                context.localBarrier();
            }

            if (sub == 0) {
                ds[row * 9] = (l > 0.0f) ? 1.0f / l : 0.0f;
            }
            context.localBarrier();
            Matrix8x8Float dn = context.simdgroupMatrixLoad(ds, 0, 8);
            o0 = context.simdgroupMatrixMultiplyAccumulate(dn, o0, zero);
            o1 = context.simdgroupMatrixMultiplyAccumulate(dn, o1, zero);
            o2 = context.simdgroupMatrixMultiplyAccumulate(dn, o2, zero);
            o3 = context.simdgroupMatrixMultiplyAccumulate(dn, o3, zero);
            o4 = context.simdgroupMatrixMultiplyAccumulate(dn, o4, zero);
            o5 = context.simdgroupMatrixMultiplyAccumulate(dn, o5, zero);
            o6 = context.simdgroupMatrixMultiplyAccumulate(dn, o6, zero);
            o7 = context.simdgroupMatrixMultiplyAccumulate(dn, o7, zero);
            int outBase = t0 * qStride + h * 256 + oc;
            if (t0 + 8 <= active) {
                context.simdgroupMatrixStore(o0, outBatch, outBase, qStride);
                context.simdgroupMatrixStore(o1, outBatch, outBase + 8, qStride);
                context.simdgroupMatrixStore(o2, outBatch, outBase + 16, qStride);
                context.simdgroupMatrixStore(o3, outBatch, outBase + 24, qStride);
                context.simdgroupMatrixStore(o4, outBatch, outBase + 32, qStride);
                context.simdgroupMatrixStore(o5, outBatch, outBase + 40, qStride);
                context.simdgroupMatrixStore(o6, outBatch, outBase + 48, qStride);
                context.simdgroupMatrixStore(o7, outBatch, outBase + 56, qStride);
            } else {
                // The last, partial tile: stage each fragment and write only the chunk's rows.
                // vt holds 8 rows of 256 columns, SIMD group sg's 64 of them at 64 * sg.
                context.simdgroupMatrixStore(o0, vt, oc, 256);
                context.simdgroupMatrixStore(o1, vt, oc + 8, 256);
                context.simdgroupMatrixStore(o2, vt, oc + 16, 256);
                context.simdgroupMatrixStore(o3, vt, oc + 24, 256);
                context.simdgroupMatrixStore(o4, vt, oc + 32, 256);
                context.simdgroupMatrixStore(o5, vt, oc + 40, 256);
                context.simdgroupMatrixStore(o6, vt, oc + 48, 256);
                context.simdgroupMatrixStore(o7, vt, oc + 56, 256);
                context.localBarrier();
                for (int e = tid; e < 2048; e += 128) {
                    int r = e >> 8;
                    if (t0 + r < active) {
                        outBatch.set((t0 + r) * qStride + h * 256 + (e & 255), vt[e]);
                    }
                }
            }
        }
    }
}

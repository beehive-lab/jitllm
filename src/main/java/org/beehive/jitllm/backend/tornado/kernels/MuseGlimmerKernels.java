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
import uk.ac.manchester.tornado.api.types.HalfFloat;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;
import uk.ac.manchester.tornado.api.types.vectors.Float4;
import uk.ac.manchester.tornado.api.types.vectors.Half2;

// @formatter:off
/**
 * The parts of a Muse Glimmer layer no other family has in this shape: the embedding's unweighted
 * RMS norm, the query and key norms with the rotation of the layers that have one, the sigmoid gate
 * on the attention result, the norms on both sub-layers' outputs, and the logit scale and soft cap.
 *
 * <p>The attention itself is {@link WindowAttentionKernels} on the sliding layers and the shared
 * full-context kernels on the global ones.
 */
// @formatter:on
public final class MuseGlimmerKernels {

    /** Lanes of the work-groups that normalize a whole row. */
    public static final int NORM_LOCAL = 256;

    /** Lanes of the one work-group that normalizes a single token's vector. */
    public static final int VECTOR_LOCAL = 1024;

    /** Lanes of the work-groups that normalize one head: one per rotated pair. */
    public static final int HEAD_LOCAL = 64;

    private static final int MAX_SPLITS = 64;

    private MuseGlimmerKernels() {}

    /** The sum of {@code local} over a work-group of {@code size} lanes, in {@code local[0]}. */
    private static void sum(KernelContext ctx, float[] local, int lane, int size) {
        for (int stride = size / 2; stride > 0; stride >>= 1) {
            if (lane < stride) {
                local[lane] = local[lane] + local[lane + stride];
            }
            ctx.localBarrier();
        }
    }

    /**
     * {@code x} over its root mean square, in place, for each of {@code rows} rows. Worker: one
     * work-group of {@link #NORM_LOCAL} lanes per row.
     */
    public static void normalizeEmbedding(
            KernelContext ctx, FloatArray x, int rows, int dim, float eps) {
        int row = ctx.groupIdx;
        int lane = ctx.localIdx;
        int size = ctx.localGroupSizeX;
        float[] local = ctx.allocateFloatLocalArray(NORM_LOCAL);
        if (row < rows) {
            int base = row * dim;
            float partial = 0.0f;
            for (int j = lane; j < dim; j += size) {
                float v = x.get(base + j);
                partial += v * v;
            }
            local[lane] = partial;
            ctx.localBarrier();
            sum(ctx, local, lane, size);
            float scale = 1.0f / TornadoMath.sqrt(local[0] / dim + eps);
            for (int j = lane; j < dim; j += size) {
                x.set(base + j, scale * x.get(base + j));
            }
        }
    }

    /**
     * The sum of {@code partial} over a work-group of {@code size} lanes, for every lane: folded
     * across each 32 lanes with shuffles, then across those through {@code local}.
     */
    private static float groupSum(
            KernelContext ctx, float[] local, int lane, int size, float partial) {
        float v = partial;
        v += ctx.simdShuffleDown(v, 16);
        v += ctx.simdShuffleDown(v, 8);
        v += ctx.simdShuffleDown(v, 4);
        v += ctx.simdShuffleDown(v, 2);
        v += ctx.simdShuffleDown(v, 1);
        if ((lane & 31) == 0) {
            local[lane >> 5] = v;
        }
        ctx.localBarrier();
        sum(ctx, local, lane, size / 32);
        return local[0];
    }

    /** The sum of {@code v}'s squares. */
    private static float squares(Float4 v) {
        return v.getX() * v.getX()
                + v.getY() * v.getY()
                + v.getZ() * v.getZ()
                + v.getW() * v.getW();
    }

    /** This lane's part of {@code x}'s sum of squares, four values per step. */
    private static float squares(FloatArray x, int lane, int size, int dim) {
        float partial = 0.0f;
        for (int j = 4 * lane; j < dim; j += 4 * size) {
            partial += squares(x.getFloat4(j));
        }
        return partial;
    }

    /**
     * {@code out = weight * rms(x)}, one work-group of {@link #VECTOR_LOCAL} lanes. {@code dim} is
     * a multiple of four.
     */
    public static void normalize(
            KernelContext ctx,
            FloatArray out,
            FloatArray x,
            FloatArray weight,
            int dim,
            float eps) {
        int lane = ctx.globalIdx;
        int size = ctx.localGroupSizeX;
        float[] local = ctx.allocateFloatLocalArray(VECTOR_LOCAL / 32);
        if (lane < size) {
            float total = groupSum(ctx, local, lane, size, squares(x, lane, size, dim));
            float scale = 1.0f / TornadoMath.sqrt(total / dim + eps);
            for (int j = 4 * lane; j < dim; j += 4 * size) {
                Float4 v = x.getFloat4(j);
                Float4 w = weight.getFloat4(j);
                out.set(j, w.getX() * (scale * v.getX()));
                out.set(j + 1, w.getY() * (scale * v.getY()));
                out.set(j + 2, w.getZ() * (scale * v.getZ()));
                out.set(j + 3, w.getW() * (scale * v.getW()));
            }
        }
    }

    // @formatter:off
    /**
     * A sub-layer's output normalized and added to the stream, then the stream normalized for the
     * next sub-layer: {@code x += postWeight * rms(branch)}, {@code out = nextWeight * rms(x)}. One
     * work-group of {@link #VECTOR_LOCAL} lanes; {@code dim} is a multiple of four.
     */
    // @formatter:on
    public static void addNormalizedThenNormalize(
            KernelContext ctx,
            FloatArray branch,
            FloatArray x,
            FloatArray out,
            FloatArray postWeight,
            FloatArray nextWeight,
            int dim,
            float postEps,
            float nextEps) {
        int lane = ctx.globalIdx;
        int size = ctx.localGroupSizeX;
        float[] local = ctx.allocateFloatLocalArray(VECTOR_LOCAL / 32);
        if (lane < size) {
            float total = groupSum(ctx, local, lane, size, squares(branch, lane, size, dim));
            float scale = 1.0f / TornadoMath.sqrt(total / dim + postEps);
            ctx.localBarrier();
            float next = 0.0f;
            for (int j = 4 * lane; j < dim; j += 4 * size) {
                Float4 v = x.getFloat4(j);
                Float4 b = branch.getFloat4(j);
                Float4 w = postWeight.getFloat4(j);
                float v0 = v.getX() + w.getX() * (scale * b.getX());
                float v1 = v.getY() + w.getY() * (scale * b.getY());
                float v2 = v.getZ() + w.getZ() * (scale * b.getZ());
                float v3 = v.getW() + w.getW() * (scale * b.getW());
                x.set(j, v0);
                x.set(j + 1, v1);
                x.set(j + 2, v2);
                x.set(j + 3, v3);
                next += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
            }
            float nextTotal = groupSum(ctx, local, lane, size, next);
            float nextScale = 1.0f / TornadoMath.sqrt(nextTotal / dim + nextEps);
            for (int j = 4 * lane; j < dim; j += 4 * size) {
                Float4 v = x.getFloat4(j);
                Float4 w = nextWeight.getFloat4(j);
                out.set(j, w.getX() * (nextScale * v.getX()));
                out.set(j + 1, w.getY() * (nextScale * v.getY()));
                out.set(j + 2, w.getZ() * (nextScale * v.getZ()));
                out.set(j + 3, w.getW() * (nextScale * v.getW()));
            }
        }
    }

    /**
     * {@code x += weight * rms(branch)}, one work-group of {@link #VECTOR_LOCAL} lanes. {@code dim}
     * is a multiple of four.
     */
    public static void addNormalized(
            KernelContext ctx,
            FloatArray branch,
            FloatArray x,
            FloatArray weight,
            int dim,
            float eps) {
        int lane = ctx.globalIdx;
        int size = ctx.localGroupSizeX;
        float[] local = ctx.allocateFloatLocalArray(VECTOR_LOCAL / 32);
        if (lane < size) {
            float total = groupSum(ctx, local, lane, size, squares(branch, lane, size, dim));
            float scale = 1.0f / TornadoMath.sqrt(total / dim + eps);
            for (int j = 4 * lane; j < dim; j += 4 * size) {
                Float4 v = x.getFloat4(j);
                Float4 b = branch.getFloat4(j);
                Float4 w = weight.getFloat4(j);
                x.set(j, v.getX() + w.getX() * (scale * b.getX()));
                x.set(j + 1, v.getY() + w.getY() * (scale * b.getY()));
                x.set(j + 2, v.getZ() + w.getZ() * (scale * b.getZ()));
                x.set(j + 3, v.getW() + w.getW() * (scale * b.getW()));
            }
        }
    }

    // @formatter:off
    /**
     * Each head of one token's query and key normalized with its learned scale, rotated by the
     * precomputed frequencies where {@code rotate} is 1, and the keys and values stored in the
     * cache. Worker: {@code heads + kvHeads} work-groups of {@link #HEAD_LOCAL} lanes, a lane per
     * pair of a 128-wide head.
     */
    // @formatter:on
    public static void normRotateCache(
            KernelContext ctx,
            IntArray positionHolder,
            FloatArray q,
            FloatArray k,
            FloatArray v,
            FloatArray queryNorm,
            FloatArray keyNorm,
            FloatArray cos,
            FloatArray sin,
            HalfFloatArray keyCache,
            HalfFloatArray valueCache,
            int heads,
            int kvHeads,
            int headSize,
            float eps,
            int rotate,
            int layer,
            IntArray blockTable,
            int blockCfg,
            int blockStride) {
        int g = ctx.groupIdx;
        int lane = ctx.localIdx;
        float[] local = ctx.allocateFloatLocalArray(HEAD_LOCAL);
        if (g < heads + kvHeads) {
            int d = 2 * lane;
            boolean query = g < heads;
            int at = (query ? g : g - heads) * headSize + d;
            float a = query ? q.get(at) : k.get(at);
            float b = query ? q.get(at + 1) : k.get(at + 1);
            local[lane] = a * a + b * b;
            ctx.localBarrier();
            sum(ctx, local, lane, HEAD_LOCAL);
            float scale = 1.0f / TornadoMath.sqrt(local[0] / headSize + eps);
            a = a * scale * (query ? queryNorm.get(d) : keyNorm.get(d));
            b = b * scale * (query ? queryNorm.get(d + 1) : keyNorm.get(d + 1));
            int pos = positionHolder.get(0);
            float c = 1.0f;
            float s = 0.0f;
            if (rotate == 1) {
                int f = pos * (headSize / 2) + lane;
                c = cos.get(f);
                s = sin.get(f);
            }
            float ra = a * c - b * s;
            float rb = a * s + b * c;
            if (query) {
                q.set(at, ra);
                q.set(at + 1, rb);
            } else {
                int kvDim = kvHeads * headSize;
                int entry =
                        KvBlockAddress.offset(
                                blockTable,
                                positionHolder.get(1),
                                pos,
                                KvBlockAddress.layerOffset(layer, kvDim, blockCfg),
                                kvDim,
                                blockCfg,
                                blockStride);
                keyCache.setHalf2(entry + at, Half2.fromFloats(ra, rb));
                valueCache.setHalf2(entry + at, Half2.fromFloats(v.get(at), v.get(at + 1)));
            }
        }
    }

    // @formatter:off
    /**
     * {@link #normRotateCache} over a chunk: work-group {@code row * (heads + kvHeads) + head}.
     * With {@code packedStride > 0} the three buffers are one, holding {@code [q|k|v]} rows that
     * far apart; otherwise each holds its own rows. Rows past the chunk's tokens are left alone.
     */
    // @formatter:on
    public static void normRotateCacheRows(
            KernelContext ctx,
            IntArray batchInfo,
            FloatArray q,
            FloatArray k,
            FloatArray v,
            FloatArray queryNorm,
            FloatArray keyNorm,
            FloatArray cos,
            FloatArray sin,
            HalfFloatArray keyCache,
            HalfFloatArray valueCache,
            int headCounts,
            int headSize,
            int packedStride,
            float eps,
            int rotate,
            int layer,
            IntArray blockTable,
            int blockCfg,
            int blockStride) {
        int heads = headCounts & 0xFFFF;
        int kvHeads = headCounts >>> 16;
        int perRow = heads + kvHeads;
        int row = ctx.groupIdx / perRow;
        int g = ctx.groupIdx % perRow;
        int lane = ctx.localIdx;
        float[] local = ctx.allocateFloatLocalArray(HEAD_LOCAL);
        if (row < batchInfo.get(1)) {
            int kvDim = kvHeads * headSize;
            int qDim = heads * headSize;
            int d = 2 * lane;
            boolean query = g < heads;
            int at = (query ? g : g - heads) * headSize + d;
            int qAt = row * (packedStride > 0 ? packedStride : qDim) + at;
            int kAt = row * (packedStride > 0 ? packedStride : kvDim) + at;
            int vAt = kAt;
            if (packedStride > 0) {
                kAt += qDim;
                vAt += qDim + kvDim;
            }
            float a = query ? q.get(qAt) : k.get(kAt);
            float b = query ? q.get(qAt + 1) : k.get(kAt + 1);
            local[lane] = a * a + b * b;
            ctx.localBarrier();
            sum(ctx, local, lane, HEAD_LOCAL);
            float scale = 1.0f / TornadoMath.sqrt(local[0] / headSize + eps);
            a = a * scale * (query ? queryNorm.get(d) : keyNorm.get(d));
            b = b * scale * (query ? queryNorm.get(d + 1) : keyNorm.get(d + 1));
            int pos = batchInfo.get(0) + row;
            float c = 1.0f;
            float s = 0.0f;
            if (rotate == 1) {
                int f = pos * (headSize / 2) + lane;
                c = cos.get(f);
                s = sin.get(f);
            }
            float ra = a * c - b * s;
            float rb = a * s + b * c;
            if (query) {
                q.set(qAt, ra);
                q.set(qAt + 1, rb);
            } else {
                int entry =
                        KvBlockAddress.offset(
                                blockTable,
                                batchInfo.get(2),
                                pos,
                                KvBlockAddress.layerOffset(layer, kvDim, blockCfg),
                                kvDim,
                                blockCfg,
                                blockStride);
                keyCache.setHalf2(entry + at, Half2.fromFloats(ra, rb));
                valueCache.setHalf2(entry + at, Half2.fromFloats(v.get(vAt), v.get(vAt + 1)));
            }
        }
    }

    private static float sigmoid(float v) {
        return 1.0f / (1.0f + TornadoMath.exp(-v));
    }

    // @formatter:off
    /**
     * {@link TransformerComputeKernelsLayered#combineSplitKVAttention} with the output gate: the
     * splits of each head merged, and the result times {@code sigmoid(gate)}. Worker: {@code heads}
     * work-groups.
     */
    // @formatter:on
    public static void combineSplitsGated(
            KernelContext ctx,
            FloatArray partials,
            FloatArray gate,
            FloatArray out,
            int heads,
            int headSize,
            int splits) {
        int lane = ctx.localIdx;
        int h = ctx.groupIdx;
        int size = ctx.localGroupSizeX;
        float[] factor = ctx.allocateFloatLocalArray(MAX_SPLITS);
        float[] shared = ctx.allocateFloatLocalArray(1);
        if (h < heads) {
            int base = h * splits * (headSize + 2);
            int maxima = base + splits * headSize;
            int sums = maxima + splits;
            if (lane == 0) {
                float top = Float.NEGATIVE_INFINITY;
                for (int s = 0; s < splits; s++) {
                    float m = partials.get(maxima + s);
                    if (m > top) {
                        top = m;
                    }
                }
                float total = 0.0f;
                for (int s = 0; s < splits; s++) {
                    float m = partials.get(maxima + s);
                    float f = m == Float.NEGATIVE_INFINITY ? 0.0f : TornadoMath.exp(m - top);
                    factor[s] = f;
                    total += f * partials.get(sums + s);
                }
                shared[0] = total > 0.0f ? 1.0f / total : 0.0f;
            }
            ctx.localBarrier();
            float inverse = shared[0];
            for (int d = lane; d < headSize; d += size) {
                float acc = 0.0f;
                for (int s = 0; s < splits; s++) {
                    acc += factor[s] * partials.get(base + s * headSize + d);
                }
                int at = h * headSize + d;
                out.set(at, acc * inverse * sigmoid(gate.get(at)));
            }
        }
    }

    /** {@code values *= sigmoid(gate)}, a lane per element. */
    public static void gateRows(KernelContext ctx, FloatArray values, FloatArray gate, int size) {
        int i = ctx.globalIdx;
        if (i < size) {
            values.set(i, values.get(i) * sigmoid(gate.get(i)));
        }
    }

    /** {@link #gateRows} over FP16 values. */
    public static void gateRowsFP16(
            KernelContext ctx, HalfFloatArray values, FloatArray gate, int size) {
        int i = ctx.globalIdx;
        if (i < size) {
            float gated = values.get(i).getFloat32() * sigmoid(gate.get(i));
            values.set(i, new HalfFloat(gated));
        }
    }

    // @formatter:off
    /**
     * {@link #addNormalized} over a chunk, with {@code residual} 1, or {@code branch = weight *
     * rms(branch)} in place with 0, for a caller that adds it itself. Worker: one work-group of
     * {@link #NORM_LOCAL} lanes per row.
     */
    // @formatter:on
    public static void normalizeBranchRows(
            KernelContext ctx,
            IntArray batchInfo,
            FloatArray branch,
            FloatArray x,
            FloatArray weight,
            int dim,
            float eps,
            int residual) {
        int row = ctx.groupIdx;
        int lane = ctx.localIdx;
        int size = ctx.localGroupSizeX;
        float[] local = ctx.allocateFloatLocalArray(NORM_LOCAL);
        if (row < batchInfo.get(1)) {
            int base = row * dim;
            float partial = 0.0f;
            for (int j = lane; j < dim; j += size) {
                float v = branch.get(base + j);
                partial += v * v;
            }
            local[lane] = partial;
            ctx.localBarrier();
            sum(ctx, local, lane, size);
            float scale = 1.0f / TornadoMath.sqrt(local[0] / dim + eps);
            for (int j = lane; j < dim; j += size) {
                float v = weight.get(j) * (scale * branch.get(base + j));
                if (residual == 1) {
                    x.set(base + j, x.get(base + j) + v);
                } else {
                    branch.set(base + j, v);
                }
            }
        }
    }

    /** {@code logits = cap * tanh(logits * scale / cap)}, or only scaled where {@code cap} is 0. */
    public static void scaleAndCapLogits(
            KernelContext ctx, FloatArray logits, float scale, float cap, int size) {
        int i = ctx.globalIdx;
        if (i < size) {
            float v = logits.get(i) * scale;
            logits.set(i, cap > 0.0f ? cap * TornadoMath.tanh(v / cap) : v);
        }
    }
}

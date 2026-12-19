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
package org.beehive.jitllm.backend.tornado.tensor;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import org.beehive.jitllm.runtime.tensor.LongIndexedTensor;
import org.beehive.jitllm.runtime.tensor.Shape;
import org.beehive.jitllm.tensor.standard.FloatTensor;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;

/**
 * Materializes GGUF tensors as this backend's device tensors.
 *
 * <p>Nothing here is a new abstraction. The methods are the ones the loaders already called, with
 * their bodies unchanged; what moved is which package holds them.
 */
public final class TornadoTensorLoader {

    private TornadoTensorLoader() {}

    /**
     * A device tensor over a host float array — rope tables, and anything else a loader computes
     * rather than reads.
     */
    public static FP32TornadoTensor fromFloats(float[] values) {
        return new FP32TornadoTensor(FloatArray.fromArray(values), Shape.of(values.length));
    }

    /**
     * Converts a BF16 tensor to an FP16 {@link FP16TornadoTensor} for TornadoVM/GPU execution.
     * TornadoVM has no native BF16 kernel support, so weights are widened to FP32 (a lossless,
     * simple bit-shift for BF16) and narrowed to IEEE FP16 at load time -- the same representation
     * the existing FP16 GPU kernels already expect.
     */
    public static FP16TornadoTensor convertBF16ToFP16(FloatTensor source, Shape shape) {
        int numElements = source.size();

        MemorySegment nativeSegment = Arena.ofAuto().allocate((long) numElements * Short.BYTES, 4);
        for (int i = 0; i < numElements; i++) {
            short f16Bits = Float.floatToFloat16(source.getFloat(i));
            nativeSegment.set(ValueLayout.JAVA_SHORT_UNALIGNED, (long) i * Short.BYTES, f16Bits);
        }
        return FP16TornadoTensor.fromTornadoMemorySegment(nativeSegment, shape);
    }

    /**
     * Like {@code CpuOperations.embeddingLookupLongIndexed}, but writes into a TornadoVM {@link
     * FloatArray} (optionally scaling each element) -- used by the GPU path to gather a per-token
     * embedding row directly into a buffer ready for transfer to the device.
     */
    public static void copyEmbeddingRowToFloatArray(
            LongIndexedTensor table, long rowIndex, int rowSize, FloatArray dest, float scale) {
        copyEmbeddingRowToFloatArray(table, rowIndex, rowSize, dest, 0, scale);
    }

    /**
     * The same gather into a row of a chunk-wide destination: {@code destOffset} is where this
     * token's row starts in a buffer that holds one row per prompt token.
     */
    public static void copyEmbeddingRowToFloatArray(
            LongIndexedTensor table,
            long rowIndex,
            int rowSize,
            FloatArray dest,
            int destOffset,
            float scale) {
        long rowStart = rowIndex * rowSize;
        for (int i = 0; i < rowSize; i++) {
            dest.set(destOffset + i, table.valueAt(rowStart + i) * scale);
        }
    }
}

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
package org.beehive.jitllm.backend.tornado.utils;

import java.util.concurrent.ForkJoinPool;
import java.util.stream.IntStream;
import uk.ac.manchester.tornado.api.math.TornadoMath;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;

/**
 * Helper class for FloatArray operations that mirror the functionality of FloatTensor methods.
 * Provides utility methods for common tensor operations on TornadoVM's FloatArray type.
 */
public final class FloatArrayUtils {

    /**
     * Below this argument {@code (float) Math.exp} rounds to exactly zero: {@code e^-104} is under
     * half the smallest float subnormal.
     */
    public static final float EXP_UNDERFLOW = -104.0f;

    private FloatArrayUtils() {
        // Utility class, not meant to be instantiated
    }

    /**
     * Divides all elements in the specified range of a FloatArray by a value in-place. Mirrors the
     * functionality of FloatTensor.divideInPlace().
     *
     * @param array The FloatArray to modify
     * @param start The starting index (inclusive)
     * @param end The ending index (exclusive)
     * @param value The value to divide by
     * @return The modified FloatArray for method chaining
     */
    public static FloatArray divideInPlace(FloatArray array, int start, int end, float value) {
        for (int i = start; i < end; i++) {
            array.set(i, array.get(i) / value);
        }
        return array;
    }

    /**
     * Applies the softmax function to a range of elements in a FloatArray in-place. Mirrors the
     * functionality of FloatTensor.softmaxInPlace().
     *
     * @param array The FloatArray to modify
     * @param start The starting index (inclusive)
     * @param end The ending index (exclusive)
     * @return The modified FloatArray for method chaining
     */
    public static FloatArray softmaxInPlace(FloatArray array, int start, int end) {
        // Find max value for numerical stability
        float maxVal = Float.NEGATIVE_INFINITY;
        for (int i = start; i < end; i++) {
            float val = array.get(i);
            if (val > maxVal) {
                maxVal = val;
            }
        }

        // Apply exp(x-max) to each element and calculate sum; below EXP_UNDERFLOW the float
        // result is exactly zero, so the exponential is skipped
        float sum = 0.0f;
        for (int i = start; i < end; i++) {
            float exp;
            if (array.get(i) - maxVal < EXP_UNDERFLOW) {
                exp = 0.0f;
            } else if (TornadoVMSupport.isTornadoVMEnabled()) {
                // Use TornadoMath for GPU execution if possible
                exp = TornadoMath.exp(array.get(i) - maxVal);
            } else {
                // Fallback to standard Math
                exp = (float) Math.exp(array.get(i) - maxVal);
            }
            array.set(i, exp);
            sum += exp;
        }

        // Normalize by sum
        if (sum == 0.0f) {
            // Handle edge case, divide evenly
            float value = 1.0f / (end - start);
            for (int i = start; i < end; i++) {
                array.set(i, value);
            }
        } else {
            // Normal case, divide by sum
            for (int i = start; i < end; i++) {
                array.set(i, array.get(i) / sum);
            }
        }

        return array;
    }

    /** {@link #divideInPlace(FloatArray, int, int, float)} over a heap copy of the scores. */
    public static float[] divideInPlace(float[] array, int start, int end, float value) {
        for (int i = start; i < end; i++) {
            array[i] = array[i] / value;
        }
        return array;
    }

    /**
     * {@link #softmaxInPlace(FloatArray, int, int)} over a heap copy of the scores: every
     * probability is bit-for-bit the one the device array's loop gives.
     *
     * <p>This runs once per sampled token over the whole vocabulary, on the thread that waits to
     * launch the next token, so its cost is decode time. It is faster in two ways that leave each
     * value as it was:
     *
     * <ul>
     *   <li>A score more than {@value #EXP_UNDERFLOW_ABS} below the maximum is set to 0 without
     *       calling {@code exp}: its exponential is below half the smallest float, which rounds to
     *       0 anyway. At low temperatures that is most of the vocabulary.
     *   <li>The maximum, the exponentials and the division run in parallel chunks over a large
     *       range. Each element's result does not depend on the order. The sum, which does, is
     *       still taken in one pass from {@code start} to {@code end}.
     * </ul>
     */
    public static float[] softmaxInPlace(float[] array, int start, int end) {
        float maxVal = HostParallel.max(array, start, end);
        HostParallel.forRange(
                start,
                end,
                (from, to) -> {
                    for (int i = from; i < to; i++) {
                        float x = array[i] - maxVal;
                        array[i] = x < -EXP_UNDERFLOW_ABS ? 0.0f : (float) Math.exp(x);
                    }
                });
        float sum = 0.0f;
        for (int i = start; i < end; i++) {
            sum += array[i];
        }
        if (sum == 0.0f) {
            float value = 1.0f / (end - start);
            for (int i = start; i < end; i++) {
                array[i] = value;
            }
        } else {
            float total = sum;
            HostParallel.forRange(
                    start,
                    end,
                    (from, to) -> {
                        for (int i = from; i < to; i++) {
                            array[i] = array[i] / total;
                        }
                    });
        }
        return array;
    }

    /**
     * Below {@code -EXP_UNDERFLOW_ABS}, {@code (float) Math.exp(x)} is 0: {@code exp(-104)} is
     * about 6.8e-46, under 2^-150 (7.0e-46), half the smallest subnormal float, so it rounds to 0.
     * {@link TornadoMath#exp(float)} on the host is that same expression, so either branch of the
     * device array's loop gives these values.
     */
    static final float EXP_UNDERFLOW_ABS = 104.0f;

    /** Splits a host loop over the vocabulary into chunks on a small pool of its own. */
    static final class HostParallel {

        /** Below this many elements one thread is faster than handing out chunks. */
        static final int MIN_PARALLEL = 1 << 15;

        private static final int CHUNK = 1 << 14;

        private HostParallel() {}

        interface Range {
            void run(int from, int to);
        }

        /**
         * Created on first use. Its own pool rather than the common one, which application code
         * (Spring, Reactor) also runs on: a sampled token must not queue behind it.
         */
        private static final class Pool {
            static final int PARALLELISM =
                    Math.max(1, Math.min(8, Runtime.getRuntime().availableProcessors() / 2));
            static final ForkJoinPool POOL = new ForkJoinPool(PARALLELISM);
        }

        static void forRange(int start, int end, Range body) {
            int n = end - start;
            if (n < MIN_PARALLEL || Pool.PARALLELISM == 1) {
                body.run(start, end);
                return;
            }
            int chunks = (n + CHUNK - 1) / CHUNK;
            Pool.POOL
                    .submit(
                            () ->
                                    IntStream.range(0, chunks)
                                            .parallel()
                                            .forEach(
                                                    c -> {
                                                        int from = start + c * CHUNK;
                                                        body.run(from, Math.min(end, from + CHUNK));
                                                    }))
                    .join();
        }

        /** The largest value in {@code [start, end)}, ignoring NaN as the sequential loop does. */
        static float max(float[] array, int start, int end) {
            int n = end - start;
            if (n < MIN_PARALLEL || Pool.PARALLELISM == 1) {
                return maxOf(array, start, end);
            }
            int chunks = (n + CHUNK - 1) / CHUNK;
            float[] partial = new float[chunks];
            forRange(
                    0,
                    chunks * CHUNK,
                    (from, to) -> {
                        int c = from / CHUNK;
                        int lo = start + from;
                        partial[c] = maxOf(array, lo, Math.min(end, lo + CHUNK));
                    });
            return maxOf(partial, 0, chunks);
        }

        private static float maxOf(float[] array, int start, int end) {
            float maxVal = Float.NEGATIVE_INFINITY;
            for (int i = start; i < end; i++) {
                if (array[i] > maxVal) {
                    maxVal = array[i];
                }
            }
            return maxVal;
        }
    }

    /**
     * Helper class to check if TornadoVM is enabled. This allows us to decide whether to use
     * TornadoMath or standard Math.
     */
    private static class TornadoVMSupport {
        private static final boolean TORNADO_VM_ENABLED;

        static {
            boolean enabled;
            try {
                // Try to access a TornadoVM-specific class
                Class.forName("uk.ac.manchester.tornado.api.math.TornadoMath");
                // Check for system property
                enabled = Boolean.parseBoolean(System.getProperty("use.tornadovm", "false"));
            } catch (ClassNotFoundException e) {
                enabled = false;
            }
            TORNADO_VM_ENABLED = enabled;
        }

        static boolean isTornadoVMEnabled() {
            return TORNADO_VM_ENABLED;
        }
    }
}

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

        // Apply exp(x-max) to each element and calculate sum
        float sum = 0.0f;
        for (int i = start; i < end; i++) {
            float exp;
            if (TornadoVMSupport.isTornadoVMEnabled()) {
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
     * {@link #divideInPlace(float[], int, int, float)} by {@code temperature} over the whole array,
     * then {@link #softmaxInPlace(float[], int, int)}: the same probabilities, bit for bit, and the
     * indices of those that are not 0.
     *
     * <p>At sampling temperatures most of the vocabulary's probabilities are 0, so this does less
     * work than the two calls while giving each element the same value:
     *
     * <ul>
     *   <li>The temperature is applied as each score is read rather than in a pass of its own. The
     *       largest score divided by the temperature is the largest of the divided scores, because
     *       rounding a division by a positive number keeps the order.
     *   <li>The sum adds the non-zero values in index order, which is the sequence the full pass
     *       adds once its {@code +0.0f} terms, which change nothing, are left out.
     *   <li>Only the non-zero values are divided by the sum: 0 divided by a positive, finite sum is
     *       0.
     *   <li>When more than a quarter of the values are non-zero, the sum and the division run over
     *       the whole array instead, as the full passes do, which is faster there.
     * </ul>
     *
     * <p>When the sum is 0 or not finite, or the temperature is not positive, the full passes run
     * instead, and there is no list.
     *
     * @param nonZero receives the indices, in increasing order; at least {@code array.length} long
     * @return how many indices {@code nonZero} received, or {@code -1} if it holds no list
     */
    public static int temperatureSoftmax(float[] array, float temperature, int[] nonZero) {
        int n = array.length;
        if (!(temperature > 0.0f) || nonZero.length < n) {
            divideInPlace(array, 0, n, temperature);
            softmaxInPlace(array, 0, n);
            return -1;
        }
        float maxVal = HostParallel.max(array, 0, n) / temperature;
        int chunks = (n + HostParallel.CHUNK - 1) / HostParallel.CHUNK;
        int[] counts = new int[chunks];
        HostParallel.forRange(
                0,
                n,
                (from, to) -> {
                    for (int lo = from; lo < to; lo += HostParallel.CHUNK) {
                        int hi = Math.min(to, lo + HostParallel.CHUNK);
                        int c = lo / HostParallel.CHUNK;
                        int k = lo;
                        for (int i = lo; i < hi; i++) {
                            float x = array[i] / temperature - maxVal;
                            float v = x < -EXP_UNDERFLOW_ABS ? 0.0f : (float) Math.exp(x);
                            array[i] = v;
                            if (v != 0.0f) {
                                nonZero[k++] = i;
                            }
                        }
                        counts[c] = k - lo;
                    }
                });
        // Each chunk's indices start at the chunk's own offset: close the gaps, keeping the order.
        int count = 0;
        for (int c = 0; c < chunks; c++) {
            int lo = c * HostParallel.CHUNK;
            if (count != lo) {
                System.arraycopy(nonZero, lo, nonZero, count, counts[c]);
            }
            count += counts[c];
        }
        // When most values are non-zero, the full passes are the faster ones and give the same
        // values: the sum adds the zeros, which change nothing, and 0 divided by the sum is 0.
        boolean dense = count > n / 4;
        float sum = 0.0f;
        if (dense) {
            for (int i = 0; i < n; i++) {
                sum += array[i];
            }
        } else {
            for (int j = 0; j < count; j++) {
                sum += array[nonZero[j]];
            }
        }
        if (!(sum > 0.0f) || Float.isInfinite(sum)) {
            if (sum == 0.0f) {
                float value = 1.0f / n;
                for (int i = 0; i < n; i++) {
                    array[i] = value;
                }
            } else {
                for (int i = 0; i < n; i++) {
                    array[i] = array[i] / sum;
                }
            }
            return -1;
        }
        float total = sum;
        if (dense) {
            HostParallel.forRange(
                    0,
                    n,
                    (from, to) -> {
                        for (int i = from; i < to; i++) {
                            array[i] = array[i] / total;
                        }
                    });
        } else {
            for (int j = 0; j < count; j++) {
                int i = nonZero[j];
                array[i] = array[i] / total;
            }
        }
        return count;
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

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
package org.beehive.jitllm.inference.op;

import static org.junit.Assert.assertEquals;

import java.util.Random;
import org.beehive.jitllm.tensor.standard.ArrayFloatTensor;
import org.beehive.jitllm.tensor.standard.FloatTensor;
import org.junit.Test;

/**
 * The operations Mistral 5's host forward pass added: a delta rule over keys and values of
 * different widths, the Mamba2 gate-then-norm, the clamped squared ReLU and the ungated expert.
 */
public class NemochonkCpuOperationsTest {

    private final Random random = new Random(20261217L);

    private ArrayFloatTensor gaussian(int size, double scale) {
        float[] values = new float[size];
        for (int i = 0; i < size; i++) {
            values[i] = (float) (random.nextGaussian() * scale);
        }
        return new ArrayFloatTensor(values);
    }

    private static ArrayFloatTensor copy(FloatTensor t) {
        float[] values = new float[t.size()];
        for (int i = 0; i < values.length; i++) {
            values[i] = t.getFloat(i);
        }
        return new ArrayFloatTensor(values);
    }

    /**
     * A rectangular state is the square one with its padding columns dropped, bit for bit: ggml
     * pads the values to the key width with zeros to reuse its square kernel, and those columns
     * stay zero and contribute nothing.
     */
    @Test
    public void aRectangularDeltaRuleIsThePaddedSquareOneWithoutItsPadding() {
        int heads = 3;
        int keyDim = 8;
        int valueDim = 5;
        ArrayFloatTensor rectState = gaussian(heads * keyDim * valueDim, 0.3);
        FloatTensor squareState = ArrayFloatTensor.allocate(heads * keyDim * keyDim);
        for (int h = 0; h < heads; h++) {
            for (int i = 0; i < keyDim; i++) {
                for (int j = 0; j < valueDim; j++) {
                    squareState.setFloat(
                            (h * keyDim + i) * keyDim + j,
                            rectState.getFloat((h * keyDim + i) * valueDim + j));
                }
            }
        }

        for (int step = 0; step < 4; step++) {
            ArrayFloatTensor q = gaussian(heads * keyDim, 0.5);
            ArrayFloatTensor k = gaussian(heads * keyDim, 0.5);
            ArrayFloatTensor v = gaussian(heads * valueDim, 1.0);
            FloatTensor paddedV = ArrayFloatTensor.allocate(heads * keyDim);
            for (int h = 0; h < heads; h++) {
                v.copyTo(h * valueDim, paddedV, h * keyDim, valueDim);
            }
            ArrayFloatTensor decay = new ArrayFloatTensor(new float[] {0.9f, 0.5f, 1f});
            ArrayFloatTensor beta = new ArrayFloatTensor(new float[] {0.3f, 0.7f, 0.1f});
            FloatTensor rectOut = ArrayFloatTensor.allocate(heads * valueDim);
            FloatTensor squareOut = ArrayFloatTensor.allocate(heads * keyDim);

            CpuOperations.deltaRuleUpdate(
                    q, k, v, decay, beta, rectState, rectOut, heads, heads, keyDim, valueDim);
            CpuOperations.deltaRuleUpdate(
                    q, k, paddedV, decay, beta, squareState, squareOut, heads, heads, keyDim);

            for (int h = 0; h < heads; h++) {
                for (int j = 0; j < valueDim; j++) {
                    assertEquals(
                            squareOut.getFloat(h * keyDim + j),
                            rectOut.getFloat(h * valueDim + j),
                            0f);
                }
                for (int j = valueDim; j < keyDim; j++) {
                    assertEquals(0f, squareOut.getFloat(h * keyDim + j), 0f);
                }
            }
        }
        for (int h = 0; h < heads; h++) {
            for (int i = 0; i < keyDim; i++) {
                for (int j = 0; j < valueDim; j++) {
                    assertEquals(
                            squareState.getFloat((h * keyDim + i) * keyDim + j),
                            rectState.getFloat((h * keyDim + i) * valueDim + j),
                            0f);
                }
            }
        }
    }

    /** The epsilon sits under the root: a tiny slice is scaled by about 1/√eps, not 1/eps. */
    @Test
    public void l2NormWithItsEpsilonUnderTheRoot() {
        float eps = 1e-6f;
        ArrayFloatTensor values = gaussian(16, 1.0);
        ArrayFloatTensor original = copy(values);
        CpuOperations.l2NormEpsilonUnderRoot(values, 0, 16, eps);
        double ss = 0;
        for (int i = 0; i < 16; i++) {
            ss += original.getFloat(i) * original.getFloat(i);
        }
        for (int i = 0; i < 16; i++) {
            assertEquals(original.getFloat(i) / Math.sqrt(ss + eps), values.getFloat(i), 1e-6);
        }

        ArrayFloatTensor tiny = new ArrayFloatTensor(new float[] {1e-7f, 0f, 0f, 0f});
        CpuOperations.l2NormEpsilonUnderRoot(tiny, 0, 4, eps);
        assertEquals(1e-7 / Math.sqrt(1e-14 + 1e-6), tiny.getFloat(0), 1e-8);
    }

    /** Gate first, then normalize per head, then a weight per channel. */
    @Test
    public void gateThenRmsNormGatesBeforeItNormalizes() {
        int heads = 2;
        int headDim = 6;
        float eps = 1e-5f;
        ArrayFloatTensor values = gaussian(heads * headDim, 1.0);
        ArrayFloatTensor gate = gaussian(heads * headDim, 2.0);
        ArrayFloatTensor weight = gaussian(heads * headDim, 1.0);
        ArrayFloatTensor original = copy(values);

        CpuOperations.gateThenRmsNorm(values, gate, weight, heads, headDim, eps);

        for (int h = 0; h < heads; h++) {
            double[] gated = new double[headDim];
            double ss = 0;
            for (int i = 0; i < headDim; i++) {
                double z = gate.getFloat(h * headDim + i);
                gated[i] = original.getFloat(h * headDim + i) * z / (1 + Math.exp(-z));
                ss += gated[i] * gated[i];
            }
            double inv = 1 / Math.sqrt(ss / headDim + eps);
            for (int i = 0; i < headDim; i++) {
                double expected = weight.getFloat(h * headDim + i) * gated[i] * inv;
                assertEquals(expected, values.getFloat(h * headDim + i), 1e-5);
            }
        }
    }

    @Test
    public void squaredReluWithoutAClampIsReluSquared() {
        ArrayFloatTensor values = new ArrayFloatTensor(new float[] {-3f, -0f, 0.5f, 2f, 40f});
        CpuOperations.squaredRelu(values, 0, 5, 0f);
        assertEquals(0f, values.getFloat(0), 0f);
        assertEquals(0f, values.getFloat(1), 0f);
        assertEquals(0.25f, values.getFloat(2), 0f);
        assertEquals(4f, values.getFloat(3), 0f);
        assertEquals(1600f, values.getFloat(4), 0f);
    }

    /** The soft clamp bounds the square by {@code limit²} and leaves small inputs nearly alone. */
    @Test
    public void theClampBoundsTheSquareAndBarelyMovesSmallInputs() {
        float limit = 16f;
        ArrayFloatTensor values = new ArrayFloatTensor(new float[] {-100f, 0.5f, 16f, 1000f});
        CpuOperations.squaredRelu(values, 0, 4, limit);
        assertEquals(0f, values.getFloat(0), 0f);
        double small = limit * Math.tanh(0.5 / limit);
        assertEquals(small * small, values.getFloat(1), 1e-6);
        double atLimit = limit * Math.tanh(1.0);
        assertEquals(atLimit * atLimit, values.getFloat(2), 1e-3);
        assertEquals(limit * limit, values.getFloat(3), 1e-3);
    }

    /**
     * A group of products, with offsets into a stacked weight, a sliced input and a shared output,
     * gives exactly what one product at a time gives.
     */
    @Test
    public void aGroupOfProductsIsBitIdenticalToOneAtATime() {
        int experts = 3;
        int hidden = 37;
        int dim = 24;
        ArrayFloatTensor up = gaussian(experts * hidden * dim, 0.5);
        ArrayFloatTensor shared = gaussian(dim * dim, 0.5);
        ArrayFloatTensor input = gaussian(2 * dim, 1.0);
        ArrayFloatTensor x = gaussian(dim, 1.0);

        FloatTensor grouped = ArrayFloatTensor.allocate(2 * hidden + dim);
        CpuOperations.matVecs(
                new CpuOperations.MatVec(up, 2 * hidden * dim, input, dim, grouped, 0, hidden, dim),
                new CpuOperations.MatVec(up, 0, input, 0, grouped, hidden, hidden, dim),
                new CpuOperations.MatVec(shared, 0, x, 0, grouped, 2 * hidden, dim, dim));

        for (int r = 0; r < hidden; r++) {
            assertBits(up.dot(2 * hidden * dim + r * dim, input, dim, dim), grouped.getFloat(r));
            assertBits(up.dot(r * dim, input, 0, dim), grouped.getFloat(hidden + r));
        }
        FloatTensor alone = ArrayFloatTensor.allocate(dim);
        CpuOperations.matVec(shared, x, alone, dim, dim);
        for (int r = 0; r < dim; r++) {
            assertBits(alone.getFloat(r), grouped.getFloat(2 * hidden + r));
        }
    }

    private static void assertBits(float expected, float actual) {
        assertEquals(Float.floatToRawIntBits(expected), Float.floatToRawIntBits(actual));
    }
}

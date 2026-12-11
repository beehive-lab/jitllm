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
package org.beehive.jitllm.backend.tornado.layers;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import org.beehive.jitllm.backend.tornado.memory.BatchPrefillWorkspace;
import org.beehive.jitllm.backend.tornado.ops.nativelib.apple.MlxPrefill;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.format.GGMLType;
import org.beehive.jitllm.inference.weights.tornado.Qwen35TornadoWeights;
import org.beehive.jitllm.model.qwen35.Qwen35Configuration;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.beehive.jitllm.runtime.tensor.Shape;
import org.junit.Test;

/**
 * What the {@code qwen35} MLX projections hold, counted by layer kind: an attention layer every
 * fourth, delta-net layers otherwise, and the dense feed-forward in all of them.
 */
public class Qwen35MlxPrefillTest {

    /** Qwen3.5-0.8B's shape. */
    private static Qwen35Configuration qwen35_0_8b() {
        return new Qwen35Configuration(
                "Q8_0", 1024, 3584, 24, 1, 8, 2, 256, 256, 4, 4, 128, 16, 16, 2048, 64, 248320,
                262144, 4096, 1e-6f, 1e7f);
    }

    @Test
    public void projectionWeightsFollowEachLayersKind() {
        Qwen35Configuration config = qwen35_0_8b();
        // Six attention layers: query/gate 4096, key and value 512 each, output from 2048.
        long attention = 1024L * (4096 + 2 * 512) + 2048L * 1024;
        // Eighteen delta-net layers: convolution input 6144, output gate 2048, beta and alpha 16
        // each, readout from 2048.
        long deltaNet = 1024L * (6144 + 2048 + 2 * 16) + 2048L * 1024;
        long feedForward = 3L * 1024 * 3584;
        assertEquals(6 * attention + 18 * deltaNet + 24 * feedForward, config.projectionWeights());
    }

    @Test
    public void theFp16CopiesAreResidentByDefaultAndTheRepackIsSmaller() {
        Qwen35Configuration config = qwen35_0_8b();
        long projections = config.projectionWeights();
        assertTrue(FP16Projections.residentBytes(projections) <= FP16Projections.RESIDENT_BYTES);
        BatchPrefillWorkspace ws = Qwen35MlxPrefill.workspace(DataType.Q8_0, config, 512);
        assertEquals(projections, ws.residentContiguousSize());
        assertEquals(
                FP16Projections.residentBytes(projections)
                        - MlxPrefill.affineBytes(DataType.Q8_0, projections),
                ws.residentBytes() - ws.perChunkBytes());
    }

    /** A tensor that only says what it holds. */
    private static TornadoTensor tensor(DataType type) {
        return new TornadoTensor(Shape.of(1)) {
            @Override
            @SuppressWarnings("deprecation")
            public GGMLType type() {
                throw new UnsupportedOperationException();
            }

            @Override
            public DataType dataType() {
                return type;
            }
        };
    }

    private static TornadoTensor[] layers(int n, DataType type) {
        TornadoTensor[] tensors = new TornadoTensor[n];
        java.util.Arrays.fill(tensors, tensor(type));
        return tensors;
    }

    /** Q4_0 projections everywhere, with {@code ffnDown} as given. */
    private static Qwen35TornadoWeights q4_0Weights(int n, TornadoTensor[] ffnDown) {
        TornadoTensor[] q = layers(n, DataType.Q4_0);
        return new Qwen35TornadoWeights(
                n,
                null,
                null,
                null,
                q,
                ffnDown,
                q,
                null,
                null,
                null,
                null,
                q,
                q,
                q,
                q,
                null,
                null,
                q,
                q,
                null,
                q,
                q,
                null,
                null,
                null,
                q,
                DataType.Q4_0);
    }

    @Test
    public void aProjectionOfAnotherTypeKeepsTheJitPrefill() {
        Qwen35Configuration config = qwen35_0_8b();
        int n = config.numberOfLayers();
        assertTrue(
                Qwen35MlxPrefill.projectionsAre(
                        DataType.Q4_0, q4_0Weights(n, layers(n, DataType.Q4_0)), config));
        // As Qwen3.5 Q4_0 files ship it: the first layers' ffn_down in Q4_1.
        TornadoTensor[] down = layers(n, DataType.Q4_0);
        down[0] = tensor(DataType.Q4_1);
        assertFalse(Qwen35MlxPrefill.projectionsAre(DataType.Q4_0, q4_0Weights(n, down), config));
    }
}

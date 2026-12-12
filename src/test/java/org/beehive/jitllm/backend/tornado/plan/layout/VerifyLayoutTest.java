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
package org.beehive.jitllm.backend.tornado.plan.layout;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertThrows;

import org.junit.Test;

/** The speculative verifier's graphs, placed after the decode logits graph. */
public class VerifyLayoutTest {

    /** Llama-3.2-1B at 512: 16 graphs per family, a narrow and a verify family. */
    @Test
    public void theVerifyGraphsFollowTheDecodeLogits() {
        var layout = new BatchPrefillDecodeForwardTaskGraphLayout(16, 16, 0, 16, 0, 16, 16, 1);
        var without = new BatchPrefillDecodeForwardTaskGraphLayout(16, 16, 0, 16, 0, 16);
        // Every graph a plan without a verifier has keeps its index.
        assertEquals(without.narrowLayerIdx(0), layout.narrowLayerIdx(0));
        assertEquals(without.decodeActivationIdx(), layout.decodeActivationIdx());
        assertEquals(without.logitsIdx(), layout.logitsIdx());
        assertEquals(50, layout.logitsIdx());
        assertEquals(51, layout.verifyLayerIdx(0));
        assertEquals(66, layout.verifyLayerIdx(15));
        assertEquals(67, layout.verifyLogitsIdx());
        assertEquals(68, layout.totalGraphs());
        assertEquals(without.totalGraphs() + 17, layout.totalGraphs());
        assertArrayEquals(new int[] {16, 16, 16, 16}, layout.layerFamilyGraphCounts());
        assertEquals(4, layout.nonLayerGraphs());
        // The topology invariant: every inference graph is a layer graph or a non-layer one.
        int layers = 0;
        for (int graphs : layout.layerFamilyGraphCounts()) {
            layers += graphs;
        }
        assertEquals(layout.inferenceGraphCount(), layers + layout.nonLayerGraphs());
    }

    @Test
    public void aVerifyFamilyHasExactlyOneLogitsGraph() {
        assertThrows(
                IllegalArgumentException.class,
                () -> new BatchPrefillDecodeForwardTaskGraphLayout(16, 16, 0, 16, 0, 16, 16, 0));
        assertThrows(
                IllegalArgumentException.class,
                () -> new BatchPrefillDecodeForwardTaskGraphLayout(16, 16, 0, 16, 0, 16, 0, 1));
    }
}

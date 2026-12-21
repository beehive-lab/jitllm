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

import java.util.List;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.ImmutableTaskGraph;

/**
 * Interface for a group of N transformer-layer TornadoVM TaskGraphs (standard or prefill-decode
 * variants).
 *
 * <p>Implemented by {@link AbstractTransformerLayerTaskGraphs} and its subclasses.
 */
public interface TransformerLayerTaskGraphs {
    List<ImmutableTaskGraph> getFFNLayerImmutableTaskGraphs();

    GridScheduler updateGridScheduler(GridScheduler scheduler);

    /**
     * Host work after layer graph {@code graphIndex} (counted from the first layer graph) ran and
     * before the next one runs. None by default.
     */
    default void afterLayerGraph(int graphIndex) {}

    String getLastFFNLayerTaskGraphID();
}

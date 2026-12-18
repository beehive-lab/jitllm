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
package org.beehive.jitllm.inference.weights.tornado;

import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.inference.weights.NemochonkLayerWeights;
import org.beehive.jitllm.runtime.tensor.DataType;

/**
 * {@code nemochonk}'s weights as the device holds them: the file's BF16 projections narrowed to
 * F16, its MXFP4 experts as stored, its norms and stream weights in F32.
 *
 * <p>The model reports F16, the representation every projection the plan dispatches on is in; the
 * experts are read by their own type.
 */
public final class NemochonkTornadoWeights extends TornadoWeights {

    public final NemochonkLayerWeights<TornadoTensor> layers;

    /** The final read across the residual streams, before {@code output_norm}. */
    public final TornadoTensor headRead;

    public NemochonkTornadoWeights(
            TornadoTensor tokenEmbeddingTable,
            NemochonkLayerWeights<TornadoTensor> layers,
            TornadoTensor headRead,
            TornadoTensor outputNorm,
            TornadoTensor output,
            TornadoTensor unusedRope) {
        super(
                tokenEmbeddingTable,
                layers.attnNorm(),
                layers.q(),
                layers.k(),
                layers.v(),
                layers.output(),
                layers.ffnNorm(),
                layers.up(),
                layers.down(),
                layers.up(),
                outputNorm,
                unusedRope,
                unusedRope,
                output,
                DataType.F16);
        this.layers = layers;
        this.headRead = headRead;
    }
}

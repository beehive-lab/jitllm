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
package org.beehive.jitllm.backend.tornado.workspace;

import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

/**
 * The {@code nemochonk} decode plan's own device arrays: the residual streams, the delta product's
 * scratch and the latent mixture of experts' scratch. The shared buffers (the hidden state, the
 * attention's query, key and value, the caches and the recurrent state) stay in {@link
 * TornadoWorkspace}.
 */
public final class NemochonkDeviceArrays {

    /** The residual streams, {@code streams × dim}, stream-major. */
    public final FloatArray streams;

    /** Where a write forms every stream's new value before any stream is overwritten. */
    public final FloatArray streamsNext;

    /** The expert router's input, read before the mixer writes. */
    public final FloatArray shortcut;

    /** The query, every step's keys and every step's values, as projected. */
    public final FloatArray qkv;

    /** The same after the convolution and SiLU, then with queries and keys normalized. */
    public final FloatArray convOut;

    public final FloatArray gate;

    /** The raw decay projection, then each head's decay factor. */
    public final FloatArray decay;

    /** Every step's raw beta projection, then its logistic. */
    public final FloatArray beta;

    /** The delta product's read-out, then gated and normalized. */
    public final FloatArray recurrentOut;

    public final FloatArray routerLogits;
    public final IntArray selectedExperts;
    public final FloatArray routingWeights;

    /** The routed experts' shared input, {@code latent_down · shortcut}. */
    public final FloatArray latent;

    /** Each selected expert's hidden vector, one slice per expert. */
    public final FloatArray expertHidden;

    /** Each selected expert's latent output, one slice per expert. */
    public final FloatArray expertOut;

    /** The weighted sum of the experts' outputs, normalized. */
    public final FloatArray latentSum;

    /** The routed experts' contribution, {@code latent_up · latentSum}. */
    public final FloatArray routedOut;

    private NemochonkDeviceArrays(
            int dim,
            int streams,
            int convChannels,
            int valueWidth,
            int heads,
            int steps,
            int experts,
            int used,
            int expertHidden,
            int latent) {
        this.streams = TornadoWorkspaces.floats(streams * dim);
        this.streamsNext = TornadoWorkspaces.floats(streams * dim);
        this.shortcut = TornadoWorkspaces.floats(dim);
        this.qkv = TornadoWorkspaces.floats(convChannels);
        this.convOut = TornadoWorkspaces.floats(convChannels);
        this.gate = TornadoWorkspaces.floats(valueWidth);
        this.decay = TornadoWorkspaces.floats(heads);
        this.beta = TornadoWorkspaces.floats(steps * heads);
        this.recurrentOut = TornadoWorkspaces.floats(valueWidth);
        this.routerLogits = TornadoWorkspaces.floats(Math.max(1, experts));
        this.selectedExperts = TornadoWorkspaces.ints(Math.max(1, used));
        this.routingWeights = TornadoWorkspaces.floats(Math.max(1, used));
        this.latent = TornadoWorkspaces.floats(Math.max(1, latent));
        this.expertHidden = TornadoWorkspaces.floats(Math.max(1, used * expertHidden));
        this.expertOut = TornadoWorkspaces.floats(Math.max(1, used * latent));
        this.latentSum = TornadoWorkspaces.floats(Math.max(1, latent));
        this.routedOut = TornadoWorkspaces.floats(dim);
    }

    // @formatter:off
    /**
     * @param dim the model width
     * @param streams the residual streams
     * @param convChannels the delta product's convolved channels
     * @param valueWidth the delta product's value heads, concatenated
     * @param heads the delta product's heads
     * @param steps the delta-rule updates per token
     * @param experts the routed experts
     * @param used the experts selected per token
     * @param expertHidden an expert's hidden width
     * @param latent the experts' latent width
     */
    // @formatter:on
    public static NemochonkDeviceArrays allocate(
            int dim,
            int streams,
            int convChannels,
            int valueWidth,
            int heads,
            int steps,
            int experts,
            int used,
            int expertHidden,
            int latent) {
        return new NemochonkDeviceArrays(
                dim,
                streams,
                convChannels,
                valueWidth,
                heads,
                steps,
                experts,
                used,
                expertHidden,
                latent);
    }
}

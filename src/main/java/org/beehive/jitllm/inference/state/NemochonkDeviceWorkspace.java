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
package org.beehive.jitllm.inference.state;

import org.beehive.jitllm.backend.tornado.workspace.NemochonkBatchArrays;
import org.beehive.jitllm.backend.tornado.workspace.NemochonkDeviceArrays;
import org.beehive.jitllm.backend.tornado.workspace.TornadoWorkspace;
import org.beehive.jitllm.backend.tornado.workspace.TornadoWorkspaces;
import org.beehive.jitllm.model.nemochonk.NemochonkConfiguration;

// @formatter:off
/**
 * The device buffers a {@code nemochonk} decode plan binds, allocated when the session runs on an
 * accelerator.
 *
 * <p>The recurrent state is one array per kind, each recurrent block addressing its slice by {@link
 * NemochonkConfiguration#recurrentIndex}, and it starts at zero: a recurrence has no mask, so
 * whatever an allocation held would be read as the sequence's own history. The key/value cache is
 * the shared paged one, sized by the attention blocks alone. A session with a batched prefill also
 * gets the chunk-wide arrays its prefill graph binds.
 */
// @formatter:on
final class NemochonkDeviceWorkspace {

    private NemochonkDeviceWorkspace() {}

    static void allocate(NemochonkState state, NemochonkConfiguration c) {
        TornadoWorkspace ws = state.workspace;
        int dim = c.dim();
        int kvDim = c.kvDim();

        TornadoWorkspaces.activationFP16(ws, dim);
        ws.wrapX = TornadoWorkspaces.floats(dim);
        ws.wrapXb =
                TornadoWorkspaces.floats(
                        Math.max(dim, Math.max(c.queryDim(), c.recurrentValueWidth())));
        ws.wrapXb2 = TornadoWorkspaces.floats(dim);
        ws.wrapXbFP16 = TornadoWorkspaces.halfFloats(dim);
        ws.wrapHb = TornadoWorkspaces.floats(Math.max(1, c.hiddenDim()));
        ws.wrapLogits = TornadoWorkspaces.floats(c.vocabularySize());
        ws.wrapQ = TornadoWorkspaces.floats(c.queryDim());
        ws.wrapK = TornadoWorkspaces.floats(kvDim);
        ws.wrapV = TornadoWorkspaces.floats(kvDim);
        ws.wrapAtt = TornadoWorkspaces.floats(c.numberOfHeads() * c.contextLength());
        // Split-KV partials: per head, the splits' unnormalized outputs, then their maxima and
        // sums.
        ws.wrapAttSplit =
                TornadoWorkspaces.floats(
                        c.numberOfHeads()
                                * NemochonkConfiguration.DECODE_ATTENTION_SPLITS
                                * (c.headSize() + 2));

        // [0] = position, [1] = table-local KV slot.
        ws.positionHolder = TornadoWorkspaces.ints(2);
        // Partial sums of a reduction over dim, at the narrowest workgroup any reduction uses.
        int partials = 1 + (dim + 31) / 32;
        ws.temp = TornadoWorkspaces.floats(partials);
        ws.tempFFN = TornadoWorkspaces.floats(partials);
        ws.tempLogits = TornadoWorkspaces.floats(partials);

        int recurrent = c.recurrentBlockCount();
        ws.wrapConvState =
                TornadoWorkspaces.zeroedFloats(Math.max(1, recurrent * c.convStateSize()));
        ws.wrapDeltaState =
                TornadoWorkspaces.zeroedFloats(Math.max(1, recurrent * c.deltaStateSize()));

        ws.nemochonk =
                NemochonkDeviceArrays.allocate(
                        dim,
                        c.streams(),
                        c.recurrentConvChannels(),
                        c.recurrentValueWidth(),
                        c.recurrentHeads(),
                        c.householderSteps(),
                        c.numberOfExperts(),
                        c.numberOfExpertsUsed(),
                        c.expertHiddenDim(),
                        c.expertLatentDim());

        if (state.prefillBatchWidth > 1) {
            ws.nemochonkBatch = NemochonkBatchArrays.forChunk(c, state.prefillBatchWidth);
        }
    }
}

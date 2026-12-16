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
import org.beehive.jitllm.runtime.tensor.LongIndexedTensor;

// @formatter:off
/**
 * The device weights of a {@code qwen4exp} model: the {@code qwen35moe} trunk and experts, with no
 * block norms, plus the hyper-connection mixers and the PLE module's projections.
 *
 * <p>The PLE n-gram table stays on the host ({@link Ple#table}): it is twenty billion elements, and
 * each token reads sixteen rows of it, which the host gathers and stages.
 */
// @formatter:on
public final class Qwen4ExpTornadoWeights extends Qwen35MoeTornadoWeights {

    /**
     * One hyper-connection mixer: the grouped norm's gamma, the low-rank down and up, and the
     * per-stream injection logits ({@code null} for the output mixer).
     */
    public record HyperConnection(
            TornadoTensor norm, TornadoTensor down, TornadoTensor up, TornadoTensor inject) {}

    /**
     * The PLE module: key and value projections, three grouped-norm gammas, the depthwise
     * convolution's kernel as F32 ({@code [hcDim][kernel]}), and the host-side table.
     */
    public record Ple(
            TornadoTensor key,
            TornadoTensor value,
            TornadoTensor normKey,
            TornadoTensor normQuery,
            TornadoTensor normConv,
            TornadoTensor conv1d,
            LongIndexedTensor table,
            float tableScale) {}

    /**
     * One sparse layer's block indexer in F32: the query and key projections and their norms'
     * gammas.
     */
    public record Indexer(
            TornadoTensor query,
            TornadoTensor key,
            TornadoTensor queryNorm,
            TornadoTensor keyNorm) {}

    /**
     * Per layer, its indexer; {@code null} for a layer that attends densely, and for every layer
     * when the context is no longer than the indexer's top-k, where dense attention is exact.
     */
    public final Indexer[] indexer;

    public final HyperConnection[] hcAttn;
    public final HyperConnection[] hcFfn;
    public final HyperConnection hcHead;

    /** The PLE module, or {@code null} for a model without one. */
    public final Ple ple;

    /** Bytes of the device's tensors besides the routed experts, which always stay mapped. */
    public final long residentBytes;

    public Qwen4ExpTornadoWeights(
            Qwen35MoeTornadoWeights trunk,
            HyperConnection[] hcAttn,
            HyperConnection[] hcFfn,
            HyperConnection hcHead,
            Indexer[] indexer,
            Ple ple,
            long residentBytes) {
        super(trunk, trunk.experts());
        this.residentBytes = residentBytes;
        this.indexer = indexer;
        this.hcAttn = hcAttn;
        this.hcFfn = hcFfn;
        this.hcHead = hcHead;
        this.ple = ple;
    }
}

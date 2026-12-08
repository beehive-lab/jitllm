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
package org.beehive.jitllm.backend.tornado;

import java.lang.foreign.MemorySegment;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.inference.weights.tornado.TornadoWeights;
import org.beehive.jitllm.model.Configuration;
import org.beehive.jitllm.model.Model;

/**
 * The accelerated <b>sequential prefill</b> pass: stage one token's embedding, then run the plan's
 * prefill graphs.
 *
 * <p>The body is the one that ran before, moved rather than rewritten: the same two data-type
 * cases, the same byte arithmetic, the same delegation to {@link
 * TornadoVMMasterPlanPrefillDecode#tornadoVMForwardPrefill}. Sequential prefill stays selectable
 * and behaves identically.
 */
public final class TornadoPrefillPass {

    private TornadoPrefillPass() {}

    /**
     * Stages {@code token}'s embedding into the session's device carrier, then executes the
     * preprocessing and layer graphs — the logits graph is deliberately skipped, because a prefill
     * position's logits are discarded and only its KV entry matters.
     *
     * @param model the model (must carry {@link TornadoWeights})
     * @param state the session's state, whose workspace holds the embedding carrier
     * @param token input token id
     * @param position sequence position being processed
     * @param prefillPlan the prefill/decode plan wrapper
     */
    public static void prefill(
            Model model,
            State state,
            int token,
            int position,
            TornadoVMMasterPlanPrefillDecode prefillPlan) {
        final Configuration configuration = model.configuration();
        final TornadoWeights weights = (TornadoWeights) model.weights();

        // The same per-token staging the decode step does first: a family whose graphs read a
        // device input besides the embedding needs it for every prompt token too.
        model.stagePerTokenDeviceInputs(state, token, position);

        // The *embedding tensor's own* representation, not the model-wide weight type: they
        // agree for a uniform file and disagree for a mixed one, and staging 18-byte blocks as
        // 34-byte ones produces a plausible activation and wrong output. This is the same
        // dispatch TornadoForwardPass makes for the decode step.
        switch (weights.getTokenEmbeddingTable().dataType()) {
            case F16 -> {
                MemorySegment tokenEmbeddings =
                        weights.getTokenEmbeddingTable().asHalfFloatArray().getSegment();
                int bytes = Short.BYTES;
                MemorySegment.copy(
                        tokenEmbeddings,
                        (long) token * configuration.dim() * bytes,
                        state.workspace.embeddingX.getSegment(),
                        0,
                        (long) configuration.dim() * bytes);
            }
            case Q8_0 -> {
                MemorySegment tokenEmbeddings =
                        weights.getTokenEmbeddingTable().asByteArray().getSegment();
                int blocksPerToken = (configuration.dim() + 31) / 32;
                long bytesPerToken = (long) blocksPerToken * 34;
                MemorySegment.copy(
                        tokenEmbeddings,
                        (long) token * bytesPerToken,
                        state.workspace.embeddingX.getSegment(),
                        0,
                        bytesPerToken);
            }
            case Q4_0 -> {
                // Retained rather than materialized, so a row is 18 bytes per 32 weights.
                MemorySegment tokenEmbeddings =
                        weights.getTokenEmbeddingTable().asByteArray().getSegment();
                int blocksPerToken = (configuration.dim() + 31) / 32;
                long bytesPerToken = (long) blocksPerToken * 18;
                MemorySegment.copy(
                        tokenEmbeddings,
                        (long) token * bytesPerToken,
                        state.workspace.embeddingX.getSegment(),
                        0,
                        bytesPerToken);
            }
            case Q4_1, Q5_0, Q4_K, Q5_K, Q6_K -> {
                // Kept as the file stores it, decoded on the device: 20 bytes per 32 weights
                // (Q4_1), 22 (Q5_0), or 144, 176 or 210 per 256 (Q4_K, Q5_K, Q6_K).
                MemorySegment tokenEmbeddings =
                        weights.getTokenEmbeddingTable().asByteArray().getSegment();
                long bytesPerToken =
                        switch (weights.getTokenEmbeddingTable().dataType()) {
                            case Q4_1 -> (long) (configuration.dim() / 32) * 20;
                            case Q5_0 -> (long) (configuration.dim() / 32) * 22;
                            case Q4_K -> (long) (configuration.dim() / 256) * 144;
                            case Q5_K -> (long) (configuration.dim() / 256) * 176;
                            default -> (long) (configuration.dim() / 256) * 210;
                        };
                MemorySegment.copy(
                        tokenEmbeddings,
                        (long) token * bytesPerToken,
                        state.workspace.embeddingX.getSegment(),
                        0,
                        bytesPerToken);
            }
            default ->
                    throw new IllegalArgumentException(
                            "Unsupported embedding weight type: "
                                    + weights.getTokenEmbeddingTable().dataType());
        }

        prefillPlan.tornadoVMForwardPrefill(position);
    }
}

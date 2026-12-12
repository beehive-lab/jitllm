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
package org.beehive.jitllm.inference.speculative;

import org.beehive.jitllm.runtime.policy.ExecutionPolicy;

// @formatter:off
/**
 * Speculative decoding's settings: how many tokens the drafter proposes per step, and the n-gram
 * lengths it matches on (vLLM's {@code num_speculative_tokens}, {@code prompt_lookup_min} and
 * {@code prompt_lookup_max}).
 *
 * <p>Read from system properties, which the launcher's {@code --num-speculative-tokens}, {@code
 * --prompt-lookup-min} and {@code --prompt-lookup-max} set: the plan sizes its verify family from
 * them when it is built, so they are a process setting, not a per-request one.
 *
 * <p>Example: {@code -Djitllm.speculative.tokens=3} proposes up to three tokens after the last one,
 * and the target checks all four positions in one pass.
 */
// @formatter:on
public record SpeculativeConfig(int tokens, int lookupMin, int lookupMax) {

    /** Proposed tokens per step; 0 turns speculative decoding off. */
    public static final String TOKENS_PROPERTY = ExecutionPolicy.SPECULATIVE_TOKENS_PROPERTY;

    /** The shortest n-gram the drafter matches. */
    public static final String LOOKUP_MIN_PROPERTY = ExecutionPolicy.PROMPT_LOOKUP_MIN_PROPERTY;

    /** The longest n-gram the drafter matches, tried first. */
    public static final String LOOKUP_MAX_PROPERTY = ExecutionPolicy.PROMPT_LOOKUP_MAX_PROPERTY;

    /**
     * The most tokens a step may propose: with the last token, the verifier's rows, which {@link
     * org.beehive.jitllm.backend.tornado.kernels.TransformerSkinnyKernels#MAX_ROWS} bounds.
     */
    public static final int MAX_TOKENS = ExecutionPolicy.MAX_SPECULATIVE_TOKENS;

    /** Speculative decoding off. */
    public static final SpeculativeConfig OFF = new SpeculativeConfig(0, 1, 1);

    public SpeculativeConfig {
        if (tokens < 0 || tokens > MAX_TOKENS) {
            throw new IllegalArgumentException(
                    "speculative tokens must be between 0 and " + MAX_TOKENS + ", got " + tokens);
        }
        if (lookupMin < 1 || lookupMax < lookupMin) {
            throw new IllegalArgumentException(
                    "prompt lookup needs 1 <= min <= max, got min "
                            + lookupMin
                            + " and max "
                            + lookupMax);
        }
    }

    /** The settings the system properties give; {@link #OFF} when none is set. */
    public static SpeculativeConfig fromSystemProperties() {
        return of(ExecutionPolicy.fromSystemProperties());
    }

    /** The settings a policy carries; {@link #OFF} when it does not speculate. */
    public static SpeculativeConfig of(ExecutionPolicy policy) {
        if (policy.speculativeTokens() == 0) {
            return OFF;
        }
        return new SpeculativeConfig(
                policy.speculativeTokens(), policy.promptLookupMin(), policy.promptLookupMax());
    }

    /** Whether speculative decoding is on. */
    public boolean enabled() {
        return tokens > 0;
    }

    /** The positions one verification pass covers: the last token and the proposed ones. */
    public int verifyRows() {
        return tokens + 1;
    }
}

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
package org.beehive.jitllm.api;

import java.time.Duration;

/**
 * How long a generation took, and how fast it ran.
 *
 * <p>Immutable and thread-safe. This is the public replacement for the CLI's printed metrics: the
 * same numbers, returned rather than printed, so a program can act on them.
 *
 * <p>Rates are derived from the counts and durations rather than stored, so they cannot disagree
 * with them. A phase that took no measurable time reports a rate of zero rather than infinity — a
 * run too short to time is not a run of infinite speed.
 */
@Experimental
public final class GenerationTimings {

    private static final double NANOS_PER_SECOND = 1e9;

    private final Duration prefill;
    private final Duration decode;
    private final int promptTokens;
    private final int generatedTokens;
    private final int reusedPromptTokens;
    private final long draftedTokens;
    private final long acceptedDraftTokens;
    private final long targetPasses;

    public GenerationTimings(
            Duration prefill, Duration decode, int promptTokens, int generatedTokens) {
        this(prefill, decode, promptTokens, generatedTokens, 0);
    }

    /**
     * @param reusedPromptTokens prompt tokens the session already held in its key/value cache and
     *     did not feed again
     */
    public GenerationTimings(
            Duration prefill,
            Duration decode,
            int promptTokens,
            int generatedTokens,
            int reusedPromptTokens) {
        this(prefill, decode, promptTokens, generatedTokens, reusedPromptTokens, 0, 0, 0);
    }

    /**
     * @param draftedTokens tokens speculative decoding proposed; 0 where it did not run
     * @param acceptedDraftTokens of those, the ones the model accepted
     * @param targetPasses the model's decode-phase forward passes, verifications included; 0 where
     *     speculative decoding did not run
     */
    public GenerationTimings(
            Duration prefill,
            Duration decode,
            int promptTokens,
            int generatedTokens,
            int reusedPromptTokens,
            long draftedTokens,
            long acceptedDraftTokens,
            long targetPasses) {
        this.draftedTokens = draftedTokens;
        this.acceptedDraftTokens = acceptedDraftTokens;
        this.targetPasses = targetPasses;
        this.prefill = prefill == null ? Duration.ZERO : prefill;
        this.decode = decode == null ? Duration.ZERO : decode;
        this.promptTokens = promptTokens;
        this.generatedTokens = generatedTokens;
        this.reusedPromptTokens = reusedPromptTokens;
    }

    /**
     * Prompt tokens served from the session's cache instead of being fed again. The full prompt is
     * {@code reusedPromptTokens() + } {@link GenerationResult#promptTokens()}, which counts only
     * the tokens fed.
     */
    public int reusedPromptTokens() {
        return reusedPromptTokens;
    }

    /**
     * Whether this generation decoded speculatively ({@code ModelOptions.Builder#speculativeTokens}
     * on a plan that verifies, and greedy sampling).
     */
    public boolean speculative() {
        return targetPasses > 0;
    }

    /** Tokens speculative decoding proposed; 0 where it did not run. */
    public long draftedTokens() {
        return draftedTokens;
    }

    /** Proposed tokens the model accepted: each one a token decoded without its own pass. */
    public long acceptedDraftTokens() {
        return acceptedDraftTokens;
    }

    /** Accepted over proposed, or 0 with nothing proposed. */
    public double draftAcceptanceRate() {
        return draftedTokens == 0 ? 0.0 : (double) acceptedDraftTokens / draftedTokens;
    }

    /**
     * The model's decode-phase forward passes, verifications included, where speculative decoding
     * ran; 0 otherwise, where it is one per generated token.
     */
    public long targetPasses() {
        return targetPasses;
    }

    /** Time spent consuming the prompt. */
    public Duration prefill() {
        return prefill;
    }

    /** Time spent generating. */
    public Duration decode() {
        return decode;
    }

    /** Prompt tokens processed per second, or 0 when the phase was too short to time. */
    public double promptTokensPerSecond() {
        return rate(promptTokens, prefill);
    }

    /** Generated tokens per second — the throughput number that gets compared between runs. */
    public double generatedTokensPerSecond() {
        return rate(generatedTokens, decode);
    }

    private static double rate(int tokens, Duration duration) {
        long nanos = duration.toNanos();
        if (tokens <= 0 || nanos <= 0) {
            return 0.0;
        }
        return tokens / (nanos / NANOS_PER_SECOND);
    }

    @Override
    public String toString() {
        return String.format(
                        "prefill %d tok in %s (%.2f tok/s), decode %d tok in %s (%.2f tok/s)",
                        promptTokens,
                        prefill,
                        promptTokensPerSecond(),
                        generatedTokens,
                        decode,
                        generatedTokensPerSecond())
                + (speculative()
                        ? String.format(
                                ", speculative %d of %d drafts accepted in %d passes",
                                acceptedDraftTokens, draftedTokens, targetPasses)
                        : "");
    }
}

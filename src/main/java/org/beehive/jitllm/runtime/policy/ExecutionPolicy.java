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
package org.beehive.jitllm.runtime.policy;

import java.util.Objects;
import java.util.OptionalInt;
import org.beehive.jitllm.api.Experimental;

/**
 * How a session executes: the choices that select <b>which components run and how</b>.
 *
 * <p>An immutable value with structural equality, <b>resolved once when a session is created</b>
 * and never re-read per token. That is the whole point of it. Today these choices are {@code static
 * final} fields initialized from system properties at class initialization, which has three
 * consequences this type removes: a property set after the class loads silently does nothing, two
 * sessions of one model cannot differ, and tests reach for orderings and workarounds to control
 * something that should have been a parameter.
 *
 * <h2>What belongs here, and what does not</h2>
 *
 * <p>The line is not "settings a user might want to change". It is:
 *
 * <blockquote>
 *
 * A value that determines the <b>type, layout, count or capacity of a device array</b> is not
 * policy. A value that selects <b>which components run against arrays already sized</b> is.
 *
 * </blockquote>
 *
 * <p>So the phase strategy, the working prefill batch size, where sampling happens and the working
 * split-KV partition count are policy — each selects among components bound to buffers that already
 * exist. Context capacity, the key/value representation, block size and count, and the sizing
 * <i>maxima</i> those working values must fit inside are <b>not</b>: they belong to whoever
 * allocates.
 *
 * <p>A policy is part of a program's signature, and therefore of the compiled-program cache key:
 * two sessions with different policies resolve to different compiled programs rather than one
 * program behaving differently.
 *
 * <h2>Where it lives</h2>
 *
 * <p>In {@code runtime}, not in the facade, for the same reason the metrics seam is there: it is
 * <b>written from above</b> — a caller sets it through {@code ModelOptions} or {@code
 * SessionOptions} — and <b>read from below</b>, by the plans and layers that must not depend on the
 * public API package. A policy type in {@code api} would have made every backend that reads a
 * policy depend on the facade.
 *
 * @see Overrides for the field-by-field session override
 */
@Experimental
public final class ExecutionPolicy {

    /** Whether a turn runs as one token at a time, or as a prefill followed by decode. */
    public enum PhaseStrategy {
        SINGLE_TOKEN,
        PREFILL_DECODE
    }

    /** Where the next token is chosen. */
    public enum SamplingResidency {
        /** The logits come back and the host samples. */
        HOST,
        /** The device chooses, and the full logits row never leaves it. */
        DEVICE
    }

    /**
     * Where a batched prefill keeps the weights it decodes to FP16 for its tensor-core GEMMs: a
     * copy of every projection decoded once and kept, or one projection at a time, decoded again
     * for each chunk.
     */
    public enum DecodedProjections {
        /** The backend decides: kept while they fit its default allowance. */
        BACKEND,
        /** Every projection decoded once and kept on the device. */
        RESIDENT,
        /** One scratch the width of the widest projection, decoded again for each chunk. */
        PER_CHUNK
    }

    private final PhaseStrategy phaseStrategy;
    private final int prefillBatchSize;
    private final SamplingResidency samplingResidency;
    private final OptionalInt splitKvPartitions;
    private final boolean packedHalf2Attention;
    private final boolean scalarFp16KeyValueReads;
    private final boolean nativeLibraries;
    private final DecodedProjections decodedProjections;
    private final boolean hiddenStateToHost;
    private final int speculativeTokens;
    private final int promptLookupMin;
    private final int promptLookupMax;

    /** Proposed tokens per decode step; 0 turns speculative decoding off. */
    public static final String SPECULATIVE_TOKENS_PROPERTY = "jitllm.speculative.tokens";

    /** The shortest n-gram the prompt-lookup drafter matches. */
    public static final String PROMPT_LOOKUP_MIN_PROPERTY = "jitllm.speculative.promptLookupMin";

    /** The longest n-gram the prompt-lookup drafter matches, tried first. */
    public static final String PROMPT_LOOKUP_MAX_PROPERTY = "jitllm.speculative.promptLookupMax";

    /**
     * The most tokens a speculative step may propose: with the last token, the rows one
     * verification covers, which the verifier's per-row projections bound at eight.
     */
    public static final int MAX_SPECULATIVE_TOKENS = 7;

    /** The prompt-lookup n-gram lengths when none is chosen: vLLM's. */
    public static final int DEFAULT_PROMPT_LOOKUP_MIN = 2;

    public static final int DEFAULT_PROMPT_LOOKUP_MAX = 4;

    private ExecutionPolicy(
            PhaseStrategy phaseStrategy,
            int prefillBatchSize,
            SamplingResidency samplingResidency,
            OptionalInt splitKvPartitions,
            boolean packedHalf2Attention,
            boolean scalarFp16KeyValueReads,
            boolean nativeLibraries,
            DecodedProjections decodedProjections,
            boolean hiddenStateToHost,
            int speculativeTokens,
            int promptLookupMin,
            int promptLookupMax) {
        this.hiddenStateToHost = hiddenStateToHost;
        if (speculativeTokens < 0 || speculativeTokens > MAX_SPECULATIVE_TOKENS) {
            throw new IllegalArgumentException(
                    "speculativeTokens must be between 0 and "
                            + MAX_SPECULATIVE_TOKENS
                            + ": "
                            + speculativeTokens);
        }
        if (promptLookupMin < 1 || promptLookupMax < promptLookupMin) {
            throw new IllegalArgumentException(
                    "prompt lookup needs 1 <= min <= max, got min "
                            + promptLookupMin
                            + " and max "
                            + promptLookupMax);
        }
        this.speculativeTokens = speculativeTokens;
        this.promptLookupMin = promptLookupMin;
        this.promptLookupMax = promptLookupMax;
        this.nativeLibraries = nativeLibraries;
        this.decodedProjections = Objects.requireNonNull(decodedProjections, "decodedProjections");
        this.packedHalf2Attention = packedHalf2Attention;
        this.scalarFp16KeyValueReads = scalarFp16KeyValueReads;
        this.phaseStrategy = Objects.requireNonNull(phaseStrategy, "phaseStrategy");
        this.prefillBatchSize = prefillBatchSize;
        this.samplingResidency = Objects.requireNonNull(samplingResidency, "samplingResidency");
        this.splitKvPartitions = Objects.requireNonNull(splitKvPartitions, "splitKvPartitions");
        if (prefillBatchSize < 1) {
            throw new IllegalArgumentException(
                    "prefillBatchSize must be at least 1: " + prefillBatchSize);
        }
        if (splitKvPartitions.isPresent() && splitKvPartitions.getAsInt() < 1) {
            throw new IllegalArgumentException(
                    "splitKvPartitions must be at least 1 when set: "
                            + splitKvPartitions.getAsInt());
        }
        if (phaseStrategy == PhaseStrategy.SINGLE_TOKEN && prefillBatchSize != 1) {
            throw new IllegalArgumentException(
                    "a single-token policy has no prefill batch;"
                            + " prefillBatchSize was "
                            + prefillBatchSize
                            + ". Select PREFILL_DECODE, or leave the batch at 1 — a policy that names a"
                            + " batch it will not use would read as a setting that had been applied.");
        }
    }

    public static Builder builder() {
        return new Builder();
    }

    /** A builder seeded from an existing policy, for a field-by-field change. */
    public static Builder from(ExecutionPolicy base) {
        Objects.requireNonNull(base, "base");
        return new Builder()
                .phaseStrategy(base.phaseStrategy)
                .prefillBatchSize(base.prefillBatchSize)
                .samplingResidency(base.samplingResidency)
                .splitKvPartitions(base.splitKvPartitions)
                .packedHalf2Attention(base.packedHalf2Attention)
                .scalarFp16KeyValueReads(base.scalarFp16KeyValueReads)
                .nativeLibraries(base.nativeLibraries)
                .decodedProjections(base.decodedProjections)
                .hiddenStateToHost(base.hiddenStateToHost)
                .speculativeTokens(base.speculativeTokens)
                .promptLookup(base.promptLookupMin, base.promptLookupMax);
    }

    /**
     * The defaults this build runs with, read from the {@code llama.*} system properties.
     *
     * <p><b>One place</b>, and read per call rather than folded into a constant — which is the
     * defect being removed, so reproducing it here would be self-defeating. Callers resolve a
     * policy once per session and carry the value; nothing consults this in a loop.
     */
    public static ExecutionPolicy fromSystemProperties() {
        boolean prefillDecode = Boolean.getBoolean("jitllm.withPrefillDecode");
        int prefillBatch = Integer.getInteger("jitllm.prefillBatchSize", 1);
        return builder()
                .phaseStrategy(
                        prefillDecode ? PhaseStrategy.PREFILL_DECODE : PhaseStrategy.SINGLE_TOKEN)
                .prefillBatchSize(prefillDecode ? Math.max(1, prefillBatch) : 1)
                .samplingResidency(
                        Boolean.getBoolean("jitllm.deviceSample")
                                ? SamplingResidency.DEVICE
                                : SamplingResidency.HOST)
                .splitKvPartitions(
                        Boolean.getBoolean("jitllm.attention.splitKv")
                                ? OptionalInt.of(
                                        Integer.getInteger("jitllm.attention.splitKv.count", 8))
                                : OptionalInt.empty())
                .packedHalf2Attention(Boolean.getBoolean("jitllm.attention.deepHalf2"))
                .scalarFp16KeyValueReads(Boolean.getBoolean("jitllm.kvcache.fp16.scalar"))
                .nativeLibraries(nativeLibrariesFromProperties())
                .decodedProjections(decodedProjectionsFromProperties())
                .speculativeTokens(Integer.getInteger(SPECULATIVE_TOKENS_PROPERTY, 0))
                .promptLookup(
                        Integer.getInteger(PROMPT_LOOKUP_MIN_PROPERTY, DEFAULT_PROMPT_LOOKUP_MIN),
                        Integer.getInteger(PROMPT_LOOKUP_MAX_PROPERTY, DEFAULT_PROMPT_LOOKUP_MAX))
                .build();
    }

    /**
     * The property that pins {@link #decodedProjections()}: {@code resident} or {@code per-chunk};
     * unset, the backend decides.
     */
    public static final String DECODED_PROJECTIONS_PROPERTY = "jitllm.prefill.decodedProjections";

    private static DecodedProjections decodedProjectionsFromProperties() {
        String value = System.getProperty(DECODED_PROJECTIONS_PROPERTY);
        if (value == null || value.isBlank()) {
            return DecodedProjections.BACKEND;
        }
        return switch (value.trim().toLowerCase(java.util.Locale.ROOT)) {
            case "resident" -> DecodedProjections.RESIDENT;
            case "per-chunk" -> DecodedProjections.PER_CHUNK;
            default ->
                    throw new IllegalArgumentException(
                            "-D"
                                    + DECODED_PROJECTIONS_PROPERTY
                                    + " must be resident or per-chunk: "
                                    + value);
        };
    }

    /**
     * The property that asks for vendor native libraries: {@code -Djitllm.nativeLibraries=true}.
     */
    public static final String NATIVE_LIBRARIES_PROPERTY = "jitllm.nativeLibraries";

    /** The earlier spelling of {@link #NATIVE_LIBRARIES_PROPERTY}, honoured when set. */
    public static final String LEGACY_NATIVE_PREFILL_PROPERTY = "jitllm.prefill.native";

    /**
     * Whether native libraries were asked for or declined through a property, rather than left to
     * the default the loaded model resolves ({@code NativeLibrarySupport.defaultFor}).
     */
    public static boolean nativeLibrariesSpecified() {
        return System.getProperty(NATIVE_LIBRARIES_PROPERTY) != null
                || System.getProperty(LEGACY_NATIVE_PREFILL_PROPERTY) != null;
    }

    private static boolean nativeLibrariesFromProperties() {
        String current = System.getProperty(NATIVE_LIBRARIES_PROPERTY);
        String legacy = System.getProperty(LEGACY_NATIVE_PREFILL_PROPERTY);
        if (current != null
                && legacy != null
                && Boolean.parseBoolean(current) != Boolean.parseBoolean(legacy)) {
            throw new IllegalArgumentException(
                    "-D"
                            + NATIVE_LIBRARIES_PROPERTY
                            + "="
                            + current
                            + " and -D"
                            + LEGACY_NATIVE_PREFILL_PROPERTY
                            + "="
                            + legacy
                            + " disagree; drop "
                            + LEGACY_NATIVE_PREFILL_PROPERTY);
        }
        return Boolean.parseBoolean(current != null ? current : legacy);
    }

    public PhaseStrategy phaseStrategy() {
        return phaseStrategy;
    }

    /** Working prefill batch size; always 1 under {@link PhaseStrategy#SINGLE_TOKEN}. */
    public int prefillBatchSize() {
        return prefillBatchSize;
    }

    public SamplingResidency samplingResidency() {
        return samplingResidency;
    }

    /** Working split-KV partition count, or empty for the backend's own choice. */
    public OptionalInt splitKvPartitions() {
        return splitKvPartitions;
    }

    /** Whether the FP16 key/value scores accumulate packed, one {@code __hfma2} per pair. */
    public boolean packedHalf2Attention() {
        return packedHalf2Attention;
    }

    /**
     * Whether the FP16 key/value cache is read with scalar half loads instead of packed ones.
     *
     * <p>An evaluation aid, and a kernel variant on the same reasoning as {@link
     * #packedHalf2Attention()}.
     */
    public boolean scalarFp16KeyValueReads() {
        return scalarFp16KeyValueReads;
    }

    /**
     * Whether vendor native libraries (cuBLAS and cuDNN on CUDA, Apple MLX on Metal) may replace
     * JIT kernels where an implementation exists. Off by default: the JIT kernels run every
     * supported configuration, and the native path is experimental, narrower, and needs more device
     * memory (projection copies beside the weights).
     */
    public boolean nativeLibraries() {
        return nativeLibraries;
    }

    /**
     * Where a batched prefill keeps the weights it decodes to FP16; {@link
     * DecodedProjections#BACKEND} until a load resolves it against the device's budget.
     */
    public DecodedProjections decodedProjections() {
        return decodedProjections;
    }

    /**
     * Whether each step also copies the final-normalised hidden state (the input of the vocabulary
     * projection, {@code dim} floats) back to the host. Embedding models read their vector from it;
     * a text-generation session leaves it off and pays nothing.
     */
    public boolean hiddenStateToHost() {
        return hiddenStateToHost;
    }

    /**
     * How many tokens a greedy decode step proposes from earlier text (prompt lookup) for the model
     * to check in one pass; 0, the default, decodes one token per pass.
     *
     * <p>A plan-shaping choice: the GPU plan builds its verifier for this many rows when it is
     * built, on the families and weight types that verify speculatively (a plan that cannot logs
     * why and decodes plainly). Only greedy sampling speculates; a request that samples falls back
     * to one token per pass on the same plan.
     */
    public int speculativeTokens() {
        return speculativeTokens;
    }

    /** The shortest n-gram the prompt-lookup drafter matches; 2 unless set. */
    public int promptLookupMin() {
        return promptLookupMin;
    }

    /** The longest n-gram the prompt-lookup drafter matches, tried first; 4 unless set. */
    public int promptLookupMax() {
        return promptLookupMax;
    }

    @Override
    public boolean equals(Object other) {
        if (this == other) {
            return true;
        }
        if (!(other instanceof ExecutionPolicy that)) {
            return false;
        }
        return prefillBatchSize == that.prefillBatchSize
                && phaseStrategy == that.phaseStrategy
                && samplingResidency == that.samplingResidency
                && splitKvPartitions.equals(that.splitKvPartitions)
                && packedHalf2Attention == that.packedHalf2Attention
                && scalarFp16KeyValueReads == that.scalarFp16KeyValueReads
                && nativeLibraries == that.nativeLibraries
                && decodedProjections == that.decodedProjections
                && hiddenStateToHost == that.hiddenStateToHost
                && speculativeTokens == that.speculativeTokens
                && promptLookupMin == that.promptLookupMin
                && promptLookupMax == that.promptLookupMax;
    }

    @Override
    public int hashCode() {
        return Objects.hash(
                phaseStrategy,
                prefillBatchSize,
                samplingResidency,
                splitKvPartitions,
                packedHalf2Attention,
                scalarFp16KeyValueReads,
                nativeLibraries,
                decodedProjections,
                hiddenStateToHost,
                speculativeTokens,
                promptLookupMin,
                promptLookupMax);
    }

    @Override
    public String toString() {
        return "ExecutionPolicy[phase="
                + phaseStrategy
                + ", prefillBatch="
                + prefillBatchSize
                + ", sampling="
                + samplingResidency
                + ", splitKv="
                + (splitKvPartitions.isPresent() ? splitKvPartitions.getAsInt() : "backend")
                + ", packedHalf2="
                + packedHalf2Attention
                + ", scalarFp16Kv="
                + scalarFp16KeyValueReads
                + ", nativeLibraries="
                + nativeLibraries
                + ", decodedProjections="
                + decodedProjections
                + (hiddenStateToHost ? ", hiddenStateToHost=true" : "")
                + (speculativeTokens > 0
                        ? ", speculativeTokens="
                                + speculativeTokens
                                + ", promptLookup="
                                + promptLookupMin
                                + ".."
                                + promptLookupMax
                        : "")
                + "]";
    }

    public static final class Builder {

        private PhaseStrategy phaseStrategy = PhaseStrategy.SINGLE_TOKEN;
        private int prefillBatchSize = 1;
        private SamplingResidency samplingResidency = SamplingResidency.HOST;
        private OptionalInt splitKvPartitions = OptionalInt.empty();
        private boolean packedHalf2Attention;
        private boolean scalarFp16KeyValueReads;
        private boolean nativeLibraries;
        private DecodedProjections decodedProjections = DecodedProjections.BACKEND;
        private boolean hiddenStateToHost;
        private int speculativeTokens;
        private int promptLookupMin = DEFAULT_PROMPT_LOOKUP_MIN;
        private int promptLookupMax = DEFAULT_PROMPT_LOOKUP_MAX;

        private Builder() {}

        /**
         * Speculative decoding with prompt-lookup drafts: up to {@code tokens} (1 to {@value
         * #MAX_SPECULATIVE_TOKENS}) proposed per greedy step; 0, the default, turns it off.
         */
        public Builder speculativeTokens(int tokens) {
            this.speculativeTokens = tokens;
            return this;
        }

        /** The n-gram lengths prompt lookup matches, longest first; 2 to 4 by default. */
        public Builder promptLookup(int min, int max) {
            this.promptLookupMin = min;
            this.promptLookupMax = max;
            return this;
        }

        /** Copy the final-normalised hidden state to the host each step; off by default. */
        public Builder hiddenStateToHost(boolean hiddenStateToHost) {
            this.hiddenStateToHost = hiddenStateToHost;
            return this;
        }

        /**
         * Where a batched prefill keeps its decoded FP16 weights; the backend's choice by default.
         */
        public Builder decodedProjections(DecodedProjections decodedProjections) {
            this.decodedProjections =
                    Objects.requireNonNull(decodedProjections, "decodedProjections");
            return this;
        }

        /** Allow vendor native libraries where implemented; experimental, off by default. */
        public Builder nativeLibraries(boolean nativeLibraries) {
            this.nativeLibraries = nativeLibraries;
            return this;
        }

        public Builder packedHalf2Attention(boolean packedHalf2Attention) {
            this.packedHalf2Attention = packedHalf2Attention;
            return this;
        }

        public Builder scalarFp16KeyValueReads(boolean scalarFp16KeyValueReads) {
            this.scalarFp16KeyValueReads = scalarFp16KeyValueReads;
            return this;
        }

        public Builder phaseStrategy(PhaseStrategy phaseStrategy) {
            this.phaseStrategy = Objects.requireNonNull(phaseStrategy, "phaseStrategy");
            return this;
        }

        public Builder prefillBatchSize(int prefillBatchSize) {
            this.prefillBatchSize = prefillBatchSize;
            return this;
        }

        public Builder samplingResidency(SamplingResidency samplingResidency) {
            this.samplingResidency = Objects.requireNonNull(samplingResidency, "samplingResidency");
            return this;
        }

        public Builder splitKvPartitions(OptionalInt splitKvPartitions) {
            this.splitKvPartitions = Objects.requireNonNull(splitKvPartitions, "splitKvPartitions");
            return this;
        }

        public Builder splitKvPartitions(int splitKvPartitions) {
            return splitKvPartitions(OptionalInt.of(splitKvPartitions));
        }

        public ExecutionPolicy build() {
            return new ExecutionPolicy(
                    phaseStrategy,
                    prefillBatchSize,
                    samplingResidency,
                    splitKvPartitions,
                    packedHalf2Attention,
                    scalarFp16KeyValueReads,
                    nativeLibraries,
                    decodedProjections,
                    hiddenStateToHost,
                    speculativeTokens,
                    promptLookupMin,
                    promptLookupMax);
        }
    }

    /**
     * A session's field-by-field override of the model's policy.
     *
     * <p>Separate from {@link ExecutionPolicy} because "override two fields" and "here is a whole
     * policy" are different statements, and a caller building a session usually does not know the
     * model's default to build from. An unset field means <b>keep the model's</b>, which a complete
     * policy cannot express.
     */
    public static final class Overrides {

        private static final Overrides NONE = builder().build();

        private final PhaseStrategy phaseStrategy;
        private final Integer prefillBatchSize;
        private final SamplingResidency samplingResidency;
        private final OptionalInt splitKvPartitions;
        private final boolean splitKvSet;
        private final Boolean nativeLibraries;
        private final Boolean hiddenStateToHost;

        private Overrides(Builder builder) {
            this.hiddenStateToHost = builder.hiddenStateToHost;
            this.nativeLibraries = builder.nativeLibraries;
            this.phaseStrategy = builder.phaseStrategy;
            this.prefillBatchSize = builder.prefillBatchSize;
            this.samplingResidency = builder.samplingResidency;
            this.splitKvPartitions = builder.splitKvPartitions;
            this.splitKvSet = builder.splitKvSet;
        }

        /** Overrides nothing: the session runs the model's policy. */
        public static Overrides none() {
            return NONE;
        }

        public static Builder builder() {
            return new Builder();
        }

        /** These overrides with the hidden-state copy set; every other field kept. */
        public Overrides withHiddenStateToHost(boolean on) {
            Builder b = builder();
            b.phaseStrategy = phaseStrategy;
            b.prefillBatchSize = prefillBatchSize;
            b.samplingResidency = samplingResidency;
            b.splitKvPartitions = splitKvPartitions;
            b.splitKvSet = splitKvSet;
            b.nativeLibraries = nativeLibraries;
            b.hiddenStateToHost = on;
            return b.build();
        }

        /** Whether this overrides anything at all. */
        public boolean isEmpty() {
            return phaseStrategy == null
                    && prefillBatchSize == null
                    && samplingResidency == null
                    && !splitKvSet
                    && nativeLibraries == null
                    && hiddenStateToHost == null;
        }

        /** The model's policy with this session's fields applied. */
        public ExecutionPolicy applyTo(ExecutionPolicy base) {
            Objects.requireNonNull(base, "base");
            if (isEmpty()) {
                return base;
            }
            ExecutionPolicy.Builder builder = ExecutionPolicy.from(base);
            if (phaseStrategy != null) {
                builder.phaseStrategy(phaseStrategy);
                // A strategy change without a batch change would otherwise inherit the base's
                // batch, and SINGLE_TOKEN with a batch greater than one is rejected at
                // construction. Falling back to 1 keeps the override meaning what it says.
                if (phaseStrategy == PhaseStrategy.SINGLE_TOKEN && prefillBatchSize == null) {
                    builder.prefillBatchSize(1);
                }
            }
            if (prefillBatchSize != null) {
                builder.prefillBatchSize(prefillBatchSize);
            }
            if (samplingResidency != null) {
                builder.samplingResidency(samplingResidency);
            }
            if (splitKvSet) {
                builder.splitKvPartitions(splitKvPartitions);
            }
            if (nativeLibraries != null) {
                builder.nativeLibraries(nativeLibraries);
            }
            if (hiddenStateToHost != null) {
                builder.hiddenStateToHost(hiddenStateToHost);
            }
            return builder.build();
        }

        @Override
        public String toString() {
            return isEmpty()
                    ? "ExecutionPolicy.Overrides[none]"
                    : "ExecutionPolicy.Overrides[phase="
                            + phaseStrategy
                            + ", prefillBatch="
                            + prefillBatchSize
                            + ", sampling="
                            + samplingResidency
                            + ", splitKv="
                            + (splitKvSet ? String.valueOf(splitKvPartitions) : "unset")
                            + ", nativeLibraries="
                            + nativeLibraries
                            + ", hiddenStateToHost="
                            + hiddenStateToHost
                            + "]";
        }

        public static final class Builder {

            private PhaseStrategy phaseStrategy;
            private Integer prefillBatchSize;
            private SamplingResidency samplingResidency;
            private OptionalInt splitKvPartitions = OptionalInt.empty();
            private boolean splitKvSet;
            private Boolean nativeLibraries;
            private Boolean hiddenStateToHost;

            private Builder() {}

            /** Copy the final-normalised hidden state to the host each step (embeddings). */
            public Builder hiddenStateToHost(boolean hiddenStateToHost) {
                this.hiddenStateToHost = hiddenStateToHost;
                return this;
            }

            /** Allow or forbid vendor native libraries for this session. */
            public Builder nativeLibraries(boolean nativeLibraries) {
                this.nativeLibraries = nativeLibraries;
                return this;
            }

            public Builder phaseStrategy(PhaseStrategy phaseStrategy) {
                this.phaseStrategy = Objects.requireNonNull(phaseStrategy, "phaseStrategy");
                return this;
            }

            public Builder prefillBatchSize(int prefillBatchSize) {
                this.prefillBatchSize = prefillBatchSize;
                return this;
            }

            public Builder samplingResidency(SamplingResidency samplingResidency) {
                this.samplingResidency =
                        Objects.requireNonNull(samplingResidency, "samplingResidency");
                return this;
            }

            /**
             * Sets the working partition count; {@code OptionalInt.empty()} means the backend's.
             */
            public Builder splitKvPartitions(OptionalInt splitKvPartitions) {
                this.splitKvPartitions =
                        Objects.requireNonNull(splitKvPartitions, "splitKvPartitions");
                this.splitKvSet = true;
                return this;
            }

            public Builder splitKvPartitions(int splitKvPartitions) {
                return splitKvPartitions(OptionalInt.of(splitKvPartitions));
            }

            public Overrides build() {
                return new Overrides(this);
            }
        }
    }
}

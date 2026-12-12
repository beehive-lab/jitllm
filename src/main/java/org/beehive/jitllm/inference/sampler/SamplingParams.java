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
package org.beehive.jitllm.inference.sampler;

import java.util.List;

/**
 * Everything that decides how one next token is picked from the scores.
 *
 * <p>The neutral values switch a processor off: {@code topK <= 0}, {@code minP <= 0}, {@code
 * repeatPenalty == 1}, {@code presencePenalty == frequencyPenalty == 0}, and an empty {@link
 * #logitsProcessors()} list. When every processor is off, {@link #isPlain()} holds and {@link
 * Sampler#select} returns exactly the sampler {@link Sampler#selectSampler} always built, so
 * existing requests keep their arithmetic and their output.
 *
 * @param temperature 0 for greedy; otherwise the divisor applied before the softmax
 * @param topP nucleus threshold; outside (0, 1) it is off
 * @param topK keep only the {@code topK} highest scores; 0 or less is off
 * @param minP drop tokens whose probability is below {@code minP} times the highest; 0 is off
 * @param repeatPenalty llama.cpp-style: over the last {@link #REPEAT_WINDOW} generated tokens, a
 *     positive score is divided by it and a negative one multiplied; 1 is off
 * @param presencePenalty OpenAI-style: subtracted once from every token generated so far
 * @param frequencyPenalty OpenAI-style: subtracted once per occurrence of a generated token
 * @param seed seeds the random generator of the stochastic paths
 * @param logitsProcessors applied in order to the scores after the penalties, before anything else;
 *     empty is off. Processors may keep per-generation state, so a {@code SamplingParams} that
 *     carries any belongs to one request
 */
public record SamplingParams(
        float temperature,
        float topP,
        int topK,
        float minP,
        float repeatPenalty,
        float presencePenalty,
        float frequencyPenalty,
        long seed,
        List<LogitsProcessor> logitsProcessors) {

    /** Greedy decoding and nothing else: what a request that asks for no sampling gets. */
    public static final SamplingParams GREEDY = of(0f, 1f, 0L);

    public SamplingParams {
        logitsProcessors = logitsProcessors == null ? List.of() : List.copyOf(logitsProcessors);
    }

    /** Every processor but the logits processors, which are left empty. */
    public SamplingParams(
            float temperature,
            float topP,
            int topK,
            float minP,
            float repeatPenalty,
            float presencePenalty,
            float frequencyPenalty,
            long seed) {
        this(
                temperature,
                topP,
                topK,
                minP,
                repeatPenalty,
                presencePenalty,
                frequencyPenalty,
                seed,
                List.of());
    }

    /** How many of the most recent generated tokens {@link #repeatPenalty} looks at. */
    public static final int REPEAT_WINDOW = 64;

    /** Only temperature and top-p: the shape every request had before the other processors. */
    public static SamplingParams of(float temperature, float topP, long seed) {
        return new SamplingParams(temperature, topP, 0, 0f, 1f, 0f, 0f, seed);
    }

    /** The same parameters with {@code processors} in place of the current logits processors. */
    public SamplingParams withLogitsProcessors(List<LogitsProcessor> processors) {
        return new SamplingParams(
                temperature,
                topP,
                topK,
                minP,
                repeatPenalty,
                presencePenalty,
                frequencyPenalty,
                seed,
                processors);
    }

    /** No processor beyond temperature and top-p is active. */
    public boolean isPlain() {
        return topK <= 0 && minP <= 0f && !hasPenalties() && logitsProcessors.isEmpty();
    }

    /** Greedy and plain: the token is the argmax of the raw scores, wherever they live. */
    public boolean isGreedyArgmax() {
        return temperature == 0f && isPlain();
    }

    /** Some penalty reads the generated history. */
    public boolean hasPenalties() {
        return repeatPenalty != 1f || presencePenalty != 0f || frequencyPenalty != 0f;
    }
}

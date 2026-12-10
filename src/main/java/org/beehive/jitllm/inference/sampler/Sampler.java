/*
 * Copyright (c) 2024-2026, APT Group, Department of Computer Science,
 * The University of Manchester.
 *
 * Portions of this file are derived from Llama3.java
 * (https://github.com/mukel/llama3.java),
 * Copyright (c) 2024 Alfonso² Peterssen and Copyright (c) 2024 Andrej Karpathy.
 * Used under the MIT License; see the LICENSE file.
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

import java.util.random.RandomGenerator;
import java.util.random.RandomGeneratorFactory;
import org.beehive.jitllm.Options;
import org.beehive.jitllm.inference.Logits;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.tensor.standard.FloatTensor;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;

/**
 * Generic interface for sampling tokens from probability distributions. Supports both FloatTensor
 * and FloatArray tensor implementations.
 */
@FunctionalInterface
public interface Sampler {

    /** Greedy sampling: the highest score, which each {@link Logits} view scans its own way. */
    Sampler TENSOR_ARGMAX = Logits::argmax;

    /**
     * Legacy ARGMAX for backward compatibility.
     *
     * @deprecated Use TENSOR_ARGMAX instead
     */
    @Deprecated Sampler ARGMAX = TENSOR_ARGMAX;

    /**
     * Creates and configures a sampler for token generation based on specified parameters.
     *
     * <p>This method selects an appropriate sampling strategy for next-token prediction in language
     * model inference. It supports several sampling approaches:
     *
     * <ul>
     *   <li>Greedy sampling (temperature = 0): Always selects the most probable token
     *   <li>Temperature sampling: Adjusts probability distribution sharpness
     *   <li>Top-p (nucleus) sampling: Considers only tokens comprising the top p probability mass
     * </ul>
     *
     * <p>The method handles both {@link FloatTensor} and {@link FloatArray} logits types to support
     * both CPU and GPU execution paths.
     *
     * @param vocabularySize The size of the model's vocabulary
     * @param temperature A value controlling randomness in sampling:
     *     <ul>
     *       <li>0.0f: No randomness (greedy sampling)
     *       <li>1.0f: Standard sampling from unmodified distribution
     *       <li>&lt;1.0f: More deterministic (sharper distribution)
     *       <li>&gt;1.0f: More random (flatter distribution)
     *     </ul>
     *
     * @param topp The cumulative probability threshold for nucleus sampling (0.0-1.0).
     *     <ul>
     *       <li>Values ≤0 or ≥1: Disables top-p sampling
     *       <li>Values in (0,1): Restricts sampling to tokens comprising the top p probability mass
     *     </ul>
     *
     * @param rngSeed Seed value for the random number generator to ensure reproducibility
     * @return A configured {@link Sampler} that implements the selected sampling strategy and
     *     handles both tensor and array-based logits
     * @throws IllegalArgumentException if logits are of an unsupported type
     */
    static Sampler selectSampler(int vocabularySize, float temperature, float topp, long rngSeed) {
        Sampler sampler;
        if (temperature == 0.0f) {
            // greedy argmax sampling: take the token with the highest probability
            sampler = Sampler.TENSOR_ARGMAX; // Use TENSOR_ARGMAX instead of ARGMAX
        } else {
            // we sample from this distribution to get the next token
            RandomGenerator rng = RandomGeneratorFactory.getDefault().create(rngSeed);
            Sampler innerSampler;
            // Determine whether to use top-p (nucleus) sampling
            if (topp <= 0 || topp >= 1) {
                // If topp is outside (0,1), use standard categorical sampling
                // This samples directly from the probability distribution
                innerSampler = new CategoricalSampler(rng);
            } else {
                // Use top-p (nucleus) sampling with the specified threshold
                // This restricts sampling to only the most likely tokens that
                // cumulatively comprise the top p probability mass
                innerSampler = new ToppSampler(vocabularySize, topp, rng);
            }

            // Create a sampler that:
            // 1. Applies temperature scaling to the logits
            // 2. Converts logits to probabilities using softmax
            // 3. Delegates the actual sampling to the appropriate inner sampler
            sampler =
                    logits -> {
                        // Temperature scaling, then softmax. Which implementation runs is the
                        // view's business: the host and device paths keep the code they had, so the
                        // arithmetic and its ordering are unchanged. On the host view, because the
                        // samplers below read every score one by one.
                        Logits scores = logits.toHost();
                        scores.divideInPlace(0, scores.size(), temperature);
                        scores.softmaxInPlace(0, scores.size());
                        return innerSampler.sampleToken(scores);
                    };
        }
        return sampler;
    }

    /**
     * The sampler for {@code params}. With only temperature and top-p set this is exactly {@link
     * #selectSampler}, so those requests keep the arithmetic and the output they always had; any
     * other processor switches to a {@link ProcessingSampler}.
     *
     * <p>Build one per generation: a sampler with penalties counts the tokens it has returned.
     */
    static Sampler select(int vocabularySize, SamplingParams params) {
        return select(vocabularySize, params, null);
    }

    /**
     * As {@link #select(int, SamplingParams)}, with {@code mask} excluding tokens before every
     * pick. A mask always needs the {@link ProcessingSampler}.
     */
    static Sampler select(int vocabularySize, SamplingParams params, LogitMask mask) {
        if (mask != null) {
            return new ProcessingSampler(vocabularySize, params, mask);
        }
        if (params.isPlain()) {
            return selectSampler(
                    vocabularySize, params.temperature(), params.topP(), params.seed());
        }
        return new ProcessingSampler(vocabularySize, params);
    }

    static Sampler createSampler(Model model, Options options) {
        float temperature =
                Float.isNaN(options.temperature())
                        ? (float) model.chatFormat().defaultTemperature()
                        : options.temperature();
        float topp =
                Float.isNaN(options.topp())
                        ? (float) model.chatFormat().defaultTopP()
                        : options.topp();
        return selectSampler(
                model.configuration().vocabularySize(), temperature, topp, options.seed());
    }

    /**
     * Find the index of the maximum value in a FloatArray.
     *
     * @param array The FloatArray to find the maximum value in
     * @return The index of the maximum value
     */

    /**
     * Sample a token from the provided tensor.
     *
     * @param tensor The tensor containing probabilities/logits
     * @return The selected token index
     */
    int sampleToken(Logits logits);
}

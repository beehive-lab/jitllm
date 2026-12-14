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
package org.beehive.jitllm.runtime.batch;

/**
 * How one batch slot picks its next token this step, in the neutral form an executor reads.
 *
 * <p>Only the processors that can run where the scores already are: temperature, top-k, top-p,
 * min-p and a seed. Penalties and logits processors read the generated history on the host, so they
 * have no field here and a request that uses them never reaches a batch.
 *
 * @param temperature 0 is greedy argmax; otherwise positive and finite
 * @param topK keep the {@code topK} highest scores; {@code <= 0} keeps all
 * @param topP keep the smallest most-probable set whose mass exceeds {@code topP}; outside {@code
 *     (0, 1)} keeps all
 * @param minP keep tokens at least {@code minP} times as probable as the best one; {@code <= 0}
 *     keeps all
 * @param seed keys the slot's random stream; the same seed draws the same numbers whatever else is
 *     in the batch
 * @param step how many tokens this request has generated before this one: the stream's counter, so
 *     a draw depends on the request and its own progress, never on the step the engine is at
 */
public record SlotSampling(
        float temperature, int topK, float topP, float minP, long seed, int step) {

    /** Argmax, what an inactive slot and a greedy request get. */
    public static final SlotSampling GREEDY = new SlotSampling(0f, 0, 1f, 0f, 0L, 0);

    public SlotSampling {
        if (!(temperature >= 0f) || Float.isInfinite(temperature)) {
            throw new IllegalArgumentException(
                    "temperature must be 0 (greedy) or positive and finite, got " + temperature);
        }
        if (Float.isNaN(topP) || Float.isNaN(minP)) {
            throw new IllegalArgumentException("topP and minP must be numbers");
        }
    }

    public boolean isGreedy() {
        return temperature == 0f;
    }
}

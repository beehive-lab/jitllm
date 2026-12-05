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

/**
 * Excludes tokens before a pick, and learns which token was picked.
 *
 * <p>{@link ProcessingSampler} calls {@link #apply} on its private copy of the scores after the
 * penalties and before any selection, so an excluded token can win neither the greedy pick nor a
 * draw; then {@link #accept} with the token it returns. One mask drives one generation.
 */
public interface LogitMask {

    /** Sets the score of every excluded token to negative infinity. */
    void apply(float[] scores);

    /** The token the sampler returned. */
    void accept(int token);
}

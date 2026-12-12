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

/**
 * Proposes the tokens most likely to follow a sequence, for the target model to check in one pass.
 *
 * <p>A drafter is only a guess: a wrong proposal costs a verification row, never a wrong token,
 * because every emitted token is the target's own choice.
 */
public interface Drafter {

    /**
     * Writes at most {@code maxTokens} proposed continuations of {@code history[0..length)} into
     * {@code out} and returns how many; 0 proposes nothing, and the step decodes one token as
     * usual.
     */
    int propose(int[] history, int length, int maxTokens, int[] out);
}

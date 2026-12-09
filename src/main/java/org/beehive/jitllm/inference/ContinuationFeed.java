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
package org.beehive.jitllm.inference;

/**
 * Where a generation loop puts a continued turn's tokens, for a call with {@code startPosition >
 * 0}.
 *
 * <p>At position zero every loop agrees: a seed equal to the prompt's first token is fed once
 * ({@link PromptIngestion}). A continuation is where the loops differ, and a caller that rewinds
 * the key/value cache has to know which one it is talking to, because the two put the same prompt
 * one slot apart:
 *
 * <pre>
 *   SEED_THEN_PROMPT   slot S = seed, slot S+1.. = prompt[0..]
 *   PROMPT_ONLY        slot S = prompt[0], slot S+1.. = prompt[1..]   (seed not fed)
 * </pre>
 *
 * <p>Each loop records its own convention on the state it ran with ({@code
 * State.recordContinuationFeed}), so the answer comes from the code that has the behaviour rather
 * than from a table of families and policies kept beside it. A state no loop has run on yet has
 * none, and a caller must then not rewind.
 */
public enum ContinuationFeed {
    /** The seed is fed at the start position, and the prompt from the position after it. */
    SEED_THEN_PROMPT,
    /** The prompt is fed from the start position; the seed is not fed at all. */
    PROMPT_ONLY
}

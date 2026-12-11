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

import java.nio.IntBuffer;

/**
 * Rewrites the scores of one request before a token is picked from them.
 *
 * <p>The seam for constraints that act on the scores rather than on the distribution: structured
 * output (mask every token the grammar does not allow), {@code logit_bias}, banned or forced
 * tokens, minimum-length stop suppression. It is the per-request form of vLLM's v1 logits
 * processors ({@code AdapterLogitsProcessor}, {@code (output_token_ids, logits)}): one instance
 * serves one generation, so it may keep state across tokens.
 *
 * <p><b>Where it runs.</b> {@link ProcessingSampler} applies the processors of {@link
 * SamplingParams#logitsProcessors()} in list order, after the penalties and before greedy argmax,
 * top-k, temperature, min-p and top-p. A processor therefore sees raw (penalized) scores, never
 * probabilities, and what it masks is out for every sampling mode, greedy included.
 *
 * <p><b>Contract.</b> Edit {@code logits} in place; set an entry to {@link Float#NEGATIVE_INFINITY}
 * to exclude that token. Do not write {@code NaN}. If every token ends up excluded, the sampler
 * refuses the step with an {@link IllegalStateException} rather than pick an arbitrary token. A
 * processor runs on the generation's own thread, once per generated token.
 *
 * <p><b>Host only.</b> A processor needs the scores on the host. Device-side sampling never shows
 * them, so a request with processors is refused there instead of silently skipping them.
 */
@FunctionalInterface
public interface LogitsProcessor {

    /**
     * @param generated the tokens this generation has produced so far, oldest first, from position
     *     0 to {@code limit()}; read-only and valid only for this call
     * @param logits the scores for the next token, one per vocabulary entry, edited in place
     */
    void apply(IntBuffer generated, float[] logits);
}

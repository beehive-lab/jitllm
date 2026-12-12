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
 * What one speculative generation did: tokens the drafter proposed, how many the target accepted,
 * and the target passes it took, verifications and plain decode steps.
 *
 * <p>Example: 120 proposed, 84 accepted, 40 verifications, 30 decodes: 0.70 of proposals accepted,
 * and 154 tokens (84 accepted, 40 corrections or bonuses, 30 decoded) in 70 passes, 2.2 a pass.
 */
public record SpeculativeStats(long proposed, long accepted, long verifications, long decodes) {

    /** No speculative generation. */
    public static final SpeculativeStats NONE = new SpeculativeStats(0, 0, 0, 0);

    /** Accepted over proposed, or 0 with nothing proposed. */
    public double acceptanceRate() {
        return proposed == 0 ? 0.0 : (double) accepted / proposed;
    }

    /** Target passes: verifications and plain decode steps. */
    public long passes() {
        return verifications + decodes;
    }

    /** Emitted tokens per target pass: 1 without speculation. */
    public double tokensPerPass() {
        long passes = passes();
        return passes == 0 ? 0.0 : (double) (accepted + passes) / passes;
    }
}

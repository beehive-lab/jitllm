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
package org.beehive.jitllm.engine;

/**
 * How the scheduler takes KV blocks for a running request.
 *
 * <p>Both modes run on the same pool, the same block table and the same compiled plan: what differs
 * is only <i>when</i> table entries are filled in. No device buffer is reallocated or re-pointed in
 * either.
 */
public enum KvAllocation {

    /**
     * Blocks are taken as the sequence grows, vLLM v1's {@code allocate_slots}. Admission takes
     * what the known tokens need (the prompt, plus any tokens being replayed after a preemption);
     * each step then grows every running lease to cover the position it is about to write. When the
     * pool cannot supply a block, the latest-admitted running request is preempted in recompute
     * mode: its blocks go back, it returns to the front of the queue, and on readmission it
     * re-feeds its prompt and the tokens it had generated.
     *
     * <p>The default: the pool is sized to what is in flight rather than to every request's worst
     * case.
     */
    LAZY,

    /**
     * Admission reserves the whole declared budget — prompt plus {@code maxNewTokens} — and holds
     * it to a terminal state. A running request can never run out of blocks, so there is never a
     * preemption; the price is a pool sized for every admitted request's worst case. The behaviour
     * before lazy allocation, kept for deployments that prefer it.
     */
    WHOLE_BUDGET
}

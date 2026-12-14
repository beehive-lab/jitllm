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
package org.beehive.jitllm.runtime.kv;

import java.util.Arrays;

/**
 * A token sequence together with the chain hashes of its leading full blocks, computed on first use
 * and kept.
 *
 * <p>A request blocked at the head of the queue is looked up again on every step until it is
 * admitted. The chain hash of a block depends only on the tokens up to and including it, so hashing
 * them once per sequence — not once per lookup — leaves a repeated lookup with map probes and token
 * comparisons. A sequence whose tokens change (a preemption appends a replay) is a new {@code
 * PrefixHashes}.
 *
 * <p>Not thread-safe; the scheduler and the KV manager use it under their own locks.
 */
public final class PrefixHashes {

    private final int[] tokens;
    private BlockHash[] chain = new BlockHash[0];
    private int blockSizeTokens;
    private int hashed;

    /**
     * @param tokens the sequence; not copied, and must not change while this is in use
     */
    public PrefixHashes(int[] tokens) {
        this.tokens = tokens;
    }

    public int[] tokens() {
        return tokens;
    }

    public int length() {
        return tokens.length;
    }

    /** How many block hashes have been computed so far. */
    public int hashedBlocks() {
        return hashed;
    }

    /**
     * The chain hash of block {@code block} (zero-based) at {@code blockSizeTokens} tokens per
     * block, hashing the blocks before it first if they are not yet.
     */
    BlockHash hash(int block, int blockSizeTokens) {
        if (this.blockSizeTokens != blockSizeTokens) {
            this.blockSizeTokens = blockSizeTokens; // a different pool shape: start over
            this.hashed = 0;
        }
        if (block >= chain.length) {
            chain = Arrays.copyOf(chain, Math.max(block + 1, chain.length * 2));
        }
        while (hashed <= block) {
            BlockHash parent = hashed == 0 ? BlockHash.ROOT : chain[hashed - 1];
            int from = hashed * blockSizeTokens;
            chain[hashed] = BlockHash.chain(parent, tokens, from, from + blockSizeTokens);
            hashed++;
        }
        return chain[block];
    }
}

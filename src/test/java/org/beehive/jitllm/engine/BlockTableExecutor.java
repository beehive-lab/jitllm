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

import org.beehive.jitllm.runtime.batch.BatchExecutor;
import org.beehive.jitllm.runtime.batch.BatchSlots;
import org.beehive.jitllm.runtime.kv.BlockPool;

/**
 * A fake backend whose output depends on the whole KV of the sequence, read through the block table
 * — the property preemption has to preserve.
 *
 * <p>Each step writes the fed token into the physical block the table maps for its position, then
 * samples a hash of every token at positions {@code 0..pos} read back through the table. So a
 * replay that feeds a wrong token, a lease that did not grow before its position was written, or a
 * shared prefix block that was freed and overwritten all change the output instead of passing
 * unnoticed. Greedy and deterministic, as the real decode is.
 */
final class BlockTableExecutor implements BatchExecutor {

    private final BlockPool pool;
    private final int maxBatchSize;
    private final int[][] storage;

    BlockTableExecutor(BlockPool pool, int maxBatchSize) {
        this.pool = pool;
        this.maxBatchSize = maxBatchSize;
        this.storage = new int[pool.allocatedBlocks()][pool.blockSizeTokens()];
    }

    @Override
    public int maxBatchSize() {
        return maxBatchSize;
    }

    @Override
    public int[] decodeStep(BatchSlots batch) {
        int[] out = new int[batch.width()];
        int blockSize = pool.blockSizeTokens();
        for (int i = 0; i < batch.width(); i++) {
            if (!batch.active()[i]) {
                continue;
            }
            int slot = batch.kvSlots()[i];
            int pos = batch.positions()[i];
            storage[physical(slot, pos)][pos % blockSize] = batch.tokens()[i];
            long hash = 1469598103934665603L;
            for (int p = 0; p <= pos; p++) {
                hash = (hash ^ storage[physical(slot, p)][p % blockSize]) * 1099511628211L;
            }
            out[i] = 1 + (int) Math.floorMod(hash, 50_000L);
        }
        return out;
    }

    private int physical(int slot, int pos) {
        int block = pool.mapped(slot, pos / pool.blockSizeTokens());
        if (block == BlockPool.UNMAPPED) {
            throw new IllegalStateException(
                    "slot " + slot + " has no block mapped for position " + pos);
        }
        return block;
    }

    @Override
    public boolean isStopToken(int token) {
        return false;
    }
}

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
 * Automatic prefix caching: full KV blocks found again by the hash of the tokens leading up to
 * them, as in vLLM v1.
 *
 * <p>A system prompt, a few-shot preamble, a tool schema, the history a chat client re-sends every
 * turn — served traffic repeats its openings, and every repetition is prefill the device has
 * already done. Every full block a sequence writes is registered under a {@link BlockHash} chain
 * hash, and a new sequence reuses the longest run of leading blocks whose hashes it finds.
 *
 * <h2>What is shared, and when</h2>
 *
 * <ul>
 *   <li><b>Only full blocks.</b> A block is registered once every position in it has been written,
 *       and nothing writes a position twice, so a cached block is immutable. A partial last block
 *       stays private to its sequence; sharing it would let one sequence's decode write into KV
 *       another is reading. No copy-on-write is needed because there is nothing to copy.
 *   <li><b>Never the last known token.</b> A lookup covers at most {@code length - 1} tokens. The
 *       cache holds KV, not the logits the next token is sampled from, so the last known token is
 *       always fed again — and if it sat in a cached block, feeding it would write into a shared
 *       block. vLLM makes the same cut ({@code max_cache_hit_length = num_tokens - 1}).
 *   <li><b>Cached blocks outlive their sequences.</b> When the last lease referencing a cached
 *       block closes, the block stays registered and goes to the pool's eviction queue. It counts
 *       as free and is reclaimed — least recently freed first — only when the pool needs a block.
 *       So the cache costs no capacity, has no entry limit of its own, and a preempted request
 *       finds its own blocks again on readmission unless something needed them first.
 * </ul>
 *
 * <p>The index itself lives on {@link BlockPool}, next to the reference counts it has to agree
 * with. This class walks the hash chain and counts what it saved.
 *
 * <p>Not thread-safe on its own; {@link KvCacheManager} is the synchronizing owner.
 */
public final class PrefixCache {

    /**
     * The longest cached run of leading blocks for a token sequence.
     *
     * @param blocks the cached blocks, in logical order; empty on a miss
     * @param lastHash the hash of the last matched block, or {@link BlockHash#ROOT} on a miss
     */
    public record Match(int[] blocks, BlockHash lastHash) {
        static final Match NONE = new Match(new int[0], BlockHash.ROOT);

        public int tokens(int blockSizeTokens) {
            return blocks.length * blockSizeTokens;
        }
    }

    private final BlockPool pool;

    private long queries;
    private long hits;
    private long queriedTokens;
    private long hitTokens;
    private long blocksReused;

    public PrefixCache(BlockPool pool) {
        this.pool = pool;
    }

    /**
     * The longest run of leading full blocks of {@code tokens} that is cached, covering at most
     * {@code tokens.length - 1} tokens and at most {@code maxBlocks} blocks. Takes no reference and
     * counts nothing; a caller that uses the match shares the blocks and then calls {@link
     * #recordQuery}.
     */
    public Match lookup(int[] tokens, int maxBlocks) {
        return lookup(new PrefixHashes(tokens), maxBlocks);
    }

    /**
     * {@link #lookup(int[], int)} over a sequence whose block hashes are kept between lookups, so
     * looking up the same sequence again hashes nothing it has hashed before.
     */
    public Match lookup(PrefixHashes known, int maxBlocks) {
        int blockSize = pool.blockSizeTokens();
        int[] tokens = known.tokens();
        int limit = lookupLimit(tokens.length, maxBlocks);
        int[] found = new int[limit];
        BlockHash hash = BlockHash.ROOT;
        int matched = 0;
        while (matched < limit) {
            int from = matched * blockSize;
            BlockHash next = known.hash(matched, blockSize);
            int block = pool.cached(next, tokens, from);
            if (block == BlockPool.UNMAPPED) {
                break; // a chain is only reachable from its head: the first miss ends the match
            }
            found[matched++] = block;
            hash = next;
        }
        return matched == 0 ? Match.NONE : new Match(Arrays.copyOf(found, matched), hash);
    }

    /** The most blocks a lookup of {@code length} tokens may match: never the last token. */
    int lookupLimit(int length, int maxBlocks) {
        return Math.min(Math.max(0, length - 1) / pool.blockSizeTokens(), maxBlocks);
    }

    /**
     * Registers the full blocks of a sequence that are not registered yet, continuing the hash
     * chain from where {@code lease} left it.
     *
     * @param tokens the sequence's tokens; at least {@code filledTokens} of them
     * @param filledTokens positions whose KV has been written
     */
    void registerFullBlocks(KvLease lease, int[] tokens, int filledTokens) {
        int blockSize = pool.blockSizeTokens();
        int full = Math.min(filledTokens / blockSize, lease.blockCount());
        int[] blocks = lease.blocks();
        BlockHash hash = lease.chainHash();
        int next = lease.hashedBlocks();
        while (next < full) {
            int from = next * blockSize;
            hash = BlockHash.chain(hash, tokens, from, from + blockSize);
            pool.register(blocks[next], hash, tokens, from);
            next++;
        }
        lease.chain(next, hash);
    }

    /** Counts one lookup that was acted on, in tokens as vLLM reports them. */
    void recordQuery(int queried, int hit) {
        queries++;
        queriedTokens += queried;
        if (hit > 0) {
            hits++;
            hitTokens += hit;
            blocksReused += hit / pool.blockSizeTokens();
        }
    }

    /** Lookups that found at least one block. */
    public long hits() {
        return hits;
    }

    /** Lookups that found nothing. */
    public long misses() {
        return queries - hits;
    }

    /** Tokens offered to the cache: the known length of every request admitted. */
    public long queriedTokens() {
        return queriedTokens;
    }

    /** Tokens whose KV came from the cache instead of being computed. */
    public long hitTokens() {
        return hitTokens;
    }

    /** Blocks handed out from the cache rather than filled — the saving, in the pool's own unit. */
    public long blocksReused() {
        return blocksReused;
    }

    /** Blocks registered in the cache, referenced or not. */
    public int size() {
        return pool.cachedBlocks();
    }

    /**
     * Forgets every cached block nobody references. Blocks a live lease holds keep their hash until
     * it lets go, since that lease is still reading them.
     */
    public void clear() {
        pool.evictAllCached();
    }
}

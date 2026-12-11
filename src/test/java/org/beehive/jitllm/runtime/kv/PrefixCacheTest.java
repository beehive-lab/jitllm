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

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import org.junit.Test;

/**
 * Class A. Automatic prefix caching without a device: what is shared is entirely a question of
 * which block a hash names and who references it — the KV inside is the backend's business.
 */
public class PrefixCacheTest {

    private static final int BLOCK_TOKENS = 4;

    private static KvCacheManager manager(int slots, int blocksPerSlot) {
        return manager(slots * blocksPerSlot, slots, blocksPerSlot);
    }

    private static KvCacheManager manager(int totalBlocks, int slots, int blocksPerSlot) {
        KvCacheManager manager =
                new KvCacheManager(
                        new BlockPool(totalBlocks, blocksPerSlot, slots, BLOCK_TOKENS, 1024));
        manager.enablePrefixCaching();
        return manager;
    }

    private static int[] tokens(int... ids) {
        return ids;
    }

    /**
     * Leases for {@code prompt}, as if it were prefilled in full, and registers its full blocks.
     */
    private static KvLease prefill(KvCacheManager manager, int[] prompt) {
        KvLease lease = manager.acquireWithPrefix(prompt.length, prompt);
        manager.cacheFullBlocks(lease, prompt, prompt.length);
        return lease;
    }

    // ── the hash chain ──────────────────────────────────────────────────────────────────────

    private static BlockHash[] chain(int[] tokens) {
        BlockHash[] out = new BlockHash[tokens.length / BLOCK_TOKENS];
        BlockHash parent = BlockHash.ROOT;
        for (int i = 0; i < out.length; i++) {
            parent = BlockHash.chain(parent, tokens, i * BLOCK_TOKENS, (i + 1) * BLOCK_TOKENS);
            out[i] = parent;
        }
        return out;
    }

    /** The same prefix is the same chain; the chain diverges at the first differing block. */
    @Test
    public void theChainIsTheSameForTheSamePrefixAndDivergesAfterTheFirstDifference() {
        int[] a = tokens(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12);
        int[] b = tokens(1, 2, 3, 4, 5, 6, 7, 0, 9, 10, 11, 12); // differs in block 1

        BlockHash[] ha = chain(a);
        BlockHash[] hb = chain(b);
        assertArrayEquals("deterministic", ha, chain(a.clone()));
        assertEquals("block 0 is the same prefix", ha[0], hb[0]);
        assertNotEquals("block 1 differs", ha[1], hb[1]);
        assertNotEquals(
                "and so does block 2, although its own tokens are identical: it names the prefix",
                ha[2],
                hb[2]);
    }

    /** A block's hash depends on its position in the chain, not only its tokens. */
    @Test
    public void theSameTokensAfterADifferentOpeningHashDifferently() {
        int[] tokens = tokens(5, 5, 5, 5);
        BlockHash first = BlockHash.chain(BlockHash.ROOT, tokens, 0, 4);
        assertNotEquals(first, BlockHash.chain(first, tokens, 0, 4));
    }

    /** Kept hashes are the chain, computed lazily and only once per block. */
    @Test
    public void prefixHashesAreTheChainComputedOnce() {
        int[] tokens = tokens(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12);
        PrefixHashes known = new PrefixHashes(tokens);
        assertEquals("nothing hashed before it is asked", 0, known.hashedBlocks());
        BlockHash[] expected = chain(tokens);
        assertEquals(expected[1], known.hash(1, BLOCK_TOKENS));
        assertEquals("blocks 0 and 1, no further", 2, known.hashedBlocks());
        assertEquals(expected[0], known.hash(0, BLOCK_TOKENS));
        assertEquals(expected[2], known.hash(2, BLOCK_TOKENS));
        assertEquals(3, known.hashedBlocks());
    }

    /**
     * A head that cannot fit even if every block it might match were a hit is refused before any
     * hashing; one that passes that check and still does not fit is hashed once, not per retry.
     */
    @Test
    public void aBlockedHeadIsNotHashedAgainOnEveryRetry() {
        // Four blocks, two slots of four. A holds three, one stays free.
        try (KvCacheManager manager = manager(4, 2, 4)) {
            int[] prompt = tokens(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12);
            KvLease a = prefill(manager, prompt);
            assertEquals(1, manager.pool().freeBlocks());

            // Five known tokens, sixteen to cover: four blocks, at most one can be a hit.
            PrefixHashes cold = new PrefixHashes(tokens(9, 9, 9, 9, 9));
            assertNull(manager.tryAcquire(16, cold));
            assertEquals("4 - 1 > 1 free: refused before hashing", 0, cold.hashedBlocks());

            // Shares A's first two blocks, then diverges. Up to three hits would leave one fresh
            // block, which fits, so it is looked up — but only two hit, and two fresh do not fit.
            int[] longer = tokens(1, 2, 3, 4, 5, 6, 7, 8, 0, 0, 0, 0, 13);
            PrefixHashes warm = new PrefixHashes(longer);
            assertNull(manager.tryAcquire(16, warm));
            int hashed = warm.hashedBlocks();
            assertTrue("the lookup hashed the matching blocks", hashed > 0);
            assertNull(manager.tryAcquire(16, warm));
            assertEquals("and the retry hashed nothing new", hashed, warm.hashedBlocks());

            a.close();
            KvLease admitted = manager.tryAcquire(16, warm);
            assertNotNull("admitted once blocks free up", admitted);
            assertEquals("still reusing the prefix", 2 * BLOCK_TOKENS, admitted.prefilledTokens());
            admitted.close();
        }
    }

    // ── sharing ─────────────────────────────────────────────────────────────────────────────

    /**
     * A second sequence with the same opening reads the first one's blocks; the pool counts both.
     */
    @Test
    public void aCachedPrefixIsTheSameBlocksInTwoSlots() {
        try (KvCacheManager manager = manager(2, 4)) {
            int[] prompt = tokens(1, 2, 3, 4, 5, 6, 7, 8, 9);

            KvLease first = prefill(manager, prompt);
            assertEquals("nothing cached yet", 0, first.prefilledTokens());
            assertEquals("two full blocks registered; the partial third is not", 2, cache(manager));

            KvLease second = manager.acquireWithPrefix(prompt.length, prompt);
            assertEquals("both full blocks reused", 2 * BLOCK_TOKENS, second.prefilledTokens());
            for (int logical = 0; logical < 2; logical++) {
                int block = manager.pool().mapped(first.slot(), logical);
                assertEquals(
                        "literally the same block",
                        block,
                        manager.pool().mapped(second.slot(), logical));
                assertEquals("held by both leases", 2, manager.pool().references(block));
            }
            assertNotEquals(
                    "the partial block is private",
                    manager.pool().mapped(first.slot(), 2),
                    manager.pool().mapped(second.slot(), 2));
            first.close();
            second.close();
        }
    }

    /**
     * The last known token is always fed again, so it never sits in a reused block: a prompt that
     * is exactly two cached blocks reuses only the first, and the second is recomputed privately.
     */
    @Test
    public void aLookupNeverCoversTheLastKnownToken() {
        try (KvCacheManager manager = manager(2, 4)) {
            int[] prompt = tokens(1, 2, 3, 4, 5, 6, 7, 8);
            prefill(manager, prompt).close();

            KvLease next = manager.acquireWithPrefix(prompt.length, prompt);
            assertEquals(BLOCK_TOKENS, next.prefilledTokens());
            next.close();
        }
    }

    /** A different opening shares nothing, however similar it looks. */
    @Test
    public void aDifferentPrefixSharesNothing() {
        try (KvCacheManager manager = manager(2, 4)) {
            KvLease a = prefill(manager, tokens(1, 2, 3, 4, 9, 9, 9, 9, 0));
            KvLease b = manager.acquireWithPrefix(9, tokens(1, 2, 3, 5, 9, 9, 9, 9, 0));

            assertEquals("no prefix reused", 0, b.prefilledTokens());
            assertNotEquals(manager.pool().mapped(a.slot(), 0), manager.pool().mapped(b.slot(), 0));
            a.close();
            b.close();
        }
    }

    /** Only whole blocks are registered: a partial block may still be written. */
    @Test
    public void partialBlocksAreNotCached() {
        try (KvCacheManager manager = manager(2, 4)) {
            int[] prompt = tokens(1, 2, 3);
            KvLease lease = prefill(manager, prompt);
            assertEquals(0, cache(manager));
            assertNull(manager.pool().hashOf(manager.pool().mapped(lease.slot(), 0)));
            lease.close();
        }
    }

    /** Registration resumes where it stopped, as a sequence's blocks fill one by one. */
    @Test
    public void blocksAreRegisteredAsTheyFill() {
        try (KvCacheManager manager = manager(1, 4)) {
            int[] sequence = tokens(1, 2, 3, 4, 5, 6, 7, 8, 9);
            KvLease lease = manager.acquireWithPrefix(9, sequence);
            manager.cacheFullBlocks(lease, sequence, 4);
            assertEquals(1, cache(manager));
            manager.cacheFullBlocks(lease, sequence, 7);
            assertEquals("block 1 is not full yet", 1, cache(manager));
            manager.cacheFullBlocks(lease, sequence, 8);
            assertEquals(2, cache(manager));
            assertEquals(
                    "under the chain hash of the whole prefix",
                    chain(sequence)[1],
                    manager.pool().hashOf(manager.pool().mapped(lease.slot(), 1)));
            lease.close();
        }
    }

    // ── freed blocks stay cached, and are evicted LRU ─────────────────────────────────────────

    /** A finished sequence's full blocks stay cached, free, and reusable. */
    @Test
    public void freedBlocksStayCachedAndCountAsFree() {
        try (KvCacheManager manager = manager(2, 4)) {
            int[] prompt = tokens(1, 2, 3, 4, 5, 6, 7, 8, 9);
            KvLease first = prefill(manager, prompt);
            int block0 = manager.pool().mapped(first.slot(), 0);
            first.close();

            assertEquals("nobody references it", 0, manager.pool().references(block0));
            assertNotNull("but it keeps its hash", manager.pool().hashOf(block0));
            assertEquals(
                    "and costs no capacity",
                    manager.capacity().totalBlocks(),
                    manager.capacity().freeBlocks());
            assertEquals(2, manager.pool().cachedFreeBlocks());

            KvLease again = manager.acquireWithPrefix(prompt.length, prompt);
            assertEquals(2 * BLOCK_TOKENS, again.prefilledTokens());
            assertEquals(block0, manager.pool().mapped(again.slot(), 0));
            assertEquals(
                    "taken back out of the eviction queue", 0, manager.pool().cachedFreeBlocks());
            again.close();
        }
    }

    /**
     * Least recently freed is evicted first; a hit refreshes a block; uncached free blocks go
     * before any cached one.
     */
    @Test
    public void evictionIsLeastRecentlyFreedFirst() {
        try (KvCacheManager manager = manager(4, 4, 4)) {
            int[] a = tokens(1, 1, 1, 1, 0);
            int[] b = tokens(2, 2, 2, 2, 0);
            int[] c = tokens(3, 3, 3, 3, 0);
            int blockA = cachedBlockOf(manager, a);
            int blockB = cachedBlockOf(manager, b);
            int blockC = cachedBlockOf(manager, c);
            assertArrayEquals(new int[] {blockA, blockB, blockC}, manager.pool().evictionOrder());

            // A hit on B takes it back; freeing it again puts it at the tail.
            KvLease hit = manager.acquireWithPrefix(1, b);
            assertEquals(BLOCK_TOKENS, hit.prefilledTokens());
            hit.close();
            assertArrayEquals(new int[] {blockA, blockC, blockB}, manager.pool().evictionOrder());

            // One block is uncached and free: it goes first, and nothing is evicted.
            KvLease fresh = manager.acquire(BLOCK_TOKENS);
            assertEquals(3, cache(manager));
            // The next one has to evict, and evicts A.
            KvLease evicting = manager.acquire(BLOCK_TOKENS);
            assertEquals(blockA, manager.pool().mapped(evicting.slot(), 0));
            assertNull("A lost its hash", manager.pool().hashOf(blockA));
            assertEquals(1, manager.pool().evictions());
            fresh.close();
            evicting.close();
            KvLease miss = manager.acquireWithPrefix(a.length, a);
            assertEquals("so A misses", 0, miss.prefilledTokens());
            miss.close();
        }
    }

    /**
     * A sequence's tail is queued for eviction before its head: a chain is reached from its head.
     */
    @Test
    public void aSequencesTailIsEvictedBeforeItsHead() {
        try (KvCacheManager manager = manager(1, 4)) {
            KvLease lease = prefill(manager, tokens(1, 2, 3, 4, 5, 6, 7, 8));
            int head = manager.pool().mapped(lease.slot(), 0);
            int tail = manager.pool().mapped(lease.slot(), 1);
            lease.close();
            assertArrayEquals(new int[] {tail, head}, manager.pool().evictionOrder());
        }
    }

    /** A referenced cached block is pinned: neither allocation nor explicit eviction takes it. */
    @Test
    public void aCachedBlockIsNeverEvictedWhileReferenced() {
        try (KvCacheManager manager = manager(2, 2, 2)) {
            KvLease holder = prefill(manager, tokens(1, 2, 3, 4));
            int cached = manager.pool().mapped(holder.slot(), 0);

            IllegalStateException refused =
                    assertThrows(IllegalStateException.class, () -> manager.evict(cached));
            assertTrue(refused.getMessage(), refused.getMessage().contains("pinned"));
            assertNull(
                    "a request needing both blocks waits rather than taking the referenced one",
                    manager.tryAcquire(2 * BLOCK_TOKENS, tokens(9, 9, 9, 9, 9)));
            KvLease other = manager.acquire(BLOCK_TOKENS);
            assertNotEquals(cached, manager.pool().mapped(other.slot(), 0));
            assertNotNull(manager.pool().hashOf(cached));
            other.close();

            holder.close();
            manager.evict(cached); // free now: eviction drops the hash
            assertNull(manager.pool().hashOf(cached));
            assertEquals(0, cache(manager));
        }
    }

    /**
     * A hit on a cached block nobody references takes it out of the free count while sparing a
     * fresh one, and admission counts both: it never over-commits the pool.
     */
    @Test
    public void aHitOnAFreeCachedBlockIsCountedAgainstCapacity() {
        try (KvCacheManager manager = manager(2, 2, 2)) {
            int[] prompt = tokens(1, 2, 3, 4, 5);
            prefill(manager, prompt).close(); // one cached free block, one uncached
            assertNull(
                    "three blocks never fit in two",
                    manager.tryAcquire(3 * BLOCK_TOKENS, tokens(8, 8, 8, 8, 8)));
            KvLease hit = manager.tryAcquire(2 * BLOCK_TOKENS, prompt);
            assertNotNull(hit);
            assertEquals(BLOCK_TOKENS, hit.prefilledTokens());
            assertEquals(0, manager.capacity().freeBlocks());
            hit.close();
        }
    }

    /** A hash hit whose stored tokens differ is a miss: a collision never serves someone's KV. */
    @Test
    public void aHashHitIsVerifiedAgainstTheTokens() {
        BlockPool pool = new BlockPool(2, 2, 1, BLOCK_TOKENS, 1024);
        try (KvCacheManager manager = new KvCacheManager(pool)) {
            KvLease lease = manager.acquire(BLOCK_TOKENS);
            int block = pool.mapped(lease.slot(), 0);
            BlockHash forged = new BlockHash(42, 42);
            assertTrue(pool.register(block, forged, tokens(1, 2, 3, 4), 0));
            assertEquals(block, pool.cached(forged, tokens(1, 2, 3, 4), 0));
            assertEquals(BlockPool.UNMAPPED, pool.cached(forged, tokens(1, 2, 3, 5), 0));
            lease.close();
        }
    }

    /** Queries and hits are counted in tokens, as vLLM reports them. */
    @Test
    public void theCacheCountsQueriesAndHitsInTokens() {
        try (KvCacheManager manager = manager(2, 4)) {
            int[] prompt = tokens(1, 2, 3, 4, 5, 6, 7, 8, 9);
            KvLease a = prefill(manager, prompt);
            KvLease b = manager.acquireWithPrefix(prompt.length, prompt);

            PrefixCache cache = manager.prefixCache();
            assertEquals(2 * prompt.length, cache.queriedTokens());
            assertEquals(2 * BLOCK_TOKENS, cache.hitTokens());
            assertEquals(1, cache.hits());
            assertEquals("the first lookup found nothing", 1, cache.misses());
            assertEquals("two blocks of prefill not repeated", 2, cache.blocksReused());
            a.close();
            b.close();
        }
    }

    /** Without prefix caching nothing is hashed and nothing is reused. */
    @Test
    public void withoutPrefixCachingNothingIsCached() {
        try (KvCacheManager manager =
                new KvCacheManager(new BlockPool(8, 4, 2, BLOCK_TOKENS, 1024))) {
            int[] prompt = tokens(1, 2, 3, 4, 5, 6, 7, 8, 9);
            KvLease a = manager.acquireWithPrefix(prompt.length, prompt);
            manager.cacheFullBlocks(a, prompt, prompt.length);
            KvLease b = manager.acquireWithPrefix(prompt.length, prompt);
            assertEquals(0, b.prefilledTokens());
            assertEquals(0, manager.pool().cachedBlocks());
            assertNull(manager.prefixCache());
            a.close();
            b.close();
        }
    }

    /** Sharing a free block nobody vouches for would hand out storage with arbitrary contents. */
    @Test
    public void aFreeUncachedBlockCannotBeShared() {
        BlockPool pool = new BlockPool(4, 2, 2, BLOCK_TOKENS, 1024);
        IllegalStateException refused =
                assertThrows(IllegalStateException.class, () -> pool.share(0, 0, 3));
        assertTrue(refused.getMessage(), refused.getMessage().contains("free"));
    }

    private static int cache(KvCacheManager manager) {
        return manager.prefixCache().size();
    }

    private static int cachedBlockOf(KvCacheManager manager, int[] prompt) {
        KvLease lease = prefill(manager, prompt);
        int block = manager.pool().mapped(lease.slot(), 0);
        lease.close();
        return block;
    }
}

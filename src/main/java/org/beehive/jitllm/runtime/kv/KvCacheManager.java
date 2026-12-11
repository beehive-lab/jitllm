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
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.Set;
import org.beehive.jitllm.runtime.backend.CapacityQuery;
import org.beehive.jitllm.runtime.backend.KvCapacity;
import org.beehive.jitllm.runtime.diagnostics.DiagnosticCode;

/**
 * Owns KV block storage and leases it to sessions.
 *
 * <p>Thread-safe: admission and release race by design, since sessions are created and closed from
 * wherever the embedder happens to be.
 *
 * <p>Closing with live leases is an error rather than a silent free — a lease is a session, and
 * sessions close first [and the same rule applies to the model].
 */
public final class KvCacheManager implements CapacityQuery, AutoCloseable {

    private final BlockPool pool;
    private final Set<KvLease> live = Collections.newSetFromMap(new IdentityHashMap<>());
    private PrefixCache prefixCache;
    private KvStorage storage;
    private long generations;
    private boolean closed;

    public KvCacheManager(BlockPool pool) {
        this.pool = pool;
    }

    /**
     * Attaches the device storage this manager's leases address.
     *
     * @throws IllegalStateException if storage is already attached, or leases are live
     */
    /**
     * Whether device storage has been attached — that is, whether leases from this manager address
     * a shared pool rather than each session allocating its own arrays.
     *
     * <p>Read by the lowered path, for which shared storage is not an option but the precondition
     * of sharing a compiled program at all.
     */
    public synchronized boolean hasStorage() {
        return storage != null;
    }

    public synchronized void attach(KvStorage storage) {
        if (this.storage != null) {
            throw new IllegalStateException(
                    "this manager already has storage attached;"
                            + " swapping it under live leases is forbidden");
        }
        if (!live.isEmpty()) {
            throw new IllegalStateException(
                    "cannot attach storage with "
                            + live.size()
                            + " live lease(s): their views would not see it");
        }
        this.storage = storage;
        storage.publishBlockTable(pool.blockTable());
    }

    /** The attached device storage, or {@code null} when this manager only does the accounting. */
    public synchronized KvStorage storage() {
        return storage;
    }

    /**
     * Sizes a manager for a context length, one sequence's worth per session.
     *
     * @param maxSessions how many sequences the pool should hold at once
     * @param contextLength tokens one sequence may reach
     * @param blockSizeTokens tokens per block
     * @param bytesPerBlock device bytes one block occupies across all layers
     */
    public static KvCacheManager sizedFor(
            int maxSessions, int contextLength, int blockSizeTokens, long bytesPerBlock) {
        int slots = Math.max(1, maxSessions);
        int blocksPerSequence = ceilDiv(contextLength, blockSizeTokens);
        // Slots and blocks are sized together here — one sequence's worth per slot — which is the
        // conservative shape. Paging's whole point is that a pool may hold fewer blocks than
        // slots * blocksPerSlot, and nothing above this method assumes otherwise.
        return new KvCacheManager(
                new BlockPool(
                        totalBlocks(slots, blocksPerSequence),
                        blocksPerSequence,
                        slots,
                        blockSizeTokens,
                        bytesPerBlock));
    }

    /**
     * Blocks for {@code sessions} sequences of {@code blocksPerSequence} each, refused rather than
     * wrapped when the product does not fit: once the session count is the caller's, an overflow
     * would silently size the pool, and every array built from it, for a nonsense capacity.
     *
     * @throws IllegalArgumentException if the block count exceeds {@link Integer#MAX_VALUE}
     */
    public static int totalBlocks(int sessions, int blocksPerSequence) {
        try {
            // The scratch block the storage adds beyond the leasable range must fit as well.
            Math.addExact(Math.multiplyExact(sessions, blocksPerSequence), 1);
            return sessions * blocksPerSequence;
        } catch (ArithmeticException overflow) {
            throw new IllegalArgumentException(
                    "a key/value pool for "
                            + sessions
                            + " sessions of "
                            + blocksPerSequence
                            + " blocks exceeds the addressable block count; reduce"
                            + " maxConcurrentSessions or the context length",
                    overflow);
        }
    }

    /**
     * Leases enough blocks for {@code tokens} tokens.
     *
     * @throws IllegalStateException if the manager is closed, or the pool cannot satisfy it
     */
    public synchronized KvLease acquire(int tokens) {
        ensureOpen();
        int blocksNeeded = ceilDiv(tokens, pool.blockSizeTokens());
        return lease(PrefixCache.Match.NONE, blocksNeeded);
    }

    /**
     * Leases blocks for {@code tokens} tokens, reusing the longest cached prefix of {@code
     * knownTokens}, or answers {@code null} when the pool cannot supply the blocks the cache does
     * not.
     *
     * <p>The lease's first {@link KvLease#prefilledTokens()} positions are shared cached blocks;
     * the caller must not feed them again. Without prefix caching this is {@link #acquire} with the
     * capacity check folded in.
     *
     * <p>A cached block nobody references counts as free, so a hit on one takes it out of the free
     * count while saving a fresh block: the check counts both.
     *
     * @param tokens tokens the lease must cover now
     * @param knownTokens the sequence's known tokens — the prompt, plus anything being replayed
     *     after a preemption; looked up in the cache, all but the last
     * @return the lease, or {@code null} if the pool has too few free blocks
     * @throws IllegalStateException if the manager is closed, or no slot is free
     */
    public synchronized KvLease tryAcquire(int tokens, int[] knownTokens) {
        return tryAcquire(tokens, new PrefixHashes(knownTokens));
    }

    /**
     * {@link #tryAcquire(int, int[])} over known tokens whose block hashes are kept by the caller,
     * so a request retried every step while it waits at the head of the queue is hashed once.
     *
     * <p>Before any lookup, the best case is checked: even if every block the lookup may match is
     * a hit on a block someone else already holds, the rest must come from free blocks. A request
     * that does not fit even then is refused without hashing or probing the cache at all.
     */
    public synchronized KvLease tryAcquire(int tokens, PrefixHashes known) {
        ensureOpen();
        int blocksNeeded = ceilDiv(tokens, pool.blockSizeTokens());
        int maxHits =
                prefixCache == null
                        ? 0
                        : prefixCache.lookupLimit(
                                known.length(), Math.min(blocksNeeded, pool.blocksPerSlot()));
        if (blocksNeeded - maxHits > pool.freeBlocks()) {
            return null; // no hit pattern can make it fit
        }
        int[] knownTokens = known.tokens();
        PrefixCache.Match match =
                prefixCache == null
                        ? PrefixCache.Match.NONE
                        : prefixCache.lookup(known, Math.min(blocksNeeded, pool.blocksPerSlot()));
        int freeHits = 0;
        for (int block : match.blocks()) {
            freeHits += pool.references(block) == 0 ? 1 : 0;
        }
        if (blocksNeeded - match.blocks().length + freeHits > pool.freeBlocks()) {
            return null;
        }
        KvLease lease = lease(match, blocksNeeded);
        if (prefixCache != null) {
            prefixCache.recordQuery(knownTokens.length, lease.prefilledTokens());
        }
        return lease;
    }

    /**
     * {@link #tryAcquire}, but refusing loudly when the pool cannot supply the blocks.
     *
     * @throws IllegalStateException if the manager is closed, or the pool cannot satisfy it
     */
    public synchronized KvLease acquireWithPrefix(int tokens, int[] knownTokens) {
        KvLease lease = tryAcquire(tokens, knownTokens);
        if (lease == null) {
            throw new IllegalStateException(
                    DiagnosticCode.KV_POOL_EXHAUSTED.message(
                                    "KV pool exhausted: asked for "
                                            + ceilDiv(tokens, pool.blockSizeTokens())
                                            + " blocks, ")
                            + pool.freeBlocks()
                            + " free of "
                            + pool.totalBlocks());
        }
        return lease;
    }

    /** Takes a slot, shares the matched blocks into it, and reserves fresh ones for the rest. */
    private KvLease lease(PrefixCache.Match match, int blocksNeeded) {
        int slot = pool.reserveSlot();
        if (slot == BlockPool.NO_SLOT) {
            throw new IllegalStateException(
                    "no free KV slot: all "
                            + pool.maxSlots()
                            + " are held. Slots are addresses in one persistent block table, so there are"
                            + " exactly as many as the table was built with");
        }
        int[] shared = match.blocks();
        int hits = Math.min(shared.length, blocksNeeded);
        int[] blocks = new int[blocksNeeded];
        try {
            // Share first: a cached block nobody references is in the eviction queue, and taking
            // fresh blocks before claiming it could evict the very block about to be reused.
            for (int logical = 0; logical < hits; logical++) {
                pool.share(slot, logical, shared[logical]);
                blocks[logical] = shared[logical];
            }
            int[] fresh = pool.reserveAt(slot, hits, blocksNeeded - hits);
            System.arraycopy(fresh, 0, blocks, hits, fresh.length);
        } catch (RuntimeException e) {
            // Neither the slot nor the shared references may leak when the fresh blocks refuse.
            pool.release(slot, Arrays.copyOf(blocks, hits));
            throw e;
        }
        KvLease lease =
                new KvLease(
                        this,
                        slot,
                        ++generations,
                        blocks,
                        blocksNeeded * pool.blockSizeTokens(),
                        storage);
        if (hits > 0) {
            lease.prefilledTokens(hits * pool.blockSizeTokens());
            lease.chain(hits, match.lastHash());
        }
        live.add(lease);
        publish();
        return lease;
    }

    /**
     * Grows a live lease so it covers {@code tokens} tokens, taking free blocks into the same slot.
     *
     * <p>This is lazy allocation: a sequence holds blocks for what it has actually written, plus
     * the position it is about to write, rather than for the whole budget it declared. A pool that
     * cannot supply the blocks answers {@code false} and changes nothing — whether that means
     * preempting someone or failing is the scheduler's policy, not the pool's.
     *
     * <p>Publishes the table when it grows, which is at most once per block a sequence crosses.
     * Only the table's contents change; its identity is the pool's for life.
     *
     * @return {@code true} if the lease now covers {@code tokens}, {@code false} if the pool has
     *     too few free blocks
     * @throws IllegalStateException if the manager is closed, or {@code tokens} exceeds what one
     *     slot can ever hold
     */
    public synchronized boolean tryGrow(KvLease lease, int tokens) {
        ensureOpen();
        int needed = ceilDiv(tokens, pool.blockSizeTokens());
        int held = lease.blockCount();
        if (needed <= held) {
            return true;
        }
        if (needed > pool.blocksPerSlot()) {
            throw new IllegalStateException(
                    "a sequence asked to grow to "
                            + tokens
                            + " tokens but one slot holds at most "
                            + tokensPerSlot()
                            + ". Admission refuses budgets past the slot length, so this is a"
                            + " scheduler defect, not a capacity event");
        }
        int extra = needed - held;
        if (extra > pool.capacity().freeBlocks()) {
            return false;
        }
        lease.extend(pool.reserveAt(lease.slot(), held, extra), pool.blockSizeTokens());
        publish();
        return true;
    }

    /** What the pool has and what is left of it (D5). */
    @Override
    public synchronized KvCapacity capacity() {
        return pool.capacity();
    }

    /** The most tokens one slot can ever hold. */
    @Override
    public synchronized int tokensPerSlot() {
        return pool.blocksPerSlot() * pool.capacity().blockSizeTokens();
    }

    /** How many leases are live. */
    public synchronized int liveLeases() {
        return live.size();
    }

    /**
     * Turns on automatic prefix caching: every full block a sequence writes is registered under its
     * chain hash, and a sequence that begins with the same tokens reads those blocks instead of
     * computing them again. See {@link PrefixCache}.
     *
     * <p>Off unless enabled, at this level; the server turns it on for continuous batching. It
     * costs no pool capacity — a cached block nobody references is free, and evicted when the pool
     * needs it — only a hash per full block written.
     *
     * @throws IllegalStateException if it is already on
     */
    public synchronized void enablePrefixCaching() {
        if (prefixCache != null) {
            throw new IllegalStateException("this manager already has prefix caching enabled");
        }
        this.prefixCache = new PrefixCache(pool);
    }

    /**
     * Turns on automatic prefix caching. The entry bound is ignored: cached blocks are now bounded
     * by the pool itself and evicted least recently used when it needs them.
     *
     * @deprecated use {@link #enablePrefixCaching()}
     */
    @Deprecated
    public synchronized void enablePrefixCache(int maxEntries) {
        if (maxEntries <= 0) {
            throw new IllegalArgumentException(
                    "a prefix cache holds at least one entry, got " + maxEntries);
        }
        enablePrefixCaching();
    }

    /** Whether automatic prefix caching is on. */
    public synchronized boolean prefixCachingEnabled() {
        return prefixCache != null;
    }

    /** The prefix cache, or {@code null} if caching was never enabled. */
    public synchronized PrefixCache prefixCache() {
        return prefixCache;
    }

    /**
     * Registers this lease's full blocks that are not registered yet, so a later sequence starting
     * with the same tokens can share them. Called as a sequence's KV is written; cheap to call
     * again, since it resumes where the previous call stopped. A no-op without prefix caching.
     *
     * @param sequenceTokens the tokens fed so far — prompt, then generated — at least {@code
     *     filledTokens} of them
     * @param filledTokens positions whose KV has been written
     */
    public synchronized void cacheFullBlocks(
            KvLease lease, int[] sequenceTokens, int filledTokens) {
        if (prefixCache != null && !lease.isClosed()) {
            prefixCache.registerFullBlocks(lease, sequenceTokens, filledTokens);
        }
    }

    /** The pool this manager owns; its block table identity is stable for the manager's life. */
    public BlockPool pool() {
        return pool;
    }

    /**
     * Evicts a block, refusing while a live lease pins it.
     *
     * <p>The refusal is the point. Eviction that re-points a block a captured graph holds fails at
     * <b>replay</b>, not at eviction, and with {@code tornado.recover.bailout} at its default that
     * arrives as wrong output rather than an error [C1]. Refusing here is the last place the
     * problem is still reportable.
     *
     * <p>Republishes the table afterwards, since an eviction that succeeds changes what the device
     * should see.
     *
     * @throws IllegalStateException if the block is pinned by a live lease, or the manager is
     *     closed
     */
    public synchronized void evict(int block) {
        ensureOpen();
        pool.evict(block);
        publish();
    }

    synchronized void release(KvLease lease, int slot, int[] blocks) {
        if (live.remove(lease)) {
            pool.release(slot, blocks);
            publish();
        }
    }

    /**
     * Pushes the table to the device after it changes. Acquire and release only — never per token;
     * the hot path is the in-kernel walk.
     */
    private void publish() {
        if (storage != null) {
            storage.publishBlockTable(pool.blockTable());
        }
    }

    /**
     * @throws IllegalStateException if any lease is still live
     */
    @Override
    public synchronized void close() {
        if (closed) {
            return;
        }
        if (!live.isEmpty()) {
            throw new IllegalStateException(
                    "cannot close the KV cache manager with "
                            + live.size()
                            + " live lease(s): a lease is a session, and sessions close first");
        }
        closed = true;
        if (prefixCache != null) {
            prefixCache.clear();
        }
        if (storage != null) {
            storage.close();
        }
    }

    private void ensureOpen() {
        if (closed) {
            throw new IllegalStateException("this KV cache manager is closed");
        }
    }

    private static int ceilDiv(int value, int divisor) {
        return (value + divisor - 1) / divisor;
    }
}

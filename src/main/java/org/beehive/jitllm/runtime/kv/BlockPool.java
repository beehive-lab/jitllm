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
import java.util.BitSet;
import java.util.HashMap;
import java.util.Iterator;
import java.util.LinkedHashSet;
import java.util.Map;
import org.beehive.jitllm.runtime.backend.KvCapacity;
import org.beehive.jitllm.runtime.diagnostics.DiagnosticCode;

/**
 * The persistent block store behind the KV cache, and the one block table the kernels walk.
 *
 * <p><b>One array, allocated once</b> [C1]. Host code updates the table's <i>contents</i>; it never
 * replaces the array. CUDA-graph capture records buffer addresses, so a captured graph replays
 * against the addresses it captured — reallocating the table on a lease would silently invalidate
 * every captured graph. That is why {@link #blockTable()} hands out the same array for the pool's
 * whole life and why growing capacity is not something a lease can trigger.
 *
 * <p><b>The table is slot-major</b>, which is what lets a KV index say <i>which lease</i>:
 *
 * <pre>
 * blockTable[slot * blocksPerSlot + logicalBlock] = physical block, or UNMAPPED
 * </pre>
 *
 * <p><b>Physical blocks and logical slots are separate scarce resources.</b> A slot is an address
 * range in the table; a block is storage. Two leases never share a slot, but they may share a full
 * block through the automatic prefix cache, in which case the same physical block appears under two
 * slots and its reference count says how many.
 *
 * <p><b>Free blocks may still be cached</b> — vLLM v1's {@code BlockPool} with its {@code
 * FreeKVCacheBlockQueue}. A full block that was registered under a {@link BlockHash} keeps its hash
 * when the last lease lets go of it: it is free, counted as free, and handed out when the pool
 * needs it, but until then a later sequence with the same prefix can take it back by hash instead
 * of recomputing it. Allocation takes free blocks in this order:
 *
 * <ol>
 *   <li>blocks with no hash, lowest index first — nothing is lost by using them;
 *   <li>then cached free blocks, least recently freed first, dropping the hash as the block is
 *       reused. A lease frees its blocks last-to-first, so a sequence's tail is evicted before its
 *       head: a chain is only reachable from its first block, and the tail is the least likely to
 *       be shared.
 * </ol>
 *
 * <p>A block with any reference is never evicted, and a block is only ever registered once it is
 * full, so a cached block is never written again: nothing that is being written is shared.
 *
 * <p>Not thread-safe on its own; {@link KvCacheManager} is the synchronizing owner.
 */
public final class BlockPool {

    /** The one persistent table. Index: {@code slot * blocksPerSlot + logicalBlock}. */
    private final int[] blockTable;

    private final BitSet leasedBlocks;

    /**
     * How many leases reference each block.
     *
     * <p>A block used to belong to exactly one lease, so a {@code BitSet} said everything. Prefix
     * sharing breaks that: two sequences that begin with the same tokens can read the same blocks,
     * and freeing on the first release would pull storage out from under the second. The bitset
     * still answers "is this block spoken for"; the counts answer "by how many".
     */
    private final int[] references;

    /** Free blocks that carry no hash: the first to be handed out. */
    private final BitSet uncachedFree;

    /**
     * Free blocks that still carry a hash, least recently freed first: the eviction order. A block
     * taken back by a cache hit leaves this queue; a block handed out for new KV is evicted from
     * the head.
     */
    private final LinkedHashSet<Integer> cachedFree = new LinkedHashSet<>();

    /** The hash a block was registered under, or {@code null}. Referenced and free blocks alike. */
    private final BlockHash[] hashes;

    /** The tokens a cached block holds, kept to verify a hit beyond the hash. */
    private final int[][] cachedTokens;

    /** The automatic prefix cache's index: one block per hash. */
    private final Map<BlockHash, Integer> cachedByHash = new HashMap<>();

    private long evictions;

    private final BitSet usedSlots;
    private final int totalBlocks;
    private final int blocksPerSlot;
    private final int maxSlots;
    private final int blockSizeTokens;
    private final long bytesPerBlock;

    /**
     * A table entry that names no block. Distinct from block 0, which is a real block.
     *
     * <p><b>Host-side only.</b> As a device index it would be an out-of-bounds negative write, and
     * inactive slots still execute the KV kernels every step. The store translates it to {@link
     * #scratchBlock()} when it publishes the table — see {@code TornadoKvStore.publishBlockTable}
     */
    public static final int UNMAPPED = -1;

    /** No slot: what a lease that could not be placed would carry. Never a valid table index. */
    public static final int NO_SLOT = -1;

    /**
     * The degenerate shape: as many slots as blocks, each able to hold the whole pool.
     *
     * <p>It asks no question about how leases will be sized, which is what makes it the right
     * default for a manager doing accounting with no device storage behind it, and for tests.
     * Production sizes the two dimensions explicitly through {@link KvCacheManager#sizedFor(int,
     * int, int, long)}, because the table it builds is {@code maxSlots * blocksPerSlot} entries and
     * this shape squares that.
     */
    public BlockPool(int totalBlocks, int blockSizeTokens, long bytesPerBlock) {
        this(totalBlocks, totalBlocks, totalBlocks, blockSizeTokens, bytesPerBlock);
    }

    /**
     * One further block is reserved beyond {@code totalBlocks} as the <b>scratch block</b>. It is
     * never leasable and never in the free set; it exists because an inactive slot still runs the
     * KV kernels every step and must write somewhere harmless. This is #129's arrangement, promoted
     * onto the pool.
     *
     * @param totalBlocks physical blocks the pool can hand out, excluding the scratch block
     * @param blocksPerSlot table entries reserved for one slot — a slot's maximum length
     * @param maxSlots how many sequences may be addressed at once
     * @param blockSizeTokens tokens one block holds
     * @param bytesPerBlock device bytes one block occupies across all layers
     */
    public BlockPool(
            int totalBlocks,
            int blocksPerSlot,
            int maxSlots,
            int blockSizeTokens,
            long bytesPerBlock) {
        if (totalBlocks <= 0) {
            throw new IllegalArgumentException(
                    "a pool needs at least one block, got " + totalBlocks);
        }
        if (blockSizeTokens <= 0) {
            throw new IllegalArgumentException(
                    "a block holds at least one token, got " + blockSizeTokens);
        }
        if (blocksPerSlot <= 0 || maxSlots <= 0) {
            throw new IllegalArgumentException(
                    "a pool needs at least one slot of at least one block, got "
                            + maxSlots
                            + " x "
                            + blocksPerSlot);
        }
        if ((long) maxSlots * blocksPerSlot > Integer.MAX_VALUE) {
            throw new IllegalArgumentException("block table would overflow an int index");
        }
        this.totalBlocks = totalBlocks;
        this.blocksPerSlot = blocksPerSlot;
        this.maxSlots = maxSlots;
        this.blockTable = new int[maxSlots * blocksPerSlot];
        Arrays.fill(this.blockTable, UNMAPPED);
        this.leasedBlocks = new BitSet(totalBlocks);
        this.references = new int[totalBlocks];
        this.uncachedFree = new BitSet(totalBlocks);
        this.uncachedFree.set(0, totalBlocks);
        this.hashes = new BlockHash[totalBlocks];
        this.cachedTokens = new int[totalBlocks][];
        this.usedSlots = new BitSet(maxSlots);
        this.blockSizeTokens = blockSizeTokens;
        this.bytesPerBlock = bytesPerBlock;
    }

    /**
     * The block table itself, not a copy.
     *
     * <p>Deliberately the live array: its identity is part of the contract, and handing back a copy
     * would let a caller believe it had updated the table when it had not.
     */
    public int[] blockTable() {
        return blockTable;
    }

    public int totalBlocks() {
        return totalBlocks;
    }

    public int blocksPerSlot() {
        return blocksPerSlot;
    }

    public int maxSlots() {
        return maxSlots;
    }

    public int blockSizeTokens() {
        return blockSizeTokens;
    }

    public KvCapacity capacity() {
        return new KvCapacity(totalBlocks, freeBlocks(), blockSizeTokens, bytesPerBlock);
    }

    public long bytesPerBlock() {
        return bytesPerBlock;
    }

    /** Claims a free slot, or {@link #NO_SLOT} when every slot is taken. */
    int reserveSlot() {
        int slot = usedSlots.nextClearBit(0);
        if (slot >= maxSlots) {
            return NO_SLOT;
        }
        usedSlots.set(slot);
        return slot;
    }

    /**
     * Reserves {@code count} blocks and maps them into {@code slot}'s range of the table.
     *
     * <p>Which physical blocks a slot gets is the pool's business, and deliberately not the
     * identity mapping any more: the whole point of the table is that the two are independent.
     *
     * @return the block indices reserved, in logical order
     * @throws IllegalStateException if the pool cannot satisfy the request
     */
    int[] reserve(int slot, int count) {
        return reserveAt(slot, 0, count);
    }

    /**
     * Reserves {@code count} more blocks and maps them into {@code slot}'s range starting at
     * logical block {@code firstLogical} — how a lease grows as its sequence does.
     *
     * <p>Only the table's <i>contents</i> change; the array is the one the pool was built with, so
     * a captured graph walking it sees the new mapping on its next upload and nothing is rebound.
     *
     * @return the block indices reserved, in logical order
     * @throws IllegalStateException if the pool cannot satisfy the request, or the slot would grow
     *     past its fixed length
     */
    int[] reserveAt(int slot, int firstLogical, int count) {
        if (count < 0) {
            throw new IllegalArgumentException(
                    "cannot reserve a negative number of blocks: " + count);
        }
        if (firstLogical < 0 || firstLogical + count > blocksPerSlot) {
            throw new IllegalStateException(
                    "a slot holds at most "
                            + blocksPerSlot
                            + " blocks, asked for "
                            + (firstLogical + count)
                            + ". The pool's slot length is fixed at"
                            + " construction, because changing it reshapes the table every graph captured");
        }
        int free = freeBlocks();
        if (count > free) {
            throw new IllegalStateException(
                    DiagnosticCode.KV_POOL_EXHAUSTED.message(
                                    "KV pool exhausted: asked for " + count + " blocks, ")
                            + free
                            + " free of "
                            + totalBlocks
                            + ". Growing the pool invalidates captured graphs, so it is not done here");
        }
        int[] blocks = new int[count];
        for (int found = 0; found < count; found++) {
            int block = takeFree();
            leasedBlocks.set(block);
            references[block] = 1;
            blockTable[slot * blocksPerSlot + firstLogical + found] = block;
            blocks[found] = block;
        }
        return blocks;
    }

    /** Free blocks: uncached ones plus cached ones nobody references, which are evictable. */
    int freeBlocks() {
        return uncachedFree.cardinality() + cachedFree.size();
    }

    /**
     * An uncached free block if there is one, else the least recently freed cached one, evicted.
     */
    private int takeFree() {
        int block = uncachedFree.nextSetBit(0);
        if (block >= 0) {
            uncachedFree.clear(block);
            return block;
        }
        Iterator<Integer> oldest = cachedFree.iterator();
        block = oldest.next();
        oldest.remove();
        dropHash(block);
        evictions++;
        return block;
    }

    /**
     * Returns blocks to the pool, unmaps the slot's range, and frees the slot.
     *
     * <p>Blocks are released last to first, so that among one sequence's cached blocks the tail is
     * queued for eviction ahead of the head.
     */
    void release(int slot, int[] blocks) {
        for (int i = blocks.length - 1; i >= 0; i--) {
            releaseOne(blocks[i]);
        }
        if (slot != NO_SLOT) {
            Arrays.fill(blockTable, slot * blocksPerSlot, (slot + 1) * blocksPerSlot, UNMAPPED);
            usedSlots.clear(slot);
        }
    }

    /** Whether a block is currently leased — a pinned block must never be handed out again. */
    public boolean isLeased(int block) {
        return block >= 0 && block < totalBlocks && leasedBlocks.get(block);
    }

    /**
     * The block inactive slots point at, and nothing else ever does.
     *
     * <p>It sits one past the leasable range, is never handed out, and never appears in a lease. A
     * slot with no sequence in it still executes the KV kernels each step [#129], so its writes
     * have to land somewhere that no live sequence reads. Pointing them at block 0 would corrupt
     * whoever holds it; leaving them {@link #UNMAPPED} would index out of bounds.
     */
    public int scratchBlock() {
        return totalBlocks;
    }

    /** Blocks the device storage must allocate: the leasable ones plus the scratch block. */
    public int allocatedBlocks() {
        return totalBlocks + 1;
    }

    /**
     * Evicts a block, or refuses if it is pinned by a live lease.
     *
     * @throws IllegalStateException if the block is leased — the caller may not evict it
     * @throws IllegalArgumentException if the block is the scratch block or out of range
     */
    public void evict(int block) {
        if (block == scratchBlock()) {
            throw new IllegalArgumentException(
                    "the scratch block is not evictable: it is what"
                            + " inactive slots write to, and every unmapped table entry points at it");
        }
        if (block < 0 || block >= totalBlocks) {
            throw new IllegalArgumentException(
                    "no such block: " + block + " (pool holds " + totalBlocks + ")");
        }
        if (leasedBlocks.get(block)) {
            throw new IllegalStateException(
                    "block "
                            + block
                            + " is pinned by "
                            + references[block]
                            + " live lease(s) and"
                            + " cannot be evicted. Re-pointing it would break replay of any captured graph"
                            + " holding it — as wrong output, not an error");
        }
        // Not leased: a cached free block loses its hash and becomes an ordinary free block. Any
        // other free block is a no-op rather than an error, so that a caller sweeping a set of
        // blocks need not first ask which of them are live.
        if (cachedFree.remove(block)) {
            dropHash(block);
            uncachedFree.set(block);
            evictions++;
        }
    }

    /** Forgets every cached free block's hash; referenced blocks keep theirs until freed. */
    void evictAllCached() {
        for (int block : cachedFree) {
            dropHash(block);
            uncachedFree.set(block);
            evictions++;
        }
        cachedFree.clear();
    }

    /** The physical block backing a slot's logical block, or {@link #UNMAPPED}. */
    public int mapped(int slot, int logicalBlock) {
        return blockTable[slot * blocksPerSlot + logicalBlock];
    }

    /**
     * Gives up one reference, freeing the block only when the last holder lets go. A freed block
     * that carries a hash joins the tail of the eviction queue rather than losing its contents.
     */
    void releaseOne(int block) {
        if (block < 0 || block >= totalBlocks || references[block] == 0) {
            return;
        }
        if (--references[block] == 0) {
            leasedBlocks.clear(block);
            if (hashes[block] != null) {
                cachedFree.add(block);
            } else {
                uncachedFree.set(block);
            }
        }
    }

    /** How many leases currently reference this block. Zero means free. */
    public int references(int block) {
        return block >= 0 && block < totalBlocks ? references[block] : 0;
    }

    /**
     * Points a slot's logical block at an existing physical block, and takes a reference on it.
     *
     * <p>This is what prefix sharing <i>is</i>: the same KV, read by two sequences, because they
     * begin with the same tokens at the same positions. The block is not copied and not re-reserved
     * — the second lease simply names it too, and the pool remembers that two of them do.
     *
     * <p>A cached block nobody references is taken back out of the eviction queue — vLLM's {@code
     * touch}. Its hash is what guarantees its contents.
     *
     * @throws IllegalStateException if the block is free and carries no hash; sharing it would hand
     *     out storage whose contents nothing guarantees
     */
    void share(int slot, int logicalBlock, int block) {
        if (block < 0 || block >= totalBlocks) {
            throw new IllegalArgumentException("no such block: " + block);
        }
        if (!leasedBlocks.get(block)) {
            if (!cachedFree.remove(block)) {
                throw new IllegalStateException(
                        "block "
                                + block
                                + " is free and uncached, so its contents are not"
                                + " anyone's to share. Only a block registered under a hash, and not"
                                + " evicted since, holds KV that a hash can vouch for");
            }
            leasedBlocks.set(block);
        }
        references[block]++;
        blockTable[slot * blocksPerSlot + logicalBlock] = block;
    }

    // ── the automatic prefix cache's index ──────────────────────────────────────────────────

    /**
     * Registers a full, referenced block under its chain hash, so later sequences can find it.
     *
     * <p>Does nothing when the hash already names another block — two sequences that prefilled the
     * same prefix at once each filled their own copy; the first registered wins, and the other
     * stays an ordinary block that is reclaimed first. Also nothing when the block already carries
     * a hash, which is the case for a block that was itself a cache hit.
     *
     * @param tokens the sequence, of which {@code [from, from + blockSizeTokens)} is this block
     * @return whether the block is now registered under {@code hash}
     */
    boolean register(int block, BlockHash hash, int[] tokens, int from) {
        if (!leasedBlocks.get(block)) {
            throw new IllegalStateException(
                    "block "
                            + block
                            + " is free; only a block a lease has just filled can be"
                            + " registered");
        }
        if (hashes[block] != null) {
            return hashes[block].equals(hash);
        }
        if (cachedByHash.containsKey(hash)) {
            return false;
        }
        hashes[block] = hash;
        cachedTokens[block] = Arrays.copyOfRange(tokens, from, from + blockSizeTokens);
        cachedByHash.put(hash, block);
        return true;
    }

    /**
     * The block cached under {@code hash} whose tokens equal {@code tokens[from, from + block
     * size)}, or {@link #UNMAPPED}. Does not take a reference; see {@link #share}.
     */
    int cached(BlockHash hash, int[] tokens, int from) {
        Integer block = cachedByHash.get(hash);
        if (block == null) {
            return UNMAPPED;
        }
        int[] stored = cachedTokens[block];
        if (!Arrays.equals(stored, 0, stored.length, tokens, from, from + blockSizeTokens)) {
            return UNMAPPED; // a hash collision: report a miss rather than someone else's KV
        }
        return block;
    }

    /** The hash a block is registered under, or {@code null} if it is not cached. */
    public BlockHash hashOf(int block) {
        return block >= 0 && block < totalBlocks ? hashes[block] : null;
    }

    /** Blocks registered in the prefix cache, referenced or not. */
    public int cachedBlocks() {
        return cachedByHash.size();
    }

    /** Cached blocks nobody references: free, and evictable when the pool needs them. */
    public int cachedFreeBlocks() {
        return cachedFree.size();
    }

    /** Cached blocks evicted so their storage could hold something else. */
    public long evictions() {
        return evictions;
    }

    /** The cached free blocks in eviction order, the next to go first. For tests and metrics. */
    public int[] evictionOrder() {
        return cachedFree.stream().mapToInt(Integer::intValue).toArray();
    }

    private void dropHash(int block) {
        BlockHash hash = hashes[block];
        if (hash != null) {
            cachedByHash.remove(hash, block);
            hashes[block] = null;
            cachedTokens[block] = null;
        }
    }
}

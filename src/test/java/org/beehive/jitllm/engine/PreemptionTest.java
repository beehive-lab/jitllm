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

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertSame;
import static org.junit.Assert.assertTrue;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import org.beehive.jitllm.auxiliary.metrics.InMemoryMetricsSink;
import org.beehive.jitllm.runtime.kv.BlockPool;
import org.beehive.jitllm.runtime.kv.KvCacheManager;
import org.beehive.jitllm.runtime.metrics.MetricKey;
import org.beehive.jitllm.runtime.metrics.MetricsReport;
import org.beehive.jitllm.runtime.metrics.MetricsSink;
import org.junit.Test;

/**
 * Lazy KV allocation and recompute preemption.
 *
 * <p>The claim is that preemption is invisible in the output: a pool too small for the load still
 * finishes every request, and each one's tokens are exactly what an unconstrained pool produces —
 * no token lost, none emitted twice. {@link BlockTableExecutor} makes that claim testable, because
 * its output is a function of the whole KV read through the block table.
 */
public class PreemptionTest {

    private static final int BLOCK_TOKENS = 4;
    private static final int BATCH = 4;
    private static final int BLOCKS_PER_SLOT = 16;

    /** Six requests, different prompts and lengths, more than B so the queue is used too. */
    private static final int[][] PROMPTS = {
        {11, 12, 13, 14, 15},
        {21, 22, 23, 24, 25, 26, 27, 28, 29},
        {31, 32, 33},
        {41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53},
        {61, 62, 63, 64, 65, 66, 67},
        {71, 72}
    };

    private static final int[] MAX_NEW = {30, 24, 40, 20, 33, 27};

    private record Run(
            List<List<Integer>> tokens, List<List<Integer>> streamed, long preemptions) {}

    private static KvCacheManager pool(int totalBlocks) {
        return new KvCacheManager(
                new BlockPool(totalBlocks, BLOCKS_PER_SLOT, BATCH, BLOCK_TOKENS, 1024));
    }

    private static Run run(int totalBlocks, KvAllocation allocation, int[][] prompts) {
        return run(pool(totalBlocks), allocation, prompts, MetricsSink.disabled(), true);
    }

    private static Run run(
            KvCacheManager manager,
            KvAllocation allocation,
            int[][] prompts,
            MetricsSink sink,
            boolean close) {
        BlockTableExecutor executor = new BlockTableExecutor(manager.pool(), BATCH);
        List<RequestHandle> handles = new ArrayList<>();
        List<List<Integer>> streamed = new ArrayList<>();
        long preemptions;
        try (LLMEngine engine =
                new LLMEngine(
                        TestModels.sharedKvCapable(),
                        manager,
                        executor,
                        BATCH,
                        16,
                        sink,
                        allocation)) {
            for (int i = 0; i < prompts.length; i++) {
                List<Integer> seen = new ArrayList<>();
                streamed.add(seen);
                handles.add(engine.addRequest(prompts[i], MAX_NEW[i], seen::add));
            }
            int guard = 0;
            while (handles.stream().anyMatch(h -> !h.isTerminal())) {
                engine.step();
                assertTrue("the engine made progress", ++guard < 10_000);
            }
            preemptions = engine.preemptionCount();
        }
        List<List<Integer>> tokens = new ArrayList<>();
        for (int i = 0; i < handles.size(); i++) {
            RequestHandle handle = handles.get(i);
            assertEquals(
                    "request " + i + " " + handle.failure(),
                    RequestState.COMPLETED,
                    handle.state());
            assertEquals("request " + i + " got its budget", MAX_NEW[i], handle.tokenCount());
            tokens.add(handle.tokens());
        }
        assertEquals("every lease went back", 0, manager.liveLeases());
        if (close) {
            assertEquals(
                    "and every block with it",
                    manager.capacity().totalBlocks(),
                    manager.capacity().freeBlocks());
            manager.close();
        }
        return new Run(tokens, streamed, preemptions);
    }

    // ── end to end ──────────────────────────────────────────────────────────────────────────────

    /**
     * The acceptance test: an oversubscribed pool finishes every request with output identical to
     * an unconstrained one, and it got there by preempting.
     */
    @Test
    public void anOversubscribedPoolProducesExactlyTheUnconstrainedOutput() {
        Run unconstrained = run(BATCH * BLOCKS_PER_SLOT, KvAllocation.LAZY, PROMPTS);
        // 53 tokens is the longest sequence: 14 blocks. 16 blocks cannot hold four sequences.
        Run oversubscribed = run(16, KvAllocation.LAZY, PROMPTS);

        assertEquals("an unconstrained pool never preempts", 0, unconstrained.preemptions());
        assertTrue(
                "the small pool did preempt (" + oversubscribed.preemptions() + ")",
                oversubscribed.preemptions() > 0);
        assertEquals(
                "and every request's tokens are bit-identical",
                unconstrained.tokens(),
                oversubscribed.tokens());
    }

    /** Whole-budget reservation is still available and agrees with lazy allocation. */
    @Test
    public void wholeBudgetAllocationIsKeptAndAgrees() {
        Run lazy = run(BATCH * BLOCKS_PER_SLOT, KvAllocation.LAZY, PROMPTS);
        Run whole = run(16, KvAllocation.WHOLE_BUDGET, PROMPTS);

        assertEquals("whole-budget never preempts", 0, whole.preemptions());
        assertEquals(lazy.tokens(), whole.tokens());
    }

    /** Tokens replayed after a preemption are fed, never streamed again. */
    @Test
    public void noTokenIsEmittedTwice() {
        Run oversubscribed = run(16, KvAllocation.LAZY, PROMPTS);
        assertTrue(oversubscribed.preemptions() > 0);
        for (int i = 0; i < PROMPTS.length; i++) {
            assertEquals(
                    "request " + i + ": the stream is exactly the handle's tokens, once",
                    oversubscribed.tokens().get(i),
                    oversubscribed.streamed().get(i));
        }
    }

    /** Preemptions reach the metrics sink; readmissions are not counted as new admissions. */
    @Test
    public void preemptionsAreCountedInTheMetrics() {
        InMemoryMetricsSink sink = new InMemoryMetricsSink();
        Run oversubscribed = run(pool(16), KvAllocation.LAZY, PROMPTS, sink, true);

        MetricsReport report = sink.report();
        assertTrue(oversubscribed.preemptions() > 0);
        assertEquals(
                oversubscribed.preemptions(),
                (long) report.valueOr(MetricKey.REQUESTS_PREEMPTED, 0));
        assertEquals(
                "a readmission is not a second admission",
                (long) PROMPTS.length,
                (long) report.valueOr(MetricKey.REQUESTS_ADMITTED, 0));
    }

    /**
     * Cached prefix blocks survive a preemption of a request that shares them, and are never
     * evicted while another running request references them: the outputs of requests that share the
     * prefix still match an unconstrained run, with sharing and preemption both happening.
     */
    @Test
    public void prefixCacheBlocksSurvivePreemption() {
        int[] system = {91, 92, 93, 94, 95, 96, 97, 98}; // two whole blocks
        int[][] prompts = withOpening(system);
        Run reference = run(BATCH * BLOCKS_PER_SLOT, KvAllocation.LAZY, prompts);

        // 26 blocks leave enough for the longest sequence (11 blocks) and far too few for four.
        KvCacheManager manager = pool(26);
        manager.enablePrefixCaching();
        BlockPool pool = manager.pool();
        InMemoryMetricsSink sink = new InMemoryMetricsSink();
        // Seed the cache with the shared opening, and remember which blocks hold it.
        BlockTableExecutor seedExecutor = new BlockTableExecutor(pool, BATCH);
        int[] seed = Arrays.copyOf(system, system.length + 1);
        seed[system.length] = 1;
        try (LLMEngine engine =
                new LLMEngine(TestModels.sharedKvCapable(), manager, seedExecutor, BATCH, 4)) {
            RequestHandle handle = engine.addRequest(seed, 1, null);
            while (!handle.isTerminal()) {
                engine.step();
            }
        }
        assertEquals("the opening's two blocks are cached", 2, manager.prefixCache().size());

        // Same executor, so the same block storage: the cached blocks' KV was written by the seed
        // run, and the shared requests skip those positions. They can only reproduce the reference
        // if a cached block was never handed to someone else while a request was reading it.
        Run shared = runWith(manager, seedExecutor, prompts, sink);

        assertTrue("the shared run preempted", shared.preemptions() > 0);
        assertTrue("and reused the prefix", manager.prefixCache().hits() > 0);
        assertEquals(
                "output unchanged by sharing and preemption", reference.tokens(), shared.tokens());
        assertEquals(
                "every block is free again, cached or not",
                pool.totalBlocks(),
                manager.capacity().freeBlocks());
        manager.close();
    }

    /**
     * Recompute preemption now hits the victim's own cached blocks: a preempted request's full
     * blocks stay cached when its lease closes, and on readmission it skips the ones nothing
     * evicted. The prompts share no opening, so every hit is a readmission finding its own KV — and
     * the output is still bit-identical, with less recomputed.
     */
    @Test
    public void aReadmittedRequestReusesItsOwnBlocks() {
        Run unconstrained = run(BATCH * BLOCKS_PER_SLOT, KvAllocation.LAZY, PROMPTS);

        InMemoryMetricsSink without = new InMemoryMetricsSink();
        Run recompute = run(pool(16), KvAllocation.LAZY, PROMPTS, without, true);

        KvCacheManager cached = pool(16);
        cached.enablePrefixCaching();
        InMemoryMetricsSink with = new InMemoryMetricsSink();
        Run reuse = run(cached, KvAllocation.LAZY, PROMPTS, with, true);

        assertTrue(recompute.preemptions() > 0 && reuse.preemptions() > 0);
        assertEquals(unconstrained.tokens(), recompute.tokens());
        assertEquals(
                "bit-identical with its own blocks reused", unconstrained.tokens(), reuse.tokens());
        long hits = with.report().valueOr(MetricKey.PREFIX_CACHE_HITS, 0);
        assertTrue("readmissions hit their own blocks (" + hits + " tokens)", hits > 0);
        assertEquals(0, hits % BLOCK_TOKENS);
        assertTrue(
                "so fewer positions were fed than with plain recompute",
                with.report().valueOr(MetricKey.BATCH_OCCUPANCY, 0)
                        < without.report().valueOr(MetricKey.BATCH_OCCUPANCY, 0));
        assertEquals(
                "without caching nothing is queried",
                0,
                (long) without.report().valueOr(MetricKey.PREFIX_CACHE_QUERIES, 0));
    }

    private static int[][] withOpening(int[] opening) {
        int[][] prompts = new int[PROMPTS.length][];
        for (int i = 0; i < PROMPTS.length; i++) {
            prompts[i] = new int[opening.length + PROMPTS[i].length];
            System.arraycopy(opening, 0, prompts[i], 0, opening.length);
            System.arraycopy(PROMPTS[i], 0, prompts[i], opening.length, PROMPTS[i].length);
        }
        return prompts;
    }

    private static Run runWith(
            KvCacheManager manager,
            BlockTableExecutor executor,
            int[][] prompts,
            MetricsSink sink) {
        List<RequestHandle> handles = new ArrayList<>();
        long preemptions;
        try (LLMEngine engine =
                new LLMEngine(
                        TestModels.sharedKvCapable(),
                        manager,
                        executor,
                        BATCH,
                        16,
                        sink,
                        KvAllocation.LAZY)) {
            for (int i = 0; i < prompts.length; i++) {
                handles.add(engine.addRequest(prompts[i], MAX_NEW[i], null));
            }
            int guard = 0;
            while (handles.stream().anyMatch(h -> !h.isTerminal())) {
                engine.step();
                assertTrue(++guard < 10_000);
            }
            preemptions = engine.preemptionCount();
        }
        List<List<Integer>> tokens = new ArrayList<>();
        for (RequestHandle handle : handles) {
            assertEquals(String.valueOf(handle.failure()), RequestState.COMPLETED, handle.state());
            tokens.add(handle.tokens());
        }
        return new Run(tokens, tokens, preemptions);
    }

    // ── the scheduler's rules ───────────────────────────────────────────────────────────────────

    private static ScheduledRequest submit(Scheduler scheduler, int promptLength, int maxNew) {
        ScheduledRequest request = scheduler.submit(promptLength + maxNew);
        int[] prompt = new int[promptLength];
        request.promptTokens(prompt);
        request.maxNewTokens(maxNew);
        return request;
    }

    private static void feed(ScheduledRequest request, int tokens) {
        for (int i = 0; i < tokens; i++) {
            request.consume();
        }
    }

    /** Admission takes the prompt's blocks, not the budget's; the lease grows block by block. */
    @Test
    public void admissionTakesOnlyThePromptAndLeasesGrowOnDemand() {
        try (KvCacheManager manager = pool(BATCH * BLOCKS_PER_SLOT)) {
            Scheduler scheduler = new Scheduler(manager, BATCH, 8);
            ScheduledRequest request = submit(scheduler, 5, 40); // budget 45 tokens = 12 blocks
            scheduler.admit();

            assertEquals("two blocks cover a five-token prompt", 2, request.lease().blockCount());
            feed(request, 8);
            scheduler.growRunning(r -> new int[0]);
            assertEquals("position 8 needs a third block", 3, request.lease().blockCount());
            assertEquals(
                    "and the table maps it",
                    request.lease().blockCount(),
                    countMapped(manager.pool(), request.slot()));

            scheduler.complete(request);
        }
    }

    /**
     * Blocks only the prefix cache holds are taken for a growing lease before anyone is preempted
     * or failed. A and B run; B finishes and its prompt blocks stay cached; A, now alone, grows into
     * them instead of failing with {@code KV_POOL_EXHAUSTED}. A's own cached prompt block is
     * referenced by A's lease, so it is not evicted.
     */
    @Test
    public void growthEvictsIdleCachedBlocksBeforeFailing() {
        // Six blocks, two slots of up to six blocks each.
        try (KvCacheManager manager =
                new KvCacheManager(new BlockPool(6, 6, 2, BLOCK_TOKENS, 1024))) {
            manager.enablePrefixCaching();
            Scheduler scheduler = new Scheduler(manager, 2, 8);
            ScheduledRequest a = submit(scheduler, 4, 16); // 1 block now, 5 at the end
            a.promptTokens(new int[] {9, 9, 9, 9});
            ScheduledRequest b = submit(scheduler, 8, 2); // 2 blocks
            b.promptTokens(new int[] {1, 2, 3, 4, 5, 6, 7, 8});
            scheduler.admit();
            assertEquals(2, scheduler.runningCount());

            feed(a, 4);
            manager.cacheFullBlocks(a.lease(), a.promptTokens(), 4);
            int aPromptBlock = manager.pool().mapped(a.slot(), 0);
            feed(b, 8);
            manager.cacheFullBlocks(b.lease(), b.promptTokens(), 8);
            scheduler.complete(b);
            assertEquals("B's blocks stay cached", 2, manager.pool().cachedFreeBlocks());

            feed(a, 12); // position 16 is the fifth block: four more than A holds
            Scheduler.Growth growth = scheduler.growRunning(r -> new int[0]);

            assertTrue("nobody failed: " + growth.failed(), growth.failed().isEmpty());
            assertTrue("nobody was preempted", growth.preempted().isEmpty());
            assertEquals(5, a.lease().blockCount());
            assertEquals("one of B's cached blocks was evicted", 1, manager.pool().evictions());
            assertTrue(
                    "A's block, referenced by A's lease, is still cached",
                    manager.pool().hashOf(aPromptBlock) != null);
            scheduler.complete(a);
        }
    }

    /**
     * When the pool is dry the latest-admitted request is the victim: it returns to the front of
     * the queue with what it generated, ahead of a request that was waiting before it.
     */
    @Test
    public void theLatestAdmittedIsPreemptedToTheFrontOfTheQueue() {
        // Four blocks for two slots of up to four blocks each.
        try (KvCacheManager manager =
                new KvCacheManager(new BlockPool(4, 4, 2, BLOCK_TOKENS, 1024))) {
            Scheduler scheduler = new Scheduler(manager, 2, 8);
            ScheduledRequest older = submit(scheduler, 1, 15);
            ScheduledRequest newer = submit(scheduler, 1, 15);
            scheduler.admit();
            ScheduledRequest waiting = submit(scheduler, 1, 3);

            feed(older, 4);
            feed(newer, 4);
            assertTrue(scheduler.growRunning(r -> new int[0]).preempted().isEmpty());
            assertEquals("two blocks each, none free", 0, manager.capacity().freeBlocks());

            feed(older, 4); // older needs a third block, and there is none
            int[] generated = {501, 502, 503, 504};
            Scheduler.Growth growth = scheduler.growRunning(r -> generated);

            assertEquals(List.of(newer), growth.preempted());
            assertEquals(RequestState.QUEUED, newer.state());
            assertNull("it gave its lease back", newer.lease());
            assertEquals(1, newer.preemptionCount());
            assertEquals("and will recompute from the start", 0, newer.consumed());
            assertArrayEquals(generated, newer.resumeTokens());
            assertEquals("prompt plus replay", 5, newer.knownLength());
            assertEquals(RequestState.RUNNING, older.state());
            assertEquals(3, older.lease().blockCount());
            assertEquals(1, scheduler.preemptionCount());

            // At the front: it is readmitted before the request that was already waiting.
            scheduler.complete(older);
            List<ScheduledRequest> admitted = scheduler.admit();
            assertSame(newer, admitted.get(0));
            assertEquals(
                    "replay covers prompt and generated tokens", 2, newer.lease().blockCount());
            assertEquals("the prompt token first", 0, newer.nextInput(-1));
            feed(newer, 1);
            assertEquals("then the generated tokens", 501, newer.nextInput(-1));

            scheduler.cancel(waiting);
            drain(scheduler);
        }
    }

    /** Cancelling a preempted request takes it out of the queue like any queued one. */
    @Test
    public void aPreemptedRequestCanBeCancelledWhileItWaits() {
        try (KvCacheManager manager =
                new KvCacheManager(new BlockPool(2, 4, 2, BLOCK_TOKENS, 1024))) {
            Scheduler scheduler = new Scheduler(manager, 2, 8);
            ScheduledRequest older = submit(scheduler, 1, 10);
            ScheduledRequest newer = submit(scheduler, 1, 10);
            scheduler.admit();
            feed(older, 4);
            scheduler.growRunning(r -> new int[] {7});
            assertEquals(RequestState.QUEUED, newer.state());

            scheduler.cancel(newer);
            assertEquals(RequestState.CANCELLED, newer.state());
            assertEquals(0, scheduler.queueDepth());
            drain(scheduler);
        }
    }

    /**
     * The only running request cannot preempt anyone. If it still cannot grow, it fails with the
     * pool-exhausted code instead of waiting for blocks nobody will return, or being truncated.
     */
    @Test
    public void aSoleRunnerThatCannotGrowFailsLoudly() {
        try (KvCacheManager manager =
                new KvCacheManager(new BlockPool(2, 4, 1, BLOCK_TOKENS, 1024))) {
            Scheduler scheduler = new Scheduler(manager, 1, 8);
            ScheduledRequest request = submit(scheduler, 1, 14);
            scheduler.admit();
            feed(request, 8);

            Scheduler.Growth growth = scheduler.growRunning(r -> new int[0]);

            assertEquals(List.of(request), growth.failed());
            assertEquals(RequestState.FAILED, request.state());
            assertTrue(
                    request.failure().getMessage(),
                    request.failure().getMessage().contains("GPUL-MEM-003"));
            assertEquals(0, manager.liveLeases());
        }
    }

    private static int countMapped(BlockPool pool, int slot) {
        int n = 0;
        for (int logical = 0; logical < pool.blocksPerSlot(); logical++) {
            if (pool.mapped(slot, logical) != BlockPool.UNMAPPED) {
                n++;
            }
        }
        return n;
    }

    private static void drain(Scheduler scheduler) {
        for (ScheduledRequest request : scheduler.activeSlots()) {
            if (request != null) {
                scheduler.complete(request);
            }
        }
    }
}

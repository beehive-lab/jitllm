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
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import java.util.ArrayList;
import java.util.List;
import org.beehive.jitllm.auxiliary.metrics.InMemoryMetricsSink;
import org.beehive.jitllm.runtime.kv.BlockPool;
import org.beehive.jitllm.runtime.kv.KvCacheManager;
import org.beehive.jitllm.runtime.metrics.MetricKey;
import org.beehive.jitllm.runtime.metrics.MetricsSink;
import org.junit.Test;

/**
 * {@link SchedulingPolicy#PRIORITY}: the queue is ordered by {@code (priority, arrival)}, the
 * victim is the running request with the worst key, and a strictly better waiting request may
 * preempt a worse running one to be admitted. Preemption is recompute, so output stays bit-exact;
 * {@link BlockTableExecutor} makes that checkable.
 */
public class PrioritySchedulingTest {

    private static final int BLOCK_TOKENS = 4;
    private static final int BATCH = 4;
    private static final int BLOCKS_PER_SLOT = 16;

    private static final int[][] PROMPTS = {
        {11, 12, 13, 14, 15},
        {21, 22, 23, 24, 25, 26, 27, 28, 29},
        {31, 32, 33},
        {41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53},
        {61, 62, 63, 64, 65, 66, 67},
        {71, 72}
    };
    private static final int[] MAX_NEW = {30, 24, 40, 20, 33, 27};
    private static final int[] PRIORITIES = {5, 1, 5, 0, 3, 0};

    private static KvCacheManager pool(int totalBlocks) {
        return new KvCacheManager(
                new BlockPool(totalBlocks, BLOCKS_PER_SLOT, BATCH, BLOCK_TOKENS, 1024));
    }

    // ── scheduler rules ─────────────────────────────────────────────────────────────────────────

    private static ScheduledRequest submit(
            Scheduler scheduler, int promptLength, int maxNew, int priority) {
        ScheduledRequest request = scheduler.submit(promptLength + maxNew, priority);
        request.promptTokens(new int[promptLength]);
        request.maxNewTokens(maxNew);
        return request;
    }

    private static void feed(ScheduledRequest request, int tokens) {
        for (int i = 0; i < tokens; i++) {
            request.consume();
        }
    }

    private static Scheduler priorityScheduler(KvCacheManager manager, int b) {
        return new Scheduler(manager, b, 16, KvAllocation.LAZY, SchedulingPolicy.PRIORITY);
    }

    /** Admission order is (priority, arrival): lower first, equal priorities by arrival. */
    @Test
    public void theQueueRunsInPriorityOrderWithTiesByArrival() {
        try (KvCacheManager manager = pool(BATCH * BLOCKS_PER_SLOT)) {
            Scheduler scheduler = priorityScheduler(manager, 1);
            ScheduledRequest p3 = submit(scheduler, 1, 4, 3);
            ScheduledRequest p1a = submit(scheduler, 1, 4, 1);
            ScheduledRequest p2 = submit(scheduler, 1, 4, 2);
            ScheduledRequest p1b = submit(scheduler, 1, 4, 1);
            ScheduledRequest negative = submit(scheduler, 1, 4, -1);

            List<ScheduledRequest> order = new ArrayList<>();
            for (int i = 0; i < 5; i++) {
                List<ScheduledRequest> admitted = scheduler.admit();
                assertEquals("one slot, one admission", 1, admitted.size());
                order.add(admitted.get(0));
                scheduler.complete(admitted.get(0));
            }
            assertEquals(List.of(negative, p1a, p1b, p2, p3), order);
        }
    }

    /** FCFS ignores priority entirely: arrival order, as before. */
    @Test
    public void fcfsIgnoresPriority() {
        try (KvCacheManager manager = pool(BATCH * BLOCKS_PER_SLOT)) {
            Scheduler scheduler = new Scheduler(manager, 1, 16);
            assertEquals(SchedulingPolicy.FCFS, scheduler.policy());
            ScheduledRequest first = submit(scheduler, 1, 4, 9);
            ScheduledRequest second = submit(scheduler, 1, 4, 0);
            assertSame(first, scheduler.admit().get(0));
            ScheduledRequest third = submit(scheduler, 1, 4, -5);
            assertTrue(
                    "no preemption for priority under FCFS",
                    scheduler.admit(r -> new int[0]).isEmpty());
            scheduler.complete(first);
            assertSame(second, scheduler.admit().get(0));
            scheduler.complete(second);
            assertSame(third, scheduler.admit().get(0));
            scheduler.complete(third);
        }
    }

    /**
     * Slots full: a strictly better arrival preempts the running request with the worst key — the
     * highest priority value, then the latest arrival — and takes its place.
     */
    @Test
    public void aBetterArrivalPreemptsTheWorstRunningRequest() {
        try (KvCacheManager manager = pool(BATCH * BLOCKS_PER_SLOT)) {
            Scheduler scheduler = priorityScheduler(manager, 3);
            ScheduledRequest mid = submit(scheduler, 1, 20, 3);
            ScheduledRequest worstEarly = submit(scheduler, 1, 20, 5);
            ScheduledRequest worstLate = submit(scheduler, 1, 20, 5);
            assertEquals(3, scheduler.admit().size());
            feed(worstLate, 3);

            ScheduledRequest urgent = submit(scheduler, 1, 4, 0);
            int[] generated = {801, 802};
            List<ScheduledRequest> admitted = scheduler.admit(r -> generated);

            assertEquals(List.of(urgent), admitted);
            assertEquals(RequestState.QUEUED, worstLate.state());
            assertNull(worstLate.lease());
            assertArrayEquals("it keeps what it delivered", generated, worstLate.resumeTokens());
            assertEquals(RequestState.RUNNING, worstEarly.state());
            assertEquals(RequestState.RUNNING, mid.state());
            assertEquals(1, scheduler.preemptionCount());

            // Requeued by its key: after the earlier-arrived equal priority, before anything worse.
            ScheduledRequest worse = submit(scheduler, 1, 4, 7);
            scheduler.complete(urgent);
            assertSame(worstLate, scheduler.admit().get(0));
            scheduler.complete(worstEarly);
            assertSame(worse, scheduler.admit().get(0));
            drain(scheduler);
        }
    }

    /** Only strictly better priority preempts; equal or worse waits its turn. */
    @Test
    public void equalOrWorsePriorityNeverPreempts() {
        try (KvCacheManager manager = pool(BATCH * BLOCKS_PER_SLOT)) {
            Scheduler scheduler = priorityScheduler(manager, 2);
            submit(scheduler, 1, 20, 2);
            submit(scheduler, 1, 20, 2);
            scheduler.admit();
            submit(scheduler, 1, 4, 2);
            submit(scheduler, 1, 4, 9);
            assertTrue(scheduler.admit(r -> new int[0]).isEmpty());
            assertEquals(0, scheduler.preemptionCount());
            assertEquals(2, scheduler.queueDepth());
            drain(scheduler);
        }
    }

    /**
     * Pool full rather than slots: the victim's blocks admit the better request, and the victim is
     * not readmitted in the same pass even though a slot and blocks are now free — the anti-thrash
     * guard.
     */
    @Test
    public void aVictimIsNotReadmittedInThePassThatPreemptedIt() {
        // Four blocks, two slots of up to four blocks each.
        try (KvCacheManager manager =
                new KvCacheManager(new BlockPool(4, 4, 2, BLOCK_TOKENS, 1024))) {
            Scheduler scheduler = priorityScheduler(manager, 2);
            ScheduledRequest low = submit(scheduler, 1, 15, 5);
            scheduler.admit();
            for (int position = 1; position < 13; position++) {
                feed(low, 1);
                scheduler.growRunning(r -> new int[0]);
            }
            assertEquals("low holds the whole pool", 0, manager.capacity().freeBlocks());

            ScheduledRequest high = submit(scheduler, 1, 3, 0);
            List<ScheduledRequest> admitted = scheduler.admit(r -> new int[] {1, 2});

            assertEquals(List.of(high), admitted);
            assertEquals(
                    "free slot and blocks, yet not readmitted", RequestState.QUEUED, low.state());
            assertTrue(manager.capacity().freeBlocks() > 0);
            assertSame("but it is next", low, scheduler.admit().get(0));
            drain(scheduler);
        }
    }

    /**
     * Growth under PRIORITY preempts the worst key, not the latest admission: a better request
     * admitted after a worse one keeps running when it needs a block.
     */
    @Test
    public void growthPreemptsTheWorstPriorityNotTheLatestAdmitted() {
        try (KvCacheManager manager =
                new KvCacheManager(new BlockPool(4, 4, 2, BLOCK_TOKENS, 1024))) {
            Scheduler scheduler = priorityScheduler(manager, 2);
            ScheduledRequest worse = submit(scheduler, 1, 15, 4);
            scheduler.admit();
            ScheduledRequest better = submit(scheduler, 1, 15, 1);
            scheduler.admit();
            feed(worse, 4);
            feed(better, 4);
            scheduler.growRunning(r -> new int[0]);
            assertEquals(0, manager.capacity().freeBlocks());

            feed(better, 4); // the later admission needs a third block
            Scheduler.Growth growth = scheduler.growRunning(r -> new int[] {9});

            assertEquals(List.of(worse), growth.preempted());
            assertEquals(RequestState.RUNNING, better.state());
            assertEquals(3, better.lease().blockCount());
            drain(scheduler);
        }
    }

    @Test
    public void thePolicyParsesFromTheFlagSpelling() {
        assertEquals(SchedulingPolicy.FCFS, SchedulingPolicy.parse("fcfs"));
        assertEquals(SchedulingPolicy.PRIORITY, SchedulingPolicy.parse("PRIORITY"));
        assertThrows(IllegalArgumentException.class, () -> SchedulingPolicy.parse("lifo"));
    }

    // ── end to end through the engine ───────────────────────────────────────────────────────────

    private record Run(
            List<List<Integer>> tokens,
            List<List<Integer>> streamed,
            List<Integer> completionOrder,
            long preemptions) {}

    /**
     * Runs PROMPTS. The first {@code upfront} are submitted before the first step; the rest one per
     * {@code stagger} steps, so later, better requests arrive while worse ones are running.
     */
    private static Run run(
            KvCacheManager manager,
            int batch,
            SchedulingPolicy policy,
            int[] priorities,
            int upfront,
            int stagger,
            MetricsSink sink) {
        BlockTableExecutor executor = new BlockTableExecutor(manager.pool(), batch);
        RequestHandle[] handles = new RequestHandle[PROMPTS.length];
        List<List<Integer>> streamed = new ArrayList<>();
        List<Integer> completionOrder = new ArrayList<>();
        long preemptions;
        try (LLMEngine engine =
                new LLMEngine(
                        TestModels.sharedKvCapable(),
                        manager,
                        executor,
                        batch,
                        16,
                        sink,
                        KvAllocation.LAZY,
                        policy)) {
            assertEquals(policy, engine.schedulingPolicy());
            int submitted = 0;
            for (int i = 0; i < PROMPTS.length; i++) {
                streamed.add(new ArrayList<>());
            }
            for (; submitted < upfront; submitted++) {
                handles[submitted] =
                        engine.addRequest(
                                PROMPTS[submitted],
                                MAX_NEW[submitted],
                                streamed.get(submitted)::add,
                                priorities[submitted]);
            }
            int steps = 0;
            while (completionOrder.size() < PROMPTS.length) {
                if (submitted < PROMPTS.length && steps > 0 && steps % stagger == 0) {
                    handles[submitted] =
                            engine.addRequest(
                                    PROMPTS[submitted],
                                    MAX_NEW[submitted],
                                    streamed.get(submitted)::add,
                                    priorities[submitted]);
                    submitted++;
                }
                engine.step();
                steps++;
                for (int i = 0; i < submitted; i++) {
                    if (handles[i].isTerminal() && !completionOrder.contains(i)) {
                        completionOrder.add(i);
                    }
                }
                assertTrue("the engine made progress", steps < 20_000);
            }
            preemptions = engine.preemptionCount();
        }
        List<List<Integer>> tokens = new ArrayList<>();
        for (int i = 0; i < handles.length; i++) {
            assertEquals(
                    "request " + i + " " + handles[i].failure(),
                    RequestState.COMPLETED,
                    handles[i].state());
            assertEquals(MAX_NEW[i], handles[i].tokenCount());
            tokens.add(handles[i].tokens());
        }
        assertEquals("every lease went back", 0, manager.liveLeases());
        return new Run(tokens, streamed, completionOrder, preemptions);
    }

    private static Run reference() {
        try (KvCacheManager manager = pool(BATCH * BLOCKS_PER_SLOT)) {
            return run(
                    manager,
                    BATCH,
                    SchedulingPolicy.FCFS,
                    new int[PROMPTS.length],
                    PROMPTS.length,
                    1,
                    MetricsSink.disabled());
        }
    }

    /** One slot, everything queued up front: requests complete in (priority, arrival) order. */
    @Test
    public void requestsRunInPriorityOrder() {
        try (KvCacheManager manager = pool(BATCH * BLOCKS_PER_SLOT)) {
            Run run =
                    run(
                            manager,
                            1,
                            SchedulingPolicy.PRIORITY,
                            PRIORITIES,
                            PROMPTS.length,
                            1,
                            MetricsSink.disabled());
            // priorities {5, 1, 5, 0, 3, 0}
            assertEquals(List.of(3, 5, 1, 4, 0, 2), run.completionOrder());
            assertEquals("nothing to preempt in a one-slot FIFO of equals", 0, run.preemptions());
        }
    }

    /** The same submissions under FCFS complete in arrival order: priority is ignored. */
    @Test
    public void fcfsRunsInArrivalOrderWhateverThePriority() {
        try (KvCacheManager manager = pool(BATCH * BLOCKS_PER_SLOT)) {
            Run run =
                    run(
                            manager,
                            1,
                            SchedulingPolicy.FCFS,
                            PRIORITIES,
                            PROMPTS.length,
                            1,
                            MetricsSink.disabled());
            assertEquals(List.of(0, 1, 2, 3, 4, 5), run.completionOrder());
        }
    }

    /**
     * Two slots full of worse requests when better ones arrive: they preempt their way in, finish
     * first, and every request's output is still bit-identical to an unconstrained FCFS run, with
     * no token streamed twice.
     */
    @Test
    public void betterArrivalsPreemptAndOutputStaysBitExact() {
        Run reference = reference();
        int[] lateAndUrgent = {9, 9, 0, 0, 0, 0};
        InMemoryMetricsSink sink = new InMemoryMetricsSink();
        try (KvCacheManager manager = pool(BATCH * BLOCKS_PER_SLOT)) {
            Run run = run(manager, 2, SchedulingPolicy.PRIORITY, lateAndUrgent, 2, 6, sink);

            assertTrue("arrivals preempted (" + run.preemptions() + ")", run.preemptions() > 0);
            assertEquals(
                    run.preemptions(),
                    (long) sink.report().valueOr(MetricKey.REQUESTS_PREEMPTED, 0));
            assertEquals(
                    "a readmission is not a new admission",
                    (long) PROMPTS.length,
                    (long) sink.report().valueOr(MetricKey.REQUESTS_ADMITTED, 0));
            assertEquals(
                    "the two worst finish last", List.of(0, 1), lastTwo(run.completionOrder()));
            assertEquals(reference.tokens(), run.tokens());
            assertEquals("streamed exactly once", run.tokens(), run.streamed());
        }
    }

    /** An oversubscribed pool under PRIORITY: growth preemption by key, output unchanged. */
    @Test
    public void anOversubscribedPoolUnderPriorityIsBitExact() {
        Run reference = reference();
        try (KvCacheManager manager = pool(16)) {
            manager.enablePrefixCaching();
            Run run =
                    run(
                            manager,
                            BATCH,
                            SchedulingPolicy.PRIORITY,
                            PRIORITIES,
                            3,
                            4,
                            MetricsSink.disabled());
            assertTrue(run.preemptions() > 0);
            assertEquals(reference.tokens(), run.tokens());
            assertEquals(run.tokens(), run.streamed());
        }
    }

    private static List<Integer> lastTwo(List<Integer> order) {
        List<Integer> tail = new ArrayList<>(order.subList(order.size() - 2, order.size()));
        tail.sort(null);
        return tail;
    }

    private static void drain(Scheduler scheduler) {
        for (ScheduledRequest request : scheduler.activeSlots()) {
            if (request != null) {
                scheduler.complete(request);
            }
        }
    }
}

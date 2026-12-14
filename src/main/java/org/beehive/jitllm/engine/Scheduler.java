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

import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedList;
import java.util.List;
import java.util.ListIterator;
import java.util.function.Function;
import org.beehive.jitllm.runtime.backend.CapacityQuery;
import org.beehive.jitllm.runtime.backend.KvCapacity;
import org.beehive.jitllm.runtime.diagnostics.DiagnosticCode;
import org.beehive.jitllm.runtime.kv.KvCacheManager;
import org.beehive.jitllm.runtime.kv.KvLease;

/**
 * Admission and slot assignment for the engine: who runs next, and against which blocks.
 *
 * <p><b>Strict FCFS, and strictly means strictly</b>. Admission looks at the head of the queue and
 * stops there. It never scans past a request it cannot yet fit to find a smaller one it can — that
 * is what defers a large request indefinitely under sustained load. The cost is head-of-line
 * blocking, which is visible and measurable; the alternative is starvation, which is neither.
 *
 * <p><b>Lazy allocation and recompute preemption</b> ({@link KvAllocation#LAZY}, the default).
 * Admission takes the blocks the known tokens need; {@link #growRunning} then grows every running
 * lease, in admission order, to cover the position it writes next. When the pool has no block to
 * give, the request chosen by {@link #selectVictim} is preempted: its lease closes (its full blocks
 * stay in the prefix cache, free but cached, until the pool needs them), it goes back to the
 * <b>front</b> of the queue with the tokens it has generated, and on readmission it reuses whatever
 * of its own blocks are still cached and re-feeds the rest of prompt and generated tokens before
 * sampling again. This is vLLM v1's {@code _preempt_request}. There is no PREEMPTED state: a
 * preempted request is {@code QUEUED} again, which is what it is.
 *
 * <p><b>Whole-budget reservation</b> ({@link KvAllocation#WHOLE_BUDGET}). An admitted request takes
 * the blocks its declared budget needs, once, and holds them until it reaches a terminal state.
 * There is no growth and no preemption, so any exhaustion afterwards is an invariant violation
 * rather than a capacity event.
 *
 * <p><b>Scheduling policy</b> ({@link SchedulingPolicy}). Under {@code FCFS}, the default, the
 * queue is arrival order and the victim is the request admitted last. Under {@code PRIORITY} the
 * queue is ordered by {@code (priority, arrival)} — a preempted request is requeued by the same key
 * rather than at the front — the victim is the running request with the worst key, and a waiting
 * head whose priority is strictly better than a running request's may preempt it to be admitted.
 * Admission still looks only at the head, so head-of-line blocking holds within each policy.
 *
 * <p><b>Fixed B</b>. The slot count is set at construction; each step may have 0…B running and
 * empty slots are inactive, not errors. Changing B means constructing again.
 *
 * <p>Thread-safety follows the contract: {@link #submit} and {@link #cancel} are safe from any
 * thread; {@link #admit} runs inside the single caller's {@code step()}.
 */
public final class Scheduler {

    private final KvCacheManager manager;

    /**
     * The capacity seam admission reads. It is the same object as {@code manager} today — what
     * changed is that admission now depends on the <b>contract</b> rather than on the
     * implementation, so a scheduler test can state a capacity instead of building a pool to imply
     * one.
     *
     * <p>Logical capacity only: blocks the pool was sized for and blocks free, never device bytes
     * free.
     */
    private final CapacityQuery capacityQuery;

    private final int maxBatchSize;
    private final int maxQueuedRequests;
    private final KvAllocation allocation;
    private final SchedulingPolicy policy;

    /**
     * {@code (priority, arrival)}, smaller first: the order {@link SchedulingPolicy#PRIORITY}
     * admits in, and the reverse of the order it preempts in. Arrival is the sequence number, which
     * is unique, so the order is total.
     */
    private static final Comparator<ScheduledRequest> PRIORITY_ORDER =
            Comparator.<ScheduledRequest>comparingInt(ScheduledRequest::priority)
                    .thenComparingLong(ScheduledRequest::sequenceNumber);

    /** A list rather than a deque so {@code PRIORITY} can insert by key. */
    private final LinkedList<ScheduledRequest> queue = new LinkedList<>();

    /**
     * Indexed by <b>KV slot</b>, not by an independent batch position.
     *
     * <p>The two must be the same number. The batched kernels read the block table at {@code
     * batchIndex * blocksPerSlot + …}, so a request whose batch position differed from its lease's
     * slot would read another sequence's mapping — silently, because both are valid indices.
     * Letting the lease choose and following it removes the second allocator that could disagree.
     *
     * <p>Sized by the pool's slot count, which is therefore required to be at least B.
     */
    private final ScheduledRequest[] slots;

    private long nextSequenceNumber;
    private long nextAdmissionOrder;
    private long preemptions;
    private boolean shuttingDown;

    /** What one {@link #growRunning} pass did besides growing leases. */
    public record Growth(List<ScheduledRequest> preempted, List<ScheduledRequest> failed) {
        static final Growth NONE = new Growth(List.of(), List.of());
    }

    /**
     * @param manager the KV runtime admission reserves against
     * @param maxBatchSize B — slots, fixed for this scheduler's life
     * @param maxQueuedRequests the queue bound. **Required and positive**; there is no default,
     *     because a wrong one is worse than an absent one — too small rejects load the deployment
     *     could have absorbed, too large hides saturation behind unbounded queue wait, and neither
     *     announces itself. The caller supplies its own
     */
    public Scheduler(KvCacheManager manager, int maxBatchSize, int maxQueuedRequests) {
        this(manager, maxBatchSize, maxQueuedRequests, KvAllocation.LAZY);
    }

    /**
     * @param allocation when blocks are taken: as sequences grow, with preemption, or the whole
     *     budget at admission
     */
    public Scheduler(
            KvCacheManager manager,
            int maxBatchSize,
            int maxQueuedRequests,
            KvAllocation allocation) {
        this(manager, maxBatchSize, maxQueuedRequests, allocation, SchedulingPolicy.FCFS);
    }

    /**
     * @param policy who is admitted next and who is preempted: arrival order, or {@code (priority,
     *     arrival)}
     */
    public Scheduler(
            KvCacheManager manager,
            int maxBatchSize,
            int maxQueuedRequests,
            KvAllocation allocation,
            SchedulingPolicy policy) {
        if (manager == null) {
            throw new IllegalArgumentException("a scheduler needs a KV runtime to reserve against");
        }
        this.capacityQuery = manager;
        if (maxBatchSize <= 0) {
            throw new IllegalArgumentException(
                    "maxBatchSize must be positive, got "
                            + maxBatchSize
                            + ". B is fixed at construction and sizes the persistent buffers");
        }
        if (maxQueuedRequests <= 0) {
            throw new IllegalArgumentException(
                    "maxQueuedRequests must be given and positive, got "
                            + maxQueuedRequests
                            + ". There is no default: the queue bound is a backpressure"
                            + " policy the deployment owns, not one the library guesses");
        }
        if (manager.pool().maxSlots() < maxBatchSize) {
            throw new IllegalArgumentException(
                    "the KV pool addresses "
                            + manager.pool().maxSlots()
                            + " slots but B is "
                            + maxBatchSize
                            + ". A running request occupies the batch"
                            + " position its lease's slot names, so the pool must have at least one slot"
                            + " per batch position");
        }
        if (allocation == null) {
            throw new IllegalArgumentException("a scheduler needs a KV allocation mode");
        }
        if (policy == null) {
            throw new IllegalArgumentException("a scheduler needs a scheduling policy");
        }
        this.allocation = allocation;
        this.policy = policy;
        this.manager = manager;
        this.maxBatchSize = maxBatchSize;
        this.maxQueuedRequests = maxQueuedRequests;
        this.slots = new ScheduledRequest[manager.pool().maxSlots()];
    }

    /**
     * Queues a request, or rejects it terminally. Non-blocking, and never runs model work.
     *
     * <p>Capacity shortfall is <b>not</b> a rejection — that is what the queue is for. The four
     * rejections are the ones no amount of waiting fixes, plus the queue bound itself.
     */
    public synchronized ScheduledRequest submit(int declaredBudgetTokens) {
        return submit(declaredBudgetTokens, 0);
    }

    /**
     * @param priority lower runs sooner under {@link SchedulingPolicy#PRIORITY}; ignored under
     *     {@code FCFS}
     */
    public synchronized ScheduledRequest submit(int declaredBudgetTokens, int priority) {
        ScheduledRequest request = new ScheduledRequest(nextSequenceNumber++, declaredBudgetTokens);
        request.priority(priority);
        if (shuttingDown) {
            request.reject(RejectionReason.SHUTDOWN);
            return request;
        }
        if (declaredBudgetTokens <= 0) {
            request.reject(RejectionReason.MALFORMED);
            return request;
        }
        if (declaredBudgetTokens > tokensPerSlot()) {
            request.reject(RejectionReason.CANNOT_EVER_FIT);
            return request;
        }
        if (queue.size() >= maxQueuedRequests) {
            request.reject(RejectionReason.QUEUE_FULL);
            return request;
        }
        if (policy == SchedulingPolicy.PRIORITY) {
            enqueueByPriority(request);
        } else {
            queue.addLast(request);
        }
        return request;
    }

    /**
     * Admits from the head of the queue while slots and blocks allow. Called at a step boundary.
     *
     * <p>Stops at the first request it cannot fit — it does not look past it. See the class note on
     * why that is the whole point rather than a simplification.
     *
     * @return the requests that moved to {@code RUNNING}, in admission order
     */
    public synchronized List<ScheduledRequest> admit() {
        return admit(null);
    }

    /**
     * Admission that may preempt for priority: under {@link SchedulingPolicy#PRIORITY} and {@link
     * KvAllocation#LAZY}, a head that does not fit — no slot, or no blocks — preempts the running
     * request with the worst {@code (priority, arrival)}, if that request's priority is strictly
     * worse than the head's, and tries again.
     *
     * <p>Two guards keep this from thrashing. A request admitted in this call is never the victim,
     * and a request preempted in this call is not readmitted in it: admission stops when one
     * reaches the head. Equal priorities never preempt each other, so two requests cannot take
     * turns evicting one another.
     *
     * @param generatedSoFar the tokens a running request has delivered, which it replays if
     *     preempted; {@code null} admits without preempting, as {@link #admit()} does
     */
    public synchronized List<ScheduledRequest> admit(
            Function<ScheduledRequest, int[]> generatedSoFar) {
        List<ScheduledRequest> admitted = new ArrayList<>();
        List<ScheduledRequest> preemptedNow = new ArrayList<>();
        while (!queue.isEmpty()) {
            ScheduledRequest head = queue.peekFirst();
            if (preemptedNow.contains(head)) {
                break; // a victim of this admission is not readmitted by it
            }
            if (runningCount() >= maxBatchSize) {
                if (preemptForPriority(head, admitted, preemptedNow, generatedSoFar)) {
                    continue;
                }
                break; // B is full; nothing to admit into
            }
            // Reuses the longest cached prefix of the known tokens — prompt, plus the replay of
            // a preempted request, which so finds its own blocks again if nothing evicted them.
            // Without prefix caching the lease comes back with nothing prefilled. Blocks the cache
            // supplies are not asked of the pool, so a hit can admit a request a miss could not.
            KvLease lease = manager.tryAcquire(admissionTokens(head), head.knownPrefix());
            if (lease == null) {
                if (preemptForPriority(head, admitted, preemptedNow, generatedSoFar)) {
                    continue;
                }
                break; // head-of-line blocking, deliberately
            }
            // The lease's slot is the batch position. See the field note: two allocators would be
            // two chances to disagree, and the disagreement reads as another sequence's KV.
            int slot = lease.slot();
            queue.removeFirst();
            head.admit(slot, lease, nextAdmissionOrder++);
            // Positions the prefix already covers are not fed again: their KV is in blocks another
            // sequence may be reading, and re-writing them is at best redundant work.
            head.skipPrefilled(lease.prefilledTokens());
            slots[slot] = head;
            admitted.add(head);
        }
        return admitted;
    }

    /**
     * Grows every running lease to cover the position it writes next, preempting when the pool is
     * dry. Called at a step boundary, before {@link #admit}.
     *
     * <p>Running requests are visited best {@code (priority, arrival)} first under {@link
     * SchedulingPolicy#PRIORITY}, so the strongest claims get blocks first; under FCFS this is
     * oldest admission first. A request first takes blocks held only by the prefix cache (evicting
     * least recently used entries). A victim is always one not yet visited or the one asking. If
     * the only running request still cannot grow — the rest of the pool is pinned by live leases or
     * the pool is smaller than its sequence — it fails with {@code KV_POOL_EXHAUSTED} rather than
     * waiting for blocks that no running request will ever give back.
     *
     * @param generatedSoFar the tokens a request has already delivered, which it replays if
     *     preempted
     * @return who was preempted (now {@code QUEUED}, at the queue's front) and who failed
     */
    public synchronized Growth growRunning(Function<ScheduledRequest, int[]> generatedSoFar) {
        List<ScheduledRequest> preempted = null;
        List<ScheduledRequest> failed = null;
        for (ScheduledRequest request : runningByAdmission()) {
            while (request.state() == RequestState.RUNNING
                    && !manager.tryGrow(request.lease(), request.consumed() + 1)) {
                if (allocation == KvAllocation.WHOLE_BUDGET) {
                    failOnExhaustion(request, "could not cover position " + request.consumed());
                    failed = add(failed, request);
                    break;
                }
                ScheduledRequest victim = selectVictim();
                if (victim == request && runningCount() == 1) {
                    fail(request, soleRunnerExhausted(request));
                    failed = add(failed, request);
                    break;
                }
                preempt(victim, generatedSoFar.apply(victim));
                preempted = add(preempted, victim);
            }
        }
        if (preempted == null && failed == null) {
            return Growth.NONE;
        }
        return new Growth(
                preempted == null ? List.of() : preempted, failed == null ? List.of() : failed);
    }

    /**
     * The running request to preempt when the pool cannot supply a block.
     *
     * <p>Under FCFS, the one admitted last, as vLLM's {@code fcfs} policy does: the most recently
     * admitted request has the least work to recompute and the weakest claim to the blocks. Under
     * PRIORITY, the one with the worst {@code (priority, arrival)} — the highest priority value,
     * then the latest arrival — as vLLM's {@code priority} policy does. Either way the request that
     * sorts first is never the victim while another runs, which is what guarantees progress.
     */
    private ScheduledRequest selectVictim() {
        return selectVictim(List.of());
    }

    private ScheduledRequest selectVictim(List<ScheduledRequest> exempt) {
        ScheduledRequest victim = null;
        for (ScheduledRequest request : slots) {
            if (request == null || exempt.contains(request)) {
                continue;
            }
            if (victim == null || worse(request, victim)) {
                victim = request;
            }
        }
        return victim;
    }

    /** Whether {@code a} is a better victim than {@code b} under this policy. */
    private boolean worse(ScheduledRequest a, ScheduledRequest b) {
        if (policy == SchedulingPolicy.PRIORITY) {
            return PRIORITY_ORDER.compare(a, b) > 0;
        }
        return a.admissionOrder() > b.admissionOrder();
    }

    /**
     * Preempts the worst running request for a waiting head with strictly better priority, so the
     * head can be admitted. Never one admitted in this same admission pass.
     *
     * @return whether a request was preempted, so admission should try the head again
     */
    private boolean preemptForPriority(
            ScheduledRequest head,
            List<ScheduledRequest> admittedNow,
            List<ScheduledRequest> preemptedNow,
            Function<ScheduledRequest, int[]> generatedSoFar) {
        if (policy != SchedulingPolicy.PRIORITY
                || allocation != KvAllocation.LAZY
                || generatedSoFar == null) {
            return false;
        }
        ScheduledRequest victim = selectVictim(admittedNow);
        if (victim == null || victim.priority() <= head.priority()) {
            return false; // strictly better only: equal priorities wait their turn
        }
        preempt(victim, generatedSoFar.apply(victim));
        preemptedNow.add(victim);
        return true;
    }

    /**
     * Recompute preemption: release the slot and every block the lease references — another lease
     * sharing a block keeps its reference, and a full block stays cached until evicted — and
     * requeue at the front.
     */
    private void preempt(ScheduledRequest victim, int[] generated) {
        victim.preempt(generated);
        release(victim);
        if (policy == SchedulingPolicy.PRIORITY) {
            enqueueByPriority(victim); // readmitted by the same key it was first admitted by
        } else {
            queue.addFirst(victim);
        }
        preemptions++;
    }

    /** Inserts after every request whose key sorts before it; the queue stays sorted. */
    private void enqueueByPriority(ScheduledRequest request) {
        ListIterator<ScheduledRequest> it = queue.listIterator();
        while (it.hasNext()) {
            if (PRIORITY_ORDER.compare(it.next(), request) > 0) {
                it.previous();
                break;
            }
        }
        it.add(request);
    }

    /** Preemptions since construction. */
    public synchronized long preemptionCount() {
        return preemptions;
    }

    public KvAllocation allocation() {
        return allocation;
    }

    public SchedulingPolicy policy() {
        return policy;
    }

    /** Finished generating: stop token, budget reached, or context full. */
    public synchronized void complete(ScheduledRequest request) {
        request.complete();
        release(request);
    }

    /**
     * Failed: a callback threw, the backend errored, or an invariant did not hold.
     *
     * <p>The cause is retained on the request so the handle can show it.
     */
    public synchronized void fail(ScheduledRequest request, Throwable cause) {
        request.fail(cause);
        release(request);
    }

    /**
     * Cancels from any thread. A queued request leaves the queue at once; a running one gives back
     * its slot and lease here, which the engine calls at the next step boundary.
     */
    public synchronized void cancel(ScheduledRequest request) {
        if (request.isTerminal()) {
            return; // idempotent: cancelling twice is not an error
        }
        boolean wasQueued = request.state() == RequestState.QUEUED;
        request.cancel();
        if (wasQueued) {
            queue.remove(request);
        } else {
            release(request);
        }
    }

    /**
     * Post-admission exhaustion is an invariant violation, never a truncation.
     *
     * <p>Under {@link KvAllocation#WHOLE_BUDGET} admission reserved the whole declared budget and
     * holds it to a terminal state, so a running request cannot legitimately run out of blocks. If
     * it does, the reservation logic is wrong, and saying so is more useful than absorbing it as a
     * capacity event and quietly producing a shorter answer.
     */
    public synchronized void failOnExhaustion(ScheduledRequest request, String detail) {
        fail(
                request,
                new IllegalStateException(
                        "KV exhausted after admission for "
                                + request
                                + ": "
                                + detail
                                + ". Admission reserves the whole declared budget and retains it to a terminal"
                                + " state, so this cannot happen unless the reservation is wrong — it is reported"
                                + " as a broken invariant rather than truncating the response"));
    }

    /**
     * Stops admission. Queued requests are rejected; running ones are left to the caller.
     *
     * <p>A queued request that was preempted has already run and delivered tokens, so it is
     * cancelled rather than rejected: "refused before running" would not be true of it.
     */
    public synchronized List<ScheduledRequest> shutdown() {
        shuttingDown = true;
        List<ScheduledRequest> rejected = new ArrayList<>(queue);
        for (ScheduledRequest request : rejected) {
            if (request.preemptionCount() > 0) {
                request.cancel();
            } else {
                request.reject(RejectionReason.SHUTDOWN);
            }
        }
        queue.clear();
        return rejected;
    }

    /** The running requests by slot; {@code null} where a slot is inactive. 0…B of them. */
    public synchronized ScheduledRequest[] activeSlots() {
        return slots.clone();
    }

    public synchronized int runningCount() {
        int n = 0;
        for (ScheduledRequest request : slots) {
            if (request != null) {
                n++;
            }
        }
        return n;
    }

    public synchronized int queueDepth() {
        return queue.size();
    }

    public int maxBatchSize() {
        return maxBatchSize;
    }

    public int maxQueuedRequests() {
        return maxQueuedRequests;
    }

    /** Tokens one slot can ever hold — the ceiling {@link RejectionReason#CANNOT_EVER_FIT} uses. */
    public int tokensPerSlot() {
        return capacityQuery.tokensPerSlot();
    }

    /**
     * What admission takes blocks for: the whole budget, or — lazily — the tokens it will feed
     * before it samples anything new (prompt, plus the replay after a preemption).
     */
    private int admissionTokens(ScheduledRequest request) {
        if (allocation == KvAllocation.WHOLE_BUDGET) {
            return request.declaredBudgetTokens();
        }
        return Math.max(1, request.knownLength());
    }

    private List<ScheduledRequest> runningByAdmission() {
        List<ScheduledRequest> running = new ArrayList<>();
        for (ScheduledRequest request : slots) {
            if (request != null) {
                running.add(request);
            }
        }
        // Under PRIORITY the best key grows first, so a victim is still always one not yet visited
        // or the one asking.
        running.sort(
                policy == SchedulingPolicy.PRIORITY
                        ? PRIORITY_ORDER
                        : Comparator.<ScheduledRequest>comparingLong(
                                ScheduledRequest::admissionOrder));
        return running;
    }

    private IllegalStateException soleRunnerExhausted(ScheduledRequest request) {
        KvCapacity capacity = capacityQuery.capacity();
        return new IllegalStateException(
                DiagnosticCode.KV_POOL_EXHAUSTED.message(
                                "KV pool exhausted for "
                                        + request
                                        + " at position "
                                        + request.consumed()
                                        + ": ")
                        + capacity.freeBlocks()
                        + " free of "
                        + capacity.totalBlocks()
                        + " and no other request is running to preempt: the pool is smaller than"
                        + " this sequence. Cached prefix blocks nobody references count as free, so"
                        + " they are not what holds it; size the pool larger."
                        + " The response is failed rather than truncated");
    }

    private static List<ScheduledRequest> add(
            List<ScheduledRequest> list, ScheduledRequest request) {
        List<ScheduledRequest> out = list == null ? new ArrayList<>() : list;
        out.add(request);
        return out;
    }

    private void release(ScheduledRequest request) {
        int slot = request.slot();
        KvLease lease = request.lease();
        if (slot >= 0) {
            slots[slot] = null;
        }
        if (lease != null) {
            lease.close();
        }
        request.releaseResources();
    }
}

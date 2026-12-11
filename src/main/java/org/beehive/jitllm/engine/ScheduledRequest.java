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

import org.beehive.jitllm.runtime.kv.KvLease;
import org.beehive.jitllm.runtime.kv.PrefixHashes;

/**
 * One request as the scheduler sees it: a declared budget, and — once admitted — a slot and a
 * lease.
 *
 * <p>Not thread-safe on its own. The {@link Scheduler} that owns it is the synchronizing point.
 */
public final class ScheduledRequest {

    /** Monotonic, and the tie-break FCFS ordering is defined on. */
    private final long sequenceNumber;

    /**
     * Tokens this request may occupy — prompt plus generation budget.
     *
     * <p>Under {@link KvAllocation#WHOLE_BUDGET} admission reserves against this number once and
     * holds it to a terminal state. Under {@link KvAllocation#LAZY} it is only the ceiling: blocks
     * are taken as the sequence grows, and this bounds how far it can.
     */
    private final int declaredBudgetTokens;

    /**
     * The prepared prompt, as exact token ids.
     *
     * <p>Tokens, never text. A caller that has a conversation renders it through the model's own
     * chat template and submits the ids — flattening a history into a string and re-encoding it
     * produces a different token sequence, and the engine would have no way to notice. This field
     * is why the engine needs no notion of a conversation at all.
     */
    private int[] promptTokens = new int[0];

    /**
     * Tokens this request had already generated, and delivered, when it was last preempted.
     *
     * <p>Recompute preemption: on readmission they are fed again after the prompt, exactly as the
     * prompt is, so the KV is rebuilt position by position and the next sample is taken from the
     * same context the uninterrupted run would have had. Their samples are discarded — they were
     * emitted once already, and emitting them twice is a duplicated stream.
     */
    private int[] resumeTokens = new int[0];

    /** {@link #knownPrefix()}, memoised; {@code null} until asked for or after it changes. */
    private PrefixHashes known;

    /** How many tokens have been fed to the model — the next sequence position. */
    private int consumed;

    /** Times this request was preempted. Never reset. */
    private int preemptions;

    /**
     * When the scheduler last admitted it, in its own admission order; victim selection reads it.
     */
    private long admissionOrder = -1;

    private int maxNewTokens;

    /**
     * Lower runs sooner, vLLM's semantics. Only {@link SchedulingPolicy#PRIORITY} reads it; ties go
     * to {@link #sequenceNumber}, the arrival order.
     */
    private int priority;

    private RequestState state = RequestState.QUEUED;
    private RejectionReason rejectionReason;
    private Throwable failure;
    private KvLease lease;
    private int slot = -1;

    public ScheduledRequest(long sequenceNumber, int declaredBudgetTokens) {
        this.sequenceNumber = sequenceNumber;
        this.declaredBudgetTokens = declaredBudgetTokens;
    }

    public long sequenceNumber() {
        return sequenceNumber;
    }

    public int declaredBudgetTokens() {
        return declaredBudgetTokens;
    }

    /** The prepared prompt. Never copied on read; the engine does not mutate it. */
    public int[] promptTokens() {
        return promptTokens;
    }

    void promptTokens(int[] tokens) {
        this.promptTokens = tokens;
        this.known = null;
    }

    /** How many tokens the caller asked to generate, beyond the prompt. */
    public int maxNewTokens() {
        return maxNewTokens;
    }

    void maxNewTokens(int maxNewTokens) {
        this.maxNewTokens = maxNewTokens;
    }

    /** Lower runs sooner under {@link SchedulingPolicy#PRIORITY}; {@code 0} by default. */
    public int priority() {
        return priority;
    }

    void priority(int priority) {
        this.priority = priority;
    }

    /** Tokens fed so far, which is also the position the next one occupies. */
    public int consumed() {
        return consumed;
    }

    void consume() {
        consumed++;
    }

    /**
     * Starts ingestion past the tokens a shared prefix already covers.
     *
     * <p>The sequence begins at that position rather than at zero, which is the entire saving: the
     * device never runs those positions.
     *
     * <p><b>The last prompt token is always re-fed</b>, even when the prefix covers the whole
     * prompt. The cache holds that position's <i>KV</i>, not the <i>logits</i> the forward
     * produced, and the logits are what the first generated token is sampled from. Skipping it
     * would leave the request with nothing to sample and nothing to feed. Qwen2-MoE's batch path
     * had already discovered this — "keep the final prompt token for the B1 decode graph, which
     * produces the first generation logits".
     */
    void skipPrefilled(int tokens) {
        this.consumed = Math.max(0, Math.min(tokens, knownLength() - 1));
    }

    /**
     * Tokens whose identity is already known: the prompt, then anything generated before a
     * preemption. Feeding all of them is what a (re)admitted request does before it samples output.
     */
    public int knownLength() {
        return promptTokens.length + resumeTokens.length;
    }

    /** The known tokens themselves: the prompt, then the replay. What a prefix lookup hashes. */
    public int[] knownTokens() {
        return knownPrefix().tokens();
    }

    /**
     * The known tokens with their block hashes, built once per known-token set and kept until a
     * preemption changes it — admission retries a blocked head every step, and neither the copy
     * nor the hashing has to be repeated.
     */
    public PrefixHashes knownPrefix() {
        if (known == null) {
            int[] tokens = promptTokens;
            if (resumeTokens.length > 0) {
                tokens = java.util.Arrays.copyOf(promptTokens, knownLength());
                System.arraycopy(resumeTokens, 0, tokens, promptTokens.length, resumeTokens.length);
            }
            known = new PrefixHashes(tokens);
        }
        return known;
    }

    /** Generated tokens to replay after the prompt on readmission; empty unless preempted. */
    public int[] resumeTokens() {
        return resumeTokens;
    }

    /** Times this request has been preempted. */
    public int preemptionCount() {
        return preemptions;
    }

    long admissionOrder() {
        return admissionOrder;
    }

    /**
     * Whether the token sampled after feeding position {@code consumed} is real output.
     *
     * <p>Prefill here is decode: the prompt is fed one token per step through the same graphs, and
     * the sample that follows each prompt token predicts the next prompt token — which is already
     * known and therefore discarded. Only the sample after the <b>last</b> prompt token is the
     * first thing the model actually generated.
     */
    public boolean isGenerating() {
        return consumed >= knownLength() - 1;
    }

    /**
     * The token to feed this step: the next prompt token, the next replayed one after a preemption,
     * or the last one sampled.
     */
    public int nextInput(int lastSampled) {
        if (consumed < promptTokens.length) {
            return promptTokens[consumed];
        }
        int replay = consumed - promptTokens.length;
        return replay < resumeTokens.length ? resumeTokens[replay] : lastSampled;
    }

    public RequestState state() {
        return state;
    }

    /** Why it was rejected, or {@code null} if it was not. */
    public RejectionReason rejectionReason() {
        return rejectionReason;
    }

    /** What broke, or {@code null}. Retained on the handle so a caller can see it. */
    public Throwable failure() {
        return failure;
    }

    /** The lease backing this request while it runs, or {@code null}. */
    public KvLease lease() {
        return lease;
    }

    /** Its position in the batch while running, or {@code -1}. */
    public int slot() {
        return slot;
    }

    public boolean isTerminal() {
        return state.isTerminal();
    }

    // ── transitions, all of them ────────────────────────────────────────────────────────────────
    // Package-private on purpose: the scheduler is the only thing allowed to move a request, so
    // the state machine has exactly one implementation rather than one per caller.

    void reject(RejectionReason reason) {
        require(state == RequestState.QUEUED, RequestState.REJECTED);
        this.state = RequestState.REJECTED;
        this.rejectionReason = reason;
    }

    void admit(int slot, KvLease lease, long admissionOrder) {
        require(state == RequestState.QUEUED, RequestState.RUNNING);
        this.state = RequestState.RUNNING;
        this.slot = slot;
        this.lease = lease;
        this.admissionOrder = admissionOrder;
    }

    /**
     * Back to the queue, keeping what it produced: the generated tokens become the replay, and the
     * sequence restarts at position zero. The scheduler releases the slot and the lease.
     */
    void preempt(int[] generatedSoFar) {
        require(state == RequestState.RUNNING, RequestState.QUEUED);
        this.state = RequestState.QUEUED;
        this.resumeTokens = generatedSoFar;
        this.known = null; // the known tokens grew by the replay
        this.consumed = 0;
        this.preemptions++;
    }

    void complete() {
        require(state == RequestState.RUNNING, RequestState.COMPLETED);
        this.state = RequestState.COMPLETED;
    }

    void cancel() {
        require(
                state == RequestState.QUEUED || state == RequestState.RUNNING,
                RequestState.CANCELLED);
        this.state = RequestState.CANCELLED;
    }

    void fail(Throwable cause) {
        require(state == RequestState.RUNNING, RequestState.FAILED);
        this.state = RequestState.FAILED;
        this.failure = cause;
    }

    /** Called by the scheduler once the slot and lease have been given back. */
    void releaseResources() {
        this.slot = -1;
        this.lease = null;
    }

    private void require(boolean allowed, RequestState target) {
        if (!allowed) {
            throw new IllegalStateException(
                    "request #"
                            + sequenceNumber
                            + " cannot go from "
                            + state
                            + " to "
                            + target
                            + "; terminal states never transition and the"
                            + " allowed set is QUEUED → RUNNING|REJECTED|CANCELLED,"
                            + " RUNNING → COMPLETED|FAILED|CANCELLED|QUEUED (preempted)");
        }
    }

    @Override
    public String toString() {
        return "request #"
                + sequenceNumber
                + " "
                + state
                + (slot >= 0 ? " slot=" + slot : "")
                + (preemptions > 0 ? " preempted=" + preemptions : "")
                + (rejectionReason != null ? " (" + rejectionReason + ")" : "");
    }
}

# Memory, ownership and concurrency

Who owns what, what `close()` releases, what may be shared, and what serializes. This is
the single place those answers live; API Javadoc agrees with it.

## Ownership

"Owner" is the object whose `close()` releases the resource. "Borrowers" hold a reference
and must not release it.

| Resource | Owner | Borrowers | Released at | Sharing |
| --- | --- | --- | --- | --- |
| Model weights, host and device | `LocalModel` | compiled programs, sessions, engine | `LocalModel.close()` | any number of sessions and programs of the same model |
| Compiled program and its fixed device workspace | its entry in the model's program cache | sessions and the engine that invoke it | model close | every session in the same binding domain |
| Compiled-program cache | `LocalModel` | none — internal | model close | n/a; no public compile entry point and no eviction |
| Backend and device selection | `LocalModel` | model, programs, engine | model close | resolved once at load, immutable after |
| `KvCacheManager` and its `BlockPool` | the engine, for engine-created sessions; otherwise the session runtime the `LocalModel` handle owns | sessions via leases, scheduler, prefix cache | engine close, or model close on the engineless path | one pool per (owner, device) |
| KV lease and its block table | the session holding it | attention kernels during an invocation | `close()`, or `reset()` for private blocks | the *blocks* may be shared and refcounted; the lease never is |
| Cached prefix blocks | `BlockPool` storage, indexed by chain hash on the pool (`PrefixCache` walks the chain) | any lease whose table references them | never freed as such: at refcount zero a block keeps its hash and joins the LRU eviction queue, and is evicted only when the pool hands it out again | any lease of the same pool whose tokens hash to the same chain |
| Session logical state — position, lease handle, sampler, conversation | the session | the invocation that writes it into control arrays | session close | never shared |
| Engine batched invocation buffers | the engine | the compiled program during a step | engine close | one set per engine; slots are positions in them, not per-session allocations |
| Session | the caller, or the engine for internal sessions | the engine schedules it, never owns it | `close()`, idempotent | many sessions per model |
| Engine | the caller | none | `engine.close()` — **never closes the model it borrows** | one engine per (model, device, execution configuration) |
| Metrics sink | the composition root that installs it | backends write, engine and API read | never device-owning | one per process is typical; per-engine is permitted. Must be thread-safe |

A live session makes `LocalModel.close()` throw, naming the sessions, and the model stays
open. Closing a model while kernels can still reach its weights is never a silent free.

## The session/program split

Before compiled programs were shared, a session owned everything it touched — its
activation buffers, staging arrays and control arrays — which is why two GPU sessions cost
two device copies of the weights. The split is what removed that:

- **A session owns its logical invocation state**: position, lease, sampler, conversation,
  budget. Per session, never shared, dies with the session.
- **A compiled program owns its fixed device workspace**: every device array bound into a
  captured graph — weights, KV pool, block table, activation and attention workspace, batch
  staging arrays, control arrays, and the arrays results are read from. Input and output
  arrays are not exempt; an output array is a device array in a captured graph.

**An invocation moves values, never arrays.** The token, the position, the block-table
slot, the active-request count and the sampling parameters are written into persistent
control and staging arrays at declared offsets. Nothing is rebound, so there is no rebind
operation to get wrong.

**Sharing a program means sharing that workspace**, which is safe because invocations are
serialized.

## Binding domains

The physical KV pool, block table and captured workspace together form a **binding
domain**, and its identity is part of the compiled-program cache key. Standalone sessions
of one model sharing one session runtime are in one domain and may share a program. An
engine has its own pool and its own domain, so an engine and a standalone session never
share a program, and neither do two engines. Equal shapes are not the same domain.

## KV storage

Storage is owned by a cache manager, never by a session and never by a loaded model. A
session holds a **lease**: a claim on blocks it does not own, released on close. Blocks
under a live lease are pinned against eviction. This wording matters, because blocks may
outlive a sequence and be shared between sequences, which is what makes prefix reuse and
paged attention possible.

The **block pool is one persistent device array**, indexed in-kernel — not a set of
separately allocated buffers. The **block table is one persistent device array** too, walked
in-kernel; host code updates its contents and never replaces the array. Host writes are
validated: an entry must name a block that exists and is leased to the writing session.
Growing the pool or the table invalidates captured graphs, so a capacity change is explicit
and off the hot path.

These are invariants, not implementation choices. Captured-graph replay bakes device
addresses, so re-pointing a slot's buffer between replays breaks replay — and with
TornadoVM's default `recover.bailout=true` a broken kernel silently falls back to
sequential Java, turning the break into wrong output rather than an error. That is why
every accelerator gate runs with `-Dtornado.recover.bailout=False`.

### Lazy allocation and preemption in the engine

The engine takes KV blocks as sequences grow, not up front (`KvAllocation.LAZY`, the
default — vLLM v1's `allocate_slots`). Admission takes the blocks the known tokens need:
the prompt, plus any tokens being replayed after a preemption. At every step boundary, before
admitting anyone, the scheduler grows each running lease, oldest admission first, to cover the
position it writes next (`KvCacheManager.tryGrow`). Growth fills further entries of the
slot's range in the one block table and republishes its contents, at most once per block a
sequence crosses. Nothing is reallocated and no device buffer is re-pointed.

When the pool has no free block, the **latest-admitted** running request is preempted in
**recompute mode** (vLLM's `_preempt_request`). Its lease closes, which drops its references.
A block another running request shares keeps that request's reference and stays put. The request
goes back to the **front** of the queue as `QUEUED`, carrying the tokens it had already
delivered. On readmission it reuses whatever of its own full blocks are still cached (see below)
and re-feeds the rest of prompt and generated tokens through the same decode step; their samples
are discarded. The next sample is then taken from exactly the context
an uninterrupted run would have had, so greedy output is bit-identical and no token is
streamed twice. A step that preempted admits nothing. Victim choice is one method
(`Scheduler.selectVictim`), which the scheduling policy below decides. If the only running
request cannot grow, because the pool is smaller than its sequence, it fails with
`GPUL-MEM-003` instead of waiting forever or being truncated. Cached blocks nobody references
count as free, so the prefix cache can never be what holds it. Preemptions are counted in
`REQUESTS_PREEMPTED`.

`KvAllocation.WHOLE_BUDGET` keeps the earlier behaviour: prompt plus `maxNewTokens` is reserved
at admission and held to a terminal state, never preempted. There, exhaustion after admission is
an invariant violation.

### Scheduling policy

`SchedulingPolicy` decides who is admitted next and who is preempted (vLLM's
`--scheduling-policy`; `serve --continuous-batching --scheduling-policy fcfs|priority`).

- **`FCFS`** (default). The queue is in arrival order, a preempted request goes back to the front,
  and the victim is the latest-admitted running request. A request's `priority` is ignored, as
  vLLM's `fcfs` ignores it.
- **`PRIORITY`**. Each request carries an int `priority` (`LLMEngine.addRequest(..., priority)`,
  the HTTP request's `priority` field), default 0. Lower runs sooner. The queue is kept sorted by
  `(priority, arrival)`, and a preempted request is reinserted by the same key, so it goes ahead
  of later arrivals with the same priority and behind any better one. When growth needs a block,
  the victim is the running request with the **worst** key: highest priority value, then latest
  arrival (vLLM's `max(running, key=(priority, arrival_time))`). Running requests grow best key
  first, so the victim is always the requester or one not yet grown.

Under `PRIORITY` with `LAZY` allocation, admission may also preempt. If the head of the queue does
not fit (B is full, or the pool has no blocks for it) and its priority is **strictly** better than
the worst running request's, that request is preempted in recompute mode and admission tries the
head again. vLLM v1 does not do this. Its scheduler only preempts by priority when a running
request needs blocks, so a better arrival waits for a slot. Here, a better arrival does not wait
behind worse work. Three guards keep this from thrashing. Equal priorities never preempt each
other. A request admitted in the same pass is never the victim. A request preempted in a pass is
not readmitted in that pass, because admission stops when it reaches the head. The best-keyed
request is never a victim while another one runs, so progress is guaranteed. A low priority can
still wait for as long as better requests keep arriving. That is the policy, as it is in vLLM.
Admission still looks only at the head, so head-of-line blocking holds under both policies.

### Automatic prefix caching

The engine shares KV between requests that begin with the same tokens (vLLM v1's automatic
prefix caching; `KvCacheManager.enablePrefixCaching()`, on by default for
`serve --continuous-batching`, off with `--no-prefix-caching`).

- **Identity is a hash chain over full blocks.** Block *i* is registered under
  `BlockHash.chain(hash(i-1), tokens of block i)`: SHA-256 over the parent hash and the block's
  tokens, truncated to 128 bits, with a fixed root. A hash names the whole prefix up to and
  including its block, which is what KV depends on. A hit also compares the block's own tokens
  with those stored when it was cached; a false hit then needs a 128-bit collision between two
  parent chains, below 10^-20 for a billion cached chains.
- **Only full, immutable blocks are shared.** The engine registers a block when the position
  that fills it has been fed, so no position in it is ever written again. A partial last block is
  private. A lookup covers at most `length - 1` known tokens: the last one is always fed again for
  its logits, so the block holding it is recomputed privately rather than written while shared.
  No copy-on-write is needed.
- **Reuse is by reference count.** Admission (`KvCacheManager.tryAcquire`) looks up the longest
  cached run of leading blocks of the known tokens (prompt, plus the replay after a preemption),
  maps those blocks into the new slot's range of the one block table, takes fresh blocks for the
  rest, and sets `prefilledTokens`; the request starts feeding there. The capacity check counts a
  hit on an unreferenced cached block as taking a free block, so admission never over-commits.
- **A blocked head is cheap to retry.** Admission retries the queue head every step until it
  fits. `tryAcquire` first checks the best case — every block the lookup may match is a hit on a
  block someone else holds — and refuses without hashing when even that does not fit. Otherwise
  the head's chain hashes are kept on the request (`ScheduledRequest.knownPrefix()`,
  `PrefixHashes`) until a preemption changes its known tokens, so a retry is map probes and token
  comparisons, never SHA-256 again.
- **Freed blocks stay cached.** At refcount zero a hashed block joins an LRU eviction queue on the
  pool and still counts as free. Allocation takes unhashed free blocks first, then evicts from the
  head of the queue, dropping the hash. A lease frees its blocks last to first, so a sequence's
  tail is evicted before its head — a chain is reachable only from its first block. A block with
  any reference is never evicted, by allocation or by `evict`. This replaces the earlier pinned
  entries and their `--prefix-cache-entries` bound: the pool is the bound.
- **Counted in tokens**: `PREFIX_CACHE_QUERIES` (known tokens per admission) and
  `PREFIX_CACHE_HITS` (tokens reused), so the hit rate is their ratio; `PREFIX_BLOCKS_REUSED`
  stays.

None of this changes a device array or the table's identity: a hit only writes existing block
ids into table entries, and the table is republished as on any lease change.

The single-session server path (`InferenceService`, #304) reuses its one session's private KV
when a request extends the previous one token for token. It does not use a block pool, so it
does not share this mechanism; bringing it onto the pool is a follow-up.

### Which topology gets a shared pool

A manager exists on both paths; only one shares a pool, and the choice follows execution
topology rather than a global switch.

| Topology | KV storage | Why |
| --- | --- | --- |
| Standalone session with a private plan | **private, by default** | TornadoVM allocates device buffers per task graph, so a pool sized for N sequences is copied per plan. Measured: two sessions cost 3808 MiB shared against 3360 MiB private |
| Engine with its batched shared plan | **one shared manager, store and pool** | one plan, one device copy, slots inside it — what the pool was designed for |

**Silent fallback is forbidden.** Engine construction *fails* for a family that cannot use
shared storage — engine execution is the shared pool, and there is no engine that quietly
runs on private per-session storage. An **explicit** standalone request for shared storage
is honoured or refused, never dropped. The standalone default asks the model nothing,
because private storage is what it already had.

A family qualifies when its layer graphs consume the block table from a *named*
predecessor. One that re-uploads its own copy would read a stale mapping from a shared,
mutable table.

## Concurrency

**A session is not thread-safe.** One thread at a time. A loaded model is thread-safe;
so is `addRequest` on the engine.

**`invoke(...)` is not thread-safe either, and does not need to be.** The program's cache
entry serializes the whole operation — bind, execute, complete, read back — which is what
makes several live sessions safe without per-session copies of the program. Two sessions
sharing a program take turns in the workspace, and each reads its results before the next
begins. In batched mode the engine is the sole invoker.

True concurrent invocation of one program is not planned: device concurrency comes from
batching, so there is no consumer for it.

**User callbacks run outside the lock.** A token callback is arbitrary user code; holding
the program lock across it would let one caller stall every other session, and re-entering
the session from a callback would deadlock.

## Engine buffers

Batched invocation buffers are allocated once at engine construction, sized by the maximum
batch width, and never reallocated while a captured graph exists. The width is fixed at
construction: changing it means reconstruction and recapture, which is a policy event, not
an allocation. A step with fewer active requests leaves the spare slots inactive; it
resizes nothing.

## Memory planning

`LocalModels.preflight(...)` predicts device memory before anything is allocated. A load uses
the prediction to choose, never to refuse: which device default to take (native libraries are
kept only where their copies are predicted to fit) and whether decoded projections stay
resident. A configuration that does not fit fails while allocating, with `GPUL-MEM-001`
naming `--gpu-memory` (`InsufficientDeviceMemoryException` from the load,
`DeviceMemoryExhaustedException` from building a plan); what it allocated is released, and a
configuration that fits runs afterwards in the same process.

A plan carries a **confidence level**, and the choices act on it. `EXACT` is claimed only
where the model has been bisected against measurement on that backend; elsewhere the plan
is capped at `CONSERVATIVE`. The model multiplies per-layer weight bytes by the number of
layer-graph families, because the TornadoVM runtime holds object state per task graph and
so allocates a device buffer per graph that binds an array — getting that count wrong
under-predicts by roughly the size of the model, and an under-prediction keeps a default whose
load then fails while allocating. `GraphTopologyConsistencyTest` pins each layout's declared family
count against its graph indices.

The tensor-core batched prefill layers add a per-session workspace — tensor-core attention
operands, split-K partial products, and the FP16 projections a Q8_0 (or native F16) prefill
decodes — which each layer class sizes with the arithmetic its constructor allocates by
(`TornadoPlanProvider.batchPrefillWorkspace`). Each session builds its own plan, so the
workspace is charged once per session. Whether the decoded projections stay resident is
decided against the budget at load (`MemoryPreflight.resolveDecodedProjections`) and carried
to the layers in the execution policy, so the plan builds what was chosen; when not even the
per-chunk scratch is predicted to fit, it keeps the per-chunk scratch, the smaller, and the
allocation decides. These
components are not bisected against measurement, so a plan that carries them is
`CONSERVATIVE`.

The MLX prefill on Metal is accounted the same way (`MlxPrefill.workspace`, through each
provider's `batchPrefillWorkspace`): the contiguous F16 copies, or the resident FP16 copies or
affine repack of Q8_0 and Q4_0 projections, the FP16 GEMM staging, and the attention's
contiguous key/value buffers sized for the whole context. The model's projection weights are
not charged twice: the prefill graphs stop binding the ones MLX replaced and the decode graphs
upload those themselves, binding the rest from the prefill graphs. Measured on Qwen3-0.6B at
width 128 and context 4096, the prediction is within 2 MiB above the allocation in every
representation.

A `CONSERVATIVE` plan is report-only, with one exception: when its **logical** bytes — every
buffer counted once, no duplication or headers — already exceed the configured budget, a device
default is set aside (`MemoryPlan.exceedsConfiguredBudgetAtLowerBound`). That is a lower bound,
so it cannot set aside a default that would have run. It is what keeps Mistral-7B Q8_0 with a
prefill of 2048 under 14 GB on the JIT kernels rather than MLX.

## A note on device memory and test forks

Device memory a closed session frees returns to TornadoVM's buffer provider but not to the
driver, and the provider recycles it only under budget pressure. Measured: five sequential
load/session/close cycles in one JVM each grow resident device memory by about 2.1 GiB and
never shrink. Process exit is what releases it. That is why the accelerator suite forks one
JVM per test class — a shared JVM exhausts the device after a handful of classes, whichever
they are, and the test that fails is the last one to run rather than the one that is wrong.

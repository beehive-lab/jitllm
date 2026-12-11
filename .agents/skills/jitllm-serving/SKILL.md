---
name: jitllm-serving
description: Serve a model with `jitllm serve` and use its vLLM-parity serving features — continuous batching, lazy KV allocation and recompute preemption, automatic prefix caching, priority scheduling, batched device sampling, OpenAI tool calling, the Prometheus /metrics endpoint, `jitllm bench serve`, and the LogitsProcessor / structured-output (JSON schema, regex, choice) Java APIs. Use when starting, configuring, load-testing or debugging the OpenAI-compatible server, or when constraining generation from Java.
license: Apache-2.0
metadata:
  author: TornadoVM Team
---

# Serving with jitllm

Build first with `build-n-run-engine` if `target/` is missing or stale. Measuring is
`jitllm-benchmark`; explaining a slowdown is `jitllm-performance-analysis`.

## When to use

| Situation | Use this skill? |
| --- | --- |
| Start the OpenAI-compatible server, single session or `--continuous-batching` | yes |
| Pick between FCFS and priority scheduling, turn prefix caching off, size the queue | yes |
| Call tools, sample with a seed, or scrape `/metrics` over HTTP | yes |
| Load-test a running server (jitllm, vLLM, llama.cpp) | yes — `jitllm bench serve` |
| Constrain output to a JSON schema / regex / choice from Java | yes — `LogitsProcessor` API |
| In-process forward-pass throughput (pp/tg) | no — `jitllm-benchmark` (`./jitllm --bench`) |

## Two server modes

| | Single session (default) | `--continuous-batching SLOTS` (experimental) |
| --- | --- | --- |
| Concurrency | one request decodes at a time, the rest wait on the session lock | up to SLOTS requests decode in one batched step; the rest queue (`--max-queued-requests N`) |
| KV | one session's cache | one paged block pool shared by all slots |
| Sampling | host or device, all `SamplingParams` | on the device: temperature, top-p, seed over HTTP; top-k, min-p via the Java API; penalties are a 400 |
| Tool calling | yes, for families that have it | refused with 400 (the batched prompt path would drop tool turns) |
| Prefix reuse | session history | automatic prefix caching, on by default |
| Scheduling | n/a | `--scheduling-policy fcfs` (default) or `priority` |

```bash
./jitllm serve -m Llama-3.2-1B-Instruct-Q8_0.gguf --gpu --port 8080 -c 4096
./jitllm serve -m Llama-3.2-1B-Instruct-F16.gguf  --gpu --port 8080 -c 4096 \
    --continuous-batching 4 [--scheduling-policy priority] [--no-prefix-caching] [--no-metrics]
scripts/server-smoke-test.sh http://localhost:8080      # health, models, chat, completion, SSE, errors, 5 parallel
```

The batched engine runs on CUDA (tensor-core path). Server-only flags (`--port`, `--host`,
`--continuous-batching`, `--max-queued-requests`, `--no-prefix-caching`, `--scheduling-policy`,
`--no-metrics`) are refused outside `serve`, and the batching-only ones without
`--continuous-batching` — a flag that would be ignored is an error, never a silent no-op.

## Continuous batching internals worth knowing

Code: `engine/{LLMEngine,Scheduler,ScheduledRequest,KvAllocation,SchedulingPolicy}.java`,
`runtime/kv/{KvCacheManager,BlockPool,PrefixCache,BlockHash}.java` (paths under
`src/main/java/org/beehive/jitllm/`). Design notes: `docs/architecture/memory-and-concurrency.md`.

- **Lazy KV allocation, recompute preemption** (`KvAllocation.LAZY`, the default). Admission takes
  blocks for the known tokens only; leases grow one block at a time as sequences cross block
  boundaries. When the pool is dry the victim (FCFS: the latest admitted) is preempted: its lease
  closes, it returns to the queue with its generated tokens, and on readmission re-feeds prompt plus
  replay. Greedy output is bit-identical to an uninterrupted run and no token is streamed twice.
  `KvAllocation.WHOLE_BUDGET` (constructor overload) keeps reserve-at-admission, never-preempt.
  A sole runner that still cannot grow fails with `GPUL-MEM-003` — it is never truncated.
  Counted as `REQUESTS_PREEMPTED` / `jitllm:num_preemptions_total`.
- **Automatic prefix caching** (on by default under batching; `--no-prefix-caching` turns it off;
  `--prefix-cache-entries N` is deprecated: 0 = off, >0 = on). Every *full* KV block is registered
  under a SHA-256 hash chain over its prefix; a request starting with the same tokens maps those
  blocks into its slot and skips feeding them. A cached block nobody references still counts as
  free and is evicted LRU when the pool needs it, so the cache costs no capacity. A lookup never
  covers the last known token (it is re-fed for its logits). A preempted request finds its own
  blocks again on readmission if nothing evicted them. To see hits: `jitllm:prefix_cache_hits_total`
  / `jitllm:prefix_cache_queries_total`, or `bench serve --shared-prefix-len N`.
- **Priority scheduling** (`--scheduling-policy priority`). Body field `"priority": <int>`; lower
  runs sooner, ties go to arrival. The queue stays sorted by (priority, arrival); a preempted
  request is reinserted by its key, not at the front. The growth victim is the worst key. A head
  with *strictly* better priority than the worst running request preempts it at admission (equal
  priorities never evict each other). Under `fcfs` the field is ignored, as in vLLM.
- **Per-request engine state** is released when a request reaches a terminal state, so a
  long-running server does not grow per request.

## HTTP API

`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/metrics`, `/rerank` and
`/v1/rerank`. Each route is one handler class under `server/` with request parsing in its own
parser classes: a new request field goes into the parser and the request record, a new endpoint is
one handler plus one route-table line.

**Sampling.** `temperature`, `top_p`, `seed` are read from the body in both modes. Under batching
they run on the device (Philox-keyed Gumbel-max draw): the same seed gives the same tokens whatever
else shares the batch and whichever slot the request lands in; temperature 0 is argmax.
`frequency_penalty`, `presence_penalty`, `repetition_penalty` are a 400 under batching.

```bash
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages":[{"role":"user","content":"A short story about a cat."}],
  "max_tokens":64,"temperature":0.8,"top_p":0.95,"seed":1234,"priority":0}'
```

**Tool calling** (single-session server, models whose `api/ModelCapabilities` reports tool
calling; the per-family parsers are in `model/format/`). OpenAI shape: `tools`, `tool_choice`
(`auto` default, `none` hides the tools and skips parsing), assistant `tool_calls`, `tool` messages
matched by `tool_call_id`. Responses carry `message.tool_calls` with `content: null` and
`finish_reason: "tool_calls"`; streaming emits `delta.tool_calls` chunks. `tool_choice: "required"`
or a named function is a 400 "not supported yet" (needs constrained decoding over HTTP), as are
tools sent to a model without tool calling or to a `--continuous-batching` server.

```bash
curl -s localhost:8080/v1/chat/completions -d '{
  "messages":[{"role":"user","content":"Weather in Paris? Use the tool."}],
  "tools":[{"type":"function","function":{"name":"get_weather","parameters":{
     "type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],
  "max_tokens":256,"temperature":0}'
# follow-up: append the assistant message with tool_calls, then
#   {"role":"tool","tool_call_id":"<id>","content":"18 C and sunny"}
```

**Metrics.** `GET /metrics` (Prometheus text 0.0.4; POST is 405), on by default in both modes;
`--no-metrics` or `-Djitllm.server.metrics=false` turns off collection and the endpoint. Names are
vLLM's under a `jitllm:` prefix with a `model_name` label and vLLM's buckets, so a vLLM dashboard
needs only the prefix changed:

| Metric | Type |
| --- | --- |
| `jitllm:num_requests_running`, `jitllm:num_requests_waiting`, `jitllm:kv_cache_usage_perc` (batching only) | gauge |
| `jitllm:prompt_tokens_total`, `jitllm:generation_tokens_total`, `jitllm:request_success_total{finished_reason}`, `jitllm:num_preemptions_total`, `jitllm:prefix_cache_queries_total`, `jitllm:prefix_cache_hits_total` | counter |
| `jitllm:time_to_first_token_seconds`, `jitllm:inter_token_latency_seconds`, `jitllm:e2e_request_latency_seconds`, `jitllm:request_queue_time_seconds` | histogram |

A Prometheus + Grafana demo (provisioned dashboard) is under `examples/prometheus/`.

## Load testing: `jitllm bench serve`

A client-only load generator (plain JVM, no model, no TornadoVM) after `vllm bench serve`, so
numbers are comparable with vLLM. Against any OpenAI-compatible server:

```bash
./jitllm bench serve --base-url http://127.0.0.1:8080 --num-prompts 32 --max-concurrency 4 \
    --random-input-len 256 --random-output-len 128 --goodput ttft:1000 tpot:50 \
    --percentiles 50,90,99 --save-result result.json
```

- Target: `--base-url`, `--endpoint /v1/chat/completions|/v1/completions`, `--model` (default: the
  first of `GET /v1/models`).
- Datasets: random (`--random-input-len/--random-output-len/--random-range-ratio`; words chosen to
  be one token each in Llama/Qwen/Mistral), fixed `--prompt`, ShareGPT `--dataset-path`.
  `--shared-prefix-len N` prepends the same N-word system prompt to every request — the APC test.
- Load: `--num-prompts`, `--request-rate` (`inf` or Poisson from `--seed`), `--max-concurrency`,
  `--warmup-requests` (one untimed request by default, keeping JIT compilation out).
- Report: vLLM's table and JSON keys (throughputs, mean/median/std/percentiles of TTFT, TPOT, ITL,
  E2EL; goodput). `--save-result` writes one line in `docs/perf-history.jsonl` shape;
  `--save-detailed` adds per-request arrays. If the server has `/metrics`, prefix-cache, preemption,
  token and outcome counters are scraped before and after and reported as deltas
  (`prefix_cache_hit_rate`).
- Every request streams with `temperature: 0`; a non-200 or a stream without `[DONE]` is a failure.
  Token counts come from the server's `usage` (estimates otherwise, and the report says so).

## Constraining generation from Java

**`LogitsProcessor`** (`inference/sampler/LogitsProcessor`): `void apply(IntBuffer generated,
float[] logits)` edits raw scores in place (`-inf` masks a token) and sees the tokens generated so
far; one instance serves one generation, so it may keep state. Attach with
`SamplingParams.withLogitsProcessors(List.of(...))`. Order in `ProcessingSampler`: penalties →
processors (list order) → greedy argmax | top-k → temperature/softmax → min-p → top-p. Masks apply
to greedy too; a fully masked row throws rather than silently picking token 0.

Processors run on the **host** sampler. They are refused (not skipped) where the scores never
reach the host: device-resident sampling, and the batched engine (`LLMEngine.addRequest` refuses
processors and penalties). They are not exposed through `GenerationRequest` or HTTP yet.

**Structured outputs** (`inference/grammar/StructuredOutput`), pure Java, no native dependency:

```java
StructuredOutput schema = StructuredOutput.jsonSchema(schemaJson); // cache it: masks are reused
SamplingParams params = SamplingParams.of(0.7f, 0.95f, seed)
        .withLogitsProcessors(List.of(schema.processor(tokenizer, stopTokens)));
// also: jsonObject(), jsonValue(), regex(String), choice(List<String>), grammar(Grammar)
```

- JSON Schema support: `type` (one or a list), `properties` (generated in declaration order),
  `required`, `additionalProperties`, `items`, `prefixItems`, `minItems`/`maxItems`, `enum`,
  `const`, `anyOf`/`oneOf`, local and recursive `$ref`, string length/`pattern`/`format` (date,
  time, date-time, uuid, ipv4, email), integer bounds, `nullable`. `number` bounds only as
  `minimum: 0`. Unsupported constraining keywords are refused at compile time; annotations ignored.
- Masks are computed per automaton state from a byte trie of the vocabulary and cached per
  `StructuredOutput`; keep one instance per schema. A disallowed token or a premature EOS throws
  `GrammarException`.
- Vocabulary bytes come from `Tokenizer.tokenBytes(int)` for byte-level (Qwen, Llama, Granite,
  Devstral) and SentencePiece (Mistral, Gemma 4, Phi-3) families.
- Mask latency on real vocabularies: `GrammarMaskBenchmark` (test tree, run by hand with GGUF paths).

## Verify a serving change

1. `./mvnw test` (CPU) — engine, scheduler, KV, server wire and parser tests.
2. GPU: `./mvnw verify -Paccel-tests -Dtest='BatchedEngineAccelTest,ServerLifecycleAccelTest,ToolCallingAccelTest,...'`
   with fixtures in `$JITLLM_TEST_MODELS` (see `docs/architecture/development.md`). Batched sampling:
   `BatchedSamplingKernelAccelTest`, `BatchedSamplingEngineAccelTest`.
3. Live: start the server in both modes, run `scripts/server-smoke-test.sh`, compare greedy outputs
   of the same prompts sent alone and concurrently (they must match), then `jitllm bench serve` and a
   `/metrics` scrape.

## Traps

- `--continuous-batching` needs **FP16 Llama or Qwen3 weights** on a CUDA tensor-core device; a
  Q8_0/Q4 GGUF fails at startup with "Continuous batching requires FP16 Llama/Qwen3 weights". Serve
  quantized files in single-session mode.
- `-c` sizes the KV capacity allocated at load; under batching every slot gets that context.
- Greedy batched output equals single-request batched output, but the batched (F16 tensor-core)
  path is not the single-session path: compare like with like.
- Single-session `/metrics` reports the lock wait as queue time; there is no KV gauge there.
- A tools request to a `--continuous-batching` server is a 400 by design, not a bug.

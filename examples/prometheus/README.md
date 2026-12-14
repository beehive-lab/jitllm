# Prometheus and Grafana for `jitllm serve`

A local monitoring stack for jitllm's `GET /metrics` endpoint: Prometheus scrapes the server every
5 s and Grafana shows a provisioned dashboard. jitllm runs on the host, on the GPU; only Prometheus
and Grafana run in docker.

<p align="center"><img src="dashboard.png" alt="The jitllm serving dashboard in Grafana during a load run with --continuous-batching 4" width="900"></p>

| File | What it is |
| --- | --- |
| `docker-compose.yml` | Prometheus `v3.5.0` on port 9090 and Grafana `12.1.1` on port 3000 |
| `prometheus.yml` | One scrape job, `host.docker.internal:8080/metrics`, every 5 s |
| `grafana/provisioning/` | The Prometheus datasource and the dashboard provider |
| `grafana/dashboards/jitllm.json` | The "jitllm serving" dashboard |
| `load.py` | Sends concurrent chat-completion requests; Python standard library only |

## Run it

Needs Docker with Compose v2, and a jitllm build (`./mvnw package -DskipTests`). Run the commands
from the repository root.

**1. Start the server.** It must listen on an address the containers can reach. The default,
`127.0.0.1`, is not reachable from docker on Linux, so bind `0.0.0.0` (this also exposes the
API to your network; use a firewall or `--host <docker bridge IP>` if that matters).

Single session (any supported model and quantization):

```bash
./jitllm serve --gpu -m model.gguf -c 4096 --host 0.0.0.0 --port 8080
```

Continuous batching (experimental: FP16 Llama or Qwen3 weights, greedy sampling only).
`--prefix-cache-entries` is off by default; turn it on to see the prefix-cache panel move:

```bash
./jitllm serve --gpu -m Llama-3.2-1B-Instruct-F16.gguf -c 4096 \
    --continuous-batching 4 --prefix-cache-entries 64 --host 0.0.0.0 --port 8080
```

Check the endpoint:

```console
$ curl -s localhost:8080/metrics | head
# HELP jitllm:num_requests_running Number of requests in model execution batches.
# TYPE jitllm:num_requests_running gauge
jitllm:num_requests_running{model_name="Llama-3.2-1B-Instruct-F16"} 0
# HELP jitllm:num_requests_waiting Number of requests waiting to be processed.
# TYPE jitllm:num_requests_waiting gauge
jitllm:num_requests_waiting{model_name="Llama-3.2-1B-Instruct-F16"} 0
# HELP jitllm:prefix_cache_queries_total Prefix cache queries, in terms of number of queried tokens.
# TYPE jitllm:prefix_cache_queries_total counter
jitllm:prefix_cache_queries_total{model_name="Llama-3.2-1B-Instruct-F16"} 0
# HELP jitllm:prefix_cache_hits_total Prefix cache hits, in terms of number of cached tokens.
```

**2. Start Prometheus and Grafana.**

```bash
cd examples/prometheus
docker compose up -d
```

The scrape target should be `UP` at <http://localhost:9090/targets> within 5 s.

**3. Open Grafana** at <http://localhost:3000>. Anonymous access is on with the Admin role and the
login form is off, so the "jitllm serving" dashboard (folder `jitllm`) opens with no password.
This is for a local machine only; remove the `GF_AUTH_*` lines in `docker-compose.yml` to get
Grafana's normal login (`admin` / `admin` on first start).

**4. Generate load.**

```bash
python3 load.py --duration 120 -c 4 --stream     # four requests in flight for two minutes
python3 load.py -n 50 -c 8                       # 50 requests, eight at a time
```

`load.py` reads the model name from `GET /v1/models`, sends `temperature: 0` (which
`--continuous-batching` requires; `--temperature` changes it for the single-session server),
alternates prompts with and without a shared system prompt, and prints client-side latency, TTFT
and tokens/s at the end. It stops on a 4xx and prints the server's reason.

**5. Stop it.**

```bash
docker compose down -v      # removes the containers and the Prometheus/Grafana volumes
```

and stop the server with Ctrl-C.

## The panels

Every query uses the names the server emits: the `jitllm:` prefix, a `model_name` label,
vLLM's histogram buckets. Rates and quantiles use Grafana's `$__rate_interval`.

| Panel | Query | What it shows |
| --- | --- | --- |
| Running / waiting requests | `jitllm:num_requests_running`, `jitllm:num_requests_waiting` | Requests being decoded and requests queued. With `--continuous-batching N`, running tops out at N. On the single-session server running is 0 or 1 and waiting counts the requests blocked on the session. |
| KV cache usage | `jitllm:kv_cache_usage_perc` | Share of the shared KV block pool in use. Only with `--continuous-batching`; the single-session server has no shared pool, so the panel says "No data". Blocks kept by the prefix cache stay counted while idle. |
| Token throughput | `rate(jitllm:prompt_tokens_total)`, `rate(jitllm:generation_tokens_total)` | Prompt and generation tokens per second. Both counters move when a request finishes, so short windows are spiky. |
| Time to first token | `histogram_quantile(0.5/0.95/0.99, rate(jitllm:time_to_first_token_seconds_bucket))` | Arrival to first token, queue and prefill included. |
| Inter-token latency | `histogram_quantile(0.5/0.99, rate(jitllm:inter_token_latency_seconds_bucket))` | Gap between consecutive tokens of one request. |
| End-to-end request latency | `histogram_quantile(0.5/0.95/0.99, rate(jitllm:e2e_request_latency_seconds_bucket))` | Arrival to the end of generation. |
| Queue time | `histogram_quantile(0.5/0.99, rate(jitllm:request_queue_time_seconds_bucket))` and `_sum / _count` | Wait for an engine slot, or for the single session. |
| Prefix cache hit rate | `rate(jitllm:prefix_cache_hits_total) / rate(jitllm:prefix_cache_queries_total)` | Share of prompt tokens a cache supplied. Engine hits are counted at admission and queries at the end of a request, so under load the two are a request apart. |
| Preemptions | `increase(jitllm:num_preemptions_total)` | Registered at zero; nothing preempts yet. |
| Finished requests by reason | `rate(jitllm:request_success_total)` by `finished_reason` | `stop`, `length`, `abort` (client went away) and `error` per second. Requests rejected before admission (a 400, or a full queue) are not counted. |

### Reading the quantiles

`histogram_quantile` interpolates inside a bucket, so a quantile is only as fine as the buckets
around it. The buckets are vLLM's: inter-token latency starts at 10 ms, so on a fast GPU p50 can
read as "somewhere below 10 ms" (it showed 5 ms for a 1B model on the single session); queue time
starts at 0.3 s, so short waits read as 0.15 s at p50. The queue panel's `mean` line
(`_sum / _count`) shows the real value.

## What a run looks like

RTX 3070 8 GB, Llama 3.2 1B Instruct, `load.py --duration 60 -c 4 --max-tokens 96 --stream`,
values from Prometheus over a one-minute window:

| | Single session, Q8_0 | `--continuous-batching 4`, F16 | same, `--prefix-cache-entries 64` |
| --- | --- | --- | --- |
| Generation tokens/s | 201 | 71 | 81 |
| Prompt tokens/s | 172 | 36 | |
| TTFT p50 / p99 | 0.93 s / 2.46 s | 0.75 s / 2.46 s | 0.18 s |
| Inter-token p50 / p99 | 5 ms / 10 ms (bucket-limited) | 38 ms / 50 ms | |
| Queue time, mean | 0.90 s | 0.3 ms | |
| Prefix cache hit rate | 0 | 0 | 64 % |
| Finished (`stop` / `length`) | 55 / 159 | 39 / 49 | |

On the single session the four clients take turns, so TTFT is mostly queue time; with batching
the four decode together and wait for nothing, and the prefix cache cuts TTFT by reusing the
shared chat-template and system-prompt blocks.

## Troubleshooting

- **Target `DOWN`, "connection refused"**: the server is bound to `127.0.0.1`; restart it with
  `--host 0.0.0.0`. A host firewall (ufw) may also drop traffic from the docker bridge.
- **Another port**: change the target in `prometheus.yml` and run `docker compose restart prometheus`.
- **`load.py` stops with "Continuous batching currently requires temperature=0"**: you passed
  `--temperature`; batching needs greedy sampling.
- **Same dashboard against vLLM**: replace `jitllm:` with `vllm:` in `jitllm.json`.

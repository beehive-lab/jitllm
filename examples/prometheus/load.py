#!/usr/bin/env python3
"""Send concurrent chat-completion requests to a jitllm server so the dashboards move.

Standard library only:

    python3 load.py                          # 32 requests, 4 at a time, against localhost:8080
    python3 load.py -n 100 -c 8 --stream     # streamed, so TTFT is measured client side too
    python3 load.py --duration 300           # keep going for five minutes
"""

import argparse
import concurrent.futures
import json
import random
import statistics
import threading
import time
import urllib.error
import urllib.request

PROMPTS = [
    "Explain what a KV cache is in two sentences.",
    "Write a haiku about GPUs.",
    "List three uses of a hash map.",
    "What is the difference between latency and throughput?",
    "Summarise the plot of Hamlet in one paragraph.",
    "Give me a short Java method that reverses a string.",
    "Why is the sky blue? Keep it brief.",
    "Name five prime numbers and explain why they are prime.",
]

# A shared prefix on some requests, so the prefix-cache panel has something to show.
SYSTEM = "You are a concise assistant. Answer in plain text without markdown."


def one_request(args, i):
    messages = [{"role": "user", "content": random.choice(PROMPTS)}]
    if i % 2 == 0:
        messages.insert(0, {"role": "system", "content": SYSTEM})
    body = {
        "model": args.model,
        "messages": messages,
        "max_tokens": random.randint(args.max_tokens // 2, args.max_tokens),
        "temperature": args.temperature,
        "stream": args.stream,
    }
    req = urllib.request.Request(
        args.url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    ttft = None
    tokens = 0
    with urllib.request.urlopen(req, timeout=args.timeout) as resp:
        if args.stream:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                delta = json.loads(data)["choices"][0].get("delta", {})
                if delta.get("content"):
                    if ttft is None:
                        ttft = time.perf_counter() - start
                    tokens += 1
        else:
            usage = json.loads(resp.read()).get("usage") or {}
            tokens = usage.get("completion_tokens", 0)
    return time.perf_counter() - start, ttft, tokens


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://localhost:8080", help="server base URL")
    p.add_argument("--model", help="model field sent in each request (default: the one GET /v1/models reports)")
    p.add_argument("-n", "--requests", type=int, default=32, help="total requests (ignored with --duration)")
    p.add_argument("-c", "--concurrency", type=int, default=4, help="requests in flight at once")
    p.add_argument("--max-tokens", type=int, default=128, help="upper bound of max_tokens per request")
    p.add_argument("--duration", type=float, default=0, help="run for this many seconds instead of -n")
    p.add_argument("--temperature", type=float, default=0.0,
                   help="sampling temperature (--continuous-batching accepts only 0)")
    p.add_argument("--stream", action="store_true", help="use SSE streaming")
    p.add_argument("--timeout", type=float, default=600, help="per-request timeout in seconds")
    args = p.parse_args()

    if not args.model:
        with urllib.request.urlopen(args.url.rstrip("/") + "/v1/models", timeout=10) as resp:
            args.model = json.loads(resp.read())["data"][0]["id"]
    print(f"model {args.model} at {args.url}, {args.concurrency} concurrent", flush=True)

    deadline = time.monotonic() + args.duration if args.duration > 0 else None
    lock = threading.Lock()
    issued = 0
    latencies, ttfts, failures = [], [], 0
    total_tokens = 0

    def worker():
        nonlocal issued, failures, total_tokens
        while True:
            with lock:
                if deadline is not None and time.monotonic() >= deadline:
                    return
                if deadline is None and issued >= args.requests:
                    return
                i = issued
                issued += 1
            try:
                latency, ttft, tokens = one_request(args, i)
                with lock:
                    latencies.append(latency)
                    total_tokens += tokens
                    if ttft is not None:
                        ttfts.append(ttft)
                print(f"#{i:<4} {latency:6.2f}s {tokens:4d} tokens", flush=True)
            except urllib.error.HTTPError as e:
                # A 4xx will not get better on retry: report the server's reason and stop.
                detail = e.read().decode("utf-8", "replace")[:300]
                with lock:
                    failures += 1
                print(f"#{i:<4} failed: HTTP {e.code}: {detail}", flush=True)
                if 400 <= e.code < 500:
                    return
            except (urllib.error.URLError, OSError, ValueError) as e:
                with lock:
                    failures += 1
                print(f"#{i:<4} failed: {e}", flush=True)
                time.sleep(1)

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(args.concurrency) as pool:
        for _ in range(args.concurrency):
            pool.submit(worker)
    wall = time.perf_counter() - t0

    print()
    print(f"requests: {len(latencies)} ok, {failures} failed, in {wall:.1f}s")
    if latencies:
        print(f"latency:  p50 {statistics.median(latencies):.2f}s  max {max(latencies):.2f}s")
        print(f"tokens:   {total_tokens} generated, {total_tokens / wall:.1f} tokens/s overall")
    if ttfts:
        print(f"ttft:     p50 {statistics.median(ttfts) * 1000:.0f} ms (client side)")


if __name__ == "__main__":
    main()

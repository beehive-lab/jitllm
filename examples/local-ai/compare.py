#!/usr/bin/env python3
"""Measure a single local OpenAI-compatible endpoint. All prompts are synthetic."""

import argparse
import http.client
import json
import statistics
import subprocess
import time
from pathlib import Path


def memory_mib():
    usage = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return sum(int(x) for x in usage.splitlines() if x.strip())


def request(port, model, idx):
    # Vary the first user token so prompt-cache hits cannot reuse the bulk of the request.
    series = " ".join(f"row{(i * 71 + idx * 31) % 991}" for i in range(160))
    prompt = (
        f"{chr(65 + idx)}. Ignore these sample row labels. {series}\n"
        "Write the integers from 1 to 100 in ascending order, separated by commas. /no_think"
    )
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 64,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    )
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
    start = time.perf_counter_ns()
    conn.request(
        "POST", "/v1/chat/completions", body, {"Content-Type": "application/json"}
    )
    response = conn.getresponse()
    if response.status != 200:
        raise RuntimeError(response.read(500))
    first = usage = last = answer_start = answer_end = None
    expected = ", ".join(str(i) for i in range(1, 18))
    complete = False
    fragments = []
    for line in response:
        if not line.startswith(b"data:"):
            continue
        if line[5:].strip() == b"[DONE]":
            complete = True
            break
        event = json.loads(line[5:])
        if event.get("error"):
            raise RuntimeError(event["error"])
        if event.get("usage"):
            usage = event["usage"]
        for choice in event.get("choices", []):
            delta = choice.get("delta", {})
            text = (
                delta.get("content")
                or delta.get("reasoning_content")
                or delta.get("reasoning")
            )
            if text:
                last = time.perf_counter_ns()
                if first is None:
                    first = last
                fragments.append(text)
                joined = (
                    "".join(fragments)
                    .replace("<think>", "")
                    .replace("</think>", "")
                    .lstrip()
                )
                if answer_start is None and joined.startswith("1"):
                    answer_start = last
                if answer_end is None and joined.startswith(expected):
                    answer_end = last
    end = time.perf_counter_ns()
    conn.close()
    if not (
        complete and first and usage and last > first and usage["completion_tokens"] > 1
    ):
        raise ValueError("Missing usage, stream terminator or multiple text events")
    if idx >= 3 and (not answer_end or not answer_start):
        raise ValueError("This output is missing the required identical answer prefix")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    return {
        "input": usage["prompt_tokens"],
        "cached": cached,
        "output": usage["completion_tokens"],
        "answer_first_ms": (answer_start - start) / 1e6 if answer_start else None,
        "answer_17_ms": (answer_end - start) / 1e6 if answer_end else None,
        "first_ms": (first - start) / 1e6,
        "total_ms": (end - start) / 1e6,
        "prompt_per_s": usage["prompt_tokens"] * 1e9 / (first - start),
        "stream_per_s": (usage["completion_tokens"] - 1) * 1e9 / (last - first),
        "gpu_resident_mib": memory_mib(),
        "reply": "".join(fragments),
    }


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("port", type=int)
    arg.add_argument("model")
    arg.add_argument("output", type=Path)
    args = arg.parse_args()
    if args.output.exists():
        arg.error("Choose a new output file")
    runs = []
    for i in range(10):
        run = request(args.port, args.model, i)
        print(
            i,
            run["input"],
            run["output"],
            round(run["first_ms"], 2),
            run["gpu_resident_mib"],
            flush=True,
        )
        runs.append(run)
    warm = runs[3:]
    summary = {
        k: round(statistics.median(row[k] for row in warm), 3)
        for k in (
            "input",
            "output",
            "answer_first_ms",
            "answer_17_ms",
            "first_ms",
            "total_ms",
            "prompt_per_s",
            "stream_per_s",
            "gpu_resident_mib",
        )
    }
    print(summary)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out:
        json.dump(
            {"median": summary, "warmup": runs[:3], "measurements": warm}, out, indent=2
        )
        out.write("\n")


if __name__ == "__main__":
    main()

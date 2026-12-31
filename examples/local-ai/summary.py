#!/usr/bin/env python3
"""Check that requests were comparable and print the medians used in BENCHMARK.md."""

from pathlib import Path
import json
import sys
from statistics import median

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("results")
fields = (
    "first_ms",
    "answer_first_ms",
    "answer_17_ms",
    "prompt_per_s",
    "stream_per_s",
    "gpu_resident_mib",
)
print("engine", *fields, sep="\t")
baseline = None
for name in ("jitllm", "llamacpp", "ollama"):
    rows = []
    for i in range(1, 4):
        data = json.loads((root / f"round{i}/{name}.json").read_text())
        if len(data["warmup"]) != 3 or len(data["measurements"]) != 7:
            raise ValueError("Expected three warm-ups and seven measurements")
        rows.extend(data["measurements"])
    prompts = [(r["input"], r["cached"]) for r in rows]
    if baseline is None:
        baseline = prompts
    if prompts != baseline:
        raise ValueError("Input token counts or cached prefixes differ")
    for r in rows:
        if r["output"] != 64:
            raise ValueError("Expected 64 completion tokens per measured request")
        plain = r["reply"].replace("<think>", "").replace("</think>", "").strip()
        if not plain.startswith(", ".join(str(x) for x in range(1, 18))):
            raise ValueError("Answers differ before the 17th number")
        if not (
            0
            < r["first_ms"]
            <= r["answer_first_ms"]
            < r["answer_17_ms"]
            <= r["total_ms"]
        ):
            raise ValueError("Invalid timing sequence")
    print(name, *(round(median(r[key] for r in rows), 2) for key in fields), sep="\t")

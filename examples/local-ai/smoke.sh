#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
unset TORNADOVM_HOME TORNADO_SDK
scratch=$(mktemp -d)
pid=
stop() {
    if [ -n "$pid" ]; then
        kill "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
        pid=
    fi
}
trap 'stop; rm -rf "$scratch"' EXIT
./run model
./run documents | tee "$scratch/doc"
grep -F 'Room 42' "$scratch/doc"
./run spring 'Which city is the capital of France?' | tee "$scratch/spring"
grep -i 'Paris' "$scratch/spring"
./run code | tee "$scratch/code"
grep -Ei 'sum|total|adds' "$scratch/code"
for command in quarkus serve; do
    if [ "$command" = quarkus ]; then port=8081; else port=8080; fi
    if curl -s --max-time 2 "http://127.0.0.1:$port/" >/dev/null; then
        echo "Port $port is already in use" >&2
        exit 1
    fi
    ./run "$command" > "$scratch/server" 2>&1 &
    pid=$!
    for _ in {1..240}; do
        if ! kill -0 "$pid" 2>/dev/null; then cat "$scratch/server"; exit 1; fi
        if grep -Eq "127.0.0.1:$port" "$scratch/server" && curl -s --max-time 2 "http://127.0.0.1:$port/" >/dev/null; then break; fi
        sleep 1
    done
    grep -Eq "127.0.0.1:$port" "$scratch/server" || { cat "$scratch/server"; exit 1; }
    if [ "$command" = quarkus ]; then
        curl -fsS --max-time 60 http://127.0.0.1:8081/ask -H 'Content-Type: text/plain' -d 'What is the capital of France?' > "$scratch/out"
    else
        curl -fsS --max-time 60 http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
            -d '{"model":"Qwen3-0.6B-Q8_0","messages":[{"role":"user","content":"What is the capital of France? /no_think"}],"temperature":0,"max_tokens":48}' > "$scratch/out"
    fi
    grep -i 'Paris' "$scratch/out"
    stop
done
model=.models/unsloth_Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf
jbang run ../../JitllmCli.java bench -m "$model" -p 16 -n 4 -r 1 --no-warmup -o json > "$scratch/bench"
grep -F '"test": "pp16' "$scratch/bench"
grep -F '"test": "tg4' "$scratch/bench"
jbang run ../../JitllmCli.java -m "$model" \
  -p 'What is the capital of France? /no_think' --temperature 0 --max-new-tokens 48 | grep -i Paris

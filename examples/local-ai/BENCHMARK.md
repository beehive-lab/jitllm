# How long until the same answer appears?

A small model in a local Java process can be useful when the first response matters. This test asks three local servers to read the same list and count from 1 to 100. It times the same visible answer prefix, through the number 17, even when a server returns extra markup.

**On one RTX 4090, jitLLM delivered the first 17 numbers in 121 ms, Ollama in 137 ms and llama.cpp in 161 ms.** Ollama had the highest reported streaming rate. The jitLLM process used about 1.8 times the resident GPU memory of either alternative. The results cover a single short, synthetic workload and include server overhead.

| Server | First text event | First answer digit | Through 17 | Input tokens/s to first event | Stream tokens/s | Resident GPU MiB |
|---|---:|---:|---:|---:|---:|---:|
| jitLLM 3.3.0 | 21.46 ms | 28.12 ms | 120.72 ms | 30,937 | 613 | 2,398 |
| llama.cpp f172be756 | 62.23 ms | 62.23 ms | 161.49 ms | 10,618 | 603 | 1,310 |
| Ollama 0.40.25 | 42.52 ms | 42.52 ms | 136.69 ms | 15,521 | 639 | 1,306 |

[All raw responses and timings](results) · [Client](compare.py) · [Recompute the table](summary.py)

## How to read this

- Each cell is a median over 21 warm requests per server. Three rounds rotated the server order (Java, llama.cpp, Ollama, then rotate left). Each server restarted for each round with three warm-ups and seven measured requests. One server ran at a time, concurrency one. The JSON includes the warm-ups.
- We used one Linux i9-13900K machine, an RTX 4090, driver 610.57.04, CUDA toolkit 12.6, JDK 25.0.2 and the **same verified GGUF** for all three servers. The client sent temperature zero, 2,048-token context configured on each server, and a 64-token request limit. Measured prompts ranged from 656 to 669 tokens. All three reported three cached tokens on each measured prompt.
- The clock starts just before the localhost HTTP request. First event means the first nonempty text delta. jitLLM exposed an empty thinking block before the answer. All three servers reported 64 output tokens in each measured request. Time through 17 includes those differences and ends on receipt of the last digit of the shared prefix. All three returned the same prefix on all measured requests.
- Input rate divides reported prompt tokens by time to first text. It includes HTTP overhead and first-token generation. Stream rate divides reported output tokens minus one by the interval between first and last text deltas. These are **client-side proxies** affected by buffering and token accounting. Use the visible answer columns for direct comparison. GPU memory is the sum of compute-process usage reported by `nvidia-smi` after each request on an otherwise idle GPU. It includes reserved memory and may miss allocation peaks.
- Other models, batch sizes, templates, initialization costs and server tuning can change the ranking. These results do not measure quality, long-context performance or concurrent serving.

## Reproduce

From this directory run `./run model` and use `model=.models/unsloth_Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf`. Use the same model file throughout and set that shell variable in each server terminal. Run the servers one at a time, wait for readiness, then run the matching Python 3 client in a second terminal. Stop the server before changing engines. Use a new results directory, with `round1`, `round2` and `round3` subdirectories.

**jitLLM** uses the JBang launcher in this checkout and TornadoVM 8.3.1.

```bash
jbang run -Dtornado.recover.bailout=false ../../JitllmCli.java serve --gpu --cuda --host 127.0.0.1 --port 19208 --ctx-size 2048 -m "$model"
# Client
python3 compare.py 19208 Qwen3-0.6B-Q8_0 my-results/round1/jitllm.json
```

**[llama.cpp](https://github.com/ggml-org/llama.cpp/tree/f172be756ae6e12a6aa294ecaeb2a387649ac6f8)** uses a CUDA-enabled build.

```bash
llama-server -m "$model" --host 127.0.0.1 --port 19210 -ngl 99 -c 2048 -np 1 --cache-prompt --no-ui --alias Qwen3-0.6B-Q8_0
# Client
python3 compare.py 19210 Qwen3-0.6B-Q8_0 my-results/round1/llamacpp.json
```

**[Ollama](https://docs.ollama.com/import)** uses its llama.cpp runner. Import the local file once with a Modelfile so quantization stays fixed. Use a fresh models directory.

```bash
export OLLAMA_HOST=127.0.0.1:19211 OLLAMA_CONTEXT_LENGTH=2048 OLLAMA_NUM_PARALLEL=1 OLLAMA_NO_CLOUD=1
export OLLAMA_MODELS="$PWD/.models/ollama"
ollama serve
# Client, while the server is running
export OLLAMA_HOST=127.0.0.1:19211
printf 'FROM %s\nPARAMETER num_ctx 2048\n' "$PWD/.models/unsloth_Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf" > .models/Modelfile
ollama create qwen-jvm -f .models/Modelfile
python3 compare.py 19211 qwen-jvm my-results/round1/ollama.json
```

Repeat with the next round directory and rotated order. Run `python3 summary.py` to check the included files, or `python3 summary.py my-results` to summarize your results. Run only on an idle GPU. The client makes requests to the local port supplied and writes responses to the explicit JSON path.

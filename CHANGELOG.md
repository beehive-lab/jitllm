# Changelog

All notable changes to jitllm (formerly GPULlama3.java) will be documented in this file.

jitllm releases are published as `io.github.beehive-lab:jitllm` and tagged `jitllm-vX.Y.Z`.
Releases up to and including 1.0.0 of 2026-07-28 are GPULlama3.java releases (artifact
`gpu-llama3`), tagged `vX.Y.Z`. Entries keep the names of their time: the
`llama-tornado` and `llamaTornado` launchers are now `jitllm` and `jitllm4j`, and `-Dllama.*`
properties are now `-Djitllm.*`.

## [3.3.0] - 2026-12-21

### Model Support

- Spring AI: auto-configure a jitLLM EmbeddingModel ([#367](https://github.com/beehive-lab/jitllm/pull/367))

### Other Changes

- [port] Run qwen4exp on Metal, and past 2048 tokens on CUDA and Metal ([#322](https://github.com/beehive-lab/jitllm/pull/322))
- Generate the full budget on a Qwen session's first turn ([#358](https://github.com/beehive-lab/jitllm/pull/358))
- Add Muse Glimmer 1.5 30B (muse-glimmer) on CPU, CUDA, HIP and Metal ([#371](https://github.com/beehive-lab/jitllm/pull/371))
- Fix three continuation bugs: CPU batched prefill, continuation budget, prompt form after a cut turn ([#350](https://github.com/beehive-lab/jitllm/pull/350))
- Add Mistral 5 Nano (nemochonk) on CPU and CUDA ([#369](https://github.com/beehive-lab/jitllm/pull/369))
- Depend on TornadoVM release 8.3.1 ([#372](https://github.com/beehive-lab/jitllm/pull/372))
- Support TornadoVM without the native array header ([#370](https://github.com/beehive-lab/jitllm/pull/370))
- CI: run native-image and spring-ai-integration on TornadoVM from Maven Central ([#368](https://github.com/beehive-lab/jitllm/pull/368))

## [3.2.0] - 2026-12-15

### Model Support

- [feat][launcher] jitllm pull, and --model owner/repo[:QUANT] from Hugging Face ([#309](https://github.com/beehive-lab/jitllm/pull/309))
- [hip] Mixed-quant qwen35 models on HIP: IQ4_NL/Q3_K/IQ3_S loading, IQ4_XS/Q5_K kernels ([#320](https://github.com/beehive-lab/jitllm/pull/320))

### Other Changes

- Turn on the verified HIP kernels, FP16 KV cache and graph replay on RDNA4 ([#362](https://github.com/beehive-lab/jitllm/pull/362))
- Keep the packed-integer path off in the lowered Q8_0 parity test ([#361](https://github.com/beehive-lab/jitllm/pull/361))
- Count Kimi-Linear weights once in the batched prefill memory plan ([#359](https://github.com/beehive-lab/jitllm/pull/359))
- Correct the glm5-next batched prefill memory estimate ([#360](https://github.com/beehive-lab/jitllm/pull/360))
- update-spring-ai-integration: bump the docs page and the examples after a release ([#325](https://github.com/beehive-lab/jitllm/pull/325))
- [fix][tokenizer] encode(text, allowedSpecial) dropped every special token ([#307](https://github.com/beehive-lab/jitllm/pull/307))
- Apply Llama 3.1/3.2 long-context RoPE scaling (rope_freqs.weight) ([#295](https://github.com/beehive-lab/jitllm/pull/295))
- [fix][llama] Write the template's date lines in every conversation when the template does ([#308](https://github.com/beehive-lab/jitllm/pull/308))
- [feat][server] OpenAI tool calling: tools, tool_choice, tool_calls (stream and non-stream) ([#333](https://github.com/beehive-lab/jitllm/pull/333))
- [feat][server] OpenAI parity: tools, stop, structured output, sampling, embeddings, metrics ([#303](https://github.com/beehive-lab/jitllm/pull/303))
- [feat][diagnostics] Performance-cliff warnings and JFR events ([#310](https://github.com/beehive-lab/jitllm/pull/310))
- [ci] Post an AI review that starts on the reasoning's last line ([#357](https://github.com/beehive-lab/jitllm/pull/357))
- [feat][api] Stop on stop sequences while generating, and never stream them ([#301](https://github.com/beehive-lab/jitllm/pull/301))
- [feat][server] Reuse the KV cache across chat turns; fix continuing a truncated turn ([#304](https://github.com/beehive-lab/jitllm/pull/304))
- [feat][template] Jinja chat-template renderer; opt-in rendering with the file's own template ([#306](https://github.com/beehive-lab/jitllm/pull/306))
- [feat][server] POST /v1/rerank: yes/no relevance scoring on the decision session ([#305](https://github.com/beehive-lab/jitllm/pull/305))
- Clear Qwen3.5 recurrent state on the device on session reset ([#347](https://github.com/beehive-lab/jitllm/pull/347))
- [hip] Grant device capabilities on HIP on request (-Djitllm.hip.capabilities) ([#290](https://github.com/beehive-lab/jitllm/pull/290))
- [feat][server] Prometheus /metrics endpoint ([#332](https://github.com/beehive-lab/jitllm/pull/332))
- [feat][bench] jitllm bench serve: OpenAI-API load generator with TTFT/TPOT/ITL percentiles ([#340](https://github.com/beehive-lab/jitllm/pull/340))
- [feat][engine] Priority scheduling policy ([#339](https://github.com/beehive-lab/jitllm/pull/339))
- [fix][engine] Release per-request engine state when a request ends ([#337](https://github.com/beehive-lab/jitllm/pull/337))
- [hip] Run gpt-oss on HIP ([#318](https://github.com/beehive-lab/jitllm/pull/318))
- [hip] LFM2 on matrix fragments; Q8_0 decoded inside the fragment GEMM ([#317](https://github.com/beehive-lab/jitllm/pull/317))
- [hip] Phi-3 96-wide heads on fragments; size Phi-3/Mistral/Granite prefill ([#316](https://github.com/beehive-lab/jitllm/pull/316))
- [hip] Gemma 4 prefill on matrix fragments and faster decode on HIP ([#315](https://github.com/beehive-lab/jitllm/pull/315))
- [feat][batch] On-device temperature/top-k/top-p/min-p sampling for continuous batching ([#338](https://github.com/beehive-lab/jitllm/pull/338))
- [hip] Qwen3.5 prefill and decode on HIP ([#314](https://github.com/beehive-lab/jitllm/pull/314))
- [hip] Batched prefill on matrix fragments and hipBLAS ([#313](https://github.com/beehive-lab/jitllm/pull/313))
- [ci] Ask for the FP32 key/value cache on every Mac run ([#356](https://github.com/beehive-lab/jitllm/pull/356))
- [ci] Start the AI review from its label with pull_request ([#354](https://github.com/beehive-lab/jitllm/pull/354))
- [ci] Build only against TornadoVM from Maven Central ([#352](https://github.com/beehive-lab/jitllm/pull/352))
- [ci] Keep Build & Run's Linux jobs off the AI review runner ([#355](https://github.com/beehive-lab/jitllm/pull/355))
- Fix the three unit-test failures on main ([#353](https://github.com/beehive-lab/jitllm/pull/353))
- [ci] Don't run Build & Run on merges to main ([#351](https://github.com/beehive-lab/jitllm/pull/351))
- [ci] Faster pull request CI, nightly accelerator tests and an LLM code review ([#335](https://github.com/beehive-lab/jitllm/pull/335))
- [fix][memory] Say what context fits when a long one runs out of memory ([#349](https://github.com/beehive-lab/jitllm/pull/349))
- Speed up Qwen batched prefill on CUDA ([#343](https://github.com/beehive-lab/jitllm/pull/343))
- Serve the longest context that fits instead of crashing on a long window ([#293](https://github.com/beehive-lab/jitllm/pull/293))
- Plan Gemma 4's memory ([#294](https://github.com/beehive-lab/jitllm/pull/294))
- Skip zero probabilities in host top-p sampling ([#348](https://github.com/beehive-lab/jitllm/pull/348))
- Speed up CUDA decode kernels for Q4_0, Q8_0, K-quants and the delta rule ([#342](https://github.com/beehive-lab/jitllm/pull/342))
- [docs][skills] jitllm-serving skill for the vLLM-parity serving features (#329-#340) ([#341](https://github.com/beehive-lab/jitllm/pull/341))
- [feat][sampler] Structured outputs: pure-Java JSON-schema, regex and choice grammars ([#336](https://github.com/beehive-lab/jitllm/pull/336))
- [hip] HIP graphs, FP16 KV cache and lane attention switches ([#319](https://github.com/beehive-lab/jitllm/pull/319))
- [hip] Faster Q8_0/F16 GEMV and 64-wide-head decode attention on AMD ([#312](https://github.com/beehive-lab/jitllm/pull/312))
- Add GLM-5.3-Flash (glm5next) on the CPU and CUDA ([#242](https://github.com/beehive-lab/jitllm/pull/242))
- Update qwen35 accelerator tests to the current plans and defaults ([#241](https://github.com/beehive-lab/jitllm/pull/241))
- [feat][sampler] LogitsProcessor SPI and full per-request SamplingParams ([#329](https://github.com/beehive-lab/jitllm/pull/329))
- [feat][engine] Automatic prefix caching: hash-chained KV blocks, on by default ([#334](https://github.com/beehive-lab/jitllm/pull/334))
- [feat][engine] Lazy KV block allocation and recompute preemption ([#331](https://github.com/beehive-lab/jitllm/pull/331))
- [refactor][server] Split OpenAIServer into request parsers and endpoint handlers ([#330](https://github.com/beehive-lab/jitllm/pull/330))
- Speed up host softmax for temperature sampling ([#346](https://github.com/beehive-lab/jitllm/pull/346))
- Reuse the KV cache across chat calls ([#345](https://github.com/beehive-lab/jitllm/pull/345))
- Speed up qwen4exp decode and prefill on CUDA ([#311](https://github.com/beehive-lab/jitllm/pull/311))
- Add HIP and a Spring AI badge to the README ([#328](https://github.com/beehive-lab/jitllm/pull/328))
- Depend on TornadoVM release 8.3.0 ([#327](https://github.com/beehive-lab/jitllm/pull/327))
- Add an update-fornax4j-integration skill ([#326](https://github.com/beehive-lab/jitllm/pull/326))
- [feat][inference] Grammar (GBNF) and JSON-schema constrained decoding ([#302](https://github.com/beehive-lab/jitllm/pull/302))
- [feat][sampler] top-k, min-p and repeat/presence/frequency penalties ([#300](https://github.com/beehive-lab/jitllm/pull/300))

## [Unreleased]

### Engine

- `LLMEngine` now drops its per-request bookkeeping (handle, generated-token count, submission
  time) when a request completes, is cancelled, fails or is rejected. Before, every request left
  an entry behind for the life of the engine, an unbounded leak under
  `jitllm serve --continuous-batching`.
- Lazy KV block allocation and recompute preemption in `LLMEngine`'s scheduler, after vLLM v1:
  leases grow as sequences do, and a pool that runs dry preempts the latest-admitted request,
  which re-feeds its prompt and generated tokens on readmission. Greedy output is unchanged
  and no token is emitted twice. Counted in the new `REQUESTS_PREEMPTED` metric. The earlier
  whole-budget reservation stays available as `KvAllocation.WHOLE_BUDGET`.

### Other Changes

- [feat][sampler] LogitsProcessor SPI and full per-request SamplingParams
- [feat][bench] `jitllm bench serve`: an OpenAI-API load generator after `vllm bench serve` (random, fixed and ShareGPT prompts, `--shared-prefix-len`, Poisson `--request-rate`, `--max-concurrency`), reporting throughput, TTFT/TPOT/ITL/E2EL mean, median and percentiles, goodput under `--goodput` SLOs, `/metrics` deltas when the server has them, and JSON with `--save-result`
- [feat][server] Prometheus `GET /metrics` on `jitllm serve`: vLLM's serving metrics under a `jitllm:` prefix (requests running/waiting, KV usage, prefix-cache hits, token counters, request success by finish reason, TTFT/ITL/e2e/queue-time histograms), for the single-session server and `--continuous-batching`; `--no-metrics` turns it off
- [docs][server] `examples/prometheus/`: Prometheus and Grafana for `jitllm serve` in one `docker compose up`, with a provisioned serving dashboard and a stdlib-only load script
- [refactor][server] Split OpenAIServer into request parsers and endpoint handlers

## [3.1.1] - 2026-12-10

### Other Changes

- Spring AI integration: @since 3.1.1 ([#323](https://github.com/beehive-lab/jitllm/pull/323))
- Add a release-jitllm skill ([#192](https://github.com/beehive-lab/jitllm/pull/192))
- Add the Spring AI integration under spring-ai/ ([#321](https://github.com/beehive-lab/jitllm/pull/321))
- [docs] Update the LangChain4j integration skill from the jitllm 3.1.0 upgrade ([#285](https://github.com/beehive-lab/jitllm/pull/285))
- Port Qwen4 (qwen4exp) ([#299](https://github.com/beehive-lab/jitllm/pull/299))
- Build and run jitllm without a TornadoVM SDK: TornadoVM from Maven Central by default ([#297](https://github.com/beehive-lab/jitllm/pull/297))
- JBang: default to CUDA only where it can run, else OpenCL ([#298](https://github.com/beehive-lab/jitllm/pull/298))
- Build native images without shared arenas, and give the real reason the CPU path is scalar ([#292](https://github.com/beehive-lab/jitllm/pull/292))
- Use split-KV lane attention for FP16-cache decode on Metal (Granite, Llama Q8_0/Q4_0, 64-wide heads) ([#291](https://github.com/beehive-lab/jitllm/pull/291))
- Restore attribution for code derived from Llama3.java ([#286](https://github.com/beehive-lab/jitllm/pull/286))
- Accept TornadoVM HIP SDKs in the jitllm and jitllm4j launchers ([#284](https://github.com/beehive-lab/jitllm/pull/284))

## [3.1.0] - 2026-11-25

### Other Changes

- Depend on TornadoVM release 8.2.0 for releases ([#280](https://github.com/beehive-lab/jitllm/pull/280))
- [feat][lfm] Port LFM2.5-24B-A2B (lfm2moe) ([#207](https://github.com/beehive-lab/jitllm/pull/207))
- Add gpt-oss-20b and gpt-oss-120b ([#276](https://github.com/beehive-lab/jitllm/pull/276))
- Add Kimi-Linear-48B-A3B (kimi-linear) ([#275](https://github.com/beehive-lab/jitllm/pull/275))
- Run the JBang script without a TornadoVM SDK; bump it on release ([#282](https://github.com/beehive-lab/jitllm/pull/282))
- Curate the README and add an architecture diagram ([#281](https://github.com/beehive-lab/jitllm/pull/281))
- Relicense under the Apache License 2.0 ([#279](https://github.com/beehive-lab/jitllm/pull/279))
- Dispatch serve and bench from JitllmApp so a native image can run them ([#278](https://github.com/beehive-lab/jitllm/pull/278))
- Add EmbeddingSession: text embeddings from the last-token hidden state on the GPU ([#274](https://github.com/beehive-lab/jitllm/pull/274))
- [fix][metal] Fall back to the JIT kernels on GPUs older than M4 instead of failing in MLX ([#277](https://github.com/beehive-lab/jitllm/pull/277))

## [3.0.0] - 2026-11-12

### Model Support

- Read model weights in place on Apple silicon ([#270](https://github.com/beehive-lab/jitllm/pull/270))
- [feat][metal] Read model weights in place from unified memory on Apple silicon ([#256](https://github.com/beehive-lab/jitllm/pull/256))
- [fix] Load Q5_0, IQ4_XS and mixed files, run Qwen3.5 and Devstral batched on Metal, keep large models' defaults in memory ([#255](https://github.com/beehive-lab/jitllm/pull/255))

### Other Changes

- [refactor] Describe each layer once and take grids from the plan's choice ([#271](https://github.com/beehive-lab/jitllm/pull/271))
- CI: build the native image and compare it with the JVM on each backend ([#268](https://github.com/beehive-lab/jitllm/pull/268))
- Stop refusing loads on predicted device memory ([#269](https://github.com/beehive-lab/jitllm/pull/269))
- Skip unused Qwen3.5 F16 quantization, verify prefill and packed decode, give cuBLAS the chunk's tokens ([#266](https://github.com/beehive-lab/jitllm/pull/266))
- GraalVM native image without tracing, AOT cache recipe, and faster native startup ([#258](https://github.com/beehive-lab/jitllm/pull/258))
- Depend on TornadoVM release 8.1.0 for releases ([#267](https://github.com/beehive-lab/jitllm/pull/267))
- Fall back to scalar dot products for unsupported vector widths ([#249](https://github.com/beehive-lab/jitllm/pull/249))
- [refactor] Choose Qwen3's prefill kernels per operation in backend.tornado.ops ([#252](https://github.com/beehive-lab/jitllm/pull/252))
- [feat] Faster Qwen3 batched prefill on Metal and CUDA: FP16 weight tiles, flash attention, staged GEMM ([#253](https://github.com/beehive-lab/jitllm/pull/253))
- [feat] Run the new prefill kernels in every family and quantized type ([#254](https://github.com/beehive-lab/jitllm/pull/254))
- [cleanup] Remove leftovers of the native-library code ([#257](https://github.com/beehive-lab/jitllm/pull/257))
- [refactor] Choose the Llama family's prefill kernels per operation ([#259](https://github.com/beehive-lab/jitllm/pull/259))
- [perf] Run Qwen3.5's K-quant prefill projections on the tensor cores ([#260](https://github.com/beehive-lab/jitllm/pull/260))
- [perf] Run Qwen3.5's F16 prefill projections on the tensor cores ([#261](https://github.com/beehive-lab/jitllm/pull/261))
- [refactor] Choose the remaining prefill projections and the attention per operation ([#262](https://github.com/beehive-lab/jitllm/pull/262))
- [refactor] Decide native libraries in one place ([#263](https://github.com/beehive-lab/jitllm/pull/263))
- [perf] Refill Qwen3 F16's contiguous cuBLAS copies per chunk where they do not fit ([#264](https://github.com/beehive-lab/jitllm/pull/264))
- Merge stacked PRs 245-248 ([#251](https://github.com/beehive-lab/jitllm/pull/251))
- [refactor] Delete the load-time Q8_0 conversion ([#248](https://github.com/beehive-lab/jitllm/pull/248))
- [refactor] Keep GGUF weights in their own format on the GPU ([#247](https://github.com/beehive-lab/jitllm/pull/247))
- [refactor] Memory check from metadata, and weight prepacking decided per plan ([#246](https://github.com/beehive-lab/jitllm/pull/246))
- [cleanup] backend.tornado: dead code, one admission entry point, one release path ([#245](https://github.com/beehive-lab/jitllm/pull/245))
- [fix] Release a plan whose start fails, and drop device defaults that admission refuses ([#244](https://github.com/beehive-lab/jitllm/pull/244))
- Depend on TornadoVM release 8.0.0 for releases ([#243](https://github.com/beehive-lab/jitllm/pull/243))
- Merge concurrent perf history appends instead of failing the push ([#240](https://github.com/beehive-lab/jitllm/pull/240))
- Native libraries on Blackwell GPUs, CUDA graphs by default, accurate native-library reporting ([#232](https://github.com/beehive-lab/jitllm/pull/232))
- Let the backend-selection unit tests run where a GPU resolves ([#239](https://github.com/beehive-lab/jitllm/pull/239))
- Bring the README, changelog and user docs in line with jitllm 2.0.0 ([#237](https://github.com/beehive-lab/jitllm/pull/237))
- Bring the architecture docs in line with the current code ([#238](https://github.com/beehive-lab/jitllm/pull/238))
- Update the Claude Code agents and skills for jitllm 2.0.0 ([#236](https://github.com/beehive-lab/jitllm/pull/236))
- Run jitllm 2.0.0 out of the box on a Mac: JBang pin, Metal by default, async MLX ([#235](https://github.com/beehive-lab/jitllm/pull/235))
- Fix the broken DeepWiki badge in the README ([#234](https://github.com/beehive-lab/jitllm/pull/234))
- Drop Phi-3 from the standalone inference CI ([#233](https://github.com/beehive-lab/jitllm/pull/233))

## [2.0.0] - 2026-10-19

### Breaking changes

- **GPU runs use the fast paths by default**: batched prefill (512 tokens per step) and the vendor native libraries (cuBLAS/cuDNN on CUDA tensor-core devices, MLX on Apple silicon) are on wherever the model supports them ([#219](https://github.com/beehive-lab/jitllm/pull/219)).
- **FP16 key/value cache by default**, now also for Gemma 4 F16/BF16, Devstral and Qwen2-MoE; `--fp32-kv-cache` keeps FP32 ([#205](https://github.com/beehive-lab/jitllm/pull/205)).
- **Llama Q4_0 stays Q4_0** (with its Q4_1 tensors) instead of being converted to Q8_0, so its outputs differ from 1.x ([#205](https://github.com/beehive-lab/jitllm/pull/205)).
- **Sampling defaults**: an unset temperature and top-p use the request defaults (0.1 / 0.95) rather than each model family's own ([#194](https://github.com/beehive-lab/jitllm/pull/194)).
- **Qwen3.8 reasons longer by default** with thinking on, as under llama.cpp and Ollama; `ReasoningEffort.MEDIUM` or `LOW` restores shorter answers ([#196](https://github.com/beehive-lab/jitllm/pull/196)).
- **TornadoVM 7.3.1** (from 7.0.1) is the release dependency, and development builds compile against the SDK at `TORNADOVM_HOME` ([#199](https://github.com/beehive-lab/jitllm/pull/199), [#216](https://github.com/beehive-lab/jitllm/pull/216)).
- **Quarkus**: the LangChain4j extension is renamed from `gpu-llama3` to JitLLM (`jitllm.version`), and the PTX backend references are gone ([#193](https://github.com/beehive-lab/jitllm/pull/193)).

### Other Changes

- Build against a TornadoVM SDK reached through a symlink (SDKMAN) ([#226](https://github.com/beehive-lab/jitllm/pull/226))
- chore: add pre-commit Black and Spotless checks ([#202](https://github.com/beehive-lab/jitllm/pull/202))
- Run Qwen3.5 Q8_0 batched prefill projections on SIMD-group GEMMs on Metal ([#224](https://github.com/beehive-lab/jitllm/pull/224))
- Turn on batched prefill and native libraries by default on GPU ([#219](https://github.com/beehive-lab/jitllm/pull/219))
- Split Qwen3.5 decode attention across positions on Metal ([#223](https://github.com/beehive-lab/jitllm/pull/223))
- Run Devstral decode on packed integer projections and split-KV attention ([#222](https://github.com/beehive-lab/jitllm/pull/222))
- Run Qwen3 FP16 prefill chunks after the first on tensor-core attention under cuDNN ([#221](https://github.com/beehive-lab/jitllm/pull/221))
- Fix Qwen3.5 packed Q4_0 prefill below the FP16 pair's output width ([#220](https://github.com/beehive-lab/jitllm/pull/220))
- Keep MLX batched-prefill projections inside FP16 range ([#217](https://github.com/beehive-lab/jitllm/pull/217))
- Run Metal batched prefill on MLX under native libraries ([#206](https://github.com/beehive-lab/jitllm/pull/206))
- Depend on TornadoVM release 7.3.1 for releases ([#216](https://github.com/beehive-lab/jitllm/pull/216))
- Report token usage on streamed replies when the client asks for it ([#197](https://github.com/beehive-lab/jitllm/pull/197))
- Parse a GGUF file's metadata once per load ([#209](https://github.com/beehive-lab/jitllm/pull/209))
- Read GGUF metadata through a buffer ([#208](https://github.com/beehive-lab/jitllm/pull/208))
- Build the Qwen 3 merge table in one loop ([#210](https://github.com/beehive-lab/jitllm/pull/210))
- Batched prefill for every family, faster prefill and decode, multi-GPU ([#205](https://github.com/beehive-lab/jitllm/pull/205))
- [build] Build against the TornadoVM SDK at TORNADOVM_HOME ([#199](https://github.com/beehive-lab/jitllm/pull/199))
- Depend on TornadoVM release 7.1.0 for releases ([#198](https://github.com/beehive-lab/jitllm/pull/198))
- Follow the Quarkus extension's rename to JitLLM, and drop PTX backend references ([#193](https://github.com/beehive-lab/jitllm/pull/193))
- Render Qwen3.8's reasoning effort, and let callers choose it ([#196](https://github.com/beehive-lab/jitllm/pull/196))
- Split text before mapping it to bytes in the byte-level BPE tokenizers ([#195](https://github.com/beehive-lab/jitllm/pull/195))
- Restore the JBang entry point; fix NaN temperature in the CLI ([#194](https://github.com/beehive-lab/jitllm/pull/194))

## [1.0.2] - 2026-09-27

### Model Support

- Tool calling for Gemma 4 and Granite, per-template tool rendering for all families, and ModelInfo.capabilities() ([#181](https://github.com/beehive-lab/jitllm/pull/181))

### Other Changes

- Add DecisionSession and a Jev-compatible POST /v1/systemone (System One scoring) ([#190](https://github.com/beehive-lab/jitllm/pull/190))
- Write the Llama templates' two newlines after <|end_header_id|> ([#189](https://github.com/beehive-lab/jitllm/pull/189))
- Run Gemma 4 and Qwen3.8 on OpenCL with FP16 and FP32 key/value caches ([#186](https://github.com/beehive-lab/jitllm/pull/186))

## [1.0.1] - 2026-09-25

### Bug Fixes

- Release the KV lease when a session fails to build ([#183](https://github.com/beehive-lab/jitllm/pull/183))

### Other Changes

- Expect Mistral-7B F16 to pass in standalone inference again ([#184](https://github.com/beehive-lab/jitllm/pull/184))
- Publish a thin library jar; TornadoVM comes from the SDK (fixes #176) ([#180](https://github.com/beehive-lab/jitllm/pull/180))
- Cancel a generation early with a CancellationToken ([#175](https://github.com/beehive-lab/jitllm/pull/175))

## [1.0.0] - 2026-09-25

### Features

- Auto-detect TornadoVM backend in llama-tornado / llamaTornado ([#137](https://github.com/beehive-lab/jitllm/pull/137))
- Add TornadoVM CUDA backend support and tensor-core (MMA) accelerated batch prefill (FP16 & Q8_0, Llama & Qwen3) ([#127](https://github.com/beehive-lab/jitllm/pull/127))

### Model Support

- [feat] OpenAI compatible server to serve model context, validate requests, log per request ([#166](https://github.com/beehive-lab/jitllm/pull/166))
- Add support for Qwen3.8 27B model CPU + GPU ([#150](https://github.com/beehive-lab/jitllm/pull/150))
- Gemma 4 model support (CPU + GPU/TornadoVM, BF16 and Q8_0) ([#120](https://github.com/beehive-lab/jitllm/pull/120))

### Bug Fixes

- Ci/metal migration ([#142](https://github.com/beehive-lab/jitllm/pull/142))

### Other Changes

- Fix prepare-release: sdkman-init.sh fails under set -u ([#173](https://github.com/beehive-lab/jitllm/pull/173))
- [gemma4] Prefill and decode: correctness gates, FP16 KV, tensor-core attention, warp decode, native cuBLAS prefill ([#171](https://github.com/beehive-lab/jitllm/pull/171))
- Depend on TornadoVM release 7.0.1 for releases ([#172](https://github.com/beehive-lab/jitllm/pull/172))
- Rename jllm to jitllm ([#170](https://github.com/beehive-lab/jitllm/pull/170))
- Pre-release fixes, CLI options cleanup, FP16 KV default, TaskGraph chain log ([#169](https://github.com/beehive-lab/jitllm/pull/169))
- Qwen3 FP16 on CUDA: native batched prefill and a faster decode path, both selected automatically ([#165](https://github.com/beehive-lab/jitllm/pull/165))
- [feat] Improve verbosity for configurations and times. ([#168](https://github.com/beehive-lab/jitllm/pull/168))
- [qwen3-8][opt][prefill] Qwen3.8 batched prefill optimization ([#163](https://github.com/beehive-lab/jitllm/pull/163))
- Gemma 4 on CUDA ([#164](https://github.com/beehive-lab/jitllm/pull/164))
- Rename GPULlama3.java to jllm ([#152](https://github.com/beehive-lab/jitllm/pull/152))
- Bump TornadoVM to 6.1.0 ([#151](https://github.com/beehive-lab/jitllm/pull/151))
- Refactor/framework abstractions ([#149](https://github.com/beehive-lab/jitllm/pull/149))
- FP16 KV cache with packed half2 split-KV attention ([#138](https://github.com/beehive-lab/jitllm/pull/138))
- Static batched decode (LLaMA + Qwen3): B independent sequences per step, up to 41x aggregate throughput ([#129](https://github.com/beehive-lab/jitllm/pull/129))
- Add Qwen2-MoE batch prefill and single-token decode ([#147](https://github.com/beehive-lab/jitllm/pull/147))
- Optimize routed-expert kernel launches and clean up code ([#145](https://github.com/beehive-lab/jitllm/pull/145))
- Add Qwen1.5-MoE Q8_0 CPU and single-token TornadoVM GPU inference ([#144](https://github.com/beehive-lab/jitllm/pull/144))
- docs(arch): ARCH-01..15 — review issues on the architecture baseline ([#140](https://github.com/beehive-lab/jitllm/pull/140))
- Release 1.0.0 ([#139](https://github.com/beehive-lab/jitllm/pull/139))
- Fix IllegalArgumentException (negative ArrayList capacity) on prompts longer than max-tokens ([#128](https://github.com/beehive-lab/jitllm/pull/128))
- On-device greedy sampling (-Dllama.deviceSample, now -Djitllm.deviceSample): GPU argmax, keep logits device-side (~500x less D2H) ([#134](https://github.com/beehive-lab/jitllm/pull/134))
- Fix Qwen3 FP16 garbage on CUDA backend: cross-workgroup race in RMS-norm reduction ([#132](https://github.com/beehive-lab/jitllm/pull/132))
- Docs: modernize README — position as JVM-native LLM inference & serving engine ([#136](https://github.com/beehive-lab/jitllm/pull/136))
- Add llama-bench-style benchmark: llama-tornado --bench (pp/tg/pg matrix, avg±stddev t/s, md/csv/json) ([#133](https://github.com/beehive-lab/jitllm/pull/133))
- OpenAI-compatible server (llama-tornado --server): /v1/chat/completions + /v1/completions, streaming, zero-dep ([#135](https://github.com/beehive-lab/jitllm/pull/135))

## [1.0.0] - 2026-07-28 (GPULlama3.java, `gpu-llama3`)

### Features

- Auto-detect TornadoVM backend in llama-tornado / llamaTornado ([#137](https://github.com/beehive-lab/GPULlama3.java/pull/137))
- Add TornadoVM CUDA backend support and tensor-core (MMA) accelerated batch prefill (FP16 & Q8_0, Llama & Qwen3) ([#127](https://github.com/beehive-lab/GPULlama3.java/pull/127))
- Add prefill-decode and batch-prefill-decode for Qwen3 (FP16 and Q8_0) ([#122](https://github.com/beehive-lab/GPULlama3.java/pull/122))
- Refactor GPU backend planner ([#117](https://github.com/beehive-lab/GPULlama3.java/pull/117))
- Several fixes and improvements for CI ([#115](https://github.com/beehive-lab/GPULlama3.java/pull/115))
- Ci/metrics history ([#114](https://github.com/beehive-lab/GPULlama3.java/pull/114))
- Improve collection of performance/throughput metrics ([#113](https://github.com/beehive-lab/GPULlama3.java/pull/113))
- Update TornadoVM dependency for jdk21 and fixed suffix regarding future releases ([#111](https://github.com/beehive-lab/GPULlama3.java/pull/111))
- Add Prefill–Decode Separation with Batched Prompt Ingestion and Logits Skipping  ([#102](https://github.com/beehive-lab/GPULlama3.java/pull/102))

### Other Changes

- Fix IllegalArgumentException (negative ArrayList capacity) on prompts longer than max-tokens ([#128](https://github.com/beehive-lab/GPULlama3.java/pull/128))
- On-device greedy sampling (-Dllama.deviceSample): GPU argmax, keep logits device-side (~500x less D2H) ([#134](https://github.com/beehive-lab/GPULlama3.java/pull/134))
- Fix Qwen3 FP16 garbage on CUDA backend: cross-workgroup race in RMS-norm reduction ([#132](https://github.com/beehive-lab/GPULlama3.java/pull/132))
- Docs: modernize README — position as JVM-native LLM inference & serving engine ([#136](https://github.com/beehive-lab/GPULlama3.java/pull/136))
- Add llama-bench-style benchmark: llama-tornado --bench (pp/tg/pg matrix, avg±stddev t/s, md/csv/json) ([#133](https://github.com/beehive-lab/GPULlama3.java/pull/133))
- OpenAI-compatible server (llama-tornado --server): /v1/chat/completions + /v1/completions, streaming, zero-dep ([#135](https://github.com/beehive-lab/GPULlama3.java/pull/135))
- Release 0.5.0 ([#125](https://github.com/beehive-lab/GPULlama3.java/pull/125))
- Qwen3 decode: split-KV attention + backend-aware warp GEMV (FP16 & Q8_0) ([#123](https://github.com/beehive-lab/GPULlama3.java/pull/123))
- Introduce tool calling support ([#116](https://github.com/beehive-lab/GPULlama3.java/pull/116))
- Cleanup of presentation materials ([#121](https://github.com/beehive-lab/GPULlama3.java/pull/121))
- Add Q4_K/Q5_K/Q6_K GPU support via Q8_0 dequantization ([#108](https://github.com/beehive-lab/GPULlama3.java/pull/108))
- llama-tornado script curation ([#112](https://github.com/beehive-lab/GPULlama3.java/pull/112))
- Add Apple Metal backend support ([#103](https://github.com/beehive-lab/GPULlama3.java/pull/103))
- Add DevoxxGreece presentation material ([#109](https://github.com/beehive-lab/GPULlama3.java/pull/109))
-   Devstral 2 support (Mistral 3 architecture, Tekken tokenizer, YaRN … ([#107](https://github.com/beehive-lab/GPULlama3.java/pull/107))
-   Add llamaTornado Java 25 single-file launcher with Metal backend support   ([#105](https://github.com/beehive-lab/GPULlama3.java/pull/105))
- [refactor] Simplify and unify the TornadoVM layer planner infrastructure ([#101](https://github.com/beehive-lab/GPULlama3.java/pull/101))
- AddCI Actions for Quarkus-LangChain4j integration ([#89](https://github.com/beehive-lab/GPULlama3.java/pull/89))
- Simplify and generalize TornadoVM version across JDK profiles in pom.xml ([#99](https://github.com/beehive-lab/GPULlama3.java/pull/99))

## [0.4.0] - 2026-02-25

### Other Changes

-   Add JDK 25 support with TornadoVM JDK25 and dual-JDK build profiles ([#97](https://github.com/beehive-lab/GPULlama3.java/pull/97))

## [0.3.3] - 2025-12-19

<!-- TODO: Add changes manually -->

## [0.3.2] - 2025-12-18

### Model Support

- [models] Support for IBM Granite Models 3.2, 3.3 & 4.0 with FP16 and Q8 ([#92](https://github.com/beehive-lab/GPULlama3.java/pull/92))

### Other Changes

- [docs] Update docs to use SDKMAN! and point to TornadoVM 2.2.0 ([#93](https://github.com/beehive-lab/GPULlama3.java/pull/93))
- Add JBang catalog and local usage examples to README.md ([#91](https://github.com/beehive-lab/GPULlama3.java/pull/91))
- Add `jbang` script and configuration to make easy to run ([#90](https://github.com/beehive-lab/GPULlama3.java/pull/90))

## [0.3.1] - 2025-12-11

### Model Support

- Add compatibility method for langchain4j and quarkus in ModelLoader ([#87](https://github.com/beehive-lab/GPULlama3.java/pull/87))

## [0.3.0] - 2025-12-11

### Model Support

- [refactor] Generalize the design of `tornadovm` package to support multiple new models and types for GPU exec  ([#62](https://github.com/beehive-lab/GPULlama3.java/pull/62))
- Refactor/cleanup model loaders ([#58](https://github.com/beehive-lab/GPULlama3.java/pull/58))
- Add Support for Q8_0 Models ([#59](https://github.com/beehive-lab/GPULlama3.java/pull/59))

### Bug Fixes

- [fix] Normalization compute step for non-nvidia hardware ([#84](https://github.com/beehive-lab/GPULlama3.java/pull/84))

### Other Changes

- Update README to enhance TornadoVM performance section and clarify GP… ([#85](https://github.com/beehive-lab/GPULlama3.java/pull/85))
- Simplify installation by replacing TornadoVM submodule with pre-built SDK ([#82](https://github.com/beehive-lab/GPULlama3.java/pull/82))
- [FP16] Improved performance by fusing dequantize with compute  in kernels: 20-30% Inference Speedup ([#78](https://github.com/beehive-lab/GPULlama3.java/pull/78))
- [cicd] Prevent workflows from running on forks ([#83](https://github.com/beehive-lab/GPULlama3.java/pull/83))
- [CI][packaging] Automate process of deploying a new release with Github actions ([#81](https://github.com/beehive-lab/GPULlama3.java/pull/81))
- [Opt] Manipulation of Q8_0 tensors with Tornado `ByteArray`s ([#79](https://github.com/beehive-lab/GPULlama3.java/pull/79))
- Optimization in Q8_0 loading ([#74](https://github.com/beehive-lab/GPULlama3.java/pull/74))
- [opt] GGUF Load Optimization for tensors in TornadoVM layout ([#71](https://github.com/beehive-lab/GPULlama3.java/pull/71))
- Add `SchedulerType` support to all TornadoVM layer planners and layer… ([#66](https://github.com/beehive-lab/GPULlama3.java/pull/66))
- Weight Abstractions ([#65](https://github.com/beehive-lab/GPULlama3.java/pull/65))
- Bug fixes in sizes and names of GridScheduler ([#64](https://github.com/beehive-lab/GPULlama3.java/pull/64))
- Add Maven wrapper support ([#56](https://github.com/beehive-lab/GPULlama3.java/pull/56))
- Add changes used in Devoxx Demo ([#54](https://github.com/beehive-lab/GPULlama3.java/pull/54))


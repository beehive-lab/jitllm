# jitLLM: LLM inference & serving for the JVM, on any GPU

[![build JDK21](https://github.com/beehive-lab/jitllm/actions/workflows/build-and-run.yml/badge.svg)](https://github.com/beehive-lab/jitllm/actions/workflows/build-and-run.yml)
[![Maven Central](https://img.shields.io/maven-central/v/io.github.beehive-lab/jitllm?&logo=apache-maven&color=blue)](https://central.sonatype.com/artifact/io.github.beehive-lab/jitllm)
![Java 21](https://img.shields.io/badge/java-21-blue?logo=openjdk)
![Java 25](https://img.shields.io/badge/java-25-yellow?logo=openjdk)
[![LangChain4j](https://img.shields.io/badge/LangChain4j-1.7.1+-purple?&logo=link&logoColor=white)](https://docs.langchain4j.dev/integrations/language-models/jitllm)
[![Spring AI](https://img.shields.io/badge/Spring%20AI-2.1.0+-6DB33F?logo=spring&logoColor=white)](spring-ai/README.md)
![NVIDIA](https://img.shields.io/badge/CUDA-supported-76B900?logo=nvidia)
![OpenCL](https://img.shields.io/badge/OpenCL-supported-blue?logo=khronos)
![AMD](https://img.shields.io/badge/HIP-AMD%20ROCm-ED1C24?logo=amd)
![Apple](https://img.shields.io/badge/Metal-Apple%20Silicon-black?logo=apple)
[![Ask DeepWiki](https://img.shields.io/badge/Ask-DeepWiki-blue)](https://deepwiki.com/beehive-lab/jitllm)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

-----------

<table style="border: none;">
<tr style="border: none;">
<td style="width: 40%; vertical-align: middle; border: none;">
<img src="docs/ll.gif" >
</td>
<td style="vertical-align: middle; padding-left: 20px; border: none;">

### Think vLLM — but pure Java, and it runs on **any** GPU.

**jitLLM** is a JVM-native LLM inference and serving engine. You write and ship plain Java; [**TornadoVM**](https://github.com/beehive-lab/TornadoVM) JIT-compiles the hot transformer kernels to **CUDA, OpenCL, HIP, or Apple Metal** at runtime — no JNI glue, no second toolchain, no native rebuild per GPU.

One `.jar` runs the same model on **NVIDIA, Intel, AMD, and Apple Silicon**.

Serve it behind an **OpenAI-compatible API**, embed it in **LangChain4j**, **Quarkus** or **Spring AI**, or run it from the CLI in one line.

</td>
</tr>
</table>


-----------

## Why jitLLM

- 🚀 **High performance.** Prompt processing on par with llama.cpp, from 1B models on a laptop GPU to 70B models split across several: tensor-core and SIMD-group kernels, CUDA graphs, and weights kept in their quantized form on the device.
- 🟦 **Pure Java, all the way down.** Transformer kernels are written in Java and accelerated by TornadoVM — no CUDA C, no hand-written JNI. Debug and build with the toolchain you already have.
- 🌍 **Write once, run on any GPU.** NVIDIA (CUDA), AMD (HIP, with a TornadoVM SDK built with it), Intel & AMD (OpenCL), Apple Silicon (Metal). Backend is auto-detected (Metal on macOS, CUDA where NVIDIA's driver and CUDA toolkit are installed, otherwise OpenCL) — switch with a flag, not a rebuild.
- 🔌 **Drop-in for the Java AI stack.** Official [LangChain4j](https://docs.langchain4j.dev/integrations/language-models/jitllm) model provider and [Quarkus LangChain4j](https://docs.quarkiverse.io/quarkus-langchain4j/dev/jitllm-chat-model.html) inference engine, and a [Spring AI](spring-ai/README.md) chat model with a Spring Boot starter.
- ⚡ **Built to serve.** OpenAI-compatible HTTP server (`jitllm serve`) with streaming, batched prefill on tensor cores (CUDA) and SIMD-group matrices (Metal), CUDA graphs, and models split across several GPUs.
- 🧩 **Vendor libraries where they pay off.** cuBLAS and cuDNN on NVIDIA and MLX on Apple silicon run as TornadoVM library tasks inside the same execution plan, and NCCL moves data between GPUs; without them jitllm uses its own kernels.
- 📦 **Many models, one runtime.** Qwen 3 to 3.8 (dense and MoE), Gemma 4, GLM-4.7 / 5.3-Flash, Kimi Linear, LFM2 / LFM2.5, Devstral, Granite, Llama 3, Mistral, Phi-3, DeepSeek-R1-Distill and more, from F16 down to 4-bit GGUF. See [Models](#models).

-----------

## Quickstart

Every option needs a GGUF model ([Models](#models)) and a GPU with its vendor driver installed.

**Need a model and a working app?** Try [five local examples](examples/local-ai) with JDK 25. From a checkout, the first command below downloads a pinned 610 MiB Qwen3 GGUF, verifies the checksum and runs Spring AI on your GPU. Reuse the same file for LangChain4j, Quarkus, the Java API and OpenAI-compatible serving.

```bash
examples/local-ai/run spring "Which city is the capital of France?"
examples/local-ai/run documents
```

[Watch the Spring AI example](docs/local-ai/spring.mp4) · [Compare latency and GPU memory with llama.cpp and Ollama](examples/local-ai/BENCHMARK.md)

### 1. JBang

One command with [JBang](https://www.jbang.dev/): it fetches jitllm and TornadoVM from Maven Central. Needs
JDK 22 or newer; no TornadoVM SDK.

```bash
jbang jitllm@beehive-lab -m model.gguf -p "Explain GPU acceleration in one sentence."
jbang app install jitllm@beehive-lab && jitllm -m model.gguf -p "Hello!"   # as a command
```

It runs on CUDA, or Metal on Apple silicon; `--opencl` (or `--cuda`, `--metal`) picks another backend. HIP needs a TornadoVM SDK (see [Source build](#3-source-build)).

### 2. Maven Central only

No TornadoVM SDK: jitllm, TornadoVM's runtime and the driver for your GPU are ordinary jars.

```xml
<dependency>
    <groupId>io.github.beehive-lab</groupId>
    <artifactId>jitllm</artifactId>
    <version>3.2.0-jdk22plus</version>
</dependency>
<dependency>
    <groupId>io.github.beehive-lab</groupId>
    <artifactId>tornado-runtime</artifactId>
    <version>8.3.0-jdk22plus</version>
</dependency>
<dependency>
    <groupId>io.github.beehive-lab</groupId>
    <artifactId>tornado-drivers-cuda</artifactId>   <!-- or tornado-drivers-metal, tornado-drivers-opencl -->
    <version>8.3.0-jdk22plus</version>
</dependency>
```

Call the [Java API](#java), or run the CLI from those jars (`mvn dependency:copy-dependencies -DoutputDirectory=lib`
collects them):

```bash
java --enable-native-access=ALL-UNNAMED --add-modules jdk.incubator.vector -cp "lib/*" \
  org.beehive.jitllm.JitllmApp --gpu -m model.gguf -p "Explain GPU acceleration in one sentence."
```

On JDK 21 use the `-jdk21` versions and add `--enable-preview`. Add `tornado-cublas` and
`tornado-cudnn` (NVIDIA) or `tornado-mlx` (Apple silicon) for the native-library prefill.

### 3. Source build

The `jitllm` launcher, from a clone. `./mvnw package` fetches TornadoVM from Maven Central too; no
TornadoVM SDK and no `TORNADOVM_HOME`. Needs JDK 21 or newer.

```bash
git clone https://github.com/beehive-lab/jitllm.git && cd jitllm
./mvnw clean package -DskipTests
./jitllm run --gpu -m model.gguf --prompt "Explain GPU acceleration in one sentence."
```

[Building from source](#building-from-source) has the details, and when a TornadoVM SDK is still the
way to go.

## Architecture

<p align="center">
  <img alt="jitllm's layers: integrations; the public API, generation, serving engine and tokenizers; GGUF loading and model families; the backend-neutral inference program; the TornadoVM backend that lowers, builds, compiles and replays each program, with kernels, native libraries, multi-GPU and a CPU backend; TornadoVM; the hardware" src="docs/images/architecture.svg" width="900">
</p>

A GGUF file is recognised by the model family that claims it and loaded into an immutable model shared
by any number of sessions. Each family describes its forward pass as a backend-neutral program. The
TornadoVM backend lowers that program once into task graphs, compiles them (and, on CUDA, captures
them as CUDA graphs), then replays them for every prompt chunk and every token, moving only small
control values. Prefill runs in batches on tensor-core or SIMD-group kernels, or on cuBLAS, cuDNN and
MLX where they are installed; decode runs one token at a time. [docs/architecture](docs/architecture/README.md)
covers the layers, execution, memory and how to add a model family.

## Models

Ready-to-run GGUF files: **[beehive-lab on Hugging Face](https://huggingface.co/beehive-lab)**. Files from
other publishers (unsloth, bartowski, the model vendors) work too.

| Model | Sizes | Quantizations | Tools |
|---|---|---|---|
| GLM-5.3-Flash ¹ |  | Q8_0 (Q4_0 experts) | no |
| Qwen 3.8 | 27B | Q8_0, Q4_0 | yes |
| Qwen 3.6 MoE | 35B-A3B | Q8_0 | yes |
| Gemma 4 | E2B, 31B | BF16, Q8_0, Q4_0, Q4_K_M | yes |
| LFM2.5 MoE ² | 24B-A2B | Q8_0, Q4_K (UD-Q4_K_XL) | yes |
| Qwen 3.5 | 0.8B, 4B | F16, Q8_0, Q4_0, Q4_K_M | yes |
| GLM-4.7-Flash | 30B-A3B | Q8_0 | no |
| Devstral Small 2 | 24B (2512) | Q8_0, Q4_K_M | no |

<details>
<summary>Older models (13 more)</summary>

| Model | Sizes | Quantizations | Tools |
|---|---|---|---|
| Kimi Linear ¹ | 48B-A3B | Q8_0 (Q4_0 experts) | no |
| LFM2 MoE ² | 8B-A1B | Q8_0, Q4_K (UD-Q4_K_XL) | yes |
| Granite 4.0 | 1B | F16, Q8_0 | yes |
| Qwen 3 | 0.6B, 1.7B, 4B, 8B | F16, Q8_0, Q6_K, Q5_K, Q4_K, Q4_1, Q4_0 | yes |
| Granite 3.2 | 2B | F16, Q8_0, Q4_K_M | yes |
| DeepSeek-R1-Distill-Qwen | 1.5B, 7B | F16, Q8_0 | no |
| Llama 3.3 | 70B | Q4_0 | yes |
| Llama 3.2 | 1B, 3B | F16, Q8_0, Q6_K, Q5_K_M, Q4_K, Q4_1, Q4_0 | yes |
| Qwen 2.5 | 0.5B, 1.5B | F16, Q8_0, Q4_K_M | yes |
| Llama 3.1 | 8B | F16, Q8_0 | yes |
| Mistral v0.3 | 7B | F16, Q8_0, Q4_K_M | no |
| Phi-3 | mini-4k | F16, Q8_0, Q4_K_M | no |
| Qwen 1.5 MoE | A2.7B | Q8_0, Q6_K, Q4_0 | no |

</details>

Sizes and quantizations are the files the tests and CI run; other sizes and GGUF
types of a family load too, and a type its kernels do not read is converted to Q8_0 at load.
Instruct or chat variants throughout.\
¹ CPU and CUDA only; Q8_0 projections. GLM-5.3-Flash runs split across several GPUs.\
² One GPU; batched prefill on CUDA and Metal.

Per-backend support and multi-GPU splits: [models-and-backends.md](docs/architecture/models-and-backends.md),
[multi-gpu.md](docs/architecture/multi-gpu.md).

## Using it

### CLI

```bash
./jitllm run   -m model.gguf --gpu --prompt "Explain SIMD."     # one response
./jitllm chat  -m model.gguf --gpu                              # terminal conversation
./jitllm serve -m model.gguf --gpu --port 8080                  # OpenAI-compatible API on 127.0.0.1
./jitllm bench -m model.gguf --gpu --pp 512 --tg 128            # llama-bench-style pp/tg table
./jitllm bench serve --base-url http://127.0.0.1:8080 \
    --num-prompts 32 --max-concurrency 4                        # load-test a running server
./jitllm pull  unsloth/Qwen3-0.6B-GGUF:Q8_0                     # download from Hugging Face, print the path
```

`-m` also takes a Hugging Face reference, `owner/repo[@revision][/file.gguf][:QUANT]`
(`-m unsloth/Qwen3-0.6B-GGUF:Q8_0`): the file goes into the shared Hugging Face cache (`HF_HUB_CACHE`,
default `~/.cache/huggingface/hub`), is checked against the SHA-256 the Hub publishes, resumes if
interrupted, and is reused from there; `HF_HUB_OFFLINE=1` or `pull --offline` uses the cache only and
`HF_TOKEN` opens gated repositories. A reference that matches several files lists them instead of picking one.

The backend is picked for the machine: Metal on macOS, CUDA where NVIDIA's driver library (`libcuda`) and
the CUDA toolkit's NVRTC (which compiles TornadoVM's CUDA kernels) are installed, otherwise OpenCL; `-v`
says which and why. `--cuda`, `--opencl` or `--metal` picks one explicitly. HIP (AMD GPUs) needs a
TornadoVM SDK built with it (`--hip --tornadovm-sdk`, see [Building from source](#building-from-source)):
TornadoVM compiles its kernels with hipRTC, so `ROCM_PATH` must name a ROCm 7 install. On RDNA4 GPUs
(gfx12, such as the Radeon AI PRO R9700) the tensor-core, packed-integer and shuffle kernels, the FP16 KV
cache and HIP graph replay are on by default; `-Djitllm.hip.capabilities=a,b,...` replaces the kernel set
(empty for none), `--fp32-kv-cache` keeps an FP32 cache and `--no-cuda-graphs` turns graph replay off. On
other AMD GPUs the scalar kernels run and the KV cache is FP32 (`--fp32-kv-cache`), as on OpenCL on a
non-NVIDIA GPU. `-v` prints the run configuration, memory plan and startup timings. `./jitllm COMMAND --help` lists every option.

The HIP options, set as JVM properties (for example `JAVA_TOOL_OPTIONS="-Djitllm.hip.fp16KeyValue=false"`):

| Option | On RDNA4 | Elsewhere | What it does |
|---|---|---|---|
| `-Djitllm.hip.capabilities=a,b,...` | all seven below | none | The kernel families the GPU runs; replaces the default set, empty for none. |
| &nbsp;&nbsp;`tensor-core-mma` | on | off | FP16 matrix-core (WMMA) kernels for batched prefill. |
| &nbsp;&nbsp;`packed-integer-dot` | on | off | Q8 activations with packed 4×int8 dot products for quantized weights. |
| &nbsp;&nbsp;`warp-shuffle` | on | off | Warp-shuffle reductions in GEMV, attention and the Qwen3.5 delta-rule scan. |
| &nbsp;&nbsp;`subgroup-shuffle-32` | on | off | The fused Q/K/V projection reduced with a 32-lane butterfly. |
| &nbsp;&nbsp;`packed-half2-math` | on | on | Paired FP16 multiplies in the FP16 kernels. |
| &nbsp;&nbsp;`single-pass-rms` | on | off | RMS norm in one task instead of two. |
| &nbsp;&nbsp;`shuffle-reduced-fp16-gemv` | on | off | FP16 GEMV reduced with warp shuffles. |
| `-Djitllm.hip.fp16KeyValue=true\|false` | `true` | `false` | FP16 KV cache; `--fp32-kv-cache` also keeps it FP32. |
| `-Djitllm.cudaGraphs=true\|false` | `true` | `false` | Capture and replay plans as HIP graphs; `--no-cuda-graphs` turns it off. |
| `-Dtornado.hip.graph.asyncLaunch=true` | off | off | Launch graphs without waiting for them. Needs a TornadoVM with [beehive-lab/TornadoVM#1433](https://github.com/beehive-lab/TornadoVM/pull/1433); TornadoVM 8.3.0 can replay a graph before its input is written. |
| `-Djitllm.attention.laneWarps=N` | 16 | 16 | Warps per head and split in the 128-wide decode attention kernels (1 to 16). |
| `-Djitllm.attention.splitKv.count=N` | 8 | 8 | Splits per head in the 256-wide decode attention kernels. |
| `-Dtornado.hip.payloadAlignment=N` | 256 | 256 | TornadoVM's device-buffer payload alignment in bytes. |

`jitllm bench serve` is a load generator for a running OpenAI-compatible server (`jitllm serve`, vLLM,
llama.cpp), modelled on `vllm bench serve`: random, fixed or ShareGPT prompts (`--dataset-path`), a
shared system prompt (`--shared-prefix-len`), Poisson arrivals (`--request-rate`, `--seed`) under
`--max-concurrency`, and a report of throughput and TTFT/TPOT/ITL/E2EL mean, median and `--percentiles`,
with goodput for `--goodput ttft:MS tpot:MS` and JSON from `--save-result`. It loads no model;
`./jitllm bench serve --help` lists its options and
[verification.md](docs/architecture/verification.md#serving-benchmark) how it measures.

<p align="center"><img src="docs/inter-output.gif" alt="jitllm chat on an RTX 5090, with nvtop showing GPU use" width="800"></p>

`jitllm serve` exposes `/v1/chat/completions`, `/v1/completions` and `/v1/models`, with streaming,
and Prometheus metrics on `GET /metrics` (vLLM's names under a `jitllm:` prefix; `--no-metrics` turns them off).
[examples/prometheus](examples/prometheus/) runs Prometheus and a Grafana dashboard against it with one `docker compose up`.
`--continuous-batching N` (experimental) decodes up to N requests together.

### Java

<!-- DEPENDENCY-SNIPPETS:START -->
**JDK 21** (`jdk21` profile, auto-activates for JDK `[21,22)`):
```xml
<dependency>
    <groupId>io.github.beehive-lab</groupId>
    <artifactId>jitllm</artifactId>
    <version>3.2.0-jdk21</version>
</dependency>
```

**JDK 22+** (`jdk22plus` profile, auto-activates for JDK `[22,)`):
```xml
<dependency>
    <groupId>io.github.beehive-lab</groupId>
    <artifactId>jitllm</artifactId>
    <version>3.2.0-jdk22plus</version>
</dependency>
```

### 📦 Gradle

**JDK 21**:
```groovy
implementation 'io.github.beehive-lab:jitllm:3.2.0-jdk21'
```

**JDK 22+**:
```groovy
implementation 'io.github.beehive-lab:jitllm:3.2.0-jdk22plus'
```
<!-- DEPENDENCY-SNIPPETS:END -->

```java
try (LocalModel model = LocalModels.load(path, ModelOptions.defaults())) {
    TextGenerationModel text = (TextGenerationModel) model;
    try (GenerationSession session = text.newSession()) {
        session.generate(GenerationRequest.builder()
                .prompt("What is the capital of France?")
                .maxNewTokens(64)
                .onEvent(e -> System.out.print(e.text()))
                .build());
    }
}
```

TornadoVM is not bundled. Either add `tornado-runtime` and a `tornado-drivers-*` jar from Maven Central
([Quickstart](#2-maven-central-only)), or start the JVM with a TornadoVM argument file and
`--add-modules jdk.incubator.vector`: `@target/tornadovm/metal.argfile` (or `cuda`, `opencl`) from a
[source build](#building-from-source), or an SDK's `@$TORNADOVM_HOME/tornado-argfile`.
The API, options, conversations and tool calls are in [api.md](docs/architecture/api.md).

### LangChain4j and Quarkus

jitllm is a model provider in [LangChain4j](https://docs.langchain4j.dev/integrations/language-models/jitllm) (`JitLLMChatModel`,
`JitLLMStreamingChatModel`) and an inference engine in
[Quarkus LangChain4j](https://docs.quarkiverse.io/quarkus-langchain4j/dev/jitllm-chat-model.html).

```java
JitLLMChatModel model = JitLLMChatModel.builder()
        .modelPath(modelPath)
        .temperature(0.7)
        .maxTokens(2048)
        .onGPU(true)
        .build();
```

### Spring AI

The [Spring AI integration](spring-ai/README.md) is released with jitllm:
`io.github.beehive-lab:jitllm-spring-ai-spring-boot-starter` auto-configures a `ChatModel` from
`spring.ai.jitllm.chat.*`.

```properties
spring.ai.jitllm.chat.model-url=hf://unsloth/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf
spring.ai.jitllm.chat.on-gpu=true
```

## Large models and several GPUs

The default device budget is 14 GB; raise it with `--gpu-memory 20GB`. A load that runs out fails with
`GPUL-MEM-001` and prints the predicted memory plan.

A model too large for one GPU splits by layers across several:

```bash
./jitllm run --gpu --cuda --devices 0:0,0:1 --tensor-split 41,39 --gpu-memory 21GB \
  -m Llama-3.3-70B-Instruct-Q4_0.gguf -c 2048 --prompt "Why is the sky blue?"
```

Supported families, `--split-transport nccl|host` and how the pipeline works:
[multi-gpu.md](docs/architecture/multi-gpu.md).

## Building from source

Needs JDK 21 or 22+ and your GPU's driver; TornadoVM comes from Maven Central, on the JDK line of the JDK
running Maven.

```bash
git clone https://github.com/beehive-lab/jitllm.git && cd jitllm
./mvnw clean package -DskipTests
./jitllm run --gpu -m model.gguf --prompt "Hello"
```

The build stages TornadoVM in `target/tornadovm`, with a JVM argument file per backend, and the
launchers run it from there. To build and run against a TornadoVM SDK instead (a TornadoVM `develop`
build, or HIP, which has no driver on Maven Central), point `TORNADOVM_HOME` at it and build with
`./mvnw clean package -Dtornadovm.sdk`; the launchers then use the SDK (or pass `--tornadovm-sdk`).

IDEs, building against TornadoVM `develop`, GraalVM native image and releases:
[development.md](docs/architecture/development.md) and [native-image.md](docs/native-image.md).

## Documentation

| | |
|---|---|
| [docs/architecture](docs/architecture/README.md) | layers, execution, memory and concurrency, model families, multi-GPU, verification |
| [CHANGELOG.md](CHANGELOG.md) | release notes |
| [CONTRIBUTING.md](CONTRIBUTING.md) | building, testing and submitting a change |

## Acknowledgments

jitllm builds on [Llama3.java](https://github.com/mukel/llama3.java) by [Alfonso² Peterssen](https://github.com/mukel),
which is released under the MIT License. Earlier Llama2 work: [llama2.tornadovm](https://github.com/mikepapadim/llama2.tornadovm.java).

Partially funded by EU Horizon Europe and UKRI grants: [AERO 101092850](https://aero-project.eu/),
[P2CODE 101093069](https://p2code-project.eu/), [ENCRYPT 101070670](https://encrypt-project.eu),
[TANGO 101070052](https://tango-project.eu).

If you use jitllm in research, please cite it ([CITATION.cff](CITATION.cff)).

## License

[Apache License 2.0](LICENSE). Code derived from Llama3.java is used under the MIT License; the affected files and the licence text are listed at the end of [LICENSE](LICENSE).

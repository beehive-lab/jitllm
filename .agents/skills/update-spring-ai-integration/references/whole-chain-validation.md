# Whole-chain validation

The verification source of truth. Run every stage for every JDK/backend you claim.

```bash
cd /path/to/jitllm                         # the integration is spring-ai/
export MODEL=/exact/path/to/model.gguf     # never commit a model path
```

Export `JAVA_HOME`/`PATH` in the same shell command as whatever uses them; `sdk use` is
interactive-only.

## 1. Build and checks, per JDK

```bash
export JAVA_HOME=/path/to/jdk-25; export PATH="$JAVA_HOME/bin:$PATH"   # then again with a JDK 21
./mvnw -B -q install -DskipTests                       # jitllm, into ~/.m2
./mvnw -B -f spring-ai/pom.xml clean install
./mvnw -B -q -f spring-ai/pom.xml -pl jitllm-spring-ai dependency:tree -Dincludes=io.github.beehive-lab:jitllm
javap -v -cp spring-ai/jitllm-spring-ai/target/classes org.beehive.jitllm.springai.JitLlmChatModel | grep major
```

Expect `-jdk22plus` on JDK 22+ and `-jdk21` on JDK 21, everywhere, with class major 66 and 65
respectively. `clean install` runs the unit tests, including the ArchUnit API boundary, and,
with `MODEL` set, the real-model ITs on the CPU.

## 2. Real-model ITs on the GPU

```bash
/path/to/jitllm/.claude/skills/update-spring-ai-integration/scripts/validate-spring-ai-integration.sh \
  . /path/to/jdk /path/to/tornadovm-sdk "$MODEL"
```

It runs every `*Tests` and `*IT` of the model and autoconfigure modules in a TornadoVM JVM
(`-Duse.tornadovm=true`, plus `--enable-preview` on JDK 21) and fails unless both report zero
failures. Build the modules on the same JDK first. `TORNADO_DEVICE_MEMORY` (default 20GB) sets
the device budget. Lower it when another process holds the GPU, because a physical out-of-memory
error reads like a budget failure. Sample `nvidia-smi` during the run to confirm the GPU is used.

Measured on 2026-12-09 in `spring-ai/`, with jitllm 3.1.0 and TornadoVM 8.2.0 on an RTX 4090:

| JDK / SDK | Model | jitllm-spring-ai | autoconfigure |
| --- | --- | --- | --- |
| 25 / 8.2.0-jdk22plus-cuda | Qwen3-0.6B-F16 | 50/50 | 7/7 |
| 25 / 8.2.0-jdk22plus-cuda (4GB) | Llama-3.2-3B-Instruct-Q8_0 | 49/50 | 6/7 |

The Llama failures are the tool round trip: the 3B model keeps calling the tool, 40 times before
Spring AI stops it, instead of answering from the result. It fails identically on jitllm 3.0.0,
and the code did not change in the move, so it is model behaviour (or an older jitllm issue),
not the adapter.

Historical, measured on jitllm 1.0.0 / TornadoVM 7.0.1, RTX 4090:

| JDK / SDK | Model | spring-ai-jitllm | autoconfigure |
| --- | --- | --- | --- |
| 25 / jdk22plus-cuda | Qwen3-0.6B-F16 | 46/46 | 7/7 |
| 21 / jdk21-cuda | Qwen3-0.6B-F16 | 46/46 | 7/7 |
| 25 / jdk22plus-opencl | Qwen3-0.6B-F16 | 37/37 | 5/5 |
| 25 / jdk22plus-cuda | Llama-3.2-3B-Instruct-Q8_0 | 36/37 | 4/5 |

(The OpenCL and Llama rows predate the download, thinking and preflight tests.) The Llama
failures are the tool round trip: the tool is called correctly, but the 3B model's final
answer ignores its result. That is model behaviour, not the adapter. Report the model with the
counts.

## 3. Spring Boot smoke app from the starter

```bash
/path/to/jitllm/.claude/skills/update-spring-ai-integration/scripts/run-boot-smoke.sh \
  /path/to/jdk /path/to/tornadovm-sdk "$MODEL"
```

It builds `scripts/boot-smoke` (only `jitllm-spring-ai-spring-boot-starter` plus the Spring AI BOM, at
the version stage 1 installed) and runs it through `tornado` on the GPU. Each line must appear:
`[call]` with an answer, `[meta]` with `on-gpu=true` and a token rate, `[stream]` with the streamed
answer, `[tool] getWeather(...)` and `[tools]` using the tool's result. On JDK 21 it uses the
`-jdk21` starter, which brings in `jitllm:<version>-jdk21`.

To check download, thinking and preflight end to end, point the smoke app at
`spring.ai.jitllm.chat.model-url=hf://unsloth/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf` with an empty
`cache-directory`, `thinking=disabled` and `logging.level.org.beehive.jitllm.springai=info`: the
first start logs the download progress, the second `Using cached model`, both the device memory
plan, and the answer uses far fewer tokens than with thinking on.

## Record

Java and TornadoVM versions, backend and device, resolved jitllm artifact, the model, test counts
with the model that produced them, and the smoke-app output.

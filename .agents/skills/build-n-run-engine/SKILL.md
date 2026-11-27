---
name: build-n-run-engine
description: Build jitllm with Maven and run it on an accelerator. Use when target/ is missing or stale, after pulling changes, or when switching JDK line or backend.
license: Apache-2.0
metadata:
  author: TornadoVM Team
---

# Build and run jitllm

## When to use

| Situation | Use this skill? |
| --- | --- |
| `target/` is missing, or older than the sources | yes |
| You just switched JDK line, or between Maven Central and an SDK | yes — always `clean` |
| You only need to run an already-built jar | no |
| You need TornadoVM `develop` (unreleased APIs) or HIP | run `build-tornado` first, then build with `-Dtornadovm.sdk` |

## Environment

Two JDK lines are supported and they are not interchangeable. The build refuses anything
else at `validate`, naming both.

| Build JDK | Artifact | TornadoVM it builds and runs against |
| --- | --- | --- |
| 21 | `jitllm:<version>-jdk21` | `tornado-*:<release>-jdk21` from Maven Central, or a jdk21 SDK (`make BACKEND=...`) |
| 22+ (CI: 25) | `jitllm:<version>-jdk22plus` | `tornado-*:<release>-jdk22plus` from Maven Central, or a jdk22plus SDK (`make jdk22plus BACKEND=...`) |

There is no flag for the line: the JDK on `JAVA_HOME` selects the profile.

**Where TornadoVM comes from.** By default, from Maven Central: `<release>` is
`tornadovm.release.version` in `pom.xml`, the build stages it in `target/tornadovm` (one argfile per
backend), and the launchers run it from there. No TornadoVM SDK and no `TORNADOVM_HOME` are needed;
the GPU vendor's driver is. Build with `-Dtornadovm.sdk` to compile against the SDK at
`TORNADOVM_HOME` instead (a TornadoVM `develop` build from `build-tornado`, or HIP); that build removes
`target/tornadovm`, so the launchers then use the SDK.

Each Bash tool call is a fresh shell, so export the environment in the **same** command as
the build or run:

```bash
export JAVA_HOME="$HOME/.sdkman/candidates/java/21.0.2-open"
export PATH="$JAVA_HOME/bin:$PATH"
java -version
# only for -Dtornadovm.sdk builds:
export TORNADOVM_HOME=/path/to/tornadovm-<version>-<backend>
```

Quote every path: some contain spaces.

With an SDK, `TORNADOVM_HOME` is the SDK root, the directory that contains `bin/`, `etc/` and
`share/java/tornado`. A build's `dist/` folder holds it one or two levels down; pointing at `dist/…`
fails `validate` with "is not a TornadoVM SDK: it has no share/java/tornado".

## Build

```bash
./mvnw clean install                 # includes the Class A gates
./mvnw clean install -DskipTests     # artifact only
./mvnw clean install -Dtornadovm.sdk # against the SDK at TORNADOVM_HOME
make lint                            # Spotless check
make format                          # Spotless apply
```

Spotless ratchets from `origin/main` (`pom.xml`), so that ref must exist; in a clone whose
remote has another name, create it with `git update-ref refs/remotes/origin/main <remote>/main`.
It cannot run inside a `git worktree` (its git library does not follow the worktree's `.git`
file): run the check from a plain clone of the branch. New Java files start with the same
Apache 2.0 header as the existing sources.

Always `clean` when the JDK line changes, or between Maven Central and an SDK. A `target/` left by the other line fails partway
through with `UnsupportedClassVersionError`, and the message names a test class rather than
the cause.

Accelerator gates are opt-in and need a device and the pinned fixtures under
`$JITLLM_TEST_MODELS` or `~/.jitllm/test-models/`. They start from
`target/tornadovm/<accel.backend>.argfile` (Metal on macOS, CUDA elsewhere; `-Daccel.backend=opencl`
to change), or with `-Dtornadovm.sdk` from the SDK's `tornado-argfile`:

```bash
./mvnw clean verify -Paccel-tests
```

## Verify the build

```bash
./mvnw help:evaluate -Dexpression=project.version -q -DforceStdout   # must end -jdk21 or -jdk22plus
cat target/tornadovm/tornadovm.properties                            # default builds: the staged TornadoVM
./jitllm --help
```

## Run

```bash
./jitllm run --gpu --model <model.gguf> --prompt "..." --max-new-tokens 128 --seed 42
```

With the staged TornadoVM (a default build), the backend is Metal on macOS, else CUDA where
`libcuda` and NVRTC (CUDA toolkit) load, else OpenCL; `--opencl`, `--cuda` and `--metal` pick one, and `--hip` needs an SDK.
With an SDK (`-Dtornadovm.sdk` build, or `--tornadovm-sdk`), it comes from
`$TORNADOVM_HOME/etc/tornado.backend`; the flags force one when the SDK has several and error out if
it does not contain it.

Both launchers take their JVM flags from a TornadoVM argfile: `target/tornadovm/<backend>.argfile`,
or the SDK's `$TORNADOVM_HOME/tornado-argfile` (if missing, run `tornado --devices` once to
regenerate it). Never add module-path, export or preview flags by hand — they differ by TornadoVM
version, JDK and backend, and the argfile is what knows them. `jitllm4j`, the single-file Java
launcher, needs JDK 25 to run itself.

### Prove what actually ran

A process that exits 0 at a plausible throughput has proved nothing. Before reporting a
result, establish all three:

```bash
# The launcher parses its own flags, so engine properties go through JAVA_TOOL_OPTIONS,
# which is what CI does too.
JAVA_TOOL_OPTIONS="-Djitllm.metrics.format=json -Djitllm.metrics.output=file -Djitllm.metrics.file=$PWD/run.json" \
  ./jitllm run --gpu -v --model <model.gguf> \
    --prompt "What is the capital of France?" --max-new-tokens 64 --seed 42
```

1. **The TornadoVM and backend resolved** — with `-v`, the launcher prints on stderr
   `TornadoVM <version> from Maven Central (...) - using <backend> (<why>)`, or with an SDK
   `Detected TornadoVM backend: <name>`.
2. **A plan was built** — `execution_path` in the metrics JSON is `LOWERED` or `LEGACY`. If
   it is absent, no accelerator plan was built and a CPU fallback looks identical to
   success.
3. **The output is right** — the generated text contains what the prompt implies. An
   accelerator computing wrong numbers exits 0 and reports normal throughput.

Add `-Dtornado.recover.bailout=False` whenever correctness matters: with the default, a
failed kernel silently falls back to sequential Java and produces a wrong answer instead of
an error.

## Flags worth knowing

| Flag | Use |
| --- | --- |
| `run` / `chat` / `serve` / `bench` | subcommand: one-shot (`--prompt "..."`), a chat loop, the OpenAI-compatible server (`--host`, `--port N`), or the llama-bench-style harness |
| `--model <path>` | required |
| `--gpu` | required for acceleration; without it the run is CPU-only |
| `-c`, `--ctx-size N` | context window (key/value-cache capacity); default 512 for `run`/`chat` |
| `--max-new-tokens N` | stop an answer after N generated tokens |
| `--temperature`, `--top-p`, `--seed` | sampling |
| `--pp`, `--tg`, `--depth`, `--repetitions`, `--output` | `bench` only: prompt lengths, generated tokens, prefilled depth, reps, result format; `bench` refuses `--ctx-size` |
| `--gpu-memory 20GB` | raise from the 14GB default for 3B/8B models |
| `--heap-max`, `--heap-min` | JVM heap, default 20g |

`-n`/`--max-tokens` is a deprecated alias of `--ctx-size`, not a generated-token limit.

Execution modes (on GPU, batched prefill of 512 tokens per step is the default where the model supports it):

| Flag | Meaning |
| --- | --- |
| `--no-batch-prefill` | read the prompt one token at a time |
| `--with-prefill-decode` | alone: separate prefill and decode plans, single-token prefill |
| `--batch-prefill-size N` | batch N prompt tokens per step instead of 512 |
| `--with-native-libraries` / `--no-native-libraries` | require, or turn off, cuBLAS/cuDNN (CUDA) or MLX (Metal) for batched prefill; default: used where implemented and installed |
| `--fp32-kv-cache` | FP32 key/value cache instead of the FP16 default |
| `--cuda-graphs` | CUDA only: capture and replay to cut launch overhead |

Diagnostics — for a specific investigation, not for normal runs:

| Flag | Use |
| --- | --- |
| `-v`, `--verbose` | startup configuration, GGUF load, copy-in and JIT timings (stderr) |
| `--show-command --execute-after-show` | print the exact JVM command first |
| `--print-kernel`, `--print-bytecodes`, `--print-threads`, `--full-dump` | codegen and scheduling detail |
| `--print-taskgraph-chain` | the plan's TaskGraphs, their kernels and worker grids, and cuBLAS/cuDNN library tasks |
| `--profiler --profiler-dump-file <FILE>` | TornadoVM profiler output |

`--profiler-dump-file` takes a **file**, not a directory. Given a directory the run bails
out to sequential Java and looks like a hang.

Run `--help` before using a flag you are not certain about. Keep profiler output, traces
and metrics files outside the repository.

# Development

Building, the TornadoVM setup this project expects, how to add a model family or a backend
capability, and how releases and the downstream integrations fit together.

## JDKs and TornadoVM

Two JDK lines are supported, and each publishes its own artifact against the TornadoVM line
of the same name.

| Build JDK | This project publishes | It compiles against | `--enable-preview` |
| --- | --- | --- | --- |
| 21 | `jitllm:<version>-jdk21` | `tornado-api`/`tornado-runtime` `<tvm>-jdk21` | yes — `java.lang.foreign` is a preview API on 21 |
| 22+ (CI: 25) | `jitllm:<version>-jdk22plus` | `tornado-api`/`tornado-runtime` `<tvm>-jdk22plus` | no |

TornadoVM 6.0.0 collapsed its per-version `jdk25`/`jdk26`/`jdk27` profiles into one
`jdk22plus` profile and publishes only `-jdk21` and `-jdk22plus`; this project mirrors that.
The `jdk22plus` line compiles with `release 22`, so its artifact runs on any JDK from 22 up
whichever JDK built it. `jdk.version.suffix` (this project) and `tornadovm.jdk.suffix`
(TornadoVM) stay separate Maven properties even though they currently agree.

Profile activation is `[21,22)` and `[22,)`, and `maven-enforcer-plugin` rejects anything
older than 21 at `validate`.

The `-jdk22plus` artifact contains **no preview class file**, so it is not pinned to one JDK
version. The JDK 21 artifact necessarily does, because the foreign-memory API it uses is
preview there.

TornadoVM comes from one of two places, chosen by one switch:

| Build | TornadoVM | Launchers run |
| --- | --- | --- |
| default (`tornadovm-central` profile) | `tornadovm.release.version` from Maven Central, on the build JDK's line, as `provided` dependencies | the copy the build stages in `target/tornadovm` |
| `-Dtornadovm.sdk` (`tornadovm-sdk` profile) | the SDK at `TORNADOVM_HOME` (8.1 or newer, same JDK line), as named modules on javac's module path | that SDK |

No TornadoVM SDK is needed for the default: since 8.x TornadoVM's drivers reach the GPU through the
vendor's own library (libOpenCL, libcuda, Metal) with the foreign-function API, so the published jars
are all of it. The SDK is for a TornadoVM `develop` build whose APIs are not released yet, and for HIP,
which has no driver on Maven Central. A `develop` build installed into `~/.m2` (`mvn install` in the
TornadoVM tree) also works without an SDK: `-Dtornadovm.version=<its artifact version>`, e.g.
`8.2.1-jdk22plus-dev` (releases refuse one).

CI builds TornadoVM `develop` at the commit each run resolves and builds against it
(`setup-tornadovm` adds `-Dtornadovm.sdk` to `MAVEN_ARGS`); its `build-maven-central` job checks the
default build. Releases (`-P release`) always use Maven Central and refuse `-Dtornadovm.sdk`. Raising
`tornadovm.release.version` is a maintainer decision, not a CI tweak, and changes what every default
build runs.

## Building TornadoVM

Only for `-Dtornadovm.sdk` builds: a TornadoVM `develop` commit, or HIP. `scripts/tornadovm-dev.sh`
prepares one the way CI does; by hand:

```bash
git clone --depth 1 --branch <tag> https://github.com/beehive-lab/TornadoVM.git
cd TornadoVM
python3 -m venv venv && source venv/bin/activate
python -m pip install --quiet requests tqdm      # bin/pull_graal_jars.py needs these
rm -rf graalJars && mkdir -p graalJars           # never seed from a shared directory

export JAVA_HOME=<a JDK 21 or JDK 25 home>
make BACKEND=cuda            # JDK 21 — the default target passes --jdk jdk21
make jdk22plus BACKEND=cuda  # JDK 22+ — everything from 22 up is one profile
```

Backends are `opencl`, `cuda` and `metal`, comma-separable. A few things repay knowing:

- **`make BACKEND=...` is the JDK 21 target.** It passes `--jdk jdk21`, and `bin/compile`
  refuses a `JAVA_HOME` that is not JDK 21 rather than compiling against one JVMCI shape
  and linking against another.
- **`make metal` is not Metal-only** — it expands to `--backend metal,opencl`. Use
  `make BACKEND=metal`.
- **Clear `graalJars/` before every build.** Seeding it from a shared directory mixes Graal
  packagings, and the boot layer then refuses to start with
  `LayerInstantiationException: Package org.graalvm.graphio in both module ...`.
- One SDK per (JDK, backend). A build overwrites the previous `dist/` for that tree.

The SDK lands in `dist/tornadovm-<version>-<backend>-<platform>/tornadovm-<version>-<backend>`.
Point `TORNADOVM_HOME` at it and put its `bin` on `PATH`.

## Building this project

```bash
export JAVA_HOME=<21 or 25>
./mvnw clean install                 # Class A gates included
./mvnw clean install -DskipTests     # just the artifact
make lint                            # Spotless check
make format                          # Spotless apply
make test-scripts                    # the Python tooling tests
```

Accelerator gates are opt-in and need a device and the pinned fixtures under
`$JITLLM_TEST_MODELS` or `~/.jitllm/test-models/`. The test JVM starts from
`target/tornadovm/<accel.backend>.argfile` (Metal on macOS, CUDA elsewhere; `-Daccel.backend=opencl`
to change it — needed on a Linux machine without CUDA, where the CUDA driver fails at startup; this
choice is not auto-detected), or with `-Dtornadovm.sdk` from the SDK's `tornado-argfile`:

```bash
./mvnw clean verify -Paccel-tests
```

IDEs (IntelliJ IDEA, VS Code, Eclipse) import the Maven project as it is: in a default build TornadoVM
is ordinary `provided` dependencies, so code insight sees what `./mvnw package` compiles against. A
`-Dtornadovm.sdk` build compiles against the SDK through javac's module path, which IDEs do not read;
they keep showing the release's API. To work on TornadoVM `develop` APIs in an IDE, install that
TornadoVM into `~/.m2` (`mvn install` in its tree) and set `-Dtornadovm.version=<its artifact
version>` in the IDE's Maven settings.

Always `clean` when switching JDKs: a `target/` left by the other line fails with
`UnsupportedClassVersionError` partway through the suite.

## Running

```bash
./jitllm --gpu --model model.gguf --prompt "..."
```

Both launchers — `jitllm` (Python) and `jitllm4j` (a single-file Java program,
which needs JDK 25 to run itself) — start the JVM from a TornadoVM argument file, which records
how to launch TornadoVM: module path, per-backend export lists, and the preview flag where the
line needs one. All of that varies by TornadoVM version, JDK and backend, so it is read rather
than reproduced. The launchers add only what the argfile does not supply: heap and
direct-memory sizes, `jdk.incubator.vector`, the interpreter bytecode buffer size, the
`tornado.*` and `jitllm.*` properties, and the backend priorities when an SDK has more than one
backend.

Which argument file:

- `--tornadovm-sdk`: the SDK's `$TORNADOVM_HOME/tornado-argfile`.
- Else, if the build staged `target/tornadovm` (a default build): `target/tornadovm/<backend>.argfile`,
  even when `TORNADOVM_HOME` is set (SDKMAN sets it for everyone who installed TornadoVM). Each
  names one driver only, because TornadoVM starts every driver on its module path and one whose
  vendor library is missing fails the run. The backend: `--metal`/`--cuda`/`--opencl` if given;
  else Metal on macOS, CUDA where `libcuda` loads and NVRTC is found (it compiles the CUDA
  driver's kernels and comes with the CUDA toolkit, not the driver; searched where TornadoVM looks:
  the library path, `CUDA_PATH`/`CUDA_HOME`/`CUDA_ROOT`, `/usr/local/cuda*`, `/usr`), then OpenCL
  where `libOpenCL` loads. A CPU run needs no driver library. `--hip` needs an SDK.
- Else the SDK at `TORNADOVM_HOME`: a `-Dtornadovm.sdk` build removes `target/tornadovm`, so the
  launchers follow the build. When `TORNADOVM_HOME` is set but the staged copy runs, the launchers
  and `scripts/tornadovm.sh` say so on stderr. Select the SDK with `-Dtornadovm.sdk`; `-P
  tornadovm-sdk` alone fails the build, as it would leave both profiles active. Neither present is an error that says to run `./mvnw package`.

`-v` prints which, and why, e.g. `TornadoVM 8.2.0-jdk22plus from Maven Central (.../target/tornadovm)
- using metal (auto-detected: macOS)`. Scripts that start the JVM themselves (`aot-cache.sh`,
`native-image.sh`, `regenerate-goldens.sh`) apply the same rules through `scripts/tornadovm.sh`, with
`JITLLM_BACKEND` to choose the staged backend. The staged argfiles also set
`-Dtornado.home=~/.tornadovm`, TornadoVM's default without an SDK, so its kernel caches do not land
in an SDK that `TORNADOVM_HOME` happens to name.

The jar they run, `target/jitllm-<version>.jar`, is the same library jar that is published:
jitllm's classes and service files only. TornadoVM and everything it depends on are
`provided` and come from the argument file's module path, never from the jar, because a second
copy on the class path collides with those modules in a container that has its own class loader
(issue #176). The enforcer rule `ban-runtime-dependencies` fails the build on any compile- or
runtime-scope dependency, and `scripts/check_library_jar.py` checks the built jar in CI.

With an SDK, if `tornado-argfile` is missing, run `$TORNADOVM_HOME/bin/tornado --devices` once —
the launcher regenerates it from `tornado-argfile.template`. The backend is detected from
`$TORNADOVM_HOME/etc/tornado.backend`; `--cuda`, `--opencl`, `--hip` and `--metal` force one on a
multi-backend SDK and error out if it is not installed.

## Adding a model family

The full workflow — inventory, the decision about whether the existing abstractions express
the model, when to stop and write a design proposal, the implementation order, and the
verification a port must pass — is the `port-model-to-jitllm` skill in
`.claude/skills/port-model-to-jitllm/`. It carries the checklist and the traps previous
families have hit. What follows is the shape of the work.

1. Add a `ModelProvider` that recognizes the GGUF and loads configuration, weights,
   tokenizer and chat format. Recognize by declared `general.architecture`; use
   `general.name` only where the format leaves no other signal.
2. Add a `ModelArchitecture` describing the layer topology and the program.
3. Compose the program from the existing operation vocabulary. If the family genuinely
   needs new arithmetic, add an **operation** — defined once, implemented by every backend
   that claims it — rather than a one-off kernel.
4. Add a `CpuForwardProvider`. The CPU path is the numerical reference, so it comes first.
5. Add a `TornadoPlanProvider`, and a `TornadoLoweringProvider` if the family is to lower.
6. Add a `KvStorageFactory` if its KV layout differs.
7. Register each in `META-INF/services`. Do not add a `switch` — the architecture rules
   forbid one, and CI counts the service files in the built jar.
8. Add the family to the CPU↔GPU parity suite. A family whose GPU path is claimed and whose
   parity is not gated is not verified.

## Adding a backend capability

Kernel selection branches on `DeviceCapability`, never on a backend name. Add the
capability, grant it in `TornadoDevices.capabilitiesOf`, and consume it where the kernel is
chosen. A capability that is withheld is withheld with a recorded reason — that is what
makes a divergence reviewable instead of looking like a bug.

## Release and integrations

`prepare-release.yml`, `deploy-maven-central.yml` and `finalize-release.yml` publish both
artifacts. `deploy-maven-central.yml` runs the JDK 21 and JDK 25 legs separately, because
each JDK produces exactly one of the two.

Four integrations consume the facade and are validated against it:

- **LangChain4j** — `langchain4j-jitllm`, selecting `-jdk21`/`-jdk22plus` from JDK-specific
  profiles.
- **Quarkus LangChain4j** — `model-providers/jitllm/{runtime,deployment}` (artifact
  `quarkus-langchain4j-jitllm`, configuration `quarkus.langchain4j.jitllm.*`), with the
  version driven by the root `jitllm.version` property and its `jdk22plus` profile
  override. Before jitllm 1.0.2 the extension was named `gpu-llama3`.
- **Spring AI** — `jitllm-spring-ai`, with its auto-configuration and starter modules
  (`jitllm-spring-ai-autoconfigure`, `jitllm-spring-ai-spring-boot-starter`), in this
  repository under `spring-ai/`: a Maven build of its own, released with jitllm at the same
  version and JDK line, and tested on the GPU by CI's Linux and macOS build jobs. Spring AI's
  reference documentation lists it as a community-maintained integration.
- **Fornax4j** — `fornax-jitllm` in `liberation-data/fornax4j`, a second engine next to
  llama.cpp for its `JitLlmModel`, `fornax chat` and `fornax server --engine jitllm`. A Gradle
  build pinning `jitllmVersion` to the `-jdk22plus` artifact only; its worker JVM takes
  TornadoVM from an SDK (`TORNADOVM_HOME`). Fornax4j's CI never loads a jitllm model.

All must import only `api/**` types, plus the two runtime types the facade's own signatures
expose: `runtime.backend.BackendId` (`ModelOptions.Builder.backend`) and
`runtime.memory.MemoryPlan` (`LocalModels.preflight`,
`InsufficientDeviceMemoryException.plan`). The Spring AI integration enforces this with an
ArchUnit test, `JitLlmApiBoundaryTests`. The repository skills
`update-langchain4j-integration`, `update-quarkus-langchain4j-integration`,
`update-spring-ai-integration` and `update-fornax4j-integration` carry the
whole-chain validation each one requires; compilation and focused tests do not complete an
integration update.

CI's `quarkus-langchain4j-integration` job clones the branch named by
`QUARKUS_LANGCHAIN4J_REF` and builds it against the artifact the run just installed, so a
facade change that breaks the extension is visible here rather than downstream.

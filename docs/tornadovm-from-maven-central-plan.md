# Plan: TornadoVM from Maven Central, no SDK required

Goal: a user with a JDK (21, or 22 and newer) and their GPU vendor's driver can run

```bash
./mvnw package
./jitllm --gpu --model model.gguf --prompt "..."
```

without installing a TornadoVM SDK or exporting `TORNADOVM_HOME`. The SDK stays available as an
explicit override for TornadoVM developers and for the cases Maven Central cannot cover (HIP,
unreleased TornadoVM APIs).

## 1. Validation (done, 2026-11-27, Apple M-series, macOS)

| Check | Result |
|---|---|
| TornadoVM on Central | `io.github.beehive-lab:*:8.2.0-jdk21` and `8.2.0-jdk22plus` both published: api, runtime, drivers-common, drivers-metal/opencl/cuda, tc-* (compiler), mlx, cublas, cudnn, clblast, nccl. |
| Driver jars on Central since | **8.1.0** for drivers-metal and drivers-opencl (drivers-cuda since 7.0.1). jitllm already requires 8.1, so the floor does not move. |
| Native libraries | None needed. 8.x drivers use the FFM API and bind directly to `libOpenCL`, `libcuda`/`libnvrtc`/`libnvidia-ml`, Metal/Foundation and MLX through `SymbolLookup`. No JNI libs, no Graal/JVMCI jars. The SDK's `lib/` and `graalJars/` are not used. |
| `TORNADOVM_HOME` inside TornadoVM | Only `Tornado` reads it (or `tornado.home`, else `~/.tornadovm`) to load optional `etc/tornado.properties`; missing is tolerated. |
| Compile + unit tests, no SDK | `env -u TORNADOVM_HOME ./mvnw -Prelease -Dmaven.javadoc.skip -Dgpg.skip package`: passes on JDK 25 and JDK 21, 1178 tests, 0 failures. |
| Run, no SDK, JDK 25 | Qwen3-0.6B Q8_0 on Metal + MLX, Central `8.2.0-jdk22plus` jars on the module path: 154 tok/s decode, same as with the SDK. |
| Run, no SDK, JDK 21 | Same with `8.2.0-jdk21` jars and `--enable-preview`: 153 tok/s decode. |
| All drivers on the module path (macOS) | **Fails as a default.** OpenCL becomes driver 0 (Apple's OpenCL exists) and jitllm picks it; the CUDA driver throws `libcuda not found` as soon as backends are enumerated (`TornadoDeviceQuery`). |

The JVM flags the SDK's `tornado-argfile` adds are short and fully reproducible: the module path,
three `-Dtornado.load.*` properties, `--add-opens java.base/java.lang=<module>` per runtime and
driver module, `--enable-native-access=tornado.runtime`, `--add-modules ...`, and on the jdk21 line
`--enable-preview`.

Not validated here (no hardware): CUDA and OpenCL on Linux, Windows, HIP.

Prior art in this repo: the desktop app (`desktop/runtime/pom.xml`,
`desktop/scripts/collect-runtime.sh`, `desktop/src-tauri/src/main.rs`) already runs SDK-less, with
TornadoVM on the class path and drivers dropped per OS.

**Conclusion: feasible.** Compile time is already solved by the `release` profile. The work is in
making that the default, staging the runtime jars, and teaching the launchers to start TornadoVM
without the SDK's argfile and `etc/tornado.backend`.

## 2. Design

### 2.1 Build (`pom.xml`) — done in step 1

One switch, `-Dtornadovm.sdk`, picks the source; two property-activated profiles implement it
(property activation, not `activeByDefault`, so `-P nccl` or `-P accel-tests` never turns the
default off).

- **`tornadovm-central`** (active unless `-Dtornadovm.sdk`): TornadoVM `${tornadovm.version}` as
  `provided` dependencies (api, runtime, cublas, cudnn, mlx for javac; drivers-common/metal/
  opencl/cuda for staging only). `tornadovm.version` follows the JDK profiles (`-jdk21` /
  `-jdk22plus`). Compile and unit tests use the class path, as `-P release` did; surefire's
  `classpathDependencyExcludes` keeps the drivers off the unit tests, so no test can start a
  driver whose vendor library is missing. At `generate-resources` it stages:

  ```text
  target/tornadovm/
    common/   tornado-api, tornado-runtime, tornado-drivers-common, tc-*
    metal/    tornado-drivers-metal, tornado-mlx
    cuda/     tornado-drivers-cuda, tornado-cublas, tornado-cudnn (+ tornado-nccl, -P nccl)
    opencl/   tornado-drivers-opencl
    metal.argfile  cuda.argfile  opencl.argfile
    tornadovm.properties   (version, artifact version, JDK suffix, backends)
  ```

  Jars are copied without their version (`stripVersion`), so a TornadoVM bump or a switch of JDK
  line overwrites them instead of leaving two copies of a module. Each argfile is filtered from
  `src/main/tornadovm/<backend>.argfile`: module path `common` + that backend's directory
  (written with forward slashes, which argfiles need on Windows), the `-Dtornado.load.*`
  properties, add-opens, `--enable-native-access=tornado.runtime`, `--add-modules`, and
  `--enable-preview` on the jdk21 line.
- **`tornadovm-sdk`** (`-Dtornadovm.sdk`): today's behaviour — the SDK's modules on javac's and the
  unit tests' module path, the `require-tornadovm-sdk` enforcer checks, nothing staged; it also
  removes a `target/tornadovm` left by an earlier default build, so the launchers follow the
  build (2.2). Explicit
  opt-in, not triggered by `TORNADOVM_HOME`, so a build that sets nothing is reproducible
  (SDKMAN exports `TORNADOVM_HOME` for everyone who ever installed it).
- `release`: its dependency copy is gone (it uses `tornadovm-central`'s); its enforcer also
  refuses `-Dtornadovm.sdk`.
- `nccl`: adds `tornado-nccl` (provided) and `,tornado.nccl` to the SDK module list and the CUDA
  argfile.
- `accel-tests`: `@${tornadovm.argfile}`, which is `target/tornadovm/${accel.backend}.argfile`
  (metal on macOS through the `macos` profile, cuda elsewhere, `-Daccel.backend=` to override) or
  the SDK's `tornado-argfile` with `-Dtornadovm.sdk`.
- `ide` profile, `scripts/ide-setup.sh` and its test removed: IDEs now see the Maven
  dependencies directly.
- TornadoVM developers can still skip the SDK: `mvn install` in the TornadoVM repository, then
  `./mvnw package -Dtornadovm.version=<its artifact version, e.g. 8.2.1-jdk22plus-dev>` resolves it from `~/.m2`. Only
  `-P release` keeps the X.Y.Z guard.

### 2.2 Launchers (done: `jitllm` in step 2, `jitllm4j` in step 3)

Both launchers change the same way; keep their behavior identical.

1. **Where TornadoVM comes from follows the build.** A default build stages
   `target/tornadovm`; a `-Dtornadovm.sdk` build removes it (maven-clean-plugin in the
   `tornadovm-sdk` profile). So:
   - `--tornadovm-sdk` → the SDK at `TORNADOVM_HOME` (error if unset);
   - else `target/tornadovm/tornadovm.properties` exists → Maven Central mode, even when
     `TORNADOVM_HOME` is set (SDKMAN sets it for everyone);
   - else `TORNADOVM_HOME` set → SDK mode, unchanged behaviour;
   - else an error that says to run `./mvnw package` or set `TORNADOVM_HOME`.
   `TORNADOVM_HOME` is no longer required; `JAVA_HOME` and `JITLLM_ROOT` still are.
2. **Backend in Maven mode** (no `etc/tornado.backend` to read):
   - `--metal` / `--cuda` / `--opencl` if given, provided the build staged it;
   - else macOS → metal; elsewhere cuda when `libcuda` can be found (`ctypes.util.find_library`
     or loading `libcuda.so.1`) and NVRTC too (CUDA toolkit; searched where TornadoVM's
     NVRTCAPI looks), then opencl when `libOpenCL` can, the same names TornadoVM's drivers load.
     With the driver but no toolkit, the reason says why OpenCL was picked;
   - a `--gpu` run with neither library → error naming the fix; a CPU run picks any staged
     argfile, since the CPU path never starts a TornadoVM driver (verified: CPU run with
     `cuda.argfile` on a Mac);
   - `--hip` → error: no HIP driver on Maven Central, use an SDK with `--tornadovm-sdk`.
3. The JVM starts with `@target/tornadovm/<backend>.argfile`. One driver per JVM, so the
   `tornado.*.priority` ranking is skipped in Maven mode.
4. `tornadovm_version()` (gates `-Dtornado.mlx.async`) reads `tornadovm.properties`.
5. `-v` prints the source and why the backend was picked, e.g. `TornadoVM 8.2.0-jdk22plus from
   Maven Central (.../target/tornadovm) - using metal (auto-detected: macOS)`.

Classpath vs module path: the launchers keep the module path (what the SDK does and what was
validated). The class-path route the desktop app uses also works; issue #176's Graal loader
conflict cannot recur on 8.x since there is no Graal, but that is a separate decision (see 2.5).

### 2.3 Scripts, CI and tooling

Scripts and accelerator tests (done in step 4):

- `scripts/tornadovm.sh`, sourced by the scripts that start the JVM themselves, finds TornadoVM
  the way the launchers do (staged copy if present, else `TORNADOVM_HOME`) and sets
  `TORNADOVM_SOURCE`, `TORNADOVM_BACKEND`, `TORNADOVM_ARGFILE`, `TORNADOVM_MODULE_PATH`,
  `TORNADOVM_VERSION`. `JITLLM_BACKEND` picks the staged backend; by default Metal on macOS, else
  CUDA when the linker cache (`ldconfig`, also from `/sbin`; or WSL's driver directory) has
  `libcuda` and NVRTC is found, else OpenCL; with no GPU library it warns and uses the OpenCL
  argfile, which serves CPU runs and builds. Bash 3.2 compatible; tested with a fake `uname` and
  `ldconfig` (`scripts/tests/test_tornadovm_sh.py`).
- `regenerate-goldens.sh`, `aot-cache.sh`, `native-image.sh`: use it. The goldens' class path
  excludes `io.github.beehive-lab` (TornadoVM comes from the argfile only); the SDK's
  `-Djava.library.path=$TORNADOVM_HOME/lib` is passed only in SDK mode.
- `perf-gate-run.sh`: the tuple's TornadoVM version is the staged artifact version
  (`8.2.0-jdk22plus`) when the launcher runs the staged copy. Perf history recorded from an SDK
  names a different version string, so the first Maven-mode run starts a new baseline.
- `perf-ab-run.sh`: both sides must run the same kind of TornadoVM. If only one side's build
  stages it (a baseline older than this feature), that side gets `--tornadovm-sdk`; if both do
  but with different releases, the log says the comparison includes that change.
- `benchmark_backends.sh`: builds an SDK per backend, so it runs `./jitllm --tornadovm-sdk`.
- `scripts/tornadovm-dev.sh`, `set-tornadovm-release.sh`: unchanged, SDK/developer tools.
- `set_paths` / `set_paths.cmd`: no `TORNADOVM_HOME` on `PATH`; they set `JITLLM_ROOT` only.
- Argfiles set `-Dtornado.home=~/.tornadovm` (TornadoVM's own default without an SDK): 8.2 keeps
  its kernel caches under `tornado.home`, else `$TORNADOVM_HOME`, so with SDKMAN's variable set a
  Maven-mode run would otherwise write its caches into the SDK.
- `-P accel-tests`: TornadoVM jars are excluded from the test class path
  (`io.github.beehive-lab:*`), so only the argfile's backend is visible. GPU cases are gated on
  `TupleInfo.tornadoVmStarted()` (TornadoVM on the module path), not on `TORNADOVM_HOME`.
  `TupleInfo.tornadoVmVersion()` reads the loaded `tornado.runtime` module: the SDK's
  `etc/tornado.release` when the module comes from that SDK, else the module version without its
  JDK suffix (`8.2.0-jdk22plus` → `8.2.0`), so goldens compare equal across the two installs.
- `examples/package-info.java`: run an example with `@target/tornadovm/metal.argfile`.

Still to do:

- CI (done in step 5): the existing jobs keep testing TornadoVM `develop` built from source;
  `setup-tornadovm` now also exports `MAVEN_ARGS=-Dtornadovm.sdk`, so every build after it
  compiles against that SDK and the launchers follow (without it they would silently have moved
  to Maven Central's release). A new `build-maven-central` job runs with no SDK
  (`TORNADOVM_HOME` empty) on Linux OpenCL and CUDA and macOS Metal, JDK 21 and 25: build and
  unit tests, the staged layout (version matches the resolved artifact, an argfile and driver
  jars per backend, `--enable-preview` only on JDK 21), and a Qwen3-0.6B run that must report
  Maven Central and the expected backend, auto-detected on CUDA and Metal. The bump workflow's
  PR text now says a bump changes what default builds run.
- Docs and skills (done in step 6): README (quick start option 3 is now a source build with no
  SDK; backend detection; building from source with `-Dtornadovm.sdk` as the SDK route),
  `docs/architecture/development.md` (where TornadoVM comes from, how the launchers choose, IDEs,
  accel gates), `models-and-backends.md`, `native-image.md`, `RELEASE-AUTOMATION.md`,
  `BATCHED_DECODE.md`, the bug report template (Maven Central or SDK, from `--verbose`), and the
  `build-n-run-engine`, `build-tornado` and `jitllm-tornado-analysis` skills.
  Not changed: the LangChain4j, Quarkus and Spring AI integration skills and their scripts. They
  never build jitllm; they test the downstream projects, whose runtime still uses an SDK (2.5).
  No hand-written CHANGELOG entry: `prepare-release.yml` writes it from merged PR titles, so the PR
  title and description carry the change and the note for existing users.

### 2.4 Desktop app

Already SDK-less. Optional alignment: make `desktop/scripts/collect-runtime.sh` copy
`target/tornadovm/` instead of resolving its own POM, so there is one TornadoVM version in the
repo (`desktop/runtime/pom.xml` currently pins `8.2.0-jdk22plus` separately).

### 2.5 Out of scope (follow-up)

Library consumers can already run without an SDK by adding `tornado-runtime` and a
`tornado-drivers-*` jar themselves (README, "Maven Central only"; the JBang script and the desktop
app do this). The LangChain4j, Quarkus and Spring AI integrations, and their validation skills,
still use an SDK at run time, because the published jitllm POM declares TornadoVM `provided`
(issue #176). With 8.x having no Graal, that
rationale may no longer hold: publishing per-backend runtime artifacts (for example
`jitllm-runtime-metal`) or documenting which `tornado-drivers-*` to add would make them SDK-less
too. Separate design and PR.

## 3. Implementation order

Work on a new branch from `main` (for example `feat/tornadovm-from-central`).

1. **pom.xml** (done): dependencies by default, runtime staging, per-backend argfile generation,
   `tornadovm-sdk` profile, `accel-tests` switch, drop `ide`. Verified on macOS/Metal: no-SDK
   `./mvnw package` on JDK 21 and 25 stages `target/tornadovm/` and passes the unit tests (980,
   0 failures, same as `-Dtornadovm.sdk`); Qwen3-0.6B runs from `metal.argfile` on both JDKs
   (157 and 164 tok/s decode); the enforcer guards and `-P nccl` work in both modes;
   `-P accel-tests` starts from the argfile (its tests skip here: no model fixtures).
2. **`jitllm` launcher** + Python tests (done). Verified on macOS/Metal: Maven mode with and
   without `TORNADOVM_HOME` set (160-166 tok/s decode), `--tornadovm-sdk`, a CPU run, the `--hip`
   error, and a `-Dtornadovm.sdk` build falling back to the SDK by itself. `scripts/tests`: 116
   tests pass (one, `test_rejects_a_short_revision`, depends on the `java` on `PATH` and fails on
   JDK 25 before this change too).
3. **`jitllm4j`** mirroring step 2 (done). Same rules and messages; the vendor-library probe
   uses FFM's `SymbolLookup.libraryLookup`, so the shebang adds
   `--enable-native-access=ALL-UNNAMED`. `scripts/tests/test_jitllm4j.py` runs it with
   `--show-command` (skipped without JDK 25). Verified on Metal: Maven mode without
   `TORNADOVM_HOME`, `--tornadovm-sdk`, and a CPU run. Not changed, found on the way: jitllm4j
   never sets `-Dtornado.mlx.async`, so its MLX prefill is slower than `jitllm`'s in both modes
   (64 vs 326 tok/s here); it also still passes `--max-tokens` and `--echo`.
4. **Scripts and accel-tests** (done). Verified on macOS/Metal: the accelerator tests that can run
   on the local Qwen3-0.6B Q8_0 (7 classes, 14 GPU tests) give identical per-class results from
   Maven Central and from the SDK, including one tolerance near-miss in both
   (`Qwen3MlxPrefillParityAccelTest.q8_0Fp16Copies`, relative L2 0.00210 vs 0.00200; the local
   file is not the pinned fixture); `TupleInfo` reports `8.2.0` either way; `aot-cache.sh`
   trains and reuses a cache; `native-image.sh` builds an image that runs on Metal and the CPU,
   as slow as one built from the SDK (24.9 vs 24.7 tok/s decode, as `docs/native-image.md`
   documents). Not run: `regenerate-goldens.sh` (needs the pinned fixtures and would rewrite
   goldens), `perf-gate-run.sh` / `perf-ab-run.sh` and `benchmark_backends.sh` (CUDA machines).
5. **CI** (done). `build-maven-central` added; the develop jobs pinned to their SDK through
   `setup-tornadovm`. Checked locally: the YAML parses and the matrix expands to 6 cells; the new
   job's steps run as the macOS Metal JDK 25 cell (980 tests, layout, auto-detected Metal) and
   fail on a wrong JDK line, version or backend; an SDK job with `MAVEN_ARGS=-Dtornadovm.sdk`
   still passes its launcher smoke test. Not run on GitHub yet: the first push runs it, and its
   CUDA and OpenCL cells are the real-hardware check of step 7.
6. **Docs and skills** (done; see 2.3). No CHANGELOG edit: release automation writes it from PR titles.
   Review fixes (after a code review of steps 1-6): the dependency plugin's copy options are set
   per staging execution (at plugin level they leaked into `dependency:build-classpath`, and
   `regenerate-goldens.sh` used a non-existent `-Dmdep.excludeGroupIds`); `regenerate-goldens.sh`
   keeps the SDK after a `-Dtornadovm.sdk` build; CUDA is auto-picked only with NVRTC as well;
   `scripts/tornadovm.sh` finds `/sbin/ldconfig`, avoids a `pipefail` false negative and falls
   back to the OpenCL argfile; empty-array expansions in `native-image.sh`/`aot-cache.sh` work on
   bash 3.2 and quote the SDK path; `tornado-nccl` is always staged and never pulled into SDK
   builds; the staged version number comes from the resolved artifact, and develop builds in
   `~/.m2` are named with `-Dtornadovm.version`. Not fixed (nits): `--metal` accepted on Linux,
   stale jars in `target/tornadovm` until `clean`, absolute paths in the argfiles,
   `-Dtornadovm.sdk=false` still selecting the SDK, the `native` profile's comment.
   Regression review (does the branch only add SDK-free build/run?): the SDK route was confirmed
   unchanged by experiment (identical classes, unit tests and launcher commands with
   `-Dtornadovm.sdk`). Fixed from it: Spotless on `TupleInfo.java` (it would have skipped every CI
   job); a stderr note from both launchers and `scripts/tornadovm.sh` when `TORNADOVM_HOME` is set
   but the staged copy runs, so the switch of default is not silent; `-P tornadovm-sdk` fails the
   build (it left both profiles active); `set_paths` puts `$TORNADOVM_HOME/bin` on `PATH` again
   when set; the SDK profile's test module path keeps `share/java/graalJars`. Accepted and
   documented: `-Paccel-tests` defaults to CUDA off macOS (`-Daccel.backend=opencl` on a Linux
   machine without CUDA); IDEs show the release's API in SDK mode (for `develop` APIs, install it
   into `~/.m2` and set `-Dtornadovm.version`); default builds need the network or a warm `~/.m2`.
   Linux test (Ubuntu, RTX 5080 Laptop, CUDA 13, no SDK): build and unit tests on JDK 21 and 25,
   auto-detected CUDA, `--opencl`, CPU, `jitllm4j`, the notice and `scripts/tornadovm.sh` all work.
   The full `-Paccel-tests` suite could not start: surefire loads every test class in Maven's JVM
   to scan it (reuseForks=false), and the test class path had no TornadoVM. The base commit fails
   the same way with an SDK; the accel profile now keeps only the drivers off the test class path,
   so the full suite runs from Maven Central (with `-Dtornadovm.sdk`, select classes with `-Dtest`).
7. **Hardware validation** on Linux NVIDIA (CUDA) and Linux Intel/AMD (OpenCL), both JDK lines:
   auto-detection picks the right backend, outputs match the golden tests, throughput matches SDK
   mode.
8. Optional: desktop alignment (2.4).

## 4. Risks and open points

- **Backend auto-detection** is now jitllm's job, and a wrong pick is a hard failure (a driver
  whose vendor library is missing throws at backend init). Mitigation: load one driver only,
  probe the vendor library before choosing, and always allow `--cuda/--opencl/--metal`.
- **Unreleased TornadoVM APIs**: when a jitllm branch needs TornadoVM `develop`, Central cannot
  serve it. Use a locally installed TornadoVM (`mvn install`) or SDK mode.
- **HIP** has no driver on Central: SDK mode only, until TornadoVM publishes one.
- **Version pinning**: dev builds now follow `tornadovm.release.version` (8.2.0), not whatever SDK
  is installed. That is the point, but the bump workflow becomes the only way to move it.
- **Behavior change for current users** who have `TORNADOVM_HOME` set: with explicit opt-in they
  silently move to the Central jars. Announce it in the CHANGELOG and print the mode in verbose
  output.
- **First build needs network** (or a warm `~/.m2`); about 3 MB of TornadoVM jars.

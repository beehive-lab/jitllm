---
name: update-fornax4j-integration
description: Update the Fornax4j jitllm engine (fornax-jitllm in liberation-data/fornax4j) to a new jitllm release. Use when bumping jitllmVersion in fornax4j, adapting its Engine/JitLlmModel/JitLlmProvider to jitllm API or capability changes, checking the TornadoVM SDK its worker JVM needs, validating the module's GPU tests, the fornax CLI and the OpenAI-compatible server on --engine jitllm, or updating Fornax4j's jitllm docs. See also update-langchain4j-integration, update-quarkus-langchain4j-integration and update-spring-ai-integration, the sibling integrations.
---

# Update the Fornax4j jitllm integration

[Fornax4j](https://github.com/liberation-data/fornax4j) runs local models in Java. Its
`fornax-jitllm` module offers jitllm as a second engine for GGUF language and embedding models,
next to llama.cpp: `JitLlmModel` takes the same `Message`s and `Options` as `LlamaModel`, and
`fornax chat` / `fornax server` take `--engine jitllm`.

Treat a version bump as an integration migration. Discover the current repository state and
preserve unrelated changes. Fornax4j is not ours: follow its `CONTRIBUTING.md`, and change only
what the jitllm release requires.

## Inputs

Determine or ask for:

- the jitllm version to move to, and the one fornax4j pins now (`jitllmVersion` in
  `gradle.properties`)
- jitllm and fornax4j checkout paths
- the exact GGUF paths for the tests: `MODEL`, a small **non-thinking, Q8_0** instruct model
  (e.g. `Llama-3.2-1B-Instruct-Q8_0.gguf`), and `THINKING_MODEL`, a Qwen3 (e.g.
  `Qwen3-0.6B-Q8_0.gguf`). The wrong fixture fails `JitLlmModelGpuTest` with no bug present: a
  thinking model spends the chat test's 16-token budget in its `<think>` block, and the embedding
  test runs `MODEL` as an embedder, which jitllm supports for Q8_0 weights only (an F16 file
  throws `UnsupportedOperationException: hiddenStateToHost is implemented for Q8_0 weights`)
- the TornadoVM SDK(s) to validate on, and their backend (CUDA, OpenCL, Metal)

Never guess paths, versions, models, flags, or backends.

## 1. Inspect the release

Read the jitllm changelog and release diff between the two versions. Then compare the jitllm API
types Fornax4j imports, in the pinned and the new release:

```bash
/path/to/jitllm/.claude/skills/update-fornax4j-integration/scripts/inspect-release.sh \
    <new-version> /path/to/fornax4j
```

It checks that `jitllm:<new>-jdk22plus` is class-file 66 (Java 22), prints the TornadoVM release
its POM names, and diffs `javap -public` of every `org.beehive.jitllm.*` type that Fornax4j's
sources import, old against new. An empty diff means the bump compiles as it is; it does not mean
behaviour is unchanged. For an unpublished version, build jitllm locally
(`./mvnw install -DskipTests` on JDK 25) and set `MAVEN_REPOSITORY_URL=file://$HOME/.m2/repository`.

Fornax4j depends on the **`-jdk22plus` artifact only**: it builds with JDK 25 for `--release 22`
(the FFM API). There is no `-jdk21` line to validate.

## 2. Inspect and update fornax4j

Re-read the layout rather than assuming it:

```bash
rg -n "jitllm" gradle.properties build.gradle settings.gradle
rg -ln "org.beehive.jitllm" --glob '*.java' .
```

The version is `jitllmVersion` in `gradle.properties`, used once in `build.gradle`'s
`project(':fornax-jitllm')` block as `io.github.beehive-lab:jitllm:${jitllmVersion}-jdk22plus`
(an `api` dependency). `-PjitllmVersion=X.Y.Z` on the command line overrides it, which is how to
try a version before editing the file.

The module (`org.liberationdata.fornax.jitllm`):

| class | role |
|---|---|
| `Engine` | the **only** class that touches jitllm's API: load, sessions, generate, embed, cancel, errors |
| `JitLlmModel` | public model; runs `Engine` in-process when the JVM has TornadoVM's options, else in a worker JVM |
| `TornadoJvm` | the worker's JVM options: the SDK's `tornado-argfile`, the Vector API, jitllm's switches |
| `JitLlmService` | the worker side of `JitLlmModel` |
| `JitLlmProvider` | chat and embeddings for `fornax server --engine jitllm` (not a `ServiceLoader` provider) |
| `ChatJson` | OpenAI request/reply mapping and what the engine refuses (tools, logprobs, penalties, ...) |

Outside the module, `fornax-cli` (`Chat.java`, `Server.java`, `Models.java`) and `fornax-server`
(`ProviderEngines`, `FornaxServer`) choose the engine and refuse what jitllm can't do.

Keep changes minimal and backend agnostic. The rules this integration already follows:

- **Only `Engine` imports jitllm**, and only from `org.beehive.jitllm.api`. A JVM that runs the
  model in a worker never loads jitllm, so a jitllm type anywhere else breaks that. Anything
  outside `api/**` is an engine internal, except the runtime types the API's own signatures
  expose: `runtime.backend.BackendId`, `runtime.policy.ExecutionPolicy` and
  `runtime.memory.MemoryPlan`.
- **Name no backend.** The worker gets `-Duse.tornadovm=true` and the SDK decides. An explicit
  `BackendId` that disagrees with the device the engine resolves is rejected, so naming CUDA stops
  it on an OpenCL or Metal SDK.
- **Fornax still needs a TornadoVM SDK.** jitllm's POM declares TornadoVM `provided`; a default
  jitllm *build* stages TornadoVM from Maven Central for its own launcher, but a library consumer
  gets no TornadoVM from the dependency. `TornadoJvm.home()` takes `-Dfornax.tornadovm.home` or
  `TORNADOVM_HOME`, and writes a `tornado-argfile` from the SDK's template when it has none. The
  SDK must be the TornadoVM release the jitllm POM names (or newer), for JDK 22+. When the bump
  raises it, update the "8.2.0 or newer" in `TornadoJvm`, its test (`TornadoJvmTest`), the
  `README.md` and `website/src/content/docs/docs/guides/jitllm.md`.
- **The worker mirrors the `jitllm` launcher.** `TornadoJvm.workerArgs()` sets
  `-Dtornado.tvm.maxbytecodesize` (`JitLlmModel.MAX_BYTECODE`, 65536), `--add-modules
  jdk.incubator.vector`, `-Duse.tornadovm=true`, and `-Dtornado.device.memory=14GB` unless set,
  and forwards every `-Djitllm.*` and `-Dtornado.*` property. Compare these with the new release's
  `jitllm` launcher (`--gpu-memory` default, the JVM options it adds); a new option the engine
  requires must reach the worker.
- **Each call starts from an empty context.** The request carries the whole conversation:
  `Engine.chat` calls `session.reset()` before every generation. Keep it so.
- **Leave the prefill policy to the engine.** `Engine` passes `ModelOptions` with at most a
  `contextLength`, so the engine picks batched prefill and native libraries on GPU. Setting an
  `executionPolicy` would force single-token prefill for every Fornax4j user.
- **Thinking.** For a model whose `capabilities().thinkingControl()` is true, `Engine` opens a
  session with `ThinkingMode.ENABLED`/`DISABLED` as the request asks (on by default, as
  llama.cpp), and replaces the session when a request asks for the other one.
  `opensInside` treats an architecture starting `deepseek_r1` as opening the reasoning in the
  prompt. A release that changes thinking defaults, templates or architecture names changes these.
- **Errors are matched, not just thrown.** `Engine.outOfMemory` looks for
  `InsufficientDeviceMemoryException` in the cause chain; `Engine.unsupported` turns an
  `IllegalStateException` whose message contains `GPUL-MOD-002` (no model for this architecture)
  into a 400. A renamed exception or error code silently turns these into 500s: check both.
- **Embeddings rely on `EmbeddingSession` details.** `Engine` counts one appended
  `<|endoftext|>` token when the vocabulary has it and keeps a 4-token margin, to refuse an input
  longer than the context before `EmbeddingSession` would cut it. To see that vocabulary it calls
  `embeddings.model().tokenizer().getSpecialTokens()`: `EmbeddingSession.model()` returns the
  internal `org.beehive.jitllm.model.Model`, so this one line depends on engine internals that
  `inspect-release.sh` does not diff (Fornax4j never imports them). Re-check it, and the
  release's `EmbeddingSession`, by hand.
- **A truncated reply is still a reply.** `MAX_TOKENS` and `CONTEXT_FULL` map to OpenAI's
  `"length"`, with the text generated so far. Only a `CONTEXT_FULL` with no generated tokens is
  a bad request (`rc=2`, the prompt does not fit).

When the release adds a capability (tool calling, logprobs, structured output, vision, a new
sampling option), Fornax4j still refuses it until someone implements both the request and the
response mapping in `ChatJson`/`Engine`/`JitLlmProvider`, with tests. That is a feature, not a
version bump: open a Fornax4j issue for it rather than folding it into the bump (their
`CONTRIBUTING.md` asks for an issue first for anything bigger than a bug fix). Keep the refusals
and the "What it doesn't cover" list in the jitllm guide accurate either way.

## 3. Validate

Use focused tests while iterating. Classify failures as integration, model behaviour, jitllm,
TornadoVM, or test harness.

Completion requires the entire sequence in
[whole-chain-validation.md](references/whole-chain-validation.md) for every claimed backend:

1. set up Java and the TornadoVM SDK
2. build fornax4j against the new jitllm
3. run the model-free build (`./gradlew build`)
4. run the module's GPU tests with a real model
5. run `fornax chat` and `fornax server` on `--engine jitllm`

Compilation or the model-free build alone does not complete the update: Fornax4j's CI never runs
a jitllm model, so step 4 and 5 are the only evidence the engine still works.

## 4. Curate and report

Update only the affected documentation, with commands that actually passed: the jitllm guide
(`website/src/content/docs/docs/guides/jitllm.md`), the `README.md` jitllm section, and the
module's Javadoc (`JitLlmModel`, `TornadoJvm`). Fornax4j's docs embed Java snippets from
`fornax-examples/src/snippets`; `./gradlew build` fails when a doc's block differs from its
snippet, and `./gradlew syncSnippets` rewrites the blocks.

Add a changelog fragment, not an edit to `CHANGELOG.md`: `changelog.d/<number>.changed.md`,
numbered by the issue (or the pull request when there is none), one `- ` entry wrapped at 120
columns, linking it as `([#N](https://github.com/liberation-data/fornax4j/issues/N))` (see
`changelog.d/README.md`). CI fails a change to shipped code without one.

Finish with:

```bash
./gradlew spotlessCheck
git diff --check
git status --short
```

Report the API changes, the exact JDK, TornadoVM SDK, backend, device and models tested, every
whole-chain result with test counts, failures, capabilities still refused, and files that must
not be committed (model paths, `build/`, local init scripts). The pull request description says
which tests ran on what hardware, as Fornax4j's `CONTRIBUTING.md` asks. Never check a PR
checklist item for tests that were not run.

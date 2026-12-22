---
name: update-spring-ai-integration
description: Update the Spring AI jitllm integration in spring-ai/ (jitllm-spring-ai, jitllm-spring-ai-autoconfigure, jitllm-spring-ai-spring-boot-starter) for a jitllm or Spring AI release, and bump what points at it. Use when adapting JitLlmChatModel to jitllm API or capability changes, bumping Spring AI / Spring Boot, validating JDK/TornadoVM combinations on a GPU, running the Spring Boot smoke app, updating spring-ai/README.md, or, after a jitllm release, bumping the jitllm version on the Spring AI community docs page (spring-projects/spring-ai) and in the examples app (mikepapadim/jitllm-spring-ai-examples). See also release-jitllm, update-langchain4j-integration and update-quarkus-langchain4j-integration.
---

# Update the Spring AI jitllm integration

Treat a version bump as an integration migration. Discover current repository state and preserve
unrelated changes.

## Inputs

Determine or ask for:

- the jitllm checkout (the integration is its `spring-ai/` directory) and, for docs changes, a
  spring-projects/spring-ai checkout (the jitLLM page is a community page there) and a
  mikepapadim/jitllm-spring-ai-examples checkout
- exact GGUF paths (a reasoning model such as `Qwen3-4B-Q8_0`, not `Qwen3-0.6B`, which is
  unreliable at calling tools, and a non-reasoning one such as `Llama-3.2-3B-Instruct-Q8_0`)
- the JDK lines (`jdk21`, `jdk22plus`) and backends to validate on: TornadoVM comes from Maven
  Central (`./mvnw package` stages it in `target/tornadovm`); a TornadoVM SDK only to test one

Never guess paths, versions, models, flags, or backends. To see which version each part names
against the latest releases on Maven Central:

```bash
.agents/skills/update-spring-ai-integration/scripts/check-versions.sh . /path/to/spring-ai /path/to/jitllm-spring-ai-examples
```

Which kind of update it is decides where to start:

- **jitllm released** (the integration shipped with it): step 5 only, unless the release changed
  the API the integration uses, which its CI would have caught before the release.
- **jitllm's API changed on `main`**: steps 1 to 4, in the same PR as the API change or right after.
- **Spring AI or Spring Boot released**: steps 2 to 4 with the new `spring-ai.version` /
  `spring-boot.version`; the next jitllm release ships it, then step 5.

## 1. Inspect the release

Read the jitllm changelog, release diff and `org.beehive.jitllm.api`. Confirm both artifacts with
the LangChain4j skill's script (it checks `-jdk21` is Java 21 and `-jdk22plus` Java 22 bytecode):

```bash
/path/to/jitllm/.claude/skills/update-langchain4j-integration/scripts/inspect-release.sh <version>
```

Check what changed in `GenerationRequest` (sampling, stop sequences, tools, events),
`GenerationResult` (finish reasons, tool calls, timings), `ChatMessage`/`ChatContent`/`ChatRole`,
`ModelOptions` and session lifecycle.

## 2. Inspect and update the integration

The integration lives in this repository, in `spring-ai/`: a Maven build of its own (the root pom
is not its parent) with three modules. Spring AI declined it as core modules (JDK 17 baseline, no
GPU runners) and lists it as a community-maintained integration instead, like Quixotic AI Jinfer.
Re-read the layout rather than assuming it:

```bash
rg -n "revision|tornadovm.release.version|spring-ai.version|spring-boot.version" spring-ai/pom.xml
ls spring-ai/*/src/main/java/org/beehive/jitllm/springai
```

- **The version is jitllm's.** `spring-ai/pom.xml` has its own `<revision>`, which
  `prepare-release.yml` sets together with the root pom's (and the coordinates in
  `spring-ai/README.md`), and `${jdk.version.suffix}` from the
  same `jdk21` / `jdk22plus` profiles. `scripts/set-tornadovm-release.sh` sets
  `tornadovm.release.version` in both poms. Do not bump them by hand.
- **Released with jitllm.** In each JDK leg, `deploy-maven-central.yml` installs jitllm and
  builds `spring-ai/` under `-P release` (javadoc, signing) before uploading either, so a broken
  integration stops the release before jitllm is public. If an upload fails after jitllm is on
  Central, rerun the workflow with `spring_ai_only` to publish only `spring-ai/`.
- **Tested with jitllm.** CI's `spring-ai-integration` job (Linux CUDA and OpenCL on JDK 21 and
  25, macOS Metal on JDK 21) runs `./mvnw -f spring-ai/pom.xml verify` and then
  `validate-spring-ai-integration.sh` on `Qwen3-0.6B-f16.gguf`, against the jitllm the job
  installed and the TornadoVM from Maven Central that build staged in `target/tornadovm`.
- **Spring AI and Spring Boot** are `spring-ai.version` / `spring-boot.version` in
  `spring-ai/pom.xml`, as published releases, never snapshots.
- **Property prefix:** `spring.ai.jitllm.chat.*`, and `spring.ai.model.chat=jitllm`
  (`JitLlmChatProperties.MODEL_ID`). Keep both. They are what users configure, and community
  integrations keep the `spring.ai.<name>` prefix (Jinfer uses `spring.ai.jinfer.chat.*`).
- **The Spring AI docs** live in spring-projects/spring-ai under
  `spring-ai-docs/src/main/antora/modules/ROOT/pages/integrations/models/jitllm/`. There is an
  `index.adoc` with the community note (`partial$community-note.adoc`) and a `chat.adoc`, plus rows
  in `nav.adoc`, `models/comparison.adoc`, `models/index.adoc` and `community/index.adoc`.
  `spring-ai/README.md` is the source of truth those pages link to. Keep them consistent.
  Spring AI enforces DCO, so commit there with `git commit -s`.

Rules this integration has already had to learn:

- **Import only `org.beehive.jitllm.api`** (plus `runtime.backend.BackendId` and the preflight's
  `runtime.memory.MemoryPlan`, both experimental). `JitLlmApiBoundaryTests` (ArchUnit) enforces
  it. Keep `@Experimental` types out of the public Spring API.
- **Never name a GPU backend.** `onGpu(true)` leaves `ModelOptions.backend` unset and requires
  `-Duse.tornadovm=true`; naming CUDA makes the engine reject an OpenCL or Metal SDK.
- **A `ChatModel` is stateless.** One session for the model's life, `reset()` before every
  request, the whole conversation every time. A session per request exhausts device memory.
- **Tool execution is not the model's.** Return `AssistantMessage.ToolCall`s with
  `TOOL_CALLS`; `ToolCallingAdvisor` executes them. Streaming with tools answers in one chunk.
- **A truncated response is still a response:** full text, `LENGTH`, a warning.
- **Publication:** the poms are flattened with `resolveCiFriendliesOnly`, so each JDK line's
  published POMs name the same line of jitllm and of each other. JDK 21 users take `-jdk21`
  throughout, with no exclusions.
- Every autoconfigure dependency on the model module must be `<optional>`, and the starter needs
  `spring-boot-starter`.
- **Thinking is load-time configuration.** jitllm keeps `ThinkingMode` off `GenerationRequest` by
  design; the adapter sets it on `ModelOptions` (`spring.ai.jitllm.chat.thinking`). A reasoning
  model spends `max-tokens` on thinking too: with the default 512, Qwen 3 can return an empty
  answer with `LENGTH`, which breaks structured output.
- **Reasoning is Spring AI's `ReasoningPart`.** `call()` returns it on the assistant message
  (`getReasoning()`); `stream()` sends it as chunks of their own, apart from the answer's, which
  `MessageAggregator` merges. GLM-4 and LFM2 open `<think>` in the prompt, so their output has only
  `</think>`: the stream filter holds back output for models with thinking control until it knows.
- **Not every chat format has tool calling** (Mistral and Phi-3 do not):
  `JitLlmChatModel.supportsToolCalling()` tells, and the tool ITs skip without it.
- **Preflight is a report.** `LocalModels.load` refuses nothing on a prediction; a configuration
  that does not fit fails while allocating, with `InsufficientDeviceMemoryException`. The adapter
  logs `LocalModels.preflight`'s plan, warns on a predicted overrun, and turns
  `InsufficientDeviceMemoryException` into a startup error. Those types are `@Experimental`: use
  them inside the adapter only.
- **One GPU model per JVM.** Closing a GPU model resets TornadoVM state another live GPU model uses
  (`reset() was called after warmup()`). Tests that need a second model load it on the CPU.

## 3. Validate

Spring AI publishes shared suites in `spring-ai-test`, which the integration runs:
`AbstractChatOptionsTests` (`JitLlmChatOptionsContractTests`) always, and
`AbstractToolCallingAdvisorIT` (`JitLlmToolCallingAdvisorIT`) with `TOOL_SUITE=true` and a real
model. On a Spring AI bump, check `spring-ai-test` for new abstract suites and subclass the ones
that apply. The tool-calling suite measures the model as much as the adapter: only Qwen3.8-27B of
the models tried passes all of it.

Completion requires every stage of [whole-chain-validation.md](references/whole-chain-validation.md)
for every claimed JDK/backend: build and checks, unit tests on the CPU, the real-model ITs on the
GPU through `tornado`, and the Spring Boot smoke app from the starter. Compilation or unit tests
alone do not complete the update. Classify failures as adapter, model behaviour, jitllm,
TornadoVM or harness.

## 4. Curate and report

Update `spring-ai/README.md`, and the Spring AI community pages if a capability, a property or
the coordinates changed, with properties and commands that actually passed. Finish with:

```bash
./mvnw -f spring-ai/pom.xml -Pspotless spotless:apply   # JDK 21: google-java-format breaks on 25
git diff --check
git status --short
```

Report the API changes, the exact JDK/backend/models and the counts each produced, the smoke-app
output, failures, unsupported capabilities, and publication caveats.

## 5. Bump the docs page and the examples after a release

Once a jitllm release is on Maven Central (`release-jitllm`'s `wait-for-central.sh` also waits for
the Spring AI starter), point the two things outside this repository at it. Every version comes
from the release tag: jitllm, and the Spring AI, Spring Boot and TornadoVM releases
`spring-ai/pom.xml` names there.

```bash
.agents/skills/update-spring-ai-integration/scripts/bump-published-version.py . X.Y.Z \
  --spring-ai /path/to/spring-ai --examples /path/to/jitllm-spring-ai-examples
```

It rewrites the jitllm, `tornado-api` and `spring-ai-bom` coordinates and the tested-against line
of `integrations/models/jitllm/chat.adoc`, and the examples' `pom.xml`, `run.sh` and README. It
commits nothing. Then:

- **Spring AI docs.** Build the page (`./mvnw -pl spring-ai-docs antora:antora`, no unresolved
  xrefs), commit with `git commit -s` (DCO) on a branch of your fork, and open a PR against
  spring-projects/spring-ai `main` titled like "Update the jitLLM community page to X.Y.Z". A
  community page changes only when its project releases, so keep it to the version and to what
  the release changed for users (properties, capabilities). The first page was #7540.
- **Examples.** Run them on the GPU against the released artifacts (`./run.sh`, a reasoning model
  such as Qwen3-4B and a non-reasoning one such as Llama-3.2-3B), update the sample output in the
  README if it changed, then commit and push.

Report the PR, the examples commit, and the models and speeds the examples ran with.


# Whole-chain validation

This is the verification source of truth. Run all five stages for every claimed backend.
Fornax4j's CI builds and publishes `fornax-jitllm` but never loads a jitllm model, so stages 4 and
5 are the only evidence that the engine still works after a bump.

## Inputs

```bash
export FORNAX_DIR=/path/to/fornax4j
export JITLLM_DIR=/path/to/jitllm
export JITLLM_VERSION=X.Y.Z                        # the version being moved to
export MODEL=/exact/path/to/Llama-3.2-1B-Instruct-Q8_0.gguf   # small, non-thinking, Q8_0
export THINKING_MODEL=/exact/path/to/Qwen3-0.6B-Q8_0.gguf       # a Qwen3: thinking on and off
export EMBED_MODEL=/exact/path/to/Qwen3-Embedding-0.6B-*.gguf   # optional, for /v1/embeddings
```

`MODEL` must not think (the chat test allows 16 tokens for a one-word answer) and must be Q8_0
(the embedding test runs it as an embedder, which jitllm supports for Q8_0 weights only). With
Qwen3-0.6B-f16 as `MODEL`, two GPU tests fail with no bug present. Never commit model paths.

## 1. Set up Java and the TornadoVM SDK

Fornax4j builds with JDK 25 (Gradle toolchain) for `--release 22`, and depends on
`jitllm:<version>-jdk22plus` only. Its worker JVM takes TornadoVM from an SDK, not from Maven
Central: use a `-jdk22plus` SDK of the TornadoVM release the jitllm POM names (the
`inspect-release.sh` output), for the backend being validated.

```bash
export JAVA_HOME=/path/to/jdk-25
export PATH="$JAVA_HOME/bin:$PATH"
export TORNADOVM_HOME=/path/to/tornadovm-<release>-jdk22plus-<backend>   # the SDK root: bin/, share/java/tornado

java -version
"$TORNADOVM_HOME/bin/tornado" --version
"$TORNADOVM_HOME/bin/tornado" --devices
ls "$TORNADOVM_HOME"/tornado-argfile*      # the worker's options come from it (or its .template)
test -f "$MODEL" && test -f "$THINKING_MODEL"
```

`sdk use` is interactive-only; from a non-interactive shell export `JAVA_HOME` and `PATH`.

## 2. Build fornax4j against the new jitllm

Try the version before editing `gradle.properties`; `-PjitllmVersion` overrides it:

```bash
cd "$FORNAX_DIR"
./gradlew :fornax-jitllm:compileJava :fornax-jitllm:compileTestJava -PjitllmVersion="$JITLLM_VERSION"
./gradlew -q :fornax-jitllm:dependencyInsight --configuration runtimeClasspath \
  --dependency io.github.beehive-lab:jitllm -PjitllmVersion="$JITLLM_VERSION"
```

Confirm it resolves `jitllm:$JITLLM_VERSION-jdk22plus`. For an unpublished jitllm, install it
from the jitllm checkout on JDK 25 (`./mvnw install -DskipTests`) and add `mavenLocal()` with an
init script (the validation script's `JITLLM_FROM_MAVEN_LOCAL=1`); Fornax4j's build lists only
Maven Central and its mirror. Never commit that.

Then set `jitllmVersion` in `gradle.properties` and make the code changes.

## 3. Run the model-free build

```bash
./gradlew build
```

Every module's tests, `spotlessCheck`, the doc snippets check and the Javadoc. This is what
Fornax4j's CI runs on each pull request; it needs no model and no SDK, and it must pass. It
covers `fornax-server`'s and `fornax-cli`'s jitllm refusals (`ProviderEnginesTest`,
`CommandsTest`), not the engine.

## 4. Run the module's GPU tests

```bash
"$JITLLM_DIR/.claude/skills/update-fornax4j-integration/scripts/validate-fornax4j-integration.sh" \
  "$FORNAX_DIR" "$JITLLM_VERSION"
```

It runs `./gradlew :fornax-jitllm:test -PjitllmModel=$MODEL -PjitllmThinkingModel=$THINKING_MODEL`
and passes only when Gradle succeeds, the JUnit reports show zero failures or errors, and
`JitLlmModelGpuTest` ran with nothing skipped: chat, streaming and `chatJson`, a stop sequence,
a prompt and an embedding input longer than the context, thinking turned off, a file jitllm has
no model for, and cancel. The test JVM has no TornadoVM options, so these run the model in a
**worker JVM** started from `TORNADOVM_HOME`: they test `TornadoJvm` too.

Use `--tests 'JitLlmModelGpuTest.<method>'` only to diagnose, then rerun the stage. Before
calling a GPU failure a regression, rerun the stage on the pinned jitllm version with the same
fixtures: a failure both versions share is the fixture or the test, not the bump.

Recorded as passing: jitllm 3.1.1 (Fornax4j pinned 3.1.0), JDK 25.0.2, TornadoVM 8.2.0
`-jdk22plus` Metal SDK on Apple silicon, `MODEL` Llama-3.2-1B-Instruct-Q8_0 and
`THINKING_MODEL` Qwen3-0.6B-Q8_0: 60 tests, `JitLlmModelGpuTest` 6 of 6.

## 5. Run the fornax command on --engine jitllm

Build the command (`native/build.sh <backend>` first, or `-Pfornax.cli.nativesVersion=<the
latest Fornax4j release>` to take its natives from Maven Central; see the README's build section):

```bash
cd "$FORNAX_DIR"
./gradlew :fornax-cli:installDist -PjitllmVersion="$JITLLM_VERSION"
export PATH="$PWD/fornax-cli/build/install/fornax-cli/bin:$PATH"
```

Chat, one shot:

```bash
fornax chat "$MODEL" "What is the capital of France? One word." --engine jitllm
```

The server, with chat (blocking and streaming) and, if given, embeddings:

```bash
fornax server -m "$MODEL" ${EMBED_MODEL:+-m "$EMBED_MODEL"} --engine jitllm --port 54154 &
server=$!
# wait for it to load the models, then:
curl -s localhost:54154/v1/models
curl -s localhost:54154/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hello in three words."}],"max_tokens":32,"temperature":0}'
curl -sN localhost:54154/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Count to five."}],"max_tokens":32,"stream":true}'
[ -n "${EMBED_MODEL:-}" ] && curl -s localhost:54154/v1/embeddings -H 'Content-Type: application/json' \
  -d "{\"model\":\"$(basename "$EMBED_MODEL" .gguf)\",\"input\":[\"a kiln\",\"a furnace\"]}"
kill "$server"
```

Use the model ids `/v1/models` lists if they differ from the file names. Startup alone is not a
pass: each request must return generated text (or vectors), the stream must end with
`data: [DONE]`, and the chat reply's `finish_reason` must be `stop` or `length`. Also check one
refusal still answers 400, not 500: a request with `"logprobs": true`.

## Record

Record the JDK, TornadoVM SDK (release, JDK line, backend), device, the resolved jitllm artifact,
the models, the model-free build result, the GPU test counts, and every command in stage 5 with
its result.

# Whole-chain validation

The verification source of truth. Run all five stages for every JDK/backend you claim.

## Inputs

```bash
export LANGCHAIN4J_DIR=/path/to/langchain4j
export DEMO_DIR=/path/to/gpullama3-langchain4j-demo   # a copy switched to langchain4j-jitllm
export MODEL=/exact/path/to/Qwen3-4B-Q8_0.gguf
```

Never commit a model path.

## 1. Java and TornadoVM

```bash
export JAVA_HOME=/path/to/jdk-21          # or a JDK 22+ (CI uses 25)
export TORNADOVM_HOME=/path/to/tornadovm-<version>-<backend>
export PATH="$JAVA_HOME/bin:$TORNADOVM_HOME/bin:$PATH"

java -version
"$TORNADOVM_HOME/bin/tornado" --version
"$TORNADOVM_HOME/bin/tornado" --devices
test -f "$MODEL"
```

The Java and TornadoVM lines must match: an SDK built with `make BACKEND=...` is the JDK 21
line, and one built with `make jdk22plus BACKEND=...` serves JDK 22 and up, which is what a
JDK 25 run needs. Export in the same shell command as whatever uses them — each tool call is
a fresh shell. `sdk use` is interactive-only; set `JAVA_HOME`/`PATH` explicitly instead.

## 2. Build the modules

```bash
cd "$LANGCHAIN4J_DIR"
./mvnw \
  -pl langchain4j-bom,langchain4j-agentic,langchain4j-jitllm \
  -am clean install \
  -DskipTests -DskipITs -Drevapi.skip=true

./mvnw -pl langchain4j-jitllm dependency:tree \
  -Dincludes=io.github.beehive-lab:jitllm
```

Confirm the resolved artifact ends in the suffix the active JDK implies — `-jdk21` on JDK 21,
`-jdk22plus` on JDK 22+. The module's own `jdk21`/`jdk22plus` profiles do that; there is no flag.

`attach-javadocs` runs with doclint on and warnings fatal. Every public and protected member
needs a comment, and a method with a return value needs `@return`. A missing one fails
`install`, not just the javadoc jar.

## 3. Run the suite

```bash
/path/to/jitllm/.claude/skills/update-langchain4j-integration/scripts/validate-langchain4j-integration.sh \
  "$LANGCHAIN4J_DIR"
```

The script runs the unit tests, then each IT class, in separate TornadoVM JVMs. The tests that
load a second model and do not fit the device budget next to the others run in a JVM of their own.
It prints the totals over all parts.

Three environment facts the suite depends on, all of which fail in ways that look like
adapter defects:

- `src/test/resources/tornado-jvm.args` must carry `--add-modules jdk.incubator.vector`.
  Without it every test dies in `FloatTensor`'s static initializer with
  `NoClassDefFoundError: jdk/incubator/vector/Vector`, before any assertion runs. The SDK's
  own flags do not supply it.
- The device budget in the same file is 20GB, for a 24GB device. Each IT class shares one model,
  and some tests load a second one; the device memory a closed model frees goes back to TornadoVM's
  buffer provider rather than to the driver. With a 4B model, a third load in one JVM fails with
  `[GPUL-MEM-001] The device ran out of memory`, or the streaming tests after it time out. Run a
  test that fails this way alone, in a fresh JVM, before calling it a failure, and add it to the
  isolated tests in the script. On a 24GB Mac the whole suite in one JVM also swaps for minutes
  without progress.
- JUnit on the module path depends on the TornadoVM SDK. SDKs from 8.3.1 on keep JUnit and the unit
  tests in `share/java/tornado-misc`, off the module path, and the suite needs no workaround. SDKs
  after 7.0.1 and before 8.3.1 have them on the module path, where the suite's classpath copies of
  JUnit cannot read their internals (`TestEngine with ID 'junit-vintage' failed to discover tests`,
  `IllegalAccessError: ... does not export org.junit.platform.commons.util`); langchain4j#7295 worked
  around that with `--add-modules org.junit.jupiter.params` in `tornado-jvm.args` and
  `--exclude-engine=junit-vintage` in the `run-tests` profile. On 8.3.1 that `--add-modules` stops
  the JVM from starting (`FindException: Module org.junit.jupiter.params not found`), so
  langchain4j#7719 removes both.

The run-tests JVM sets `-Duse.tornadovm=true`, so a unit test that asserts `onGPU(true)` fails
without TornadoVM must be disabled there (`@DisabledIfSystemProperty`), not counted as a failure.

To run one inherited test, select its class and filter by method name; `--select-method`
does not find a method declared in LangChain4j's abstract base class:

```bash
../mvnw -P run-tests "-Dit.selection=--select-class=dev.langchain4j.model.jitllm.JitLLMChatModelIT \
  --include-methodname=.*should_execute_a_tool_then_answer.*"
```

### The inherited tests measure the model as much as the adapter

Several of LangChain4j's shared contract tests assert model behaviour. Which of them pass
depends on the fixture.

The ITs build their models with `.think(false)`, and jitllm rejects `ThinkingMode.DISABLED`
for a model without a reasoning phase (`thinkingMode(DISABLED) was requested, but LLAMA_3 has
no reasoning phase to control`). Until the ITs set it only for thinking models, use a
fixture with a reasoning phase, such as Qwen3; a Llama fixture fails every generating test
on that error, not on its output.

### The fixture is Qwen3-4B

Validate on `Qwen3-4B-Q8_0`, or a larger Qwen3 where the device has room for two of them. Do not use
`Qwen3-0.6B`: it decides on its own whether to call a tool and often answers instead, so
`should_execute_a_tool_then_answer` fails on it, sync and streaming, with no bug present (seen on
jitllm 1.0.2 to 3.3.0).

Measured with the script's selection, unit tests included; re-measure on the current release
before relying on it:

| jitllm / TornadoVM | Fixture | Result |
| --- | --- | --- |
| 3.3.0 / 8.3.1 | `Qwen3-4B-Q8_0` | 84/84 on JDK 25 Metal and JDK 21 Metal (Apple M4 Pro); 3 skipped |
| 1.0.0 / 7.0.1 | `Llama-3.2-3B-Instruct-Q8_0` | 36/42: the six tool tests call the tool correctly, but the final answer lacks the expected text |

The tests that make the model call a tool are the inherited `should_execute_*tool*` methods,
in both IT classes: with arguments, without arguments, and several in parallel. The fourth,
with a JSON response schema, is skipped, because the adapter does not combine tools with a
schema. To iterate on them alone (about a minute on an M4 Pro):

```bash
cd "$LANGCHAIN4J_DIR/langchain4j-jitllm"
../mvnw -P run-tests \
  "-Dit.selection=--select-class=dev.langchain4j.model.jitllm.JitLLMChatModelIT \
  --select-class=dev.langchain4j.model.jitllm.JitLLMStreamingChatModelIT \
  --include-methodname=.*should_execute.*tool.*"
```

Before recording a failure as an adapter defect, establish which it is: rerun the test on the
CPU (`-Duse.tornadovm=false` in a copy of `tornado-jvm.args`) and on the previous release in a
separate worktree. Identical output on both points to the model. Tool transport is covered
deterministically by `JitLLMConversionsTest`, whatever a given fixture emits.

**Report the fixture with the counts.**

## 4. Build the demos

```bash
cd "$DEMO_DIR"
mvn clean package dependency:build-classpath -Dmdep.outputFile=cp.txt -DskipTests
mvn dependency:tree \
  -Dincludes=dev.langchain4j:langchain4j-jitllm,io.github.beehive-lab:jitllm
```

Confirm the local artifacts resolved rather than a stale release. Do not commit `cp.txt`.

## 5. Run the demos

Read the current commands and classes first — do not reuse remembered ones:

```bash
cd "$DEMO_DIR"
rg -n "tornado|--params|public static void main" README.md src/main/java
```

Run basic chat, streaming chat, the capability this release changed, and any long-running
demo through to its end. Startup is not a pass: each demo must perform inference and reach
its expected end.

The demo repository still targets `langchain4j-gpu-llama3`. Validate on a copy: set
`langchain4j.version` to the LangChain4j snapshot you built, switch the dependency to
`langchain4j-jitllm`, the imports to `dev.langchain4j.model.jitllm.JitLLM*`,
`agentBuilder(...).outputName(...)` to `outputKey(...)`, and pass `MODEL` as the model path.
Delete the `printLastMetrics()` calls in `_1_ChatExample` and `_2_StreamingExample`: that
method belongs to the GPULlama3 adapter, and the JitLLM adapter has never had it.

Launch with `tornado --jvm="-Duse.tornadovm=true --add-modules jdk.incubator.vector ..."`, and
add `--enable-preview` on JDK 21. `TicTacToeAgenticGame` takes `--gpu-model` and `--cpu-model`
and runs one model on each, so it covers the CPU path too.

## Record

Java and TornadoVM versions, backend and device, resolved dependencies, the fixture, test
counts with the fixture that produced them, build results, and every demo command with its result.

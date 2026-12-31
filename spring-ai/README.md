# jitLLM for Spring AI

A [Spring AI](https://docs.spring.io/spring-ai/reference/) `ChatModel`, `StreamingChatModel` and
`EmbeddingModel` backed by jitLLM, with Spring Boot auto-configuration and a starter. GGUF models run inside your
application's JVM, on the CPU or, through [TornadoVM](https://github.com/beehive-lab/TornadoVM),
on a GPU (CUDA, OpenCL or Metal). It needs no inference server, container or Python runtime.

This integration is maintained in the jitLLM repository and released with jitLLM. Spring AI lists
it as a community-maintained integration. Report problems in
[jitLLM's issue tracker](https://github.com/beehive-lab/jitllm/issues).

| Artifact | Contents |
|---|---|
| `io.github.beehive-lab:jitllm-spring-ai` | `JitLlmChatModel`, `JitLlmChatOptions`, `JitLlmEmbeddingModel` (package `org.beehive.jitllm.springai`) |
| `io.github.beehive-lab:jitllm-spring-ai-autoconfigure` | auto-configuration, `spring.ai.jitllm.chat.*` and `spring.ai.jitllm.embedding.*` |
| `io.github.beehive-lab:jitllm-spring-ai-spring-boot-starter` | the two above, plus `ChatClient`, tool calling and chat memory auto-configuration |

## Prerequisites

- **JDK 21 or newer**, started with `--add-modules jdk.incubator.vector`. On JDK 21 you also
  need `--enable-preview`.
- **Spring Boot 4.2 and Spring AI 2.1.** The integration is built and tested against Spring Boot
  `4.2.0` and Spring AI `2.1.0`.
- **A GGUF model** (FP16, Q8_0 or Q4_0) of a family jitLLM supports, such as Llama 3, Mistral,
  Qwen 2.5 and 3, Phi-3, IBM Granite, Gemma 4 or DeepSeek-R1-Distill.
- **For GPU inference** install the vendor driver and matching libraries. Use the TornadoVM runtime
  and driver jars from Maven Central as in the [runnable ChatClient example](../examples/local-ai),
  or a [TornadoVM SDK](https://www.tornadovm.org/downloads) for your JDK and GPU backend.

Like jitLLM itself, each release comes in two JDK lines. Use **one suffix for every jitLLM
artifact**, and each line brings in the jitLLM of the same line:

| JDK | Version |
|---|---|
| 22 and newer | `<version>-jdk22plus` |
| 21 | `<version>-jdk21` |

## Auto-configuration

Maven:

```xml
<properties>
    <!-- the jitLLM release; -jdk21 on JDK 21 -->
    <jitllm.version>3.3.0-jdk22plus</jitllm.version>
</properties>

<dependencyManagement>
    <dependencies>
        <dependency>
            <groupId>org.springframework.ai</groupId>
            <artifactId>spring-ai-bom</artifactId>
            <version>2.1.0</version>
            <type>pom</type>
            <scope>import</scope>
        </dependency>
    </dependencies>
</dependencyManagement>

<dependencies>
    <dependency>
        <groupId>io.github.beehive-lab</groupId>
        <artifactId>jitllm-spring-ai-spring-boot-starter</artifactId>
        <version>${jitllm.version}</version>
    </dependency>
</dependencies>
```

Gradle:

```groovy
dependencies {
    implementation platform('org.springframework.ai:spring-ai-bom:2.1.0')
    implementation 'io.github.beehive-lab:jitllm-spring-ai-spring-boot-starter:3.3.0-jdk22plus'
}
```

For GPU inference from Maven Central, use [the runtime and driver dependencies](../examples/local-ai/pom.xml)
and select the driver for your GPU. These bring in the API transitively. If you use the SDK, its
launcher supplies these modules. For a CPU-only application without the SDK, jitLLM still needs
TornadoVM's array types. Add `tornado-api` with `runtime` scope as follows.

```xml
<dependency>
    <groupId>io.github.beehive-lab</groupId>
    <artifactId>tornado-api</artifactId>
    <version>8.3.1-jdk22plus</version> <!-- 8.3.1-jdk21 on JDK 21 -->
    <scope>runtime</scope>
</dependency>
```

The chat model is created when `spring.ai.jitllm.chat.model-path` or
`spring.ai.jitllm.chat.model-url` is set:

```properties
spring.ai.jitllm.chat.model-url=hf://unsloth/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf
```

### Chat properties

The prefix is `spring.ai.jitllm.chat`.

| Property | Description | Default |
|---|---|---|
| `spring.ai.model.chat` | Selects the chat model. Set it to `jitllm`, or leave it unset. Any other value disables this auto-configuration. | - |
| `spring.ai.jitllm.chat.model-path` | The GGUF model file to load. Set this or `model-url`. | - |
| `spring.ai.jitllm.chat.model-url` | The GGUF model to download once into the cache directory: an `https` URL, or `hf://<owner>/<repository>/<file>.gguf` for a file on a Hugging Face repository's `main` branch. Set this or `model-path`. | - |
| `spring.ai.jitllm.chat.cache-directory` | Where downloaded models are kept. | `~/.cache/jitllm/models` |
| `spring.ai.jitllm.chat.hugging-face-token` | A Hugging Face access token, for gated or private models. It is sent only to Hugging Face, for an `hf://` `model-url`. | - |
| `spring.ai.jitllm.chat.thinking` | Whether a model with a reasoning phase, such as Qwen 3, uses it: `default` (the model's own behaviour), `enabled` or `disabled`. A model that cannot represent the control rejects `enabled` and `disabled`. | `default` |
| `spring.ai.jitllm.chat.model-name` | The model name reported in response metadata. | the model file name |
| `spring.ai.jitllm.chat.on-gpu` | Run on a GPU through TornadoVM. Start the JVM with `-Duse.tornadovm=true` and a TornadoVM driver. | `false` |
| `spring.ai.jitllm.chat.context-length` | The context length to allocate, in tokens. `0` uses the model's own. | `0` |
| `spring.ai.jitllm.chat.max-tokens` | The maximum number of tokens to generate. | `512` |
| `spring.ai.jitllm.chat.temperature` | The sampling temperature. | `0.1` |
| `spring.ai.jitllm.chat.top-p` | The nucleus sampling probability mass. | `0.95` |
| `spring.ai.jitllm.chat.seed` | The sampling seed. | - |
| `spring.ai.jitllm.chat.stop-sequences` | Sequences that stop generation when they appear in the output. | - |

`ChatOptions` accepts `topK`, `frequencyPenalty` and `presencePenalty`, but jitLLM ignores them
because its sampler does not support them. You can override the sampling properties (`max-tokens`,
`temperature`, `top-p`, `seed`, `stop-sequences`) per request with `JitLlmChatOptions`. The other
properties are fixed when the model loads.

A downloaded model goes to `<cache-directory>/<owner>/<repository>/<file>`, or to
`<cache-directory>/<host>/<path>` for an `https` URL. The download is written to a `.part` file
first and moved into place only once it is complete. Later starts use the cached copy.

## Embeddings

The starter also provides an `EmbeddingModel`, so a `VectorStore` and retrieval-augmented
generation work with jitLLM alone. Name an embedding model, such as Qwen3-Embedding, and Spring AI
injects a `JitLlmEmbeddingModel` wherever an `EmbeddingModel` is needed:

```properties
spring.ai.jitllm.embedding.model-url=hf://Qwen/Qwen3-Embedding-0.6B-GGUF/Qwen3-Embedding-0.6B-Q8_0.gguf
```

```java
@Bean
VectorStore vectorStore(EmbeddingModel embeddingModel) {
    return SimpleVectorStore.builder(embeddingModel).build();
}
```

The embedding model is configured apart from the chat model, and each loads only when its own
`model-path` or `model-url` is set. A text's vector is the model's final hidden state at its last
token, L2-normalised (last-token pooling), as Qwen3-Embedding is trained. jitLLM computes
embeddings **on the GPU only**: the JVM must be started through TornadoVM with
`-Duse.tornadovm=true` (see [Running on a GPU](#running-on-a-gpu)). The chat and embedding models
then share the GPU, so the device memory budget must hold both.

### Embedding properties

The prefix is `spring.ai.jitllm.embedding`.

| Property | Description | Default |
|---|---|---|
| `spring.ai.model.embedding` | Selects the embedding model. Set it to `jitllm`, or leave it unset. Any other value disables this auto-configuration. | - |
| `spring.ai.jitllm.embedding.model-path` | The GGUF embedding model file to load. Set this or `model-url`. | - |
| `spring.ai.jitllm.embedding.model-url` | The GGUF model to download once into the cache directory, as for the chat model. Set this or `model-path`. | - |
| `spring.ai.jitllm.embedding.cache-directory` | Where downloaded models are kept. | `~/.cache/jitllm/models` |
| `spring.ai.jitllm.embedding.hugging-face-token` | A Hugging Face access token, for gated or private models. | - |
| `spring.ai.jitllm.embedding.model-name` | The model name reported in response metadata and observations. | the model file name |
| `spring.ai.jitllm.embedding.context-length` | The context length to allocate, in tokens: the longest text embedded whole. Longer texts are truncated. `0` uses the model's own, often 32K tokens, with device memory to match. | `2048` |

Vectors have the model's own width (1024 for Qwen3-Embedding-0.6B). `EmbeddingOptions.dimensions`
does not change it. Texts are embedded one at a time.

## Tool calling

jitLLM uses the model's own chat template to offer tools and to parse the calls the model makes.
The calls come back as `AssistantMessage.ToolCall`s, which Spring AI's tool calling then executes.
Tool calling needs a chat format that supports it, as Llama 3, Qwen 3, Gemma 4, IBM Granite and
LFM2 do. Mistral and Phi-3 do not, and a request that offers them tools fails with an
`UnsupportedOperationException`; `JitLlmChatModel.supportsToolCalling()` tells which a model is.
Forced tool choice is not supported, and neither are tools combined with a JSON response format.
When a request offers tools, a streaming call returns the response in a single chunk, because the
calls are only known once generation ends.

## Thinking

For reasoning models such as Qwen 3, the content of `<think>` blocks is removed from the answer and
returned as the assistant message's `ReasoningPart`s, which `getReasoning()` returns and `getText()`
leaves out. A stream sends the reasoning as chunks of its own, with a `ReasoningPart` and no text,
so `ChatClient.stream().content()` returns only the answer and `MessageAggregator` collects the
reasoning apart from it. Set `spring.ai.jitllm.chat.thinking=disabled` to skip the reasoning phase.
jitLLM treats the reasoning mode as model configuration, so it is set when the model loads rather
than per request.

The reasoning counts toward `max-tokens`. With the default of 512, a reasoning model can spend the
whole budget thinking and return an empty answer with finish reason `LENGTH`, which breaks
structured output in particular. Raise `max-tokens` (2048 suits Qwen 3) or disable thinking.

## Running on a GPU

Set `spring.ai.jitllm.chat.on-gpu=true`. With the runtime and driver on the class path, run
`examples/local-ai/run spring` from the repository root for a complete example. The [launcher](../examples/local-ai/run)
shows the JVM options and the [application](../examples/local-ai/spring/src/main/java/demo/Chat.java)
shows how to obtain the auto-configured `ChatClient.Builder`.

With the SDK, start the application through TornadoVM's launcher.

```bash
tornado --jvm="-Duse.tornadovm=true --add-modules jdk.incubator.vector -Dtornado.device.memory=8GB" \
  -cp "target/classes:$(cat cp.txt)" com.example.Application
```

Response metadata reports `on-gpu`, plus the prompt and generated token rates. Before the model
loads on the GPU, its device memory is predicted from the model's metadata, logged, and compared
with TornadoVM's budget, `-Dtornado.device.memory`. A predicted overrun is logged as a warning.

A model that runs out of device memory fails with an `IllegalStateException` that names what to
change: a larger budget, a shorter context, or a smaller or more quantized model. It fails at
startup, or on the first request on backends that build the execution plan at that point.

Load only one GPU model per JVM. Closing a GPU model resets TornadoVM state that another GPU
model in the same JVM still uses.

## Manual configuration

`JitLlmChatModel` loads the model when it is built. Depend on `jitllm-spring-ai` instead of the
starter, and close the model when you are done with it:

```java
try (JitLlmChatModel chatModel = JitLlmChatModel.builder()
        .modelPath(Path.of("/models/Qwen3-0.6B-F16.gguf"))
        .onGpu(true)
        .defaultOptions(JitLlmChatOptions.builder().temperature(0.2).build())
        .build()) {
    String answer = ChatClient.create(chatModel).prompt("Tell me a joke").call().content();
}
```

## Building and testing

This directory is a Maven build of its own, released with jitLLM at the same version:

```bash
./mvnw -q install -DskipTests            # jitLLM itself, into ~/.m2
./mvnw -f spring-ai/pom.xml verify       # unit tests on the CPU; real-model ITs need MODEL=<gguf>
```

Spring AI's shared tool-calling suite (`AbstractToolCallingAdvisorIT`, in
`JitLlmToolCallingAdvisorIT`) also runs when `TOOL_SUITE=true`. It is opt-in because it needs a
model that fills in the latitude and longitude its weather tool requires: Qwen3.8-27B passes it,
while Qwen 3 up to 4B asks the user for them instead.

To run the unit tests and the real-model ITs on a GPU, with the TornadoVM that `./mvnw package`
stages from Maven Central in `target/tornadovm` (`JITLLM_BACKEND=metal|cuda|opencl` picks the
backend):

```bash
./mvnw -q -DskipTests package
.agents/skills/update-spring-ai-integration/scripts/validate-spring-ai-integration.sh \
  . "$JAVA_HOME" "" /models/Qwen3-0.6B-F16.gguf
```

Without `target/tornadovm`, it runs from the TornadoVM SDK given in place of `""`, such as
`"$TORNADOVM_HOME"`.

Export `EMBEDDING_MODEL=<embedding gguf>` as well (Qwen3-Embedding-0.6B, say) to run the embedding
ITs, which need the GPU.

CI runs both on every push, on CUDA and OpenCL on Linux, and on Metal on macOS.

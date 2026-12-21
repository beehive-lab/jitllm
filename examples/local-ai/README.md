# Five ways to run the same local model in Java

Ask a question with Spring AI, check a quote with LangChain4j or expose a local endpoint. All five examples use the same Qwen3 0.6B Q8_0 file, jitLLM 3.3.0 and TornadoVM 8.3.1. The GPU runtime comes from Maven Central. The chat and file examples run inside the application JVM.

From the repository root, with a **JDK 25** on `PATH` and in `JAVA_HOME`, Bash, curl, a GPU and its driver, run

```bash
cd examples/local-ai
./run spring "Which city is the capital of France?"
```

The first run downloads a [610 MiB GGUF](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/tree/50968a4468ef4233ed78cd7c3de230dd1d61a56b) and Maven dependencies. The launcher checks the model's SHA-256 before use. Subsequent runs reuse it in `.models/`. The [original Qwen model](https://huggingface.co/Qwen/Qwen3-0.6B) uses Apache 2.0. Network access is needed for setup. Prompts and file contents go to the local model. Review model output before relying on it.

| Try | Java entry point | Short terminal replay |
|---|---|---|
| `./run spring` | [Spring AI ChatClient](spring/src/main/java/demo/Chat.java) | [Interactive prompt](../../docs/local-ai/spring.mp4) |
| `./run documents` | [LangChain4j ChatModel](documents/src/main/java/demo/Notes.java) | [Check a quote](../../docs/local-ai/documents.mp4) |
| `./run code` | [jitLLM session](code/src/main/java/demo/Explain.java) | [Explain a Java loop](../../docs/local-ai/code.mp4) |
| `./run quarkus` | [Quarkus REST resource](quarkus/src/main/java/demo/Question.java) | [Local POST](../../docs/local-ai/quarkus.mp4) |
| `./run serve` | [JBang launcher](../../JitllmCli.java) | [OpenAI-compatible call](../../docs/local-ai/serve.mp4) |

The replays use actual console output with waits and diagnostic messages omitted. The first request includes model loading and JIT compilation. For measured latency, throughput and GPU memory see the [comparison with llama.cpp and Ollama](BENCHMARK.md).

## Use your own input

- **Spring AI 2.1.0 with Spring Boot 4.2.0** uses the community-maintained [starter](../../spring-ai/README.md). Without a question the process stays open for additional prompts. Each turn is independent. Type `/quit` to close the application context and release the model.
- **LangChain4j 1.25.0-beta35** reads [a short text file](documents/notes.txt) and accepts a nonempty, case-sensitive substring of the file as a quote. This check verifies the words, but a quote can still be irrelevant. The example sends the full excerpt in a single prompt. Use UTF-8 and keep it within 1,200 bytes and the question within 300 bytes.
- **The Java API** reads up to 1,500 bytes of source text and asks for a one-sentence explanation. It never compiles or executes the supplied file.

```bash
./run documents documents/notes.txt "Where is the code review?"
./run documents documents/notes.txt "What is the cafeteria's lunch menu?"
./run code code/Sum.java
```

In the test run, the first command quoted `The code review is in Room 42.` and the second returned `No matching quote. Check the original notes.`

## Use a local HTTP endpoint

Run one service at a time. Keep these unauthenticated examples on loopback. Stop the server with Ctrl+C before starting the next one.

**Quarkus 4.0.1** uses the [Quarkus LangChain4j jitLLM extension 2.0.0](quarkus/pom.xml). Start `./run quarkus` and in a second terminal run

```bash
curl -fsS http://127.0.0.1:8081/ask \
  -H 'Content-Type: text/plain' -d 'What is the capital of France?'
```

The endpoint handles one request at a time and accepts 1–400 characters. The launcher verifies the model and populates the extension's version-specific cache **before** Maven packages the app. If you change models or upgrade the extension, check the [configuration](quarkus/src/main/resources/application.properties), cache layout and digest together.

**OpenAI-compatible chat** also needs [JBang](https://www.jbang.dev/download/). Start `./run serve`, then in a second terminal run

```bash
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3-0.6B-Q8_0","messages":[{"role":"user","content":"What is the capital of France? /no_think"}],"temperature":0,"max_tokens":48}'
```

## Hardware and checks

- Tested on Linux with JDK 25.0.2, an RTX 4090 and CUDA 12.6. Install a compatible driver and CUDA toolkit including NVRTC. The launcher selects CUDA on a visible NVIDIA GPU, Metal on Apple silicon and OpenCL otherwise. Override with `BACKEND=opencl ./run spring` or `BACKEND=metal ./run code`. Check the selected driver and available memory on your machine. Each Maven example sets a 4 GB TornadoVM budget. The JBang server uses the settings in `JitllmCli.java`.
- To verify the model alone, use `./run model`. The expected SHA-256 is `e150ed544dfe6016930c026a93913a5e3184181ebfe6ab2223ae01dd0491784c`. On a mismatch, move the file aside and fetch it again. The launcher checks it on every run.
- Run `./smoke.sh` with JBang installed and ports 8080 and 8081 free to check the five paths, a short CLI benchmark and a one-shot prompt. The expected wording can vary across devices. For a smaller GPU check [run the TornadoVM challenge](https://github.com/beehive-lab/TornadoVM/discussions/1478).

/*
 * Copyright (c) 2024-2026, APT Group, Department of Computer Science,
 * The University of Manchester.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 */
package org.beehive.jitllm.server;

import static org.beehive.jitllm.model.loader.ModelLoader.loadModel;

import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;
import java.io.IOException;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicLong;
import org.beehive.jitllm.api.ChatContent;
import org.beehive.jitllm.api.ChatMessage;
import org.beehive.jitllm.api.FinishReason;
import org.beehive.jitllm.api.LocalModel;
import org.beehive.jitllm.api.LocalModels;
import org.beehive.jitllm.api.ModelOptions;
import org.beehive.jitllm.integration.cli.StartupDiagnostics;
import org.beehive.jitllm.model.Model;

/**
 * OpenAI-compatible HTTP server for jitllm, built on the JDK {@link HttpServer} (no external
 * dependencies). Exposes the loaded model behind the endpoints an OpenAI client already speaks:
 *
 * <ul>
 *   <li>{@code POST /v1/chat/completions} — chat, streaming (SSE) or full JSON.
 *   <li>{@code POST /v1/completions} — text completion (prompt as a single user turn).
 *   <li>{@code GET /v1/models} — the one served model, with the context length it was loaded with,
 *       so a client can size its token budget instead of guessing.
 *   <li>{@code GET /health} — liveness.
 * </ul>
 *
 * <p>Generation is serialized on a single {@link InferenceService} (the GPU is one context); HTTP
 * accept is multi-threaded so clients queue cleanly. Run:
 *
 * <pre>
 *   java. org.beehive.jitllm.server.OpenAIServer --model model.gguf --port 8080 --gpu
 * </pre>
 *
 * <p>{@code --ctx N} sizes the KV cache and therefore the context the server advertises. It
 * defaults to the model's own, which is what {@code ModelOptions} means by 0 and what the loaders
 * already clamp a larger request down to.
 */
public final class OpenAIServer implements AutoCloseable {

    /**
     * Either path, behind one call. The engine-backed service batches several conversations; the
     * original serializes them behind a lock. The HTTP handlers do not need to know which.
     * Package-private so the wire format can be tested without a model.
     */
    interface Generator extends AutoCloseable {
        InferenceService.Result generate(
                InferenceService.Request request, java.util.function.Consumer<String> onToken);

        default boolean greedyOnly() {
            return false;
        }

        @Override
        void close();
    }

    /** Reported when the context length is not known — {@code /v1/models} then omits it. */
    static final int UNKNOWN_CONTEXT_LENGTH = 0;

    private final Generator service;
    private final String servedModel;
    private final boolean gpu;
    private final int contextLength;
    private int port;
    private HttpServer http;
    private java.util.concurrent.ExecutorService httpWorkers;
    private LocalModel ownedModel;

    /** {@code POST /v1/systemone}; null when the serving mode cannot host a decision session. */
    private SystemOneService systemOne;

    /**
     * {@code POST /v1/embeddings}; null unless the server was started with {@code --embeddings}.
     */
    private org.beehive.jitllm.api.EmbeddingSession embeddings;

    private final Object embeddingsLock = new Object();

    private final ServerMetrics metrics = new ServerMetrics();

    private boolean closed;
    private final AtomicLong seq = new AtomicLong();

    public OpenAIServer(InferenceService service, String servedModel, boolean gpu) {
        this(wrap(service), servedModel, gpu, UNKNOWN_CONTEXT_LENGTH);
    }

    /**
     * @param contextLength tokens the model was loaded with, advertised on {@code /v1/models}; 0
     *     when unknown, which omits the field rather than publishing a zero a client would believe
     */
    public OpenAIServer(
            InferenceService service, String servedModel, boolean gpu, int contextLength) {
        this(wrap(service), servedModel, gpu, contextLength);
    }

    /** Engine-backed: concurrent requests share one batch instead of one lock. */
    public OpenAIServer(EngineInferenceService service, String servedModel, boolean gpu) {
        this(wrap(service), servedModel, gpu, UNKNOWN_CONTEXT_LENGTH);
    }

    /** Engine-backed, advertising the context length the batch was sized for. */
    public OpenAIServer(
            EngineInferenceService service, String servedModel, boolean gpu, int contextLength) {
        this(wrap(service), servedModel, gpu, contextLength);
    }

    private static Generator wrap(InferenceService delegate) {
        return new Generator() {
            @Override
            public InferenceService.Result generate(
                    InferenceService.Request request, java.util.function.Consumer<String> onToken) {
                return delegate.generate(request, onToken);
            }

            @Override
            public void close() {
                delegate.close();
            }
        };
    }

    private static Generator wrap(EngineInferenceService delegate) {
        return new Generator() {
            @Override
            public InferenceService.Result generate(
                    InferenceService.Request request, java.util.function.Consumer<String> onToken) {
                return delegate.generate(request, onToken);
            }

            @Override
            public boolean greedyOnly() {
                return true;
            }

            @Override
            public void close() {
                delegate.close();
            }
        };
    }

    OpenAIServer(Generator service, String servedModel, boolean gpu, int contextLength) {
        this.service = service;
        this.servedModel = servedModel;
        this.gpu = gpu;
        this.contextLength = contextLength;
    }

    /**
     * The context length to load and advertise, following the rule the model loaders already use: a
     * positive request is honoured but never beyond what the model itself supports, and anything
     * else means the model's own.
     *
     * @param requested the {@code --ctx} value, or 0 when the flag was not given
     * @param modelContextLength the context length the model declares
     */
    /**
     * The loaders' spelling of a requested window: they take {@code -1} for "the model's own", and
     * serve's {@code 0} means the same. Passing 0 through sized a zero-block key/value pool.
     */
    static int loaderContextLength(int requested) {
        return requested > 0 ? requested : -1;
    }

    static int resolveContextLength(int requested, int modelContextLength) {
        return requested > 0 ? Math.min(requested, modelContextLength) : modelContextLength;
    }

    /**
     * Characters per token assumed when checking a prompt against the window.
     *
     * <p>An exact count needs the tokenizer, and this package cannot reach one: the facade path
     * holds a {@link org.beehive.jitllm.api.LocalModel}, whose surface is identity and
     * configuration only. Four is deliberately generous — real text, and code especially, tokenizes
     * to *more* tokens than this predicts — so the estimate errs toward accepting. It therefore
     * catches a prompt that is grossly over the window and lets a marginal one through to the
     * engine, which is the right way round for a guard that must never refuse a request that would
     * have worked.
     */
    static final int ESTIMATED_CHARS_PER_TOKEN = 4;

    /**
     * Why this request cannot be served, or {@code null} when it can.
     *
     * <p>Every check here is one that used to be absent, and each absence produced a failure that
     * looked like something else: a model name nobody validated meant a client asking for model A
     * was answered by model B with no indication; a prompt past the window was accepted, ground for
     * hours, and returned a successful response with an empty completion.
     *
     * @param requestedModel the request's {@code model} field, or {@code null} when absent
     * @param servedModel the one model this server loaded
     * @param maxTokens the request's output cap
     * @param promptChars total characters of prompt content
     * @param contextLength the window, or 0 when unknown (every context check is then skipped)
     */
    static String validationError(
            String requestedModel,
            String servedModel,
            int maxTokens,
            int promptChars,
            int contextLength) {
        if (requestedModel != null
                && !requestedModel.isBlank()
                && !requestedModel.equals(servedModel)) {
            return "This server serves '"
                    + servedModel
                    + "', not '"
                    + requestedModel
                    + "'. One model is loaded per process; GET /v1/models reports which.";
        }
        if (contextLength <= 0) {
            return null;
        }
        if (maxTokens >= contextLength) {
            return "max_tokens "
                    + maxTokens
                    + " leaves no room for a prompt in a context of "
                    + contextLength
                    + " tokens.";
        }
        int estimatedPromptTokens = promptChars / ESTIMATED_CHARS_PER_TOKEN;
        if (estimatedPromptTokens >= contextLength) {
            return "prompt is about "
                    + estimatedPromptTokens
                    + " tokens ("
                    + promptChars
                    + " characters), which does not fit a context of "
                    + contextLength
                    + " tokens.";
        }
        if (estimatedPromptTokens + maxTokens >= contextLength) {
            return "prompt (about "
                    + estimatedPromptTokens
                    + " tokens) plus max_tokens "
                    + maxTokens
                    + " exceeds the context of "
                    + contextLength
                    + " tokens.";
        }
        return null;
    }

    /**
     * One line describing an inbound completion request.
     *
     * <p>The server used to log nothing per request, which made a client's behaviour invisible:
     * whether a prompt ever arrived, which model name it asked for, how large it was, and whether a
     * reply was a rejection or a real generation all had to be inferred from the outside.
     *
     * @param id the response id this request will carry, so a log line and a reply can be paired
     */
    static String requestSummary(
            String id, String path, String model, int promptChars, int maxTokens, boolean stream) {
        return "[req "
                + id
                + "] "
                + path
                + " model="
                + (model == null || model.isBlank() ? "(unset)" : model)
                + " promptChars="
                + promptChars
                + " maxTokens="
                + maxTokens
                + (stream ? " stream" : "");
    }

    /**
     * Total characters of message text, the input to the prompt-size estimate.
     *
     * <p>Only {@link ChatContent.Text} carries characters a tokenizer would see here; a tool call
     * or result contributes its JSON through a different path and is not counted.
     */
    static int promptCharacters(List<ChatMessage> messages) {
        int total = 0;
        for (ChatMessage m : messages) {
            if (m == null) {
                continue;
            }
            for (ChatContent piece : m.content()) {
                if (piece instanceof ChatContent.Text t && t.text() != null) {
                    total += t.text().length();
                }
            }
        }
        return total;
    }

    /**
     * The {@code /v1/models} body: the OpenAI model shape plus {@code context_length}.
     *
     * <p>OpenAI does not specify a context field, so clients read one of a handful of de-facto
     * spellings; {@code context_length} is the one OpenRouter established and the widest set of
     * OpenAI-compatible clients already look for.
     */
    static Map<String, Object> modelsPayload(String servedModel, int contextLength) {
        Map<String, Object> entry = new LinkedHashMap<>();
        entry.put("id", servedModel);
        entry.put("object", "model");
        entry.put("created", 0);
        entry.put("owned_by", "jitllm");
        if (contextLength > 0) {
            entry.put("context_length", contextLength);
        }
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("object", "list");
        body.put("data", List.of(entry));
        return body;
    }

    public static void main(String[] args) throws IOException {
        org.beehive.jitllm.integration.cli.CliErrors.reportDiagnostics(() -> run(args));
    }

    private static void run(String[] args) throws IOException {
        if (java.util.Arrays.asList(args).contains("--help")
                || java.util.Arrays.asList(args).contains("-h")) {
            System.out.println(
                    "Usage: OpenAIServer [serve] --model FILE [--ctx-size|--ctx N (default: model's own)] [--host 127.0.0.1] [--port 8080] [--gpu] [--embeddings] [--continuous-batching SLOTS (experimental)] [-v]");
            return;
        }
        ServerOptions options = ServerOptions.parse(args);
        var config = options.model();
        // HTTP requests choose sampling independently; a greedy-only device sampler cannot be
        // pinned globally.
        System.clearProperty("jitllm.deviceSample");
        long startedNs = System.nanoTime();
        Path path = config.model();
        String served = path.getFileName().toString().replaceAll("\\.gguf$", "");
        ModelOptions modelOptions = config.modelOptions();
        OpenAIServer server;
        if (options.continuousBatching()) {
            System.err.println(ServerOptions.CONTINUOUS_BATCHING_WARNING);
            Model model =
                    loadModel(
                            path, loaderContextLength(config.contextLength()), true, config.gpu());
            long loadNs = System.nanoTime() - startedNs;
            // The engine needs a concrete window; the facade path reads its own back after load.
            int contextLength =
                    resolveContextLength(
                            config.contextLength(), model.configuration().contextLength());
            if (model.weights().dataType() != org.beehive.jitllm.runtime.tensor.DataType.F16) {
                throw new IllegalArgumentException(
                        "Continuous batching requires FP16 Llama/Qwen3 weights");
            }
            EngineInferenceService service =
                    new EngineInferenceService(
                            model,
                            options.batchSlots(),
                            options.maxQueuedRequests(),
                            contextLength,
                            options.prefixCacheEntries());
            server = new OpenAIServer(service, served, config.gpu(), contextLength);
            try {
                if (StartupDiagnostics.verbose()) {
                    System.err.print(
                            StartupDiagnostics.render(
                                    model,
                                    path,
                                    service.executionInfo(),
                                    "greedy (continuous batching)",
                                    modelOptions,
                                    loadNs,
                                    startedNs));
                }
                server.start(options.host(), options.port());
            } catch (IOException | RuntimeException | Error failure) {
                server.close();
                throw failure;
            }
        } else {
            // One more session than the chat path uses: /v1/systemone scores on its own session, so
            // a decision request never rewinds a conversation the chat endpoint is in the middle
            // of.
            ModelOptions loadOptions = withExtraSession(modelOptions);
            if (options.embeddings()) {
                // /v1/embeddings runs on a session of its own, like /v1/systemone.
                loadOptions = withExtraSession(loadOptions);
            }
            LocalModel model = LocalModels.load(path, loadOptions);
            long loadNs = System.nanoTime() - startedNs;
            InferenceService service;
            try {
                service = new InferenceService(model);
            } catch (RuntimeException | Error failure) {
                model.close();
                throw failure;
            }
            server = new OpenAIServer(service, served, config.gpu(), model.info().contextLength());
            server.ownedModel = model;
            if (model instanceof org.beehive.jitllm.api.TextGenerationModel generator) {
                try {
                    server.systemOne = new SystemOneService(generator, served);
                } catch (RuntimeException unavailable) {
                    System.err.println(
                            "jitllm serve: /v1/systemone disabled: " + unavailable.getMessage());
                }
                if (options.embeddings()) {
                    try {
                        server.embeddings = org.beehive.jitllm.api.EmbeddingSession.open(generator);
                        // Not every plan can hand back the hidden state; find out now, not on the
                        // first client request.
                        server.embeddings.embed("probe");
                    } catch (RuntimeException unavailable) {
                        server.close();
                        throw new IllegalArgumentException(
                                "--embeddings: " + unavailable.getMessage(), unavailable);
                    }
                }
            }
            try {
                if (StartupDiagnostics.verbose()) {
                    System.err.print(
                            StartupDiagnostics.render(
                                    model,
                                    service.prepare(),
                                    "per HTTP request",
                                    modelOptions,
                                    loadNs,
                                    startedNs));
                }
                server.start(options.host(), options.port());
            } catch (IOException | RuntimeException | Error failure) {
                server.close();
                throw failure;
            }
        }
        if (StartupDiagnostics.verbose()) {
            System.err.println(
                    "[server] context per request="
                            + server.contextLength
                            + " continuousBatchingSlots="
                            + options.batchSlots()
                            + " maxQueuedRequests="
                            + options.maxQueuedRequests());
        }
        Runtime.getRuntime().addShutdownHook(new Thread(server::close, "server-shutdown"));
    }

    public void start(int port) throws IOException {
        start("127.0.0.1", port);
    }

    public synchronized void start(String host, int port) throws IOException {
        if (http != null || closed)
            throw new IllegalStateException("Server already started or closed");
        http = HttpServer.create(new InetSocketAddress(host, port), 0);
        this.port = http.getAddress().getPort();
        http.createContext("/", this::handleIndex);
        http.createContext("/health", this::handleHealth);
        http.createContext("/v1/models", this::handleModels);
        http.createContext("/v1/chat/completions", ex -> handleCompletion(ex, true));
        http.createContext("/v1/completions", ex -> handleCompletion(ex, false));
        http.createContext("/v1/systemone", this::handleSystemOne);
        http.createContext("/v1/embeddings", this::handleEmbeddings);
        http.createContext("/metrics", this::handleMetrics);
        httpWorkers = Executors.newFixedThreadPool(8);
        http.setExecutor(httpWorkers);
        http.start();
        String bound = http.getAddress().getAddress().getHostAddress();
        if (bound.contains(":")) bound = "[" + bound + "]";
        System.err.println(
                "[server] listening on http://"
                        + bound
                        + ":"
                        + this.port
                        + "  model="
                        + servedModel
                        + (contextLength > 0 ? "  ctx=" + contextLength : ""));
    }

    public synchronized int port() {
        return port;
    }

    @Override
    public synchronized void close() {
        if (closed) return;
        closed = true;
        if (http != null) http.stop(1);
        if (httpWorkers != null) httpWorkers.shutdownNow();
        try {
            if (systemOne != null) systemOne.close();
            if (embeddings != null) embeddings.close();
            service.close();
        } finally {
            if (ownedModel != null) ownedModel.close();
        }
    }

    // ── Endpoints ─────────────────────────────────────────────────────────────

    private void handleIndex(HttpExchange ex) throws IOException {
        if (!"/".equals(ex.getRequestURI().getPath())) {
            sendError(ex, 404, "Not found");
            return;
        }
        byte[] bytes =
                INDEX_HTML
                        .replace("{{model}}", servedModel)
                        .replace("{{backend}}", gpu ? "GPU (TornadoVM)" : "CPU")
                        .replace("{{port}}", String.valueOf(port))
                        .getBytes(StandardCharsets.UTF_8);
        ex.getResponseHeaders().set("Content-Type", "text/html; charset=utf-8");
        ex.sendResponseHeaders(200, bytes.length);
        try (OutputStream os = ex.getResponseBody()) {
            os.write(bytes);
        }
    }

    private static final String INDEX_HTML =
            """
            <!doctype html>
            <html lang="en">
            <head>
            <meta charset="utf-8">
            <title>jitllm server</title>
            <meta name="viewport" content="width=device-width, initial-scale=1">
            <style>
              body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
                     max-width: 780px; margin: 40px auto; padding: 0 20px; line-height: 1.5; color: #1a1a1a; }
              h1 { font-size: 1.5rem; margin-bottom: 0; }
              .sub { color: #666; margin-top: 4px; }
              .badges span { display: inline-block; background: #eee; border-radius: 4px; padding: 2px 8px;
                             margin: 4px 6px 0 0; font-size: 0.85rem; }
              table { border-collapse: collapse; margin: 12px 0; }
              td { padding: 3px 10px 3px 0; vertical-align: top; }
              td.k { color: #666; }
              code, pre { background: #f4f4f4; border-radius: 4px; }
              code { padding: 1px 5px; }
              pre { padding: 10px; overflow-x: auto; }
              a { color: #0969da; }
              hr { border: none; border-top: 1px solid #eee; margin: 24px 0; }
              ul { padding-left: 20px; }
            </style>
            </head>
            <body>
              <h1>jitllm</h1>
              <div class="sub">Local OpenAI-compatible inference server</div>

              <table>
                <tr><td class="k">Model</td><td><code>{{model}}</code></td></tr>
                <tr><td class="k">Backend</td><td>{{backend}}</td></tr>
                <tr><td class="k">Port</td><td>{{port}}</td></tr>
              </table>

              <p>
                This is a local instance of
                <a href="https://github.com/beehive-lab/jitllm" target="_blank">jitllm</a>,
                a Llama3-family inference engine written in native Java and automatically accelerated on
                GPUs with <a href="https://github.com/beehive-lab/TornadoVM" target="_blank">TornadoVM</a>.
                It supports Llama3, Mistral, Devstral 2, Qwen2.5, Qwen3, Phi-3, IBM Granite 3.2+, and
                IBM Granite 4.0 models in GGUF format, and is also used as the GPU inference engine behind
                the <a href="https://docs.quarkiverse.io/quarkus-langchain4j/dev/gpullama3-chat-model.html" target="_blank">Quarkus</a>
                and <a href="https://docs.langchain4j.dev/integrations/language-models/gpullama3-java" target="_blank">LangChain4j</a>
                integrations.
              </p>

              <hr>

              <h3>API endpoints</h3>
              <ul>
                <li><code>GET  /health</code> — liveness check</li>
                <li><code>GET  /v1/models</code> — list the served model</li>
                <li><code>POST /v1/chat/completions</code> — chat completions (supports <code>"stream": true</code> SSE)</li>
                <li><code>POST /v1/completions</code> — text completions (supports <code>"stream": true</code> SSE)</li>
                <li><code>POST /v1/embeddings</code> — embeddings (with <code>--embeddings</code>)</li>
                <li><code>POST /v1/systemone</code> — decisions: typed questions answered with probabilities</li>
                <li><code>GET  /metrics</code> — Prometheus metrics</li>
              </ul>

              <h3>Quick test</h3>
              <pre><code>curl http://localhost:{{port}}/v1/chat/completions \\
      -H "Content-Type: application/json" \\
      -d '{
            "model": "{{model}}",
            "messages": [{"role": "user", "content": "Hello!"}]
          }'</code></pre>

              <p class="sub">
                Any OpenAI-compatible client (e.g. the <code>openai</code> Python/Node SDK) can point its
                base URL at this server. Generation runs on a single serialized GPU/CPU context, so
                concurrent requests are queued and processed one at a time.
              </p>
            </body>
            </html>
            """;

    private void handleHealth(HttpExchange ex) throws IOException {
        sendJson(ex, 200, Map.of("status", "ok"));
    }

    private void handleModels(HttpExchange ex) throws IOException {
        System.err.println(
                "[req] GET /v1/models -> "
                        + servedModel
                        + (contextLength > 0 ? " ctx=" + contextLength : " ctx=unknown"));
        sendJson(ex, 200, modelsPayload(servedModel, contextLength));
    }

    private void handleCompletion(HttpExchange ex, boolean chat) throws IOException {
        if (!"POST".equals(ex.getRequestMethod())) {
            sendError(ex, 405, "Method not allowed — use POST");
            return;
        }
        Map<String, Object> body;
        try {
            String raw = new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8);
            body = Json.parseObject(raw);
        } catch (Exception e) {
            sendError(ex, 400, "Invalid JSON body: " + e.getMessage());
            return;
        }

        String path = chat ? "POST /v1/chat/completions" : "POST /v1/completions";
        String id = (chat ? "chatcmpl-" : "cmpl-") + seq.incrementAndGet();
        long created = System.currentTimeMillis() / 1000;

        ChatRequests.Parsed parsed;
        try {
            parsed = ChatRequests.parse(body, chat);
        } catch (IllegalArgumentException | ClassCastException e) {
            metrics.rejected();
            System.err.println("[req " + id + "] " + path + " -> 400 " + e.getMessage());
            sendError(ex, 400, e.getMessage());
            return;
        }
        InferenceService.Request req = parsed.request();
        int promptChars = promptCharacters(req.messages());
        String summary =
                requestSummary(
                        id, path, parsed.model(), promptChars, req.maxTokens(), parsed.stream());

        String rejection =
                validationError(
                        parsed.model(), servedModel, req.maxTokens(), promptChars, contextLength);
        if (rejection == null && service.greedyOnly()) {
            if (req.temperature() != 0.0f) {
                rejection =
                        "Continuous batching currently requires temperature=0 (greedy sampling)";
            } else if (!req.options().isPlain()) {
                rejection =
                        "Continuous batching supports plain greedy requests only: no tools, stop,"
                                + " response_format, grammar, top_k, min_p or penalties";
            }
        }
        if (rejection == null && !service.greedyOnly()) {
            try {
                // Every option the facade would refuse, refused before anything is sent.
                InferenceService.toGenerationRequest(req, null);
            } catch (IllegalArgumentException invalid) {
                rejection = invalid.getMessage();
            }
        }
        if (rejection != null) {
            metrics.rejected();
            System.err.println(summary + " -> 400 " + rejection);
            sendError(ex, 400, rejection);
            return;
        }

        System.err.println(summary);
        long startNanos = System.nanoTime();
        try {
            if (parsed.stream()) {
                streamResponse(ex, req, id, created, chat, parsed.includeUsage(), startNanos);
            } else {
                fullResponse(ex, req, id, created, chat, startNanos);
            }
        } finally {
            // Generation is serialized, so this covers queue wait as well as the work itself —
            // which is the number that explains a slow reply in a client.
            System.err.printf(
                    "[req %s] done in %.1fs%n", id, (System.nanoTime() - startNanos) / 1e9);
        }
    }

    /** The OpenAI {@code finish_reason} for how a generation ended. */
    static String finishReason(InferenceService.Result r) {
        return switch (r.finishReason()) {
            case TOOL_CALL -> "tool_calls";
            case STOP_TOKEN, STOP_SEQUENCE -> "stop";
            case CANCELLED -> "stop";
            case MAX_TOKENS, CONTEXT_FULL -> "length";
        };
    }

    /** The OpenAI {@code tool_calls} array for the calls the model asked for. */
    static List<Map<String, Object>> toolCalls(List<ChatContent.ToolCall> calls) {
        List<Map<String, Object>> out = new ArrayList<>();
        for (int i = 0; i < calls.size(); i++) {
            ChatContent.ToolCall call = calls.get(i);
            Map<String, Object> function = new LinkedHashMap<>();
            function.put("name", call.name());
            function.put("arguments", call.argumentsJson());
            Map<String, Object> entry = new LinkedHashMap<>();
            entry.put("index", i);
            entry.put("id", call.id());
            entry.put("type", "function");
            entry.put("function", function);
            out.add(entry);
        }
        return out;
    }

    /** The prompt did not fit: the session refused it before generating anything. */
    private static boolean promptDidNotFit(InferenceService.Result r) {
        return r.finishReason() == FinishReason.CONTEXT_FULL && r.completionTokens() == 0;
    }

    private String contextError(InferenceService.Result r) {
        return "prompt is "
                + r.promptTokens()
                + " tokens, which does not fit a context of "
                + contextLength
                + " tokens.";
    }

    // ── Non-streaming ─────────────────────────────────────────────────────────

    private void fullResponse(
            HttpExchange ex,
            InferenceService.Request req,
            String id,
            long created,
            boolean chat,
            long startNanos)
            throws IOException {
        InferenceService.Result r;
        try {
            r = service.generate(req, null);
        } catch (Exception e) {
            metrics.failed();
            sendError(ex, 500, "Generation failed: " + e);
            return;
        }
        if (promptDidNotFit(r)) {
            metrics.rejected();
            sendError(ex, 400, contextError(r));
            return;
        }
        metrics.completed(r, System.nanoTime() - startNanos, -1);
        Map<String, Object> choice = new LinkedHashMap<>();
        choice.put("index", 0);
        if (chat) {
            Map<String, Object> message = new LinkedHashMap<>();
            message.put("role", "assistant");
            if (r.toolCalls().isEmpty()) {
                message.put("content", r.text());
            } else {
                // The text holds the model's tool-call markup, which the calls below restate.
                message.put("content", null);
                message.put("tool_calls", toolCalls(r.toolCalls()));
            }
            choice.put("message", message);
        } else {
            choice.put("text", r.text());
        }
        choice.put("finish_reason", finishReason(r));

        Map<String, Object> resp = new LinkedHashMap<>();
        resp.put("id", id);
        resp.put("object", chat ? "chat.completion" : "text_completion");
        resp.put("created", created);
        resp.put("model", servedModel);
        resp.put("choices", List.of(choice));
        resp.put("usage", usage(r.promptTokens(), r.completionTokens()));
        sendJson(ex, 200, resp);
    }

    static Map<String, Object> usage(int promptTokens, int completionTokens) {
        Map<String, Object> u = new LinkedHashMap<>();
        u.put("prompt_tokens", promptTokens);
        u.put("completion_tokens", completionTokens);
        u.put("total_tokens", promptTokens + completionTokens);
        return u;
    }

    // ── Streaming (Server-Sent Events) ────────────────────────────────────────

    /**
     * Streams the reply. Headers go out with the first token, not before, so a prompt that does not
     * fit can still be answered with a 400 instead of an empty stream.
     *
     * <p>With tools, text is not streamed as it comes: until the end it is not known whether the
     * text is an answer or a tool call's markup, and a client must never be shown the markup as
     * content. Such a reply arrives as one content delta, or as {@code tool_calls} deltas.
     */
    private void streamResponse(
            HttpExchange ex,
            InferenceService.Request req,
            String id,
            long created,
            boolean chat,
            boolean includeUsage,
            long startNanos)
            throws IOException {
        String object = chat ? "chat.completion.chunk" : "text_completion";
        boolean buffered = chat && !req.options().tools().isEmpty();
        OutputStream[] stream = new OutputStream[1];
        long[] firstTokenNanos = {-1};
        java.util.function.Supplier<OutputStream> open =
                () -> {
                    if (stream[0] == null) {
                        try {
                            ex.getResponseHeaders()
                                    .set("Content-Type", "text/event-stream; charset=utf-8");
                            ex.getResponseHeaders().set("Cache-Control", "no-cache");
                            ex.getResponseHeaders().set("Connection", "keep-alive");
                            ex.sendResponseHeaders(200, 0);
                            stream[0] = ex.getResponseBody();
                            if (chat) {
                                // First chunk carries the assistant role.
                                writeSse(
                                        stream[0],
                                        chunk(
                                                id,
                                                object,
                                                created,
                                                roleDelta(),
                                                null,
                                                includeUsage));
                            }
                        } catch (IOException io) {
                            throw new java.io.UncheckedIOException(io);
                        }
                    }
                    return stream[0];
                };
        try {
            InferenceService.Result r;
            try {
                r =
                        service.generate(
                                req,
                                piece -> {
                                    if (firstTokenNanos[0] < 0) {
                                        firstTokenNanos[0] = System.nanoTime() - startNanos;
                                    }
                                    if (buffered) {
                                        return;
                                    }
                                    try {
                                        writeSse(
                                                open.get(),
                                                chunk(
                                                        id,
                                                        object,
                                                        created,
                                                        chat
                                                                ? contentDelta(piece)
                                                                : textField(piece),
                                                        null,
                                                        includeUsage));
                                    } catch (IOException io) {
                                        // client disconnected — abort generation
                                        throw new java.io.UncheckedIOException(io);
                                    }
                                });
            } catch (RuntimeException failure) {
                metrics.failed();
                if (stream[0] == null) {
                    sendError(ex, 500, "Generation failed: " + failure);
                }
                return;
            }
            if (stream[0] == null && promptDidNotFit(r)) {
                metrics.rejected();
                sendError(ex, 400, contextError(r));
                return;
            }
            metrics.completed(r, System.nanoTime() - startNanos, firstTokenNanos[0]);
            OutputStream os = open.get();
            if (buffered) {
                Map<String, Object> delta = new LinkedHashMap<>();
                if (r.toolCalls().isEmpty()) {
                    delta.put("content", r.text());
                } else {
                    delta.put("tool_calls", toolCalls(r.toolCalls()));
                }
                writeSse(os, chunk(id, object, created, delta, null, includeUsage));
            }
            writeSse(
                    os,
                    chunk(
                            id,
                            object,
                            created,
                            chat ? Map.of() : textField(""),
                            finishReason(r),
                            includeUsage));
            if (includeUsage) {
                writeSse(
                        os,
                        Json.write(
                                usageChunk(
                                        id,
                                        object,
                                        created,
                                        servedModel,
                                        r.promptTokens(),
                                        r.completionTokens())));
            }
            os.write("data: [DONE]\n\n".getBytes(StandardCharsets.UTF_8));
            os.flush();
        } catch (Exception e) {
            // Best-effort: nothing more we can send on a half-written SSE stream.
        } finally {
            if (stream[0] != null) {
                stream[0].close();
            }
        }
    }

    /**
     * Whether the client asked for token usage on a streamed reply ({@code
     * stream_options.include_usage}). Usage is optional, so a malformed {@code stream_options}
     * means "no", not a 400.
     */
    @SuppressWarnings("unchecked")
    static boolean includeUsage(Map<String, Object> body) {
        return body.get("stream_options") instanceof Map<?, ?> options
                && Json.bool((Map<String, Object>) options, "include_usage", false);
    }

    /**
     * The OpenAI usage chunk: sent after the finish chunk and before {@code [DONE]}, with empty
     * {@code choices}, so a client that does not read usage ignores it.
     */
    static Map<String, Object> usageChunk(
            String id,
            String object,
            long created,
            String model,
            int promptTokens,
            int completionTokens) {
        Map<String, Object> obj = new LinkedHashMap<>();
        obj.put("id", id);
        obj.put("object", object);
        obj.put("created", created);
        obj.put("model", model);
        obj.put("choices", List.of());
        obj.put("usage", usage(promptTokens, completionTokens));
        return obj;
    }

    private Map<String, Object> roleDelta() {
        Map<String, Object> d = new LinkedHashMap<>();
        d.put("role", "assistant");
        d.put("content", "");
        return d;
    }

    private Map<String, Object> contentDelta(String piece) {
        return Map.of("content", piece);
    }

    private Map<String, Object> textField(String piece) {
        return Map.of("text", piece);
    }

    /**
     * One SSE data object. {@code delta} is the chat delta map or the completion text map. When the
     * client asked for usage, every ordinary chunk carries {@code "usage": null}, as OpenAI's do;
     * only the final usage chunk has the counts.
     */
    private String chunk(
            String id,
            String object,
            long created,
            Map<String, Object> delta,
            String finish,
            boolean includeUsage) {
        Map<String, Object> choice = new LinkedHashMap<>();
        choice.put("index", 0);
        if (object.startsWith("chat")) {
            choice.put("delta", delta);
        } else {
            choice.putAll(delta); // {"text": ...}
        }
        choice.put("finish_reason", finish);
        Map<String, Object> obj = new LinkedHashMap<>();
        obj.put("id", id);
        obj.put("object", object);
        obj.put("created", created);
        obj.put("model", servedModel);
        obj.put("choices", List.of(choice));
        if (includeUsage) {
            obj.put("usage", null);
        }
        return Json.write(obj);
    }

    private void writeSse(OutputStream os, String jsonData) throws IOException {
        os.write(("data: " + jsonData + "\n\n").getBytes(StandardCharsets.UTF_8));
        os.flush();
    }

    // ── Wire helpers ──────────────────────────────────────────────────────────

    private void sendJson(HttpExchange ex, int status, Map<String, Object> body)
            throws IOException {
        byte[] bytes = Json.write(body).getBytes(StandardCharsets.UTF_8);
        ex.getResponseHeaders().set("Content-Type", "application/json; charset=utf-8");
        ex.sendResponseHeaders(status, bytes.length);
        try (OutputStream os = ex.getResponseBody()) {
            os.write(bytes);
        }
    }

    /**
     * {@code POST /v1/systemone}: a state plus typed questions, answered with probabilities. See
     * {@link SystemOneService}.
     */
    private void handleSystemOne(HttpExchange ex) throws IOException {
        if (!"POST".equals(ex.getRequestMethod())) {
            sendError(ex, 405, "Method not allowed — use POST");
            return;
        }
        if (systemOne == null) {
            sendError(
                    ex,
                    501,
                    "/v1/systemone is not available in this serving mode"
                            + " (it needs the per-request session path, not --batch)");
            return;
        }
        Map<String, Object> body;
        try {
            String raw = new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8);
            body = Json.parseObject(raw);
        } catch (Exception e) {
            sendError(ex, 400, "Invalid JSON body: " + e.getMessage());
            return;
        }
        try {
            sendJson(ex, 200, systemOne.evaluate(body));
        } catch (SystemOneService.BadRequest bad) {
            sendError(ex, bad.status, bad.getMessage());
        } catch (RuntimeException failure) {
            sendError(ex, 500, "decision failed: " + failure.getMessage());
        }
    }

    /** {@code GET /metrics}: Prometheus text format. */
    private void handleMetrics(HttpExchange ex) throws IOException {
        byte[] bytes = metrics.render().getBytes(StandardCharsets.UTF_8);
        ex.getResponseHeaders().set("Content-Type", "text/plain; version=0.0.4; charset=utf-8");
        ex.sendResponseHeaders(200, bytes.length);
        try (OutputStream os = ex.getResponseBody()) {
            os.write(bytes);
        }
    }

    /**
     * {@code POST /v1/embeddings}: last-token embeddings of the served model (see {@link
     * org.beehive.jitllm.api.EmbeddingSession}), one per input, as floats or base64 of
     * little-endian float32.
     */
    private void handleEmbeddings(HttpExchange ex) throws IOException {
        if (!"POST".equals(ex.getRequestMethod())) {
            sendError(ex, 405, "Method not allowed — use POST");
            return;
        }
        if (embeddings == null) {
            sendError(
                    ex,
                    501,
                    "/v1/embeddings is off; start the server with --embeddings (it needs --gpu and"
                            + " one more session of memory)");
            return;
        }
        Map<String, Object> body;
        List<String> inputs;
        try {
            body =
                    Json.parseObject(
                            new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8));
            inputs = embeddingInputs(body);
        } catch (IllegalArgumentException | ClassCastException e) {
            sendError(ex, 400, e.getMessage());
            return;
        }
        String model = Json.str(body, "model", null);
        if (model != null && !model.isBlank() && !model.equals(servedModel)) {
            sendError(ex, 400, "This server serves '" + servedModel + "', not '" + model + "'.");
            return;
        }
        String encoding = Json.str(body, "encoding_format", "float");
        if (!encoding.equals("float") && !encoding.equals("base64")) {
            sendError(ex, 400, "'encoding_format' must be 'float' or 'base64'");
            return;
        }
        Object dimensions = body.get("dimensions");
        if (dimensions != null && ((Number) dimensions).intValue() != embeddings.dimension()) {
            sendError(
                    ex,
                    400,
                    "'dimensions' must be "
                            + embeddings.dimension()
                            + ": this model's vectors cannot be shortened");
            return;
        }
        List<Map<String, Object>> data = new ArrayList<>();
        int tokens = 0;
        try {
            synchronized (embeddingsLock) {
                for (int i = 0; i < inputs.size(); i++) {
                    float[] vector = embeddings.embed(inputs.get(i));
                    tokens += embeddings.tokens(inputs.get(i)).size();
                    Map<String, Object> entry = new LinkedHashMap<>();
                    entry.put("object", "embedding");
                    entry.put("index", i);
                    entry.put(
                            "embedding",
                            encoding.equals("base64") ? base64(vector) : floats(vector));
                    data.add(entry);
                }
            }
        } catch (RuntimeException failure) {
            sendError(ex, 500, "embedding failed: " + failure.getMessage());
            return;
        }
        metrics.embedded(inputs.size());
        Map<String, Object> resp = new LinkedHashMap<>();
        resp.put("object", "list");
        resp.put("data", data);
        resp.put("model", servedModel);
        resp.put("usage", Map.of("prompt_tokens", tokens, "total_tokens", tokens));
        sendJson(ex, 200, resp);
    }

    /** {@code input}: one string or an array of strings; token arrays are refused. */
    static List<String> embeddingInputs(Map<String, Object> body) {
        Object input = body.get("input");
        if (input instanceof String s) {
            return List.of(s);
        }
        if (input instanceof List<?> list && !list.isEmpty()) {
            List<String> out = new ArrayList<>();
            for (Object o : list) {
                if (!(o instanceof String s)) {
                    throw new IllegalArgumentException(
                            "'input' must be a string or an array of strings; token arrays are"
                                    + " not supported");
                }
                out.add(s);
            }
            return out;
        }
        throw new IllegalArgumentException(
                "'input' must be a string or a non-empty array of strings");
    }

    private static List<Double> floats(float[] vector) {
        List<Double> out = new ArrayList<>(vector.length);
        for (float v : vector) {
            out.add((double) v);
        }
        return out;
    }

    static String base64(float[] vector) {
        java.nio.ByteBuffer buffer =
                java.nio.ByteBuffer.allocate(vector.length * Float.BYTES)
                        .order(java.nio.ByteOrder.LITTLE_ENDIAN);
        for (float v : vector) {
            buffer.putFloat(v);
        }
        return java.util.Base64.getEncoder().encodeToString(buffer.array());
    }

    /** {@code options} with room for one more concurrent session. */
    private static ModelOptions withExtraSession(ModelOptions options) {
        ModelOptions.Builder b =
                ModelOptions.builder()
                        .contextLength(options.contextLength())
                        .maxConcurrentSessions(options.maxConcurrentSessions() + 1)
                        .thinkingMode(options.thinkingMode());
        // A properties-derived policy is left unset, so the device's default still applies.
        if (options.executionPolicy() != null
                && !options.executionPolicy()
                        .equals(
                                org.beehive.jitllm.runtime.policy.ExecutionPolicy
                                        .fromSystemProperties())) {
            b.executionPolicy(options.executionPolicy());
        }
        if (options.storageOptions() != null) b.storageOptions(options.storageOptions());
        if (options.backend() != null) b.backend(options.backend());
        if (options.device() != null) b.device(options.device());
        return b.build();
    }

    private void sendError(HttpExchange ex, int status, String message) throws IOException {
        Map<String, Object> err =
                Map.of("error", Map.of("message", message, "type", "invalid_request_error"));
        sendJson(ex, status, err);
    }
}

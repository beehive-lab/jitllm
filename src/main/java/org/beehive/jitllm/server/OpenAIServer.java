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

import com.sun.net.httpserver.HttpHandler;
import com.sun.net.httpserver.HttpServer;
import java.io.IOException;
import java.net.InetSocketAddress;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicLong;
import org.beehive.jitllm.api.ChatMessage;
import org.beehive.jitllm.api.LocalModel;
import org.beehive.jitllm.api.LocalModels;
import org.beehive.jitllm.api.ModelOptions;
import org.beehive.jitllm.auxiliary.metrics.PrometheusMetricsSink;
import org.beehive.jitllm.integration.cli.StartupDiagnostics;
import org.beehive.jitllm.model.Configuration;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.model.loader.ModelLoader;
import org.beehive.jitllm.runtime.memory.KeyValueAddressing;
import org.beehive.jitllm.runtime.memory.KeyValueReservation;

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
 * <p>This class owns loading and the server's lifecycle. Each route is its own handler in this
 * package (see {@code endpoints()}), and the generation endpoints parse their bodies with {@link
 * OpenAIRequestParser} into a {@link ChatCompletionRequest} or {@link CompletionRequest}, which
 * keep the raw JSON so a field can be supported without changing how requests are routed.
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

    /** {@code POST /v1/rerank}; shares {@link #systemOne}'s session, null when that is. */
    private RerankService rerank;

    /** Behind {@code GET /metrics}; null when metrics are off. */
    PrometheusMetricsSink metrics;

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
     * The loaders' spelling of a requested window: they take {@code -1} for "the model's own", and
     * serve's {@code 0} means the same. Passing 0 through sized a zero-block key/value pool.
     */
    static int loaderContextLength(int requested) {
        return requested > 0 ? requested : -1;
    }

    /**
     * The context length to load and advertise, following the rule the model loaders already use: a
     * positive request is honoured but never beyond what the model itself supports, and anything
     * else means the model's own.
     *
     * @param requested the {@code --ctx} value, or 0 when the flag was not given
     * @param modelContextLength the context length the model declares
     */
    static int resolveContextLength(int requested, int modelContextLength) {
        return requested > 0 ? Math.min(requested, modelContextLength) : modelContextLength;
    }

    // ── Wire shapes and checks, kept here for existing callers ───────────────
    // They live with the handler that uses them; see GenerationHandler, ModelsHandler and
    // OpenAIRequestParser.

    /** See {@link GenerationHandler#ESTIMATED_CHARS_PER_TOKEN}. */
    static final int ESTIMATED_CHARS_PER_TOKEN = GenerationHandler.ESTIMATED_CHARS_PER_TOKEN;

    /** See {@link GenerationHandler#validationError}. */
    static String validationError(
            String requestedModel,
            String servedModel,
            int maxTokens,
            int promptChars,
            int contextLength) {
        return GenerationHandler.validationError(
                requestedModel, servedModel, maxTokens, promptChars, contextLength);
    }

    /** See {@link GenerationHandler#requestSummary}. */
    static String requestSummary(
            String id, String path, String model, int promptChars, int maxTokens, boolean stream) {
        return GenerationHandler.requestSummary(id, path, model, promptChars, maxTokens, stream);
    }

    /** See {@link GenerationHandler#promptCharacters}. */
    static int promptCharacters(List<ChatMessage> messages) {
        return GenerationHandler.promptCharacters(messages);
    }

    /** See {@link ModelsHandler#payload}. */
    static Map<String, Object> modelsPayload(String servedModel, int contextLength) {
        return ModelsHandler.payload(servedModel, contextLength);
    }

    static Map<String, Object> usage(int promptTokens, int completionTokens) {
        return usage(promptTokens, completionTokens, 0);
    }

    /** See {@link GenerationHandler#usage}. */
    static Map<String, Object> usage(int promptTokens, int completionTokens, int cachedTokens) {
        return GenerationHandler.usage(promptTokens, completionTokens, cachedTokens);
    }

    /** See {@link OpenAIRequestParser#includeUsage}. */
    static boolean includeUsage(Map<String, Object> body) {
        return OpenAIRequestParser.includeUsage(body);
    }

    static Map<String, Object> usageChunk(
            String id,
            String object,
            long created,
            String model,
            int promptTokens,
            int completionTokens) {
        return usageChunk(id, object, created, model, promptTokens, completionTokens, 0);
    }

    /** See {@link GenerationHandler#usageChunk}. */
    static Map<String, Object> usageChunk(
            String id,
            String object,
            long created,
            String model,
            int promptTokens,
            int completionTokens,
            int cachedTokens) {
        return GenerationHandler.usageChunk(
                id, object, created, model, promptTokens, completionTokens, cachedTokens);
    }

    public static void main(String[] args) throws IOException {
        org.beehive.jitllm.integration.cli.CliErrors.reportDiagnostics(() -> run(args));
    }

    private static void run(String[] args) throws IOException {
        if (java.util.Arrays.asList(args).contains("--help")
                || java.util.Arrays.asList(args).contains("-h")) {
            System.out.println(
                    "Usage: OpenAIServer [serve] --model FILE [--ctx-size|--ctx N (default: model's own)] [--host 127.0.0.1] [--port 8080] [--gpu] [--continuous-batching SLOTS (experimental)] [--no-metrics] [-v]");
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
        // Decided before any weight is read: an explicit window that cannot fit fails now, and
        // without --ctx-size the longest window that fits is used rather than the model's own.
        int chosenContext =
                chooseContextLength(path, config.contextLength(), options, modelOptions);
        modelOptions = withContextLength(modelOptions, chosenContext);
        OpenAIServer server;
        PrometheusMetricsSink metrics = MetricsEndpoint.fromSystemProperties(served);
        if (options.continuousBatching()) {
            System.err.println(ServerOptions.CONTINUOUS_BATCHING_WARNING);
            Model model = loadModel(path, loaderContextLength(chosenContext), true, config.gpu());
            long loadNs = System.nanoTime() - startedNs;
            // The engine needs a concrete window; the facade path reads its own back after load.
            int contextLength =
                    resolveContextLength(chosenContext, model.configuration().contextLength());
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
                            options.prefixCacheEntries(),
                            metrics);
            server = new OpenAIServer(service, served, config.gpu(), contextLength);
            server.metrics = metrics;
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
            LocalModel model = LocalModels.load(path, withExtraSession(modelOptions));
            long loadNs = System.nanoTime() - startedNs;
            InferenceService service;
            try {
                service = new InferenceService(model, metrics);
            } catch (RuntimeException | Error failure) {
                model.close();
                throw failure;
            }
            server = new OpenAIServer(service, served, config.gpu(), model.info().contextLength());
            server.ownedModel = model;
            server.metrics = metrics;
            if (model instanceof org.beehive.jitllm.api.TextGenerationModel generator) {
                try {
                    server.systemOne = new SystemOneService(generator, served);
                    server.rerank =
                            new RerankService(
                                    server.systemOne.decisions(), server.systemOne, served);
                } catch (RuntimeException unavailable) {
                    System.err.println(
                            "jitllm serve: /v1/systemone disabled: " + unavailable.getMessage());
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
        endpoints().forEach(http::createContext);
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

    /**
     * Every route and its handler, in registration order. A new endpoint is one handler class under
     * this package and one line here.
     */
    private Map<String, HttpHandler> endpoints() {
        ServerContext context = new ServerContext(service, servedModel, contextLength, seq);
        RerankHandler rerankHandler = new RerankHandler(rerank, servedModel);
        Map<String, HttpHandler> routes = new LinkedHashMap<>();
        routes.put("/", new IndexHandler(servedModel, gpu, port));
        routes.put("/health", new HealthHandler());
        routes.put("/v1/models", new ModelsHandler(servedModel, contextLength));
        routes.put("/v1/chat/completions", new ChatCompletionsHandler(context));
        routes.put("/v1/completions", new CompletionsHandler(context));
        routes.put("/v1/systemone", new SystemOneHandler(systemOne));
        routes.put("/v1/rerank", rerankHandler);
        routes.put("/rerank", rerankHandler);
        if (metrics != null) {
            routes.put("/metrics", new MetricsEndpoint(metrics));
        }
        return routes;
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
            service.close();
        } finally {
            if (ownedModel != null) ownedModel.close();
        }
    }


    /**
     * The window to load. An explicit {@code requested} window is kept (the loaders clamp it to the
     * model's own) unless one key/value array cannot hold it, which is a coded error before the
     * load. Without one ({@code 0}), the longest window that fits: the model's own unless the array
     * limit or the GPU memory budget is shorter, as {@link LocalModels#largestFittingContext}
     * predicts from metadata. Says on stderr which it chose and why.
     */
    static int chooseContextLength(
            Path path, int requested, ServerOptions options, ModelOptions modelOptions)
            throws IOException {
        Configuration described = ModelLoader.describe(path, -1).configuration();
        int own = described.contextLength();
        int block = KeyValueReservation.BLOCK_SIZE_TOKENS;
        // Continuous batching keeps every slot in one pooled array; the default path gives each
        // session its own.
        int addressable =
                options.continuousBatching()
                        ? KeyValueAddressing.largestPooledContext(
                                described.keyValueLayerCount(),
                                described.keyValueAddressingWidth(),
                                block,
                                options.batchSlots())
                        : KeyValueAddressing.largestPrivateContext(
                                described.keyValueLayerCount(),
                                described.keyValueAddressingWidth(),
                                block);
        if (requested > 0) {
            int effective = Math.min(requested, own);
            if (effective > addressable) {
                throw new IllegalArgumentException(
                        KeyValueAddressing.tooLongMessage(effective, addressable));
            }
            return requested;
        }
        int chosen;
        String why;
        if (options.continuousBatching()) {
            chosen = Math.min(own, addressable);
            if (chosen < own) chosen = chosen >= 4096 ? chosen / 1024 * 1024 : chosen;
            why =
                    chosen < own
                            ? options.batchSlots()
                                    + " slots of key/value cache in one TornadoVM array hold at"
                                    + " most "
                                    + addressable
                                    + " tokens each"
                            : null;
        } else {
            var fit = LocalModels.largestFittingContext(path, withExtraSession(modelOptions));
            chosen = fit.contextLength();
            why =
                    switch (fit.limitedBy()) {
                        case MODEL -> null;
                        case ADDRESSING ->
                                "one key/value array (a TornadoVM array is int-indexed) holds at"
                                        + " most "
                                        + fit.addressableContextLength()
                                        + " tokens of this model";
                        case MEMORY_BUDGET ->
                                "the GPU memory budget ("
                                        + System.getProperty("tornado.device.memory", "unset")
                                        + ", --gpu-memory) holds the weights and caches up to this"
                                        + " window";
                    };
        }
        System.err.println(
                why == null
                        ? "[server] context " + chosen + " tokens (the model's own window)"
                        : "[server] context "
                                + chosen
                                + " tokens; the model supports "
                                + own
                                + ", but "
                                + why
                                + ". Set --ctx-size to choose another.");
        return chosen;
    }

    /** {@code options} with its context length set to {@code contextLength}. */
    private static ModelOptions withContextLength(ModelOptions options, int contextLength) {
        ModelOptions.Builder b =
                ModelOptions.builder()
                        .contextLength(contextLength)
                        .maxConcurrentSessions(options.maxConcurrentSessions())
                        .thinkingMode(options.thinkingMode());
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
}

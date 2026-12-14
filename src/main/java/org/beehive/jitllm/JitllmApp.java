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
package org.beehive.jitllm;

import java.io.IOException;
import java.util.Locale;
import java.util.Scanner;
import org.beehive.jitllm.api.FinishReason;
import org.beehive.jitllm.api.GenerationRequest;
import org.beehive.jitllm.api.GenerationResult;
import org.beehive.jitllm.api.GenerationSession;
import org.beehive.jitllm.api.LocalModel;
import org.beehive.jitllm.api.LocalModels;
import org.beehive.jitllm.api.ModelOptions;
import org.beehive.jitllm.api.TextGenerationModel;
import org.beehive.jitllm.auxiliary.RunMetrics;
import org.beehive.jitllm.integration.cli.ModelRunConfig;
import org.beehive.jitllm.integration.cli.StartupDiagnostics;

/**
 * The command-line integration.
 *
 * <p>It enters through the public facade, like any other caller: load a {@code LocalModel}, open a
 * {@code GenerationSession}, send {@code GenerationRequest}s. The chat template, the conversation
 * history, the stop tokens and the streaming decode all belong to the session, so what is left here
 * is what a CLI is actually for — parsing arguments and writing to the console.
 */
public class JitllmApp {
    // Configuration flags for hardware acceleration and optimizations
    public static final boolean USE_VECTOR_API =
            Boolean.parseBoolean(
                    System.getProperty(
                            "jitllm.VectorAPI",
                            "true")); // Enable Java Vector API for CPU acceleration
    public static final boolean SHOW_PERF_INTERACTIVE =
            Boolean.parseBoolean(
                    System.getProperty(
                            "jitllm.ShowPerfInteractive",
                            "true")); // Show performance metrics in interactive mode

    /**
     * On-device greedy sampling ({@code -Djitllm.deviceSample=true}) keeps the logits on the GPU
     * and returns only the argmax token id, so it is only valid for greedy decoding (temperature
     * 0): anything else is cleared here. Where the model's GPU plans cannot sample on the device,
     * the model falls back to the host itself.
     *
     * <p>Must run before the model is loaded: the property is read into the model's execution
     * policy when it loads.
     */
    private static void guardDeviceSample(Options options) {
        if (!Boolean.getBoolean("jitllm.deviceSample")) {
            return;
        }
        if (!(options.useTornadovm() && options.temperature() == 0.0f)) {
            System.err.println("[deviceSample] ignored — requires GPU + greedy (temperature 0)");
            System.clearProperty("jitllm.deviceSample");
        }
    }

    /**
     * The request shape both modes share; only the prompt and system prompt differ per turn.
     *
     * <p>An unset {@code --temperature} or {@code --top-p} is NaN in {@link Options} and is left to
     * the request's own defaults. Passing it through would divide every logit by NaN.
     */
    static GenerationRequest.Builder request(Options options) {
        GenerationRequest.Builder builder =
                GenerationRequest.builder()
                        .maxNewTokens(options.maxNewTokens())
                        .seed(options.seed());
        if (!Float.isNaN(options.temperature())) {
            builder.temperature(options.temperature());
        }
        if (!Float.isNaN(options.topp())) {
            builder.topP(options.topp());
        }
        return builder;
    }

    private static String orDefault(float value) {
        return Float.isNaN(value) ? "default" : String.format(Locale.ROOT, "%.3f", value);
    }

    private static void runSingleInstruction(GenerationSession session, Options options) {
        GenerationRequest.Builder builder =
                request(options).prompt(options.prompt()).systemPrompt(options.systemPrompt());
        if (options.stream()) {
            builder.onEvent(event -> System.out.print(event.text()));
        }
        GenerationResult result = session.generate(builder.build());
        if (options.stream()) {
            System.out.println();
        } else {
            System.out.println(result.text());
        }
        if (result.finishReason() == FinishReason.CONTEXT_FULL && result.generatedTokens() == 0) {
            // The prompt alone filled the capacity --max-tokens sized: nothing was generated,
            // and printing a zero-token metrics block was the only sign of it.
            throw new IllegalArgumentException(
                    contextFullMessage(result.promptTokens(), options.maxTokens()));
        }
        if (SHOW_PERF_INTERACTIVE) {
            RunMetrics.printMetrics();
        }
    }

    /**
     * The diagnostic for a prompt that leaves no room to generate: {@code --max-tokens} is the
     * capacity in positions this run was sized for, prompt included.
     */
    static String contextFullMessage(int promptTokens, int maxTokens) {
        return "the prompt is "
                + promptTokens
                + " tokens and --ctx-size "
                + maxTokens
                + " is the whole capacity (prompt plus generated tokens), so nothing could be"
                + " generated; pass --ctx-size larger than the prompt";
    }

    /**
     * The chat loop. The session carries the conversation, so each turn sends only the new user
     * text; the system prompt goes with the first turn and is retained from there.
     */
    private static void runInteractive(GenerationSession session, Options options) {
        Scanner in = new Scanner(System.in);
        boolean firstTurn = true;
        while (true) {
            System.out.print("> ");
            System.out.flush();
            if (!in.hasNextLine()) {
                break;
            }
            String userText = in.nextLine();
            if (userText.equals("quit") || userText.equals("exit")) {
                break;
            }

            GenerationRequest.Builder builder = request(options).prompt(userText);
            if (firstTurn) {
                builder.systemPrompt(options.systemPrompt());
                firstTurn = false;
            }
            if (options.stream()) {
                builder.onEvent(event -> System.out.print(event.text()));
            }

            GenerationResult result = session.generate(builder.build());
            if (options.stream()) {
                System.out.println();
            } else {
                System.out.println(result.text());
            }

            if (result.finishReason() == FinishReason.CONTEXT_FULL) {
                System.err.println(
                        "\n"
                                + contextFullMessage(result.promptTokens(), options.maxTokens())
                                + " (or start a new session)");
                break;
            }
            if (SHOW_PERF_INTERACTIVE) {
                RunMetrics.printMetrics();
            }
        }
    }

    /**
     * Entry point for running the LLaMA-based model with provided command-line arguments.
     *
     * @param args command-line arguments used to configure model path, temperature, seed, etc.
     * @throws IOException if model loading or file operations fail.
     */
    static void main(String[] args) throws Exception {
        switch (entryPoint(args)) {
            case SERVE -> {
                // the server skips a leading "serve" only: spell the legacy flags that way
                String[] serve = args.clone();
                serve[0] = "serve";
                org.beehive.jitllm.server.OpenAIServer.main(serve);
            }
            case BENCH ->
                    org.beehive.jitllm.bench.JitllmBench.main(
                            java.util.Arrays.copyOfRange(args, 1, args.length));
            case BENCH_SERVE ->
                    org.beehive.jitllm.integration.cli.BenchServeCommand.main(
                            java.util.Arrays.copyOfRange(args, 2, args.length));
            case RUN ->
                    org.beehive.jitllm.integration.cli.CliErrors.reportDiagnostics(() -> run(args));
        }
    }

    /** Which program a command line starts. */
    enum EntryPoint {
        RUN,
        SERVE,
        BENCH,
        BENCH_SERVE
    }

    // @formatter:off
    /**
     * The program a command line names with its first argument: {@code serve} (or the legacy {@code
     * --server}/{@code --serve}) is the OpenAI-compatible server, {@code bench serve} the serving
     * load generator, {@code bench} the benchmark, anything else this application.
     *
     * <p>The {@code jitllm} launcher picks the main class itself, so on the JVM this only matters
     * when the class is started directly. A native image has one entry point, this one, and without
     * the dispatch {@code ./target/jitllm serve ...} failed with "Invalid option serve". {@code
     * OpenAIServer} skips a leading {@code serve}, so the server gets the arguments with the legacy
     * flags spelled that way.
     */
    // @formatter:on
    static EntryPoint entryPoint(String[] args) {
        if (args.length == 0) {
            return EntryPoint.RUN;
        }
        return switch (args[0]) {
            case "serve", "--server", "--serve" -> EntryPoint.SERVE;
            case "bench" ->
                    args.length > 1 && args[1].equals("serve")
                            ? EntryPoint.BENCH_SERVE
                            : EntryPoint.BENCH;
            default -> EntryPoint.RUN;
        };
    }

    private static void run(String[] args) throws IOException {
        Options options = Options.parseOptions(args);
        guardDeviceSample(options);
        long startedNs = System.nanoTime();
        ModelOptions modelOptions =
                new ModelRunConfig(
                                options.modelPath(),
                                options.contextLength(),
                                options.useTornadovm())
                        .modelOptions();

        try (LocalModel model = LocalModels.load(options.modelPath(), modelOptions)) {
            long modelLoadNs = System.nanoTime() - startedNs;
            try (GenerationSession session = ((TextGenerationModel) model).newSession()) {
                if (StartupDiagnostics.verbose()) {
                    String sampling =
                            options.temperature() == 0
                                    ? "greedy"
                                    : String.format(
                                            Locale.ROOT,
                                            "temperature %s / top-p %s / seed %d",
                                            orDefault(options.temperature()),
                                            orDefault(options.topp()),
                                            options.seed());
                    System.err.print(
                            StartupDiagnostics.render(
                                    model,
                                    session.prepare(),
                                    sampling,
                                    modelOptions,
                                    modelLoadNs,
                                    startedNs));
                }
                if (options.interactive()) {
                    runInteractive(session, options);
                } else {
                    runSingleInstruction(session, options);
                }
            }
        }
    }
}

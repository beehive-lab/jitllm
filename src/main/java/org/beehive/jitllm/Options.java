/*
 * Copyright (c) 2024-2026, APT Group, Department of Computer Science,
 * The University of Manchester.
 *
 * Portions of this file are derived from Llama3.java
 * (https://github.com/mukel/llama3.java),
 * Copyright (c) 2024 Alfonso² Peterssen and Copyright (c) 2024 Andrej Karpathy.
 * Used under the MIT License; see the LICENSE file.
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

import java.io.PrintStream;
import java.nio.file.Path;
import java.nio.file.Paths;

public record Options(
        Path modelPath,
        String prompt,
        String systemPrompt,
        String suffix,
        boolean interactive,
        float temperature,
        float topp,
        long seed,
        int maxTokens,
        boolean stream,
        boolean echo,
        boolean useTornadovm,
        boolean withPrefillDecode,
        int batchPrefillSize,
        int maxNewTokens) {

    /** Compatibility constructor: the former limit sized context and bounded generation. */
    public Options(
            Path modelPath,
            String prompt,
            String systemPrompt,
            String suffix,
            boolean interactive,
            float temperature,
            float topp,
            long seed,
            int maxTokens,
            boolean stream,
            boolean echo,
            boolean useTornadovm,
            boolean withPrefillDecode,
            int batchPrefillSize) {
        this(
                modelPath,
                prompt,
                systemPrompt,
                suffix,
                interactive,
                temperature,
                topp,
                seed,
                maxTokens,
                stream,
                echo,
                useTornadovm,
                withPrefillDecode,
                batchPrefillSize,
                maxTokens);
    }

    public int contextLength() {
        return maxTokens;
    }

    public static final int DEFAULT_MAX_TOKENS = 1024;

    public Options {
        require(maxTokens > 0, "--ctx-size must be positive");
        require(maxNewTokens > 0, "--max-new-tokens must be positive");
        require(
                interactive || prompt != null,
                "Missing argument: --prompt is required in --instruct mode e.g. --prompt \"Why is the sky blue?\"");
        require(
                Float.isNaN(temperature) || 0 <= temperature,
                "Invalid argument: --temperature must be non-negative");
        require(
                Float.isNaN(topp) || 0 <= topp && topp <= 1,
                "Invalid argument: --top-p must be within [0, 1]");
        require(batchPrefillSize >= 1, "Invalid argument: --batch-prefill-size must be >= 1");
        require(
                batchPrefillSize == 1 || withPrefillDecode,
                "Invalid argument: --batch-prefill-size requires --with-prefill-decode");
        // Publish to system properties so TornadoVMMasterPlan and Llama read the right values
        // even when the JAR is invoked directly (without the Python launcher).
        if (withPrefillDecode) System.setProperty("jitllm.withPrefillDecode", "true");
        if (batchPrefillSize > 1)
            System.setProperty("jitllm.prefillBatchSize", String.valueOf(batchPrefillSize));
    }

    static void require(boolean condition, String messageFormat, Object... args) {
        if (!condition) {
            throw new IllegalArgumentException(messageFormat.formatted(args));
        }
    }

    private static boolean getDefaultTornadoVM() {
        return Boolean.parseBoolean(System.getProperty("use.tornadovm", "false"));
    }

    public static void printUsage(PrintStream out) {
        out.println("Usage: jitllm run|chat [options] (legacy mode flags remain supported)");
        out.println();
        out.println("Options:");
        out.println("  --model, -m <path>            required, path to .gguf file");
        out.println("  --interactive, --chat, -i     run in chat mode");
        out.println("  --instruct                    run in instruct (once) mode, default mode");
        out.println("  --prompt, -p <string>         input prompt");
        out.println("  --system-prompt, -sp <string> (optional) system prompt (Llama models)");
        out.println(
                "  --suffix <string>             suffix for fill-in-the-middle request (Codestral)");
        out.println(
                "  --temperature, -temp <float>  temperature in [0,inf], default: auto-detected from model family");
        out.println(
                "  --top-p <float>               p value in top-p (nucleus) sampling in [0,1], default: auto-detected from model family");
        out.println("  --seed <long>                 random seed, default System.nanoTime()");
        out.println(
                "  --ctx-size, -c <int>          context capacity, including prompt and generated tokens");
        out.println(
                "  --max-new-tokens <int>        generated-token limit per request/turn, default: context capacity");
        out.println(
                "  --max-tokens, -n <int>        capacity in positions, prompt plus generated tokens (the context"
                        + " this run allocates; a prompt this long or longer is refused), default "
                        + DEFAULT_MAX_TOKENS);
        out.println(
                "  --stream <boolean>            print tokens during generation; may cause encoding artifacts for non ASCII text, default true");
        out.println(
                "  --echo <boolean>              print ALL tokens to stderr, if true, recommended to set --stream=false, default false");
        out.println(
                "  --with-prefill-decode         enable prefill/decode separation (skip logits during prefill)");
        out.println(
                "  --batch-prefill-size <int>    batched prefill chunk size; requires --with-prefill-decode, must be > 1, enables batched CPU/GPU prefill"
                        + " (default on GPU: 512, where the model supports it)");
        out.println("  --no-batch-prefill            read the prompt one token at a time on GPU");
        out.println(
                "  --no-native-libraries         keep the JIT kernels where cuBLAS/cuDNN or MLX would run (GPU default)");
        out.println(
                "  --devices <list>              split the model's layers across these TornadoVM devices, one pipeline stage each, e.g. 0:0,0:1");
        out.println(
                "  --split-mode <name>           layer (default): whole layers per device; tensor: a shard of every layer per device");
        out.println(
                "  --tensor-split <list>         share of layers per --devices entry, e.g. 41,39, default by weight bytes");
        out.println(
                "  --split-transport <name>      nccl (default, needs a -Pnccl build) or host: how the hidden state moves between devices");
        out.println(
                "  --print-taskgraph-chain       print every TaskGraph of the GPU plan and when it runs (stderr)");
        out.println();
    }

    public static Options getDefaultOptions() {
        String prompt = "Tell me a story with Java"; // Hardcoded for testing
        String systemPrompt = null;
        String suffix = null;
        float temperature = Float.NaN; // resolved from model family after loading
        float topp = Float.NaN; // resolved from model family after loading
        Path modelPath = null;
        long seed = System.nanoTime();
        int maxTokens = DEFAULT_MAX_TOKENS;
        boolean interactive = false;
        boolean stream = true;
        boolean echo = false;
        boolean useTornadoVM = getDefaultTornadoVM();

        return new Options(
                modelPath,
                prompt,
                systemPrompt,
                suffix,
                interactive,
                temperature,
                topp,
                seed,
                maxTokens,
                stream,
                echo,
                useTornadoVM,
                false,
                1);
    }

    public static Options parseOptions(String[] args) {
        String prompt = null;
        String systemPrompt = null;
        String suffix = null;
        float temperature = Float.NaN; // resolved from model family after loading
        float topp = Float.NaN; // resolved from model family after loading
        Path modelPath = null;
        long seed = System.nanoTime();
        int maxTokens = DEFAULT_MAX_TOKENS;
        boolean interactive = false;
        String mode = null;
        int firstArg = 0;
        if (args.length > 0 && (args[0].equals("run") || args[0].equals("chat"))) {
            mode = args[0];
            interactive = mode.equals("chat");
            firstArg = 1;
        }
        Integer maxNewTokens = null;
        boolean contextSpecified = false;
        boolean stream = false;
        boolean echo = false;
        Boolean useTornadovm = null; // null means not specified via command line
        boolean withPrefillDecode = false;
        int batchPrefillSize = 1;
        boolean noBatchPrefill = false;

        for (int i = firstArg; i < args.length; i++) {
            String optionName = args[i];
            require(optionName.startsWith("-"), "Invalid option %s", optionName);
            switch (optionName) {
                case "--interactive", "--chat", "-i", "--instruct" -> {
                    String requested = optionName.equals("--instruct") ? "run" : "chat";
                    require(mode == null || mode.equals(requested), "Conflicting run/chat modes");
                    mode = requested;
                    interactive = mode.equals("chat");
                }
                case "--gpu" -> useTornadovm = true;
                case "--print-taskgraph-chain" ->
                        System.setProperty(
                                org.beehive.jitllm.backend.tornado.TaskGraphChainPrinter.PROPERTY,
                                "true");
                case "--with-native-libraries" ->
                        System.setProperty(
                                org.beehive.jitllm.runtime.policy.ExecutionPolicy
                                        .NATIVE_LIBRARIES_PROPERTY,
                                "true");
                case "--no-native-libraries" ->
                        System.setProperty(
                                org.beehive.jitllm.runtime.policy.ExecutionPolicy
                                        .NATIVE_LIBRARIES_PROPERTY,
                                "false");
                case "--no-batch-prefill" -> noBatchPrefill = true;
                case "--verbose", "-v" -> System.setProperty("jitllm.verbose", "true");
                case "--with-prefill-decode" -> withPrefillDecode = true;
                case "--help", "-h" -> {
                    printUsage(System.out);
                    System.exit(0);
                }
                default -> {
                    String nextArg;
                    if (optionName.contains("=")) {
                        String[] parts = optionName.split("=", 2);
                        optionName = parts[0];
                        nextArg = parts[1];
                    } else {
                        require(i + 1 < args.length, "Missing argument for option %s", optionName);
                        nextArg = args[i + 1];
                        i += 1; // skip arg
                    }
                    switch (optionName) {
                        case "--prompt", "-p" -> prompt = nextArg;
                        case "--system-prompt", "-sp" -> systemPrompt = nextArg;
                        case "--suffix" -> suffix = nextArg;
                        case "--temperature", "--temp" -> temperature = Float.parseFloat(nextArg);
                        case "--top-p" -> topp = Float.parseFloat(nextArg);
                        case "--model", "-m" -> modelPath = Paths.get(nextArg);
                        case "--seed", "-s" -> seed = Long.parseLong(nextArg);
                        case "--ctx-size", "-c", "--max-tokens", "-n" -> {
                            require(
                                    !contextSpecified,
                                    "Specify context capacity once (--ctx-size or --max-tokens)");
                            contextSpecified = true;
                            maxTokens = Integer.parseInt(nextArg);
                            if (optionName.equals("--max-tokens") || optionName.equals("-n")) {
                                System.err.println(
                                        "--max-tokens/-n is deprecated; use --ctx-size/-c (context capacity).");
                            }
                        }
                        case "--max-new-tokens" -> maxNewTokens = Integer.parseInt(nextArg);
                        case "--stream" -> stream = Boolean.parseBoolean(nextArg);
                        case "--echo" -> echo = Boolean.parseBoolean(nextArg);
                        case "--use-tornadovm" -> useTornadovm = Boolean.parseBoolean(nextArg);
                        case "--batch-prefill-size" -> batchPrefillSize = Integer.parseInt(nextArg);
                        case "--devices" ->
                                System.setProperty(
                                        org.beehive.jitllm.runtime.backend.DeviceSplit
                                                .DEVICES_PROPERTY,
                                        nextArg);
                        case "--tensor-split" ->
                                System.setProperty(
                                        org.beehive.jitllm.runtime.backend.DeviceSplit
                                                .SHARES_PROPERTY,
                                        nextArg);
                        case "--split-mode" ->
                                System.setProperty(
                                        org.beehive.jitllm.runtime.backend.DeviceSplit
                                                .MODE_PROPERTY,
                                        nextArg);
                        case "--split-transport" ->
                                System.setProperty(
                                        org.beehive.jitllm.runtime.backend.DeviceSplit
                                                .TRANSPORT_PROPERTY,
                                        nextArg);
                        default -> require(false, "Unknown option: %s", optionName);
                    }
                }
            }
        }

        require(modelPath != null, "Missing argument: --model <path> is required");
        require(
                !interactive || (prompt == null && suffix == null),
                "chat reads prompts from the terminal; --prompt/--suffix belong to run");

        if (useTornadovm == null) {
            useTornadovm = getDefaultTornadoVM();
        }
        if (noBatchPrefill) {
            require(
                    !withPrefillDecode && batchPrefillSize == 1,
                    "--no-batch-prefill conflicts with --with-prefill-decode and --batch-prefill-size");
            System.setProperty("jitllm.withPrefillDecode", "false");
        }

        return new Options(
                modelPath,
                prompt,
                systemPrompt,
                suffix,
                interactive,
                temperature,
                topp,
                seed,
                maxTokens,
                stream,
                echo,
                useTornadovm,
                withPrefillDecode,
                batchPrefillSize,
                maxNewTokens == null ? maxTokens : maxNewTokens);
    }
}

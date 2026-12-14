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
package org.beehive.jitllm.integration.cli;

import org.beehive.jitllm.bench.serve.ServeBenchmark;
import org.beehive.jitllm.bench.serve.ServeConfig;
import org.beehive.jitllm.bench.serve.ServeResult;

/**
 * The command line of {@code jitllm bench serve}: parses the options, runs {@link ServeBenchmark}
 * and prints the report. Progress goes to stderr, the table to stdout.
 *
 * <p>It loads no model and starts no TornadoVM, so the launcher runs it on a plain JVM.
 */
public final class BenchServeCommand {

    private BenchServeCommand() {}

    public static void main(String[] args) throws Exception {
        System.exit(run(args));
    }

    /** Exit status: 0 success, 1 every request failed or the run could not start, 2 usage. */
    public static int run(String[] args) throws Exception {
        ServeConfig config;
        try {
            config = ServeConfig.parse(args);
        } catch (ServeConfig.HelpRequested h) {
            System.out.print(ServeConfig.USAGE);
            return 0;
        } catch (ServeConfig.UsageException e) {
            System.err.println("jitllm bench serve: " + e.getMessage());
            System.err.println("jitllm bench serve --help lists the options");
            return 2;
        }
        ServeResult result;
        try {
            result =
                    ServeBenchmark.run(config, line -> System.err.println("[bench serve] " + line));
        } catch (java.io.IOException | IllegalArgumentException e) {
            System.err.println("jitllm bench serve: " + e.getMessage());
            return 1;
        }
        System.out.print(result.table());
        if (config.saveResult() != null) {
            result.save(config.saveResult());
            System.err.println("[bench serve] result written to " + config.saveResult());
        }
        if (result.allFailed()) {
            System.err.println(
                    "jitllm bench serve: every request failed; first error: "
                            + result.firstError());
            return 1;
        }
        return 0;
    }
}

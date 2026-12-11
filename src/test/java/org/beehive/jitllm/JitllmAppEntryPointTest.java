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

import static org.junit.Assert.assertEquals;

import org.beehive.jitllm.JitllmApp.EntryPoint;
import org.junit.Test;

/**
 * A native image has one entry point, {@link JitllmApp}, so it dispatches the subcommands the
 * {@code jitllm} launcher would have mapped to another main class.
 */
public class JitllmAppEntryPointTest {

    @Test
    public void serveStartsTheServer() {
        assertEquals(
                EntryPoint.SERVE, JitllmApp.entryPoint(new String[] {"serve", "-m", "m.gguf"}));
        assertEquals(EntryPoint.SERVE, JitllmApp.entryPoint(new String[] {"--server", "-m", "x"}));
        assertEquals(EntryPoint.SERVE, JitllmApp.entryPoint(new String[] {"--serve"}));
    }

    @Test
    public void benchStartsTheBenchmark() {
        assertEquals(
                EntryPoint.BENCH, JitllmApp.entryPoint(new String[] {"bench", "-m", "m.gguf"}));
    }

    @Test
    public void benchServeStartsTheLoadGenerator() {
        assertEquals(
                EntryPoint.BENCH_SERVE,
                JitllmApp.entryPoint(new String[] {"bench", "serve", "--num-prompts", "4"}));
        assertEquals(EntryPoint.BENCH_SERVE, JitllmApp.entryPoint(new String[] {"bench", "serve"}));
    }

    @Test
    public void everythingElseRunsTheApplication() {
        assertEquals(EntryPoint.RUN, JitllmApp.entryPoint(new String[] {}));
        assertEquals(
                EntryPoint.RUN, JitllmApp.entryPoint(new String[] {"-m", "m.gguf", "-p", "hi"}));
        assertEquals(EntryPoint.RUN, JitllmApp.entryPoint(new String[] {"--instruct", "serve"}));
    }
}

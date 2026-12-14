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
package org.beehive.jitllm.bench.serve;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import java.nio.file.Path;
import java.util.Map;
import org.junit.Test;

public class ServeConfigTest {

    @Test
    public void defaultsFollowVllm() {
        ServeConfig c = ServeConfig.parse(new String[] {});
        assertEquals("http://127.0.0.1:8080", c.baseUrl());
        assertEquals("/v1/chat/completions", c.endpoint());
        assertTrue(c.chat());
        assertEquals("random", c.dataset());
        assertEquals(1024, c.randomInputLen());
        assertEquals(128, c.randomOutputLen());
        assertEquals(1000, c.numPrompts());
        assertTrue(Double.isInfinite(c.requestRate()));
        assertEquals(0, c.maxConcurrency());
        assertArrayEquals(new double[] {99}, c.percentiles(), 0);
        assertTrue(c.goodputMs().isEmpty());
        assertTrue(c.scrapeMetrics());
        assertNull(c.saveResult());
    }

    @Test
    public void everyOptionParses() {
        ServeConfig c =
                ServeConfig.parse(
                        new String[] {
                            "--base-url",
                            "http://localhost:8090/",
                            "--endpoint",
                            "v1/completions",
                            "--model",
                            "llama",
                            "--random-input-len",
                            "256",
                            "--random-output-len=64",
                            "--random-range-ratio",
                            "0.25",
                            "--shared-prefix-len",
                            "512",
                            "--num-prompts",
                            "32",
                            "--request-rate",
                            "2.5",
                            "--max-concurrency",
                            "4",
                            "--seed",
                            "7",
                            "--percentiles",
                            "50,90,99.9",
                            "--goodput",
                            "ttft:500",
                            "tpot:50",
                            "--ignore-eos",
                            "--no-metrics-scrape",
                            "--save-result",
                            "out/r.json",
                            "--save-detailed",
                            "--label",
                            "c4"
                        });
        assertEquals("http://localhost:8090", c.baseUrl());
        assertEquals("/v1/completions", c.endpoint());
        assertFalse(c.chat());
        assertEquals("llama", c.model());
        assertEquals(256, c.randomInputLen());
        assertEquals(64, c.randomOutputLen());
        assertEquals(0.25, c.randomRangeRatio(), 0);
        assertEquals(512, c.sharedPrefixLen());
        assertEquals(32, c.numPrompts());
        assertEquals(2.5, c.requestRate(), 0);
        assertEquals(4, c.maxConcurrency());
        assertEquals(7, c.seed());
        assertArrayEquals(new double[] {50, 90, 99.9}, c.percentiles(), 0);
        assertEquals(Map.of("ttft", 500.0, "tpot", 50.0), c.goodputMs());
        assertTrue(c.ignoreEos());
        assertFalse(c.scrapeMetrics());
        assertEquals(Path.of("out/r.json"), c.saveResult());
        assertTrue(c.saveDetailed());
        assertEquals("c4", c.label());
    }

    @Test
    public void datasetIsInferredAndChecked() {
        assertEquals(
                "sharegpt", ServeConfig.parse(new String[] {"--dataset-path", "x.json"}).dataset());
        assertEquals(
                "fixed",
                ServeConfig.parse(new String[] {"--dataset", "fixed", "--prompt", "hi"}).dataset());
        reject("--dataset", "fixed");
        reject("--dataset", "sharegpt");
        reject("--dataset", "sonnet");
    }

    @Test
    public void badValuesAreRefused() {
        reject("--num-prompts", "0");
        reject("--request-rate", "0");
        reject("--random-range-ratio", "1");
        reject("--percentiles", "101");
        reject("--goodput", "latency:5");
        reject("--goodput");
        reject("--endpoint", "/v1/embeddings");
        reject("--frobnicate");
        ServeConfig.UsageException unknown =
                assertThrows(
                        ServeConfig.UsageException.class,
                        () -> ServeConfig.parse(new String[] {"--bogus"}));
        assertEquals("unknown option --bogus", unknown.getMessage());
        reject("--model");
        assertThrows(ServeConfig.HelpRequested.class, () -> ServeConfig.parse(new String[] {"-h"}));
    }

    private static void reject(String... args) {
        assertThrows(ServeConfig.UsageException.class, () -> ServeConfig.parse(args));
    }
}

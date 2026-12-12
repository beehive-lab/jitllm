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
package org.beehive.jitllm.auxiliary.metrics;

import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import org.beehive.jitllm.inference.speculative.SpeculativeStats;
import org.junit.Test;

/** Speculative decoding's counts in every metrics format, and nothing where it did not run. */
public class SpeculativeMetricsRenderTest {

    private static RunMetricsSnapshot snapshot(SpeculativeStats speculative) {
        return RunMetricsSnapshot.of(
                1_000_000_000L,
                0L,
                100,
                100_000_000L,
                154,
                800_000_000L,
                true,
                0L,
                0L,
                0L,
                null,
                null,
                null,
                null,
                speculative);
    }

    @Test
    public void everyFormatReportsTheCounts() {
        RunMetricsSnapshot s = snapshot(new SpeculativeStats(120, 84, 40, 30));
        String human = new HumanMetricsRenderer().render(s);
        assertTrue(human, human.contains("84 of 120 drafted tokens accepted (70%)"));
        assertTrue(human, human.contains("2.20 tokens per target pass (40 verify, 30 decode)"));
        String json = new JsonMetricsRenderer().render(s);
        assertTrue(json, json.contains("\"speculative\": {"));
        assertTrue(json, json.contains("\"accepted\": 84"));
        assertTrue(json, json.contains("\"tokens_per_pass\": 2.2000"));
        String github = new GitHubMetricsRenderer().render(s);
        assertTrue(github, github.contains("| speculative acceptance | 0.70 |"));
    }

    @Test
    public void aRunWithoutItRendersAsBefore() {
        RunMetricsSnapshot s = snapshot(null);
        assertFalse(new HumanMetricsRenderer().render(s).contains("Speculative"));
        assertFalse(new JsonMetricsRenderer().render(s).contains("speculative"));
        assertFalse(new GitHubMetricsRenderer().render(s).contains("speculative"));
    }
}

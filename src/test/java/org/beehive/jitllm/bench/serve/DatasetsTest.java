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

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotEquals;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

public class DatasetsTest {

    @Rule public TemporaryFolder tmp = new TemporaryFolder();

    @Test
    public void randomPromptsHaveTheDrawnWordCountAndLengthsInRange() {
        List<SampleRequest> rs = Datasets.random(200, 100, 50, 0.2, 0, 1);
        assertEquals(200, rs.size());
        Set<Integer> outs = new HashSet<>();
        for (SampleRequest r : rs) {
            int words = r.prompt().split(" ").length;
            assertEquals(words, r.estimatedPromptTokens());
            assertTrue(words >= 80 && words <= 120);
            assertTrue(r.outputLen() >= 40 && r.outputLen() <= 60);
            assertNull(r.sharedPrefix());
            outs.add(r.outputLen());
        }
        assertTrue("lengths should vary with a range ratio", outs.size() > 5);
    }

    @Test
    public void randomWithoutRangeIsExactAndSeeded() {
        List<SampleRequest> a = Datasets.random(10, 64, 16, 0, 0, 5);
        for (SampleRequest r : a) {
            assertEquals(64, r.prompt().split(" ").length);
            assertEquals(16, r.outputLen());
        }
        assertEquals(a, Datasets.random(10, 64, 16, 0, 0, 5));
        assertNotEquals(a, Datasets.random(10, 64, 16, 0, 0, 6));
        assertNotEquals("prompts differ", a.get(0).prompt(), a.get(1).prompt());
    }

    @Test
    public void sharedPrefixIsTheSameForEveryRequest() {
        List<SampleRequest> rs = Datasets.random(8, 32, 8, 0, 256, 9);
        String prefix = rs.get(0).sharedPrefix();
        assertEquals(256, prefix.split(" ").length);
        for (SampleRequest r : rs) {
            assertEquals(prefix, r.sharedPrefix());
            assertEquals(32 + 256, r.estimatedPromptTokens());
        }
        assertThrows(IllegalArgumentException.class, () -> Datasets.random(1, 8, 8, 1.0, 0, 1));
    }

    @Test
    public void fixedRepeatsThePrompt() {
        List<SampleRequest> rs = Datasets.fixed("Explain SIMD in one paragraph.", 3, 64, 0, 0);
        assertEquals(3, rs.size());
        for (SampleRequest r : rs) {
            assertEquals("Explain SIMD in one paragraph.", r.prompt());
            assertEquals(64, r.outputLen());
        }
    }

    @Test
    public void shareGptLoadsFiltersShufflesAndOversamples() throws Exception {
        Path file = tmp.newFile("sharegpt.json").toPath();
        Files.writeString(
                file,
                """
                [
                  {"id": "a", "conversations": [
                    {"from": "human", "value": "What is the tallest mountain on Earth, and how tall?"},
                    {"from": "gpt", "value": "Mount Everest, at about 8849 metres above sea level."}]},
                  {"id": "b", "conversations": [{"from": "human", "value": "only one turn here"}]},
                  {"id": "c", "conversations": [
                    {"from": "human", "value": "hi"},
                    {"from": "gpt", "value": "A prompt this short is skipped by the length filter."}]},
                  {"id": "d", "conversations": [
                    {"from": "human", "value": "Write a haiku about the sea and the shore, please."},
                    {"from": "gpt", "value": "Waves fold into sand / salt wind carries gull voices / the tide keeps its time"}]}
                ]
                """,
                StandardCharsets.UTF_8);
        List<SampleRequest> rs = Datasets.shareGpt(file, 5, 0, 0, 0);
        assertEquals(5, rs.size());
        Set<String> prompts = new HashSet<>();
        for (SampleRequest r : rs) {
            prompts.add(r.prompt());
            assertEquals(Datasets.estimateTokens(r.prompt()), r.estimatedPromptTokens());
            assertTrue(r.outputLen() >= 4);
        }
        assertEquals(2, prompts.size());
        assertEquals(List.of(rs.get(0), rs.get(1)), List.of(rs.get(2), rs.get(3)));
        assertEquals(rs, Datasets.shareGpt(file, 5, 0, 0, 0));

        List<SampleRequest> fixedOut = Datasets.shareGpt(file, 2, 32, 16, 0);
        for (SampleRequest r : fixedOut) {
            assertEquals(32, r.outputLen());
            assertEquals(16, r.sharedPrefix().split(" ").length);
        }
    }

    @Test
    public void shareGptWithoutUsableConversationsFails() throws Exception {
        Path file = tmp.newFile("empty.json").toPath();
        Files.writeString(file, "[{\"conversations\": []}]");
        assertThrows(IllegalArgumentException.class, () -> Datasets.shareGpt(file, 1, 0, 0, 0));
        Files.writeString(file, "{\"not\": \"a list\"}");
        assertThrows(IllegalArgumentException.class, () -> Datasets.shareGpt(file, 1, 0, 0, 0));
    }
}

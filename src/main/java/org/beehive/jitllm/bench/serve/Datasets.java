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

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Random;

/**
 * The workloads of {@code jitllm bench serve}: random, fixed and ShareGPT prompts, each optionally
 * behind a shared system prompt.
 *
 * <p>The client has no tokenizer: it does not load the model. Random prompts are built from common
 * English words that the Llama, Qwen and Mistral tokenizers each encode as one token after a space,
 * so a prompt of N words lands near N tokens; the report counts the server's {@code
 * usage.prompt_tokens} instead wherever the server returns usage.
 */
final class Datasets {

    private Datasets() {}

    /** One token each (with the leading space) in the common BPE vocabularies. */
    static final List<String> WORDS =
            List.of(
                    "the",
                    "of",
                    "and",
                    "to",
                    "in",
                    "is",
                    "for",
                    "that",
                    "with",
                    "on",
                    "as",
                    "was",
                    "by",
                    "at",
                    "from",
                    "his",
                    "an",
                    "were",
                    "are",
                    "which",
                    "this",
                    "be",
                    "or",
                    "has",
                    "had",
                    "not",
                    "but",
                    "first",
                    "one",
                    "their",
                    "its",
                    "new",
                    "after",
                    "who",
                    "they",
                    "have",
                    "her",
                    "she",
                    "two",
                    "been",
                    "other",
                    "when",
                    "there",
                    "all",
                    "during",
                    "into",
                    "school",
                    "time",
                    "may",
                    "years",
                    "more",
                    "most",
                    "only",
                    "over",
                    "city",
                    "some",
                    "world",
                    "would",
                    "where",
                    "later",
                    "up",
                    "such",
                    "used",
                    "many",
                    "can",
                    "state",
                    "about",
                    "national",
                    "out",
                    "known",
                    "university",
                    "united",
                    "then",
                    "made",
                    "film",
                    "him",
                    "also",
                    "under",
                    "these",
                    "between",
                    "american",
                    "series",
                    "three",
                    "season",
                    "year",
                    "team",
                    "game",
                    "music",
                    "people",
                    "part",
                    "work",
                    "family",
                    "house",
                    "water",
                    "light",
                    "small",
                    "large",
                    "river",
                    "road",
                    "north",
                    "south",
                    "east",
                    "west",
                    "town",
                    "early",
                    "local",
                    "public",
                    "group",
                    "number",
                    "line",
                    "high",
                    "long",
                    "great",
                    "book",
                    "life",
                    "day",
                    "home",
                    "field",
                    "power",
                    "point",
                    "place",
                    "case",
                    "system",
                    "history",
                    "church",
                    "court",
                    "party",
                    "station",
                    "company",
                    "war",
                    "army",
                    "player",
                    "show",
                    "story",
                    "name",
                    "area",
                    "member",
                    "general",
                    "best",
                    "own",
                    "second",
                    "left",
                    "right",
                    "old",
                    "young",
                    "side",
                    "end",
                    "set",
                    "back",
                    "open",
                    "red",
                    "black",
                    "white",
                    "green",
                    "blue",
                    "king",
                    "son",
                    "father",
                    "mother",
                    "free",
                    "air",
                    "land",
                    "sea",
                    "fire",
                    "art",
                    "song",
                    "album",
                    "band");

    static String words(Random rng, int count) {
        StringBuilder sb = new StringBuilder(count * 6);
        for (int k = 0; k < count; k++) {
            if (k > 0) {
                sb.append(' ');
            }
            sb.append(WORDS.get(rng.nextInt(WORDS.size())));
        }
        return sb.toString();
    }

    /**
     * The common system prompt of {@code --shared-prefix-len}: the same text for every request of a
     * run, so a server with prefix caching reuses it.
     */
    static String sharedPrefix(int words, long seed) {
        if (words <= 0) {
            return null;
        }
        return words(new Random(seed ^ 0x5eed_0f_5ba7edL), words);
    }

    /**
     * vLLM's random dataset: input and output lengths drawn uniformly from {@code [len*(1-r),
     * len*(1+r)]}, the output at least 1.
     */
    static List<SampleRequest> random(
            int numPrompts,
            int inputLen,
            int outputLen,
            double rangeRatio,
            int sharedPrefixLen,
            long seed) {
        if (!(rangeRatio >= 0 && rangeRatio < 1)) {
            throw new IllegalArgumentException("--random-range-ratio must be in [0, 1)");
        }
        Random rng = new Random(seed);
        String prefix = sharedPrefix(sharedPrefixLen, seed);
        int inLow = (int) Math.floor(inputLen * (1 - rangeRatio));
        int inHigh = (int) Math.ceil(inputLen * (1 + rangeRatio));
        int outLow = Math.max(1, (int) Math.floor(outputLen * (1 - rangeRatio)));
        int outHigh = Math.max(1, (int) Math.ceil(outputLen * (1 + rangeRatio)));
        List<SampleRequest> out = new ArrayList<>(numPrompts);
        for (int k = 0; k < numPrompts; k++) {
            int in = Math.max(1, uniform(rng, inLow, inHigh));
            int o = uniform(rng, outLow, outHigh);
            out.add(new SampleRequest(prefix, words(rng, in), in + sharedPrefixLen, o));
        }
        return out;
    }

    /** The same prompt {@code numPrompts} times. */
    static List<SampleRequest> fixed(
            String prompt, int numPrompts, int outputLen, int sharedPrefixLen, long seed) {
        String prefix = sharedPrefix(sharedPrefixLen, seed);
        int estimate = estimateTokens(prompt) + sharedPrefixLen;
        List<SampleRequest> out = new ArrayList<>(numPrompts);
        for (int k = 0; k < numPrompts; k++) {
            out.add(new SampleRequest(prefix, prompt, estimate, outputLen));
        }
        return out;
    }

    /**
     * A ShareGPT file (a JSON list of {@code {"conversations": [{"from", "value"}, ...]}}): the
     * first turn is the prompt and the second sets the output length, unless {@code
     * outputLenOverride} is positive. Shuffled with the seed, like vLLM; conversations with fewer
     * than two turns, a prompt or reply under 4 estimated tokens, a prompt over 1024 estimated
     * tokens, or a prompt plus output over 2048 estimated tokens, are skipped; the rest repeat when
     * the file has fewer than {@code numPrompts}.
     */
    static List<SampleRequest> shareGpt(
            Path path, int numPrompts, int outputLenOverride, int sharedPrefixLen, long seed)
            throws IOException {
        Object root = BenchJson.parse(Files.readString(path, StandardCharsets.UTF_8));
        if (!(root instanceof List<?> entries)) {
            throw new IllegalArgumentException(path + ": expected a JSON list of conversations");
        }
        List<String[]> pairs = new ArrayList<>();
        for (Object e : entries) {
            if (e instanceof Map<?, ?> m && m.get("conversations") instanceof List<?> turns) {
                if (turns.size() >= 2
                        && turns.get(0) instanceof Map<?, ?> q
                        && turns.get(1) instanceof Map<?, ?> a
                        && q.get("value") instanceof String prompt
                        && a.get("value") instanceof String reply) {
                    pairs.add(new String[] {prompt, reply});
                }
            }
        }
        Collections.shuffle(pairs, new Random(seed));
        String prefix = sharedPrefix(sharedPrefixLen, seed);
        List<SampleRequest> valid = new ArrayList<>();
        for (String[] pair : pairs) {
            if (valid.size() >= numPrompts) {
                break;
            }
            int promptIn = estimateTokens(pair[0]);
            int in = promptIn + sharedPrefixLen;
            int replyLen = estimateTokens(pair[1]);
            int o = outputLenOverride > 0 ? outputLenOverride : replyLen;
            if (promptIn < 4
                    || (outputLenOverride <= 0 && replyLen < 4)
                    || in > 1024
                    || in + o > 2048) {
                continue;
            }
            valid.add(new SampleRequest(prefix, pair[0], in, o));
        }
        if (valid.isEmpty()) {
            throw new IllegalArgumentException(path + ": no usable conversations");
        }
        List<SampleRequest> out = new ArrayList<>(numPrompts);
        for (int k = 0; k < numPrompts; k++) {
            out.add(valid.get(k % valid.size()));
        }
        return out;
    }

    /** About four characters per token, the usual rule of thumb for English BPE vocabularies. */
    static int estimateTokens(String text) {
        return Math.max(1, Math.round(text.length() / 4.0f));
    }

    private static int uniform(Random rng, int low, int high) {
        return high <= low ? low : low + rng.nextInt(high - low + 1);
    }
}

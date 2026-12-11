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
package org.beehive.jitllm.inference.grammar;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.beehive.jitllm.format.GGUF;
import org.beehive.jitllm.tokenizer.LlamaTokenizer;
import org.beehive.jitllm.tokenizer.Qwen3Tokenizer;
import org.beehive.jitllm.tokenizer.Tokenizer;
import org.beehive.jitllm.tokenizer.Vocabulary;

/**
 * Mask latency per generated token, on real vocabularies read from GGUF metadata only (no weights),
 * and on a synthetic 150k byte-level one. Not a test: run by hand.
 *
 * <pre>
 * java --enable-preview -cp target/classes:target/test-classes \
 *     org.beehive.jitllm.inference.grammar.GrammarMaskBenchmark [model.gguf ...]
 * </pre>
 *
 * <p>Each case tokenizes a document that satisfies the schema and feeds it token by token, timing
 * the mask of every step: the first pass on a fresh grammar (every state new: the cold cost), the
 * second on a new processor of the same grammar (masks cached: what a repeated schema costs).
 */
public final class GrammarMaskBenchmark {

    private static final String SCHEMA =
            "{\"type\":\"object\",\"properties\":{"
                    + "\"name\":{\"type\":\"string\"},"
                    + "\"age\":{\"type\":\"integer\",\"minimum\":0,\"maximum\":150},"
                    + "\"email\":{\"type\":\"string\",\"format\":\"email\"},"
                    + "\"tags\":{\"type\":\"array\",\"items\":{\"type\":\"string\"}},"
                    + "\"address\":{\"type\":\"object\",\"properties\":{"
                    + "\"street\":{\"type\":\"string\"},\"city\":{\"type\":\"string\"},"
                    + "\"zip\":{\"type\":[\"string\",\"null\"]}},\"required\":[\"city\"]},"
                    + "\"active\":{\"type\":\"boolean\"}},"
                    + "\"required\":[\"name\",\"age\",\"tags\",\"address\"]}";

    private static final String DOCUMENT =
            "{\"name\": \"Ada Lovelace, Countess of Lovelace\", \"age\": 36, \"email\":"
                    + " \"ada.lovelace@example.org\", \"tags\": [\"mathematics\", \"poetry\","
                    + " \"analytical engine\", \"notes on the Bernoulli numbers\"], \"address\":"
                    + " {\"street\": \"12 St James's Square\", \"city\": \"London\", \"zip\":"
                    + " null}, \"active\": false}";

    public static void main(String[] args) throws Exception {
        List<String> models =
                args.length > 0
                        ? List.of(args)
                        : List.of(
                                "/mnt/storage/gguf_models/Qwen2.5-0.5B-Instruct-f16.gguf",
                                "/mnt/storage/gguf_models/Llama-3.2-1B-Instruct-Q8_0.gguf");
        for (String model : models) {
            Path path = Path.of(model);
            if (!Files.exists(path)) {
                System.out.println("skip (missing): " + model);
                continue;
            }
            Map<String, Object> metadata = GGUF.loadGGUFMetadata(path).getMetadata();
            String arch = (String) metadata.get("general.architecture");
            Tokenizer tokenizer;
            Set<Integer> eos;
            if (arch.startsWith("qwen")) {
                Qwen3Tokenizer qwen =
                        new Qwen3Tokenizer(
                                metadata, Vocabulary.fromTokensAndScores(metadata), false);
                tokenizer = qwen;
                eos =
                        Set.of(
                                qwen.getSpecialTokens().get("<|im_end|>"),
                                qwen.getSpecialTokens().get("<|endoftext|>"));
            } else {
                LlamaTokenizer llama =
                        new LlamaTokenizer(metadata, Vocabulary.fromTokens(metadata));
                tokenizer = llama;
                eos = Set.of(llama.getSpecialTokens().get("<|eot_id|>"));
            }
            long t0 = System.nanoTime();
            TokenVocabulary vocabulary = TokenVocabulary.of(tokenizer, eos);
            long t1 = System.nanoTime();
            List<Integer> tokens = tokenizer.encodeAsList(DOCUMENT);
            report(path.getFileName().toString(), vocabulary, (t1 - t0) / 1e6, tokens);
        }

        // Synthetic: 150k tokens, each byte string decoded from the real-like corpus.
        long t0 = System.nanoTime();
        byte[][] synthetic = SyntheticVocabulary.build(150_000, 1);
        int eos = SyntheticVocabulary.eos(synthetic);
        TokenVocabulary vocabulary = TokenVocabulary.of(synthetic, Set.of(eos));
        long t1 = System.nanoTime();
        report("synthetic-150k", vocabulary, (t1 - t0) / 1e6, greedyBytes(synthetic, DOCUMENT));
    }

    /** {@code text} as the longest-match tokens of {@code vocabulary}. */
    private static List<Integer> greedyBytes(byte[][] vocabulary, String text) {
        byte[] b = text.getBytes(java.nio.charset.StandardCharsets.UTF_8);
        List<Integer> out = new ArrayList<>();
        int i = 0;
        while (i < b.length) {
            int best = b[i] & 0xFF;
            int bestLength = 1;
            for (int t = 256; t < vocabulary.length; t++) {
                byte[] v = vocabulary[t];
                if (v != null
                        && v.length > bestLength
                        && i + v.length <= b.length
                        && Arrays.equals(v, 0, v.length, b, i, i + v.length)) {
                    best = t;
                    bestLength = v.length;
                }
            }
            out.add(best);
            i += bestLength;
        }
        return out;
    }

    private static void report(
            String name, TokenVocabulary vocabulary, double buildMs, List<Integer> tokens) {
        // Warm the JIT on a throwaway grammar first, so the numbers are steady-state code.
        for (int k = 0; k < 3; k++) {
            run(StructuredOutput.jsonSchema(SCHEMA), vocabulary, tokens);
        }
        StructuredOutput out = StructuredOutput.jsonSchema(SCHEMA);
        double[] cold = run(out, vocabulary, tokens);
        double[] warm = run(out, vocabulary, tokens);
        StructuredOutput any = StructuredOutput.jsonObject();
        double[] anyCold = run(any, vocabulary, tokens);
        System.out.printf(
                "%s: vocab %d, trie %d nodes, decode+trie %.0f ms, %d tokens%n",
                name, vocabulary.size(), vocabulary.trieNodes(), buildMs, tokens.size());
        System.out.println("  schema, first request (cold): " + stats(cold));
        System.out.println("  schema, repeat request (warm): " + stats(warm));
        System.out.println("  json_object, first request:    " + stats(anyCold));
    }

    private static double[] run(
            StructuredOutput out, TokenVocabulary vocabulary, List<Integer> tokens) {
        GrammarLogitsProcessor p = out.processor(vocabulary);
        float[] logits = new float[vocabulary.size()];
        double[] ms = new double[tokens.size() + 1];
        for (int i = 0; i <= tokens.size(); i++) {
            long t0 = System.nanoTime();
            p.applyMask(logits);
            ms[i] = (System.nanoTime() - t0) / 1e6;
            if (i < tokens.size()) {
                p.acceptToken(tokens.get(i));
            }
        }
        if (!p.isAccepting()) {
            throw new AssertionError("document not accepted");
        }
        return ms;
    }

    private static String stats(double[] ms) {
        double[] sorted = ms.clone();
        Arrays.sort(sorted);
        double mean = Arrays.stream(ms).average().orElse(0);
        return String.format(
                "mean %.3f ms, p50 %.3f, p90 %.3f, p99 %.3f, max %.3f",
                mean,
                sorted[sorted.length / 2],
                sorted[(int) (sorted.length * 0.9)],
                sorted[Math.min(sorted.length - 1, (int) (sorted.length * 0.99))],
                sorted[sorted.length - 1]);
    }
}

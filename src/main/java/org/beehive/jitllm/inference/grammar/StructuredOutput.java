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

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.beehive.jitllm.inference.grammar.Grammar.Expr;
import org.beehive.jitllm.tokenizer.Tokenizer;

/**
 * Structured output: constrain generation to a JSON schema, any JSON, a regular expression or a
 * fixed list of choices — vLLM's {@code structured_outputs} ({@code json}, {@code json_object},
 * {@code regex}, {@code choice}) in plain Java.
 *
 * <p>A {@code StructuredOutput} is compiled once and is immutable and thread-safe; keep it and
 * reuse it across requests, since what it learns about a vocabulary (byte transitions, token masks)
 * is shared by every processor it makes for that vocabulary. Each generation needs its own
 * processor:
 *
 * <pre>{@code
 * StructuredOutput schema = StructuredOutput.jsonSchema(schemaJson);
 * SamplingParams params =
 *         SamplingParams.of(0.7f, 0.95f, seed)
 *                 .withLogitsProcessors(List.of(schema.processor(tokenizer, stopTokens)));
 * }</pre>
 *
 * <p>The processor masks every token that would break the structure and allows a stop token only
 * once the output is complete. It needs the scores on the host, so it applies wherever {@link
 * org.beehive.jitllm.inference.sampler.ProcessingSampler} does.
 */
public final class StructuredOutput {

    private final Grammar grammar;
    private final ByteProgram program;
    private final Map<TokenVocabulary, CompiledGrammar> compiled = new HashMap<>();

    private StructuredOutput(Grammar grammar) {
        this.grammar = grammar;
        this.program = ByteProgram.lower(grammar);
    }

    /** Output that is valid JSON and matches {@code schema}; see {@link JsonSchemaCompiler}. */
    public static StructuredOutput jsonSchema(String schema) {
        return new StructuredOutput(JsonSchemaCompiler.compile(schema));
    }

    public static StructuredOutput jsonSchema(String schema, JsonSchemaCompiler.Options options) {
        return new StructuredOutput(JsonSchemaCompiler.compile(schema, options));
    }

    /** Any JSON object: OpenAI's {@code response_format: {"type": "json_object"}}. */
    public static StructuredOutput jsonObject() {
        return new StructuredOutput(
                JsonSchemaCompiler.anyObject(JsonSchemaCompiler.Options.DEFAULT));
    }

    /** Any JSON value (object, array, string, number, boolean or null). */
    public static StructuredOutput jsonValue() {
        return new StructuredOutput(
                JsonSchemaCompiler.anyValue(JsonSchemaCompiler.Options.DEFAULT));
    }

    /** Output that {@code pattern} matches as a whole; see {@link RegexCompiler}. */
    public static StructuredOutput regex(String pattern) {
        return new StructuredOutput(RegexCompiler.compile(pattern));
    }

    /** Output that is exactly one of {@code choices}, verbatim. */
    public static StructuredOutput choice(List<String> choices) {
        if (choices.isEmpty()) {
            throw new GrammarException("choice needs at least one option");
        }
        List<Expr> options = new ArrayList<>();
        for (String c : choices) {
            options.add(Grammar.literal(c));
        }
        return new StructuredOutput(Grammar.of(Grammar.alt(options)));
    }

    /** Output that {@code grammar} matches. */
    public static StructuredOutput grammar(Grammar grammar) {
        return new StructuredOutput(grammar);
    }

    public Grammar grammar() {
        return grammar;
    }

    /** A byte-level matcher of this grammar, for checking text. */
    public GrammarMatcher matcher() {
        return GrammarMatcher.of(grammar);
    }

    /**
     * A processor for one generation with {@code tokenizer}.
     *
     * @param stopTokens the tokens that end generation (the chat format's stop tokens); they are
     *     allowed only once the output is complete
     */
    public GrammarLogitsProcessor processor(Tokenizer tokenizer, Set<Integer> stopTokens) {
        return processor(TokenVocabulary.of(tokenizer, stopTokens));
    }

    /** A processor for one generation over {@code vocabulary}. */
    public GrammarLogitsProcessor processor(TokenVocabulary vocabulary) {
        return compile(vocabulary).newProcessor();
    }

    /**
     * This grammar bound to {@code vocabulary}; cached per vocabulary for as long as this {@code
     * StructuredOutput} is reachable (in practice one tokenizer per model).
     */
    public CompiledGrammar compile(TokenVocabulary vocabulary) {
        synchronized (compiled) {
            return compiled.computeIfAbsent(vocabulary, v -> new CompiledGrammar(program, v));
        }
    }
}

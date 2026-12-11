# Structured outputs

Constrained decoding in plain Java: a request can require its output to match a JSON
schema, be any JSON object, match a regular expression, or be one of a fixed list of
strings. This is the shape of vLLM's `structured_outputs` (`json`, `json_object`,
`regex`, `choice`), which vLLM delegates to xgrammar. Here it is a JVM library in
`org.beehive.jitllm.inference.grammar` with no native code and no dependencies. It plugs
into sampling through the `LogitsProcessor` seam (see [`execution.md`](execution.md#sampling)).

```java
StructuredOutput schema = StructuredOutput.jsonSchema(schemaJson); // compile once, reuse
SamplingParams params =
        SamplingParams.of(0.7f, 0.95f, seed)
                .withLogitsProcessors(List.of(
                        schema.processor(model.tokenizer(), model.chatFormat().getStopTokens())));
```

`StructuredOutput.jsonObject()`, `jsonValue()`, `regex(String)`, `choice(List)` and
`grammar(Grammar)` build the other kinds. Each generation needs a processor of its own,
because the processor holds the matcher state. HTTP `response_format` is not wired yet.

## Pipeline

| Stage | Type | What it does |
| --- | --- | --- |
| Front ends | `JsonSchemaCompiler`, `RegexCompiler`, `StructuredOutput.choice` | turn a schema, pattern or list into a `Grammar` |
| IR | `Grammar` | context-free grammar over Unicode characters: `Chars`, `Seq`, `Alt`, `Repeat`, named `Ref`s (recursion allowed) |
| Lowering | `ByteProgram` | turns character sets into UTF-8 byte-range sequences and alternations and repetitions into rules. It refuses left recursion |
| Matcher | `Automaton` (`GrammarMatcher` exposes it) | byte-level pushdown automaton with hash-consed stacks, determinized lazily: each set of live stacks becomes a state id, and each `(state, byte)` transition is computed once |
| Vocabulary | `TokenVocabulary` | every token decoded once to its raw bytes (`Tokenizer.tokenBytes`), laid out as a preorder byte trie. Cached per tokenizer |
| Masks | `CompiledGrammar` | allowed-token bitmask per state, from one scan of the trie that skips any subtree whose prefix is rejected. Cached per state and shared by every request using the grammar |
| Sampling | `GrammarLogitsProcessor` | sets disallowed tokens to `-inf`, then advances on each generated token |

**Bytes, not strings.** Byte-level BPE tokens (Llama 3, Qwen, Granite) often carry half a
UTF-8 character, so the matcher runs on bytes and the vocabulary is decoded to bytes. The
two halves of a character split across two tokens match exactly as if they were one token.

**EOS and control tokens.** The stop tokens are allowed only when the grammar accepts the
output so far. Control tokens, meaning those `tokenBytes` returns `null` for, are never
allowed, and neither are tokens with no bytes.

**No silent fallback.** If the processor is asked to consume a token the grammar does not
allow, or a stop token before the output is complete, it throws `GrammarException`. A
schema keyword that constrains values but cannot be enforced is refused at compile time,
not dropped. If a mask excludes every token, the sampler refuses the step.

**Memory.** A `CompiledGrammar` serializes access per *epoch* (an automaton plus its mask
cache). Once an epoch passes 65,536 states, new processors start a fresh epoch. Masks are
cached LRU, up to 64 MiB per epoch.

## JSON Schema subset

Supported: `type` (one or a list); `properties`, `required`, `additionalProperties`;
`items`, `prefixItems` (and the legacy tuple form), `minItems`, `maxItems`; `enum`,
`const`; `anyOf`, `oneOf` (treated as "any of"); a one-element `allOf`; local `$ref`,
including recursive ones; `minLength`, `maxLength`, `pattern`, and the `format`s `date`,
`time`, `date-time`, `uuid`, `ipv4`, `email`; integer `minimum`, `maximum`,
`exclusiveMinimum`, `exclusiveMaximum`; `minimum: 0` on `number`; OpenAPI's `nullable`.

Choices made, matching xgrammar and OpenAI's strict mode:

- Properties appear in the order the schema declares them. Optional ones may be skipped.
- With `properties` present and `additionalProperties` absent, no other key is allowed.
- Whitespace between tokens is any JSON whitespace by default. `Options.COMPACT` allows
  none, which also stops a model from padding the output with newlines.
- Keys are not checked for uniqueness where any key is allowed (`additionalProperties`,
  `json_object`), because uniqueness is not context-free.
- Unknown keywords and unknown formats are annotations and are ignored. `not`, `if`,
  `patternProperties`, `uniqueItems: true`, `multipleOf`, bounds on `number` other than
  `minimum: 0`, and similar keywords are refused.

## Performance

The mask computed for each generated token is measured by `GrammarMaskBenchmark` (test
tree; run by hand). It feeds an 87–89 token document that satisfies a nested schema with
eight properties, one token at a time, on one CPU core.

| Vocabulary | Trie nodes | Decode + trie | First request, mean (p90) | Repeat request, mean |
| --- | --- | --- | --- | --- |
| Qwen2.5 (151,936) | 333,009 | 205 ms | 1.01 ms (2.18) | 0.06 ms |
| Llama 3.2 (128,256) | 274,520 | 145 ms | 0.89 ms (1.90) | 0.06 ms |
| synthetic byte-level (150,000) | 670,376 | 87 ms | 1.56 ms (2.37) | 0.24 ms |

In the "first request" column, every state is new to the grammar. In the "repeat request"
column, a second request with the same grammar is served from the mask cache, and the time
is mostly the pass that writes `-inf` into the logits row.

## Not yet

- HTTP `response_format` / `guided_*` wiring in the OpenAI server.
- Device-side sampling: processors need the scores on the host.
- Speculative decoding: `GrammarLogitsProcessor.rollback(n)` exists, but nothing calls it yet.

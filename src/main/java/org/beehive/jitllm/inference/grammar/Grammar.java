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

import java.util.List;

/**
 * A context-free grammar over Unicode code points, compiled to flat arrays.
 *
 * <p>Every rule is a list of alternatives; every alternative is a sequence of elements. An element
 * {@code e >= 0} is the character set {@code charSets[e]}; an element {@code e < 0} refers to rule
 * {@code -e - 1}. Repetition, optionality and grouping have already been rewritten into plain rules
 * by {@link GbnfParser}, so this is all a matcher needs.
 *
 * <p>Immutable and thread-safe.
 */
public final class Grammar {

    final CharSet[] charSets;

    /** {@code alternatives[a]} is the element sequence of alternative {@code a}. */
    final int[][] alternatives;

    /** Alternatives of rule {@code r} are {@code ruleStart[r] .. ruleStart[r + 1] - 1}. */
    final int[] ruleStart;

    final String[] ruleNames;
    final int root;

    /** The GBNF this was parsed from: equal sources are equal grammars. */
    final String source;

    Grammar(
            List<CharSet> charSets,
            List<int[]> alternatives,
            int[] ruleStart,
            String[] ruleNames,
            int root,
            String source) {
        this.charSets = charSets.toArray(CharSet[]::new);
        this.alternatives = alternatives.toArray(int[][]::new);
        this.ruleStart = ruleStart;
        this.ruleNames = ruleNames;
        this.root = root;
        this.source = source;
    }

    /**
     * Parses a grammar in the GBNF notation (the one llama.cpp documents in its {@code
     * grammars/README.md}), starting from the rule named {@code root}.
     *
     * @throws IllegalArgumentException with the position, on a syntax error, an undefined rule, or
     *     a grammar with no {@code root}
     */
    public static Grammar parse(String gbnf) {
        return new GbnfParser(gbnf).parse();
    }

    /**
     * The grammar of JSON documents valid under {@code jsonSchema}.
     *
     * @throws IllegalArgumentException for a schema keyword this converter cannot enforce; such a
     *     schema is refused rather than enforced in part
     */
    public static Grammar fromJsonSchema(String jsonSchema) {
        return parse(JsonSchemaGrammar.toGbnf(jsonSchema));
    }

    int ruleCount() {
        return ruleNames.length;
    }

    @Override
    public String toString() {
        return "Grammar[" + ruleCount() + " rules, " + alternatives.length + " alternatives]";
    }
}

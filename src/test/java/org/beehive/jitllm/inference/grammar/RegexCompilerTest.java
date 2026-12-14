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

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import java.util.List;
import java.util.Random;
import java.util.regex.Pattern;
import org.junit.Test;

/** The regex subset, checked against {@link java.util.regex} on the same strings. */
public class RegexCompilerTest {

    private static final List<String> PATTERNS =
            List.of(
                    "abc",
                    "a|bc|",
                    "a*b+c?",
                    "(ab)*",
                    "(?:a|b){2,3}c",
                    "a{3}",
                    "a{2,}",
                    "[a-c]+x",
                    "[^ab]*",
                    "\\d{1,3}(\\.\\d+)?",
                    "\\w+@\\w+\\.com",
                    "(?<word>[a-z]+)-(?P<n>\\d+)",
                    "x.y",
                    "[\\d.]+",
                    "a+?b*?",
                    "[-a]+",
                    "[a-]+",
                    "\\(\\)",
                    "(a|ab)(c|bcd)(d*)",
                    "[é東😀]+",
                    "\\u00e9|\\x41",
                    "\\s*\\S+");

    private static final char[] ALPHABET = "abcdxy-.@(){},12 \t\n_é東😀A".toCharArray();

    @Test
    public void agreesWithJavaRegexOnRandomStrings() {
        Random random = new Random(7);
        for (String pattern : PATTERNS) {
            Grammar grammar = RegexCompiler.compile(pattern);
            Pattern reference = Pattern.compile(pattern.replace("(?P<", "(?<"));
            for (int k = 0; k < 400; k++) {
                String text = randomString(random, pattern);
                boolean expected = reference.matcher(text).matches();
                assertEquals(
                        "/" + pattern + "/ on \"" + text + "\"",
                        expected,
                        GrammarMatcher.matches(grammar, text));
            }
        }
    }

    /** Mostly strings the pattern matches, built by sampling until some do. */
    private static String randomString(Random random, String pattern) {
        StringBuilder sb = new StringBuilder();
        int length = random.nextInt(8);
        for (int i = 0; i < length; i++) {
            // half the time a character from the pattern itself, so matches are common
            if (random.nextBoolean()) {
                int cp = pattern.codePointAt(random.nextInt(pattern.length()));
                if (Character.isLowSurrogate((char) cp)) {
                    continue;
                }
                sb.appendCodePoint(cp);
            } else {
                char c = ALPHABET[random.nextInt(ALPHABET.length)];
                if (Character.isSurrogate(c)) {
                    sb.append("😀");
                } else {
                    sb.append(c);
                }
            }
        }
        return sb.toString();
    }

    @Test
    public void anchorsAtTheEndsAreAccepted() {
        assertTrue(GrammarMatcher.matches(RegexCompiler.compile("^ab$"), "ab"));
        assertTrue(GrammarMatcher.matches(RegexCompiler.compile("a\\$"), "a$"));
    }

    @Test
    public void unsupportedSyntaxIsRefused() {
        for (String bad :
                List.of(
                        "a\\1", "(?=a)", "(?i)a", "\\bword", "a^b", "a$b", "*a", "(a", "a)", "[a",
                        "\\p{L}")) {
            assertThrows(bad, GrammarException.class, () -> RegexCompiler.compile(bad));
        }
    }

    @Test
    public void matcherAdvanceIsAllOrNothing() {
        GrammarMatcher m = GrammarMatcher.of(RegexCompiler.compile("ab+c"));
        assertTrue(m.advance("ab"));
        int mark = m.mark();
        assertFalse(m.advance("bx"));
        assertTrue(m.advance("bbc"));
        assertTrue(m.isAccepting());
        assertFalse(m.canAdvance());
        m.reset(mark);
        assertFalse(m.isAccepting());
        assertTrue(m.advance("c"));
        assertTrue(m.isAccepting());
    }

    @Test
    public void everyCodePointClassLowersToItsExactUtf8() {
        // A class over ranges that cross every UTF-8 length boundary and the surrogates.
        CharSet set =
                CharSet.range(0x70, 0x90)
                        .union(CharSet.range(0x7F0, 0x810))
                        .union(CharSet.range(0xD7F0, 0xE010))
                        .union(CharSet.range(0xFFF0, 0x10010))
                        .union(CharSet.range(0x10FFF0, CharSet.MAX));
        Grammar grammar = Grammar.of(Grammar.chars(set));
        GrammarMatcher m = GrammarMatcher.of(grammar);
        for (int cp = 0; cp <= CharSet.MAX; cp += (cp < 0x11000 ? 1 : 97)) {
            if (cp >= 0xD800 && cp <= 0xDFFF) {
                continue;
            }
            m.reset();
            boolean matched = m.advance(new String(Character.toChars(cp))) && m.isAccepting();
            assertEquals(Integer.toHexString(cp), set.contains(cp), matched);
        }
    }
}

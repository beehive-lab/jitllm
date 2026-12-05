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
import static org.junit.Assert.assertNotSame;
import static org.junit.Assert.assertSame;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import java.nio.charset.StandardCharsets;
import org.junit.Test;

/** GBNF parsing and the byte-level automaton. */
public class GrammarTest {

    private static GrammarAutomaton automaton(String gbnf) {
        return new GrammarAutomaton(Grammar.parse(gbnf));
    }

    @Test
    public void alternativesOfLiterals() {
        GrammarAutomaton a = automaton("root ::= \"yes\" | \"no\"");
        assertTrue(a.matches("yes"));
        assertTrue(a.matches("no"));
        assertFalse(a.matches("ye"));
        assertTrue(a.isPrefix("ye"));
        assertFalse(a.isPrefix("yess"));
        assertFalse(a.isPrefix("x"));
    }

    @Test
    public void classesAndBoundedRepetition() {
        GrammarAutomaton a = automaton("root ::= [a-c]{2,3} \"!\"?");
        assertTrue(a.matches("ab"));
        assertTrue(a.matches("abc!"));
        assertFalse(a.matches("a"));
        assertFalse(a.matches("abcd"));
        assertFalse(a.matches("abd"));
    }

    @Test
    public void exactAndOpenEndedRepetition() {
        assertTrue(automaton("root ::= \"x\"{3}").matches("xxx"));
        assertFalse(automaton("root ::= \"x\"{3}").matches("xx"));
        GrammarAutomaton atLeast = automaton("root ::= \"x\"{2,}");
        assertFalse(atLeast.matches("x"));
        assertTrue(atLeast.matches("xxxxxxx"));
    }

    @Test
    public void negatedClassesAndAnyCharacter() {
        GrammarAutomaton a = automaton("root ::= [^0-9]+");
        assertTrue(a.matches("abc"));
        assertFalse(a.matches("a1"));
        assertTrue(automaton("root ::= . .").matches("é!"));
    }

    @Test
    public void groupsStarAndPlus() {
        GrammarAutomaton star = automaton("root ::= (\"ab\")*");
        assertTrue(star.matches(""));
        assertTrue(star.matches("abab"));
        assertFalse(star.matches("aba"));
        GrammarAutomaton plus = automaton("root ::= (\"a\" | \"b\")+ \"c\"");
        assertTrue(plus.matches("abbac"));
        assertFalse(plus.matches("c"));
    }

    @Test
    public void rulesReferToEachOtherAcrossLinesWithComments() {
        String gbnf =
                """
                # a list of digits
                root ::=
                  "[" items? "]"   # brackets
                items ::= digit ("," digit)*
                digit ::= [0-9]
                """;
        GrammarAutomaton a = automaton(gbnf);
        assertTrue(a.matches("[]"));
        assertTrue(a.matches("[1,2,3]"));
        assertFalse(a.matches("[1,]"));
    }

    @Test
    public void escapes() {
        assertTrue(automaton("root ::= \"\\x41\\u00e9\\n\\\"\"").matches("Aé\n\""));
        assertTrue(automaton("root ::= [\\]\\-]+").matches("]-]"));
    }

    @Test
    public void multiByteCharactersAreJudgedByteByByte() {
        GrammarAutomaton a = automaton("root ::= \"é\" | [α-ω]+");
        assertTrue(a.matches("é"));
        assertTrue(a.matches("αβγ"));
        byte[] zhe = "ж".getBytes(StandardCharsets.UTF_8); // U+0436, outside both
        byte[] e = "é".getBytes(StandardCharsets.UTF_8);
        assertSame(
                "no code point with this lead byte is in the grammar",
                a.dead,
                a.step(a.initial, zhe[0] & 0xFF));
        GrammarAutomaton.State half = a.step(a.initial, e[0] & 0xFF);
        assertNotSame(a.dead, half);
        assertFalse("mid-character is never accepting", half.accepting);
        assertTrue(a.step(half, e[1] & 0xFF).accepting);
    }

    @Test
    public void equalStatesAreTheSameObject() {
        GrammarAutomaton a = automaton("root ::= \"\\\"\" [a-z]* \"\\\"\"");
        GrammarAutomaton.State open = a.step(a.initial, '"');
        GrammarAutomaton.State afterOne = a.step(open, 'x');
        GrammarAutomaton.State afterTwo = a.step(afterOne, 'y');
        assertSame("a string body returns to one state", afterOne, afterTwo);
    }

    @Test
    public void leftRecursionIsRefused() {
        IllegalArgumentException e =
                assertThrows(
                        IllegalArgumentException.class,
                        () -> automaton("root ::= root \"a\" | \"a\""));
        assertTrue(e.getMessage(), e.getMessage().contains("left recursion"));
    }

    @Test
    public void malformedGrammarsNameTheProblem() {
        assertTrue(
                assertThrows(IllegalArgumentException.class, () -> Grammar.parse("x ::= \"a\""))
                        .getMessage()
                        .contains("root"));
        assertTrue(
                assertThrows(IllegalArgumentException.class, () -> Grammar.parse("root ::= y"))
                        .getMessage()
                        .contains("'y'"));
        String message =
                assertThrows(
                                IllegalArgumentException.class,
                                () -> Grammar.parse("root ::= \"a\"\nother ::= [abc"))
                        .getMessage();
        assertTrue(message, message.contains("line 2"));
        assertThrows(IllegalArgumentException.class, () -> Grammar.parse("root ::= \"a\"{3,1}"));
        assertThrows(IllegalArgumentException.class, () -> Grammar.parse("root ::= \"a\" )"));
    }

    @Test
    public void completeStatesTakeNoMoreInput() {
        GrammarAutomaton a = automaton("root ::= \"ok\"");
        GrammarAutomaton.State done = a.step(a.initial, "ok".getBytes(StandardCharsets.UTF_8));
        assertTrue(done.isComplete());
        assertEquals(a.dead, a.step(done, '!'));
    }

    @Test
    public void onlyShortestFormUtf8IsAccepted() {
        GrammarAutomaton a = automaton("root ::= \"d\" | [\\u0100-\\U0010FFFF]");
        // C1 A4 and E0 81 A4 both "decode" to 'd' but are not UTF-8.
        assertSame(a.dead, a.step(a.initial, new byte[] {(byte) 0xC1, (byte) 0xA4}));
        assertSame(a.dead, a.step(a.initial, new byte[] {(byte) 0xE0, (byte) 0x81, (byte) 0xA4}));
        // A lead byte that can only start an overlong form dies at once.
        assertSame(a.dead, a.step(a.initial, (byte) 0xC0 & 0xFF));
        // Surrogates and code points past U+10FFFF are not characters.
        assertSame(a.dead, a.step(a.initial, new byte[] {(byte) 0xED, (byte) 0xA0}));
        assertSame(a.dead, a.step(a.initial, (byte) 0xF5 & 0xFF));
        assertTrue(a.matches("d"));
        assertTrue(a.matches("\u0100"));
        assertTrue(a.matches("\uD83D\uDE00")); // U+1F600, four bytes
    }
}

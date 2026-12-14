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

import static org.beehive.jitllm.inference.grammar.Grammar.alt;
import static org.beehive.jitllm.inference.grammar.Grammar.chars;
import static org.beehive.jitllm.inference.grammar.Grammar.literal;
import static org.beehive.jitllm.inference.grammar.Grammar.repeat;
import static org.beehive.jitllm.inference.grammar.Grammar.seq;

import java.math.BigInteger;
import java.util.ArrayList;
import java.util.List;
import org.beehive.jitllm.inference.grammar.Grammar.Expr;

/**
 * The canonical decimal integers (no leading zeros, no {@code -0}, no {@code +}) in a range, as a
 * grammar: the usual digit-by-digit construction, one fixed-length piece per digit count.
 */
final class IntegerRange {

    private IntegerRange() {}

    private static final CharSet DIGIT = CharSet.range('0', '9');

    /**
     * @param lo the least value, or {@code null} for no lower bound
     * @param hi the greatest value, or {@code null} for no upper bound
     */
    static Expr of(BigInteger lo, BigInteger hi) {
        List<Expr> options = new ArrayList<>();
        if (lo == null || lo.signum() < 0) {
            // -hi'..-lo' over the positive magnitudes
            BigInteger magnitudeLo = hi != null && hi.signum() < 0 ? hi.negate() : BigInteger.ONE;
            BigInteger magnitudeHi = lo == null ? null : lo.negate();
            options.add(seq(literal("-"), natural(magnitudeLo, magnitudeHi)));
        }
        if (hi == null || hi.signum() >= 0) {
            BigInteger from = lo == null || lo.signum() < 0 ? BigInteger.ZERO : lo;
            options.add(natural(from, hi));
        }
        return alt(options);
    }

    /** {@code a..b}, both non-negative; {@code b == null} is unbounded. */
    private static Expr natural(BigInteger a, BigInteger b) {
        String as = a.toString();
        List<Expr> options = new ArrayList<>();
        int lengthA = as.length();
        int lengthB = b == null ? lengthA : b.toString().length();
        for (int length = lengthA; length <= lengthB; length++) {
            String lower = length == lengthA ? as : "1" + "0".repeat(length - 1);
            String upper = b != null && length == lengthB ? b.toString() : "9".repeat(length);
            options.add(fixed(lower, upper));
        }
        if (b == null) {
            options.add(
                    seq(
                            chars(CharSet.range('1', '9')),
                            repeat(chars(DIGIT), lengthA, Grammar.Repeat.UNBOUNDED)));
        }
        return alt(options);
    }

    /** Digit strings of one length between {@code lo} and {@code hi}. */
    private static Expr fixed(String lo, String hi) {
        if (lo.isEmpty()) {
            return Grammar.EMPTY;
        }
        char l = lo.charAt(0);
        char h = hi.charAt(0);
        String loRest = lo.substring(1);
        String hiRest = hi.substring(1);
        if (l == h) {
            return seq(literal(String.valueOf(l)), fixed(loRest, hiRest));
        }
        int n = loRest.length();
        if (loRest.equals("0".repeat(n)) && hiRest.equals("9".repeat(n))) {
            return seq(chars(CharSet.range(l, h)), repeat(chars(DIGIT), n, n));
        }
        List<Expr> options = new ArrayList<>();
        options.add(seq(literal(String.valueOf(l)), fixed(loRest, "9".repeat(n))));
        if (l + 1 <= h - 1) {
            options.add(seq(chars(CharSet.range(l + 1, h - 1)), repeat(chars(DIGIT), n, n)));
        }
        options.add(seq(literal(String.valueOf(h)), fixed("0".repeat(n), hiRest)));
        return alt(options);
    }
}

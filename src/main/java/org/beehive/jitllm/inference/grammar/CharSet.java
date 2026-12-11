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
import java.util.Arrays;
import java.util.List;

/**
 * An immutable set of Unicode code points, kept as sorted, disjoint, non-adjacent closed ranges.
 *
 * <p>The terminal of a {@link Grammar}: grammars are written over characters, and only lowering
 * turns a set into the UTF-8 byte sequences the matcher walks. Surrogates ({@code U+D800..U+DFFF})
 * have no UTF-8 encoding and are dropped when a set is lowered.
 */
public final class CharSet {

    /** The highest code point. */
    public static final int MAX = 0x10FFFF;

    public static final CharSet EMPTY = new CharSet(new int[0]);

    /** Every code point. */
    public static final CharSet ANY = range(0, MAX);

    /** {@code [lo0, hi0, lo1, hi1, ...]}, sorted, disjoint and non-adjacent. */
    private final int[] ranges;

    private CharSet(int[] ranges) {
        this.ranges = ranges;
    }

    /** The code points {@code lo..hi}, both inclusive. */
    public static CharSet range(int lo, int hi) {
        if (lo < 0 || hi > MAX || lo > hi) {
            throw new IllegalArgumentException("bad code point range " + lo + ".." + hi);
        }
        return new CharSet(new int[] {lo, hi});
    }

    /** One code point. */
    public static CharSet of(int codePoint) {
        return range(codePoint, codePoint);
    }

    /** Every code point of {@code chars}. */
    public static CharSet of(String chars) {
        CharSet set = EMPTY;
        for (int cp : chars.codePoints().toArray()) {
            set = set.union(of(cp));
        }
        return set;
    }

    /** The ranges as {@code [lo, hi]} pairs; a copy. */
    public int[] ranges() {
        return ranges.clone();
    }

    public boolean isEmpty() {
        return ranges.length == 0;
    }

    public boolean contains(int codePoint) {
        for (int i = 0; i < ranges.length; i += 2) {
            if (codePoint < ranges[i]) {
                return false;
            }
            if (codePoint <= ranges[i + 1]) {
                return true;
            }
        }
        return false;
    }

    /** The single code point of a one-element set, or -1. */
    public int single() {
        return ranges.length == 2 && ranges[0] == ranges[1] ? ranges[0] : -1;
    }

    public CharSet union(CharSet other) {
        int[] all = new int[ranges.length + other.ranges.length];
        System.arraycopy(ranges, 0, all, 0, ranges.length);
        System.arraycopy(other.ranges, 0, all, ranges.length, other.ranges.length);
        return normalize(all);
    }

    /** Every code point not in this set. */
    public CharSet complement() {
        List<Integer> out = new ArrayList<>();
        int next = 0;
        for (int i = 0; i < ranges.length; i += 2) {
            if (ranges[i] > next) {
                out.add(next);
                out.add(ranges[i] - 1);
            }
            next = ranges[i + 1] + 1;
        }
        if (next <= MAX) {
            out.add(next);
            out.add(MAX);
        }
        return new CharSet(out.stream().mapToInt(Integer::intValue).toArray());
    }

    public CharSet intersect(CharSet other) {
        return complement().union(other.complement()).complement();
    }

    public CharSet minus(CharSet other) {
        return intersect(other.complement());
    }

    private static CharSet normalize(int[] pairs) {
        int n = pairs.length / 2;
        long[] packed = new long[n];
        for (int i = 0; i < n; i++) {
            packed[i] = ((long) pairs[2 * i] << 32) | pairs[2 * i + 1];
        }
        Arrays.sort(packed);
        int[] out = new int[pairs.length];
        int m = 0;
        for (long p : packed) {
            int lo = (int) (p >>> 32);
            int hi = (int) p;
            if (m > 0 && lo <= out[m - 1] + 1) {
                out[m - 1] = Math.max(out[m - 1], hi);
            } else {
                out[m++] = lo;
                out[m++] = hi;
            }
        }
        return new CharSet(Arrays.copyOf(out, m));
    }

    /**
     * The UTF-8 encodings of this set, as byte-range sequences: a byte string is the encoding of a
     * member exactly when it matches one sequence, each byte inside its {@code [lo, hi]} pair. The
     * split is the classic one (RE2, Rust's {@code regex-syntax}): every range is cut where its
     * encoded length changes and where its continuation bytes stop spanning the full {@code
     * 80..BF}, so that each piece is a plain product of byte ranges.
     *
     * @return one {@code int[]} per sequence: {@code [lo0, hi0, lo1, hi1, ...]}, one pair per byte
     */
    List<int[]> utf8Sequences() {
        List<int[]> out = new ArrayList<>();
        for (int i = 0; i < ranges.length; i += 2) {
            int lo = ranges[i];
            int hi = ranges[i + 1];
            // Drop the surrogates.
            if (lo <= 0xDFFF && hi >= 0xD800) {
                if (lo < 0xD800) {
                    split(lo, 0xD7FF, out);
                }
                if (hi > 0xDFFF) {
                    split(0xE000, hi, out);
                }
            } else {
                split(lo, hi, out);
            }
        }
        return out;
    }

    private static final int[] LENGTH_LIMITS = {0x7F, 0x7FF, 0xFFFF, MAX};

    private static void split(int lo, int hi, List<int[]> out) {
        // Cut where the encoded length changes.
        for (int limit : LENGTH_LIMITS) {
            if (lo <= limit && hi > limit) {
                split(lo, limit, out);
                split(limit + 1, hi, out);
                return;
            }
        }
        if (hi <= 0x7F) {
            out.add(new int[] {lo, hi});
            return;
        }
        int length = utf8Length(lo);
        for (int k = 1; k < length; k++) {
            int mask = (1 << (6 * k)) - 1;
            if ((lo & ~mask) != (hi & ~mask)) {
                if ((lo & mask) != 0) {
                    split(lo, lo | mask, out);
                    split((lo | mask) + 1, hi, out);
                    return;
                }
                if ((hi & mask) != mask) {
                    split(lo, (hi & ~mask) - 1, out);
                    split(hi & ~mask, hi, out);
                    return;
                }
            }
        }
        byte[] a = encode(lo);
        byte[] b = encode(hi);
        int[] seq = new int[2 * a.length];
        for (int k = 0; k < a.length; k++) {
            seq[2 * k] = a[k] & 0xFF;
            seq[2 * k + 1] = b[k] & 0xFF;
        }
        out.add(seq);
    }

    private static int utf8Length(int cp) {
        return cp <= 0x7F ? 1 : cp <= 0x7FF ? 2 : cp <= 0xFFFF ? 3 : 4;
    }

    /** The UTF-8 encoding of one code point; surrogates included, for the splitter only. */
    static byte[] encode(int cp) {
        return switch (utf8Length(cp)) {
            case 1 -> new byte[] {(byte) cp};
            case 2 -> new byte[] {(byte) (0xC0 | cp >> 6), (byte) (0x80 | cp & 0x3F)};
            case 3 ->
                    new byte[] {
                        (byte) (0xE0 | cp >> 12),
                        (byte) (0x80 | cp >> 6 & 0x3F),
                        (byte) (0x80 | cp & 0x3F)
                    };
            default ->
                    new byte[] {
                        (byte) (0xF0 | cp >> 18),
                        (byte) (0x80 | cp >> 12 & 0x3F),
                        (byte) (0x80 | cp >> 6 & 0x3F),
                        (byte) (0x80 | cp & 0x3F)
                    };
        };
    }

    @Override
    public boolean equals(Object o) {
        return o instanceof CharSet other && Arrays.equals(ranges, other.ranges);
    }

    @Override
    public int hashCode() {
        return Arrays.hashCode(ranges);
    }

    @Override
    public String toString() {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < ranges.length; i += 2) {
            sb.append(String.format("%X", ranges[i]));
            if (ranges[i + 1] != ranges[i]) {
                sb.append('-').append(String.format("%X", ranges[i + 1]));
            }
            if (i + 2 < ranges.length) {
                sb.append(' ');
            }
        }
        return sb.append(']').toString();
    }
}

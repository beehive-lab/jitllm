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
 * A set of Unicode code points as sorted, disjoint, inclusive ranges.
 *
 * <p>Immutable. A negated class is stored by its complement, so matching never needs to know it was
 * negated.
 */
final class CharSet {

    static final int MAX_CODE_POINT = Character.MAX_CODE_POINT;

    static final CharSet ANY = new CharSet(new int[] {0, MAX_CODE_POINT});

    /** {@code lo0, hi0, lo1, hi1, ...}: sorted, disjoint, not adjacent. */
    private final int[] ranges;

    private CharSet(int[] ranges) {
        this.ranges = ranges;
    }

    static CharSet of(int codePoint) {
        return new CharSet(new int[] {codePoint, codePoint});
    }

    /** From inclusive {@code [lo, hi]} pairs in any order, possibly overlapping. */
    static CharSet ofRanges(List<int[]> pairs, boolean negated) {
        List<int[]> sorted = new ArrayList<>(pairs);
        sorted.sort((a, b) -> Integer.compare(a[0], b[0]));
        List<int[]> merged = new ArrayList<>();
        for (int[] r : sorted) {
            if (r[0] > r[1]) {
                throw new IllegalArgumentException(
                        "character range is backwards: " + r[0] + "-" + r[1]);
            }
            if (!merged.isEmpty() && r[0] <= merged.getLast()[1] + 1) {
                merged.getLast()[1] = Math.max(merged.getLast()[1], r[1]);
            } else {
                merged.add(new int[] {r[0], r[1]});
            }
        }
        if (negated) {
            List<int[]> complement = new ArrayList<>();
            int next = 0;
            for (int[] r : merged) {
                if (r[0] > next) {
                    complement.add(new int[] {next, r[0] - 1});
                }
                next = r[1] + 1;
            }
            if (next <= MAX_CODE_POINT) {
                complement.add(new int[] {next, MAX_CODE_POINT});
            }
            merged = complement;
        }
        int[] flat = new int[merged.size() * 2];
        for (int i = 0; i < merged.size(); i++) {
            flat[2 * i] = merged.get(i)[0];
            flat[2 * i + 1] = merged.get(i)[1];
        }
        return new CharSet(flat);
    }

    boolean contains(int codePoint) {
        return intersects(codePoint, codePoint);
    }

    /** Whether any code point in {@code [lo, hi]} is in the set. */
    boolean intersects(int lo, int hi) {
        // first range whose upper bound is >= lo
        int left = 0;
        int right = ranges.length / 2;
        while (left < right) {
            int mid = (left + right) >>> 1;
            if (ranges[2 * mid + 1] < lo) {
                left = mid + 1;
            } else {
                right = mid;
            }
        }
        return left < ranges.length / 2 && ranges[2 * left] <= hi;
    }

    boolean isEmpty() {
        return ranges.length == 0;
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
            sb.append(Integer.toHexString(ranges[i]));
            if (ranges[i + 1] != ranges[i]) {
                sb.append('-').append(Integer.toHexString(ranges[i + 1]));
            }
            if (i + 2 < ranges.length) {
                sb.append(' ');
            }
        }
        return sb.append(']').toString();
    }
}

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
package org.beehive.jitllm.auxiliary.metrics;

import java.util.Arrays;
import java.util.concurrent.atomic.LongAdder;

/**
 * A Prometheus histogram over durations, recorded in nanoseconds and exposed in seconds.
 *
 * <p>Lock-free on the hot path: an observation is one binary search over the bucket bounds and two
 * {@link LongAdder} increments. Buckets are stored non-cumulative and summed into Prometheus's
 * cumulative {@code le} form only when scraped, so a recording thread never touches more than the
 * one bucket its value falls in.
 */
final class PrometheusHistogram {

    private final double[] upperBoundsSeconds;
    private final long[] upperBoundsNanos;

    /** One per finite bound, then the {@code +Inf} bucket. Non-cumulative. */
    private final LongAdder[] buckets;

    private final LongAdder sumNanos = new LongAdder();

    PrometheusHistogram(double... upperBoundsSeconds) {
        if (upperBoundsSeconds.length == 0) {
            throw new IllegalArgumentException("a histogram needs at least one finite bucket");
        }
        this.upperBoundsSeconds = upperBoundsSeconds.clone();
        this.upperBoundsNanos = new long[upperBoundsSeconds.length];
        for (int i = 0; i < upperBoundsSeconds.length; i++) {
            if (i > 0 && upperBoundsSeconds[i] <= upperBoundsSeconds[i - 1]) {
                throw new IllegalArgumentException(
                        "bucket bounds must be strictly increasing: "
                                + Arrays.toString(upperBoundsSeconds));
            }
            upperBoundsNanos[i] = Math.round(upperBoundsSeconds[i] * 1e9);
        }
        this.buckets = new LongAdder[upperBoundsSeconds.length + 1];
        for (int i = 0; i < buckets.length; i++) {
            buckets[i] = new LongAdder();
        }
    }

    /** Records one duration. A negative one — a clock read out of order — counts as zero. */
    void observeNanos(long nanos) {
        long value = Math.max(0L, nanos);
        int at = Arrays.binarySearch(upperBoundsNanos, value);
        // Found: the value sits on a bound, and le is inclusive. Not found: the insertion point is
        // the first bound above it, or buckets.length - 1 (+Inf) when it is above them all.
        buckets[at >= 0 ? at : -at - 1].increment();
        sumNanos.add(value);
    }

    double[] upperBoundsSeconds() {
        return upperBoundsSeconds.clone();
    }

    /**
     * Cumulative counts, one per finite bound and then {@code +Inf}. The last element is the count:
     * deriving it from the buckets, rather than from a separate adder, keeps {@code _count} equal
     * to the {@code +Inf} bucket in every scrape however observations interleave with it.
     */
    long[] cumulativeCounts() {
        long[] cumulative = new long[buckets.length];
        long running = 0;
        for (int i = 0; i < buckets.length; i++) {
            running += buckets[i].sum();
            cumulative[i] = running;
        }
        return cumulative;
    }

    double sumSeconds() {
        return sumNanos.sum() / 1e9;
    }
}

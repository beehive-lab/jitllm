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
package org.beehive.jitllm.runtime.memory;

import org.beehive.jitllm.runtime.diagnostics.DiagnosticCode;

/**
 * How long a context one batched-prefill attention-score array can hold.
 *
 * <p>Batched prefill keeps the scores of a whole chunk at once: one row per (query token, head),
 * one column per key, so the array grows with the context times the prefill width. Like the
 * key/value cache ({@link KeyValueAddressing}) it is one TornadoVM array, indexed by {@code int}.
 * Qwen3.8-27B (24 heads) at the default 512-token chunk reaches that at about 174,700 tokens, well
 * short of its 262,144-token window. The product used to be taken in {@code int} — where it wrapped
 * silently — or with {@code Math.toIntExact}, which failed with a bare {@code ArithmeticException}
 * that named neither the context nor what would fit.
 */
public final class AttentionScoreAddressing {

    /**
     * Contexts are offered in whole multiples of this: the families pad their key columns to 32 or
     * 128, and a multiple of 128 is its own padded width under either.
     */
    private static final int GRANULE = 128;

    private AttentionScoreAddressing() {}

    /**
     * Elements of a score array of {@code rows} rows by {@code keys} columns, for a context of
     * {@code contextLength} tokens, or the coded refusal when one array cannot hold them.
     *
     * @param rows query rows: the prefill width (as padded) times the heads
     * @param keys key columns: the context as the family pads it
     */
    public static int elements(int rows, int keys, int contextLength) {
        long elements = (long) rows * keys;
        if (elements > KeyValueAddressing.MAX_ARRAY_ELEMENTS) {
            throw new IllegalArgumentException(
                    tooLongMessage(contextLength, rows, largestContext(rows)));
        }
        return (int) elements;
    }

    /** The longest context, in whole granules, whose score array of {@code rows} rows fits. */
    public static int largestContext(int rows) {
        long keys = KeyValueAddressing.MAX_ARRAY_ELEMENTS / Math.max(1, rows);
        return (int) Math.min(Integer.MAX_VALUE, keys / GRANULE * GRANULE);
    }

    /** The coded refusal for a context whose score array one array cannot hold. */
    static String tooLongMessage(int contextLength, int rows, int largest) {
        return DiagnosticCode.KV_CACHE_NOT_ADDRESSABLE.message(
                "a context of "
                        + contextLength
                        + " tokens needs a batched-prefill attention-score array ("
                        + rows
                        + " query rows by the context) larger than one TornadoVM array can"
                        + " address; at this prefill width the most it can hold is "
                        + largest
                        + " tokens. Pass --ctx-size "
                        + largest
                        + " or less, or a smaller --batch-prefill-size.");
    }
}

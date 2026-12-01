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
 * How long a context one key/value array can hold.
 *
 * <p>A TornadoVM array is indexed by {@code int}, so the keys of one sequence (and, separately, its
 * values) must fit in {@link Integer#MAX_VALUE} elements: {@code blocks × layers × blockSize ×
 * kvDim}, the context rounded up to whole blocks. That is independent of how much memory the device
 * has. Llama-3.2-3B (28 key/value layers × 1024 values per token) reaches it at about 74,900
 * tokens, well short of its 131,072-token window; Llama-3.2-1B (16 × 512) never does.
 *
 * <p>One place for the arithmetic, so the allocation that refuses a context, the preflight that
 * picks one and the server that explains it agree.
 */
public final class KeyValueAddressing {

    /** The most elements one TornadoVM array can hold. */
    public static final long MAX_ARRAY_ELEMENTS = Integer.MAX_VALUE;

    private KeyValueAddressing() {}

    /** Elements of one sequence's key (or value) array for {@code contextLength} tokens. */
    public static long privateElements(int contextLength, int kvLayers, int kvDim, int blockSize) {
        long blocks = (contextLength + (long) blockSize - 1) / blockSize;
        return blocks * kvLayers * blockSize * kvDim;
    }

    /** The longest context, in whole blocks, whose private key/value arrays one array can hold. */
    public static int largestPrivateContext(int kvLayers, int kvDim, int blockSize) {
        long perBlock = (long) kvLayers * blockSize * kvDim;
        long blocks = MAX_ARRAY_ELEMENTS / perBlock;
        return (int) Math.min(Integer.MAX_VALUE, blocks * blockSize);
    }

    /**
     * The longest context per slot a shared pool of {@code slots} sequences can hold: the pool is
     * one array of {@code slots × blocks + 1} blocks (the extra one is the scratch block inactive
     * slots write to).
     */
    public static int largestPooledContext(int kvLayers, int kvDim, int blockSize, int slots) {
        long perBlock = (long) kvLayers * blockSize * kvDim;
        long blocks = (MAX_ARRAY_ELEMENTS / perBlock - 1) / Math.max(1, slots);
        return (int) Math.max(0, Math.min(Integer.MAX_VALUE, blocks * blockSize));
    }

    /** The coded refusal for a context whose key/value cache one array cannot hold. */
    public static String tooLongMessage(int contextLength, int largest) {
        return DiagnosticCode.KV_CACHE_NOT_ADDRESSABLE.message(
                "a context of "
                        + contextLength
                        + " tokens needs a key/value cache larger than one TornadoVM array can"
                        + " address; the most this model can hold is "
                        + largest
                        + " tokens. Pass --ctx-size "
                        + largest
                        + " or less (or leave it out to use the largest that fits).");
    }
}

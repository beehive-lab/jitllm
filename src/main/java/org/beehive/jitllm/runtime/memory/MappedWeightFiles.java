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

import java.nio.file.Path;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Where each memory-mapped weight's data lies in its model file, recorded by the loader that maps
 * it, for code that reads the bytes without the mapping. Example: Qwen4's batched prefill reads a
 * staged layer's experts from the file without the page cache.
 */
public final class MappedWeightFiles {

    /** The file holding a weight's data, and the data's offset in it. */
    public record Range(Path path, long offset) {}

    private static final Map<Long, Range> RANGES = new ConcurrentHashMap<>();

    private MappedWeightFiles() {}

    /**
     * Records that the weight data mapped at {@code address} starts at {@code offset} of {@code
     * path}.
     */
    public static void record(long address, Path path, long offset) {
        RANGES.put(address, new Range(path, offset));
    }

    /** The file range of the weight data mapped at {@code address}, or {@code null}. */
    public static Range of(long address) {
        return RANGES.get(address);
    }
}

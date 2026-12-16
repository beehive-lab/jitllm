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
package org.beehive.jitllm.runtime.backend;

import org.beehive.jitllm.api.Experimental;

/**
 * A <b>resolved</b> device: the answer a backend gives to a {@link DeviceSelector}.
 *
 * <p>An interface, not a value, because the descriptor is <b>backend-owned</b> — the Tornado
 * backend has a {@code TornadoDevice} behind it and the CPU backend has nothing behind it at all,
 * and neither of those belongs in {@code runtime.backend}. What crosses the boundary is this: an
 * identity, a capability set, and a name a human can read in an error message.
 */
@Experimental
public interface Device {

    /** Stable opaque identity. This, not the selector, is what a cache key compares. */
    DeviceId id();

    /**
     * What lowering may vary on. Not derivable from {@link #id()} — see {@link DeviceCapabilities}.
     */
    DeviceCapabilities capabilities();

    /**
     * A human-readable name for diagnostics — a platform or product string. Never parsed, and never
     * used as an identity: {@link #id()} is for that.
     */
    String displayName();

    default BackendId backend() {
        return id().backend();
    }

    /**
     * The largest workgroup (threads per block) the device accepts, as the runtime reports it, or 0
     * when unknown. A kernel whose lane mapping assumes an exact local size asks this before it is
     * selected: a runtime that silently shrinks a workgroup does not run that kernel's arithmetic,
     * it runs a different one.
     */
    default long maxWorkGroupSize() {
        return 0L;
    }

    /**
     * Bytes of local (shared, threadgroup) memory one workgroup may use, as the runtime reports it,
     * or 0 when unknown. A kernel whose local arrays scale with its workgroup size asks this to
     * pick a size whose arrays fit: a device refuses to build a kernel that asks for more.
     */
    default long localMemoryBytes() {
        return 0L;
    }

    /**
     * Whether this device's native arrays can be built over a file mapped read-only and shared, and
     * read there in place.
     *
     * <p>Example: on an Apple M4 Pro, Qwen4-35B-A3B's 19 GiB of weights mapped copy-on-write are
     * copied into anonymous memory when Metal maps them in place, and page to swap; mapped
     * read-only they stay the file's pages. False by default, and wherever a device copies weights
     * into its own memory.
     */
    default boolean readsReadOnlyMappings() {
        return false;
    }

    /**
     * How many compute units (streaming multiprocessors) the device runs blocks on, or 0 when
     * unknown. A GEMM sized in waves of blocks asks this to decide how far to split its reduction.
     */
    default int computeUnits() {
        return 0;
    }
}

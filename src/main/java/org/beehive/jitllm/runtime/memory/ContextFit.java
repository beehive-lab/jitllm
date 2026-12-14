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

import org.beehive.jitllm.api.Experimental;

/**
 * The longest context a model can be loaded with here, and what decided it.
 *
 * @param contextLength the chosen context, in tokens
 * @param modelContextLength the window the model file declares
 * @param addressableContextLength the longest context one key/value array can hold ({@link
 *     KeyValueAddressing})
 * @param limitedBy which of the three set {@code contextLength}
 */
@Experimental
public record ContextFit(
        int contextLength, int modelContextLength, int addressableContextLength, Limit limitedBy) {

    /** What bounded the context. */
    public enum Limit {
        /** The model's own window: everything it supports fits. */
        MODEL,
        /** The longest key/value array the backend can address. */
        ADDRESSING,
        /** The configured device memory budget ({@code tornado.device.memory}). */
        MEMORY_BUDGET
    }

    /** Whether the context is shorter than the model's own window. */
    public boolean limited() {
        return contextLength < modelContextLength;
    }
}

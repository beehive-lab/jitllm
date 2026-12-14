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
package org.beehive.jitllm.model.template;

/**
 * A chat template that cannot be parsed, uses something this renderer does not support, or raised
 * an error itself ({@code raise_exception}).
 */
public final class TemplateException extends RuntimeException {

    private final int line;

    TemplateException(String message, int line) {
        super(message);
        this.line = line;
    }

    /** The template line, or 0 when not known. */
    public int line() {
        return line;
    }
}

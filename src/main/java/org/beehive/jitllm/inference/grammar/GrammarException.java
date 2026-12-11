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

/**
 * A grammar, schema or pattern that cannot be compiled, or a generation that broke one.
 *
 * <p>Thrown rather than degrading to unconstrained output: a request that asked for structure and
 * cannot get it is refused.
 */
public class GrammarException extends RuntimeException {

    public GrammarException(String message) {
        super(message);
    }
}

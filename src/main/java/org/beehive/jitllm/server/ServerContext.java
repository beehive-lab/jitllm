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
package org.beehive.jitllm.server;

import java.util.concurrent.atomic.AtomicLong;

/**
 * What the generation endpoints share: the one generator, the model it serves, the window it was
 * loaded with, and the response-id counter (one sequence across chat and text completions).
 *
 * @param contextLength tokens the model was loaded with, or {@link
 *     OpenAIServer#UNKNOWN_CONTEXT_LENGTH}
 */
record ServerContext(
        OpenAIServer.Generator generator,
        String servedModel,
        int contextLength,
        AtomicLong responseIds) {}

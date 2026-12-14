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
package org.beehive.jitllm.bench.serve;

/**
 * One request of a benchmark run.
 *
 * @param sharedPrefix the common system prompt every request carries ({@code --shared-prefix-len}),
 *     or {@code null}
 * @param prompt the user prompt
 * @param estimatedPromptTokens the client's estimate of the prompt length; the server's {@code
 *     usage.prompt_tokens} replaces it when the server reports usage
 * @param outputLen {@code max_tokens} for this request
 */
record SampleRequest(
        String sharedPrefix, String prompt, int estimatedPromptTokens, int outputLen) {}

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

import java.util.List;

/**
 * What one streamed request measured. Times are seconds; {@code startSeconds} is relative to the
 * start of the run.
 *
 * @param success the server answered 200 and ended the stream with {@code [DONE]}
 * @param error why it failed, or {@code null}
 * @param promptTokens the server's {@code usage.prompt_tokens}, else the client's estimate
 * @param outputTokens the server's {@code usage.completion_tokens}, else the number of content
 *     chunks
 * @param usageReported whether the server sent a usage chunk
 * @param ttft send to the first chunk with text
 * @param itl the gaps between consecutive chunks with text
 * @param e2e send to the end of the stream
 * @param startSeconds when the request was sent
 * @param generatedText the concatenated text
 */
record RequestOutput(
        boolean success,
        String error,
        int promptTokens,
        int outputTokens,
        boolean usageReported,
        double ttft,
        List<Double> itl,
        double e2e,
        double startSeconds,
        String generatedText) {

    static RequestOutput failed(String error, int promptTokens, double startSeconds, double e2e) {
        return new RequestOutput(
                false, error, promptTokens, 0, false, 0, List.of(), e2e, startSeconds, "");
    }

    /** {@code (e2e - ttft) / (outputTokens - 1)}; 0 when there is at most one output token. */
    double tpot() {
        return outputTokens > 1 ? (e2e - ttft) / (outputTokens - 1) : 0;
    }
}

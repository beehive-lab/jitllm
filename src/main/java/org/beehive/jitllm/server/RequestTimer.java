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

import java.io.IOException;
import org.beehive.jitllm.auxiliary.metrics.PrometheusMetricsSink;
import org.beehive.jitllm.auxiliary.metrics.PrometheusMetricsSink.FinishedReason;
import org.beehive.jitllm.runtime.metrics.MetricKey;

/**
 * One request's clock, from the moment it reaches a generation service to its end.
 *
 * <p>Single-threaded by construction: a request's tokens are delivered one after another, by the
 * engine's step thread or by the thread holding the single session.
 */
final class RequestTimer {

    private final PrometheusMetricsSink metrics;
    private final boolean recordsFirstToken;
    private final long arrivedNanos = System.nanoTime();
    private long lastTokenNanos;
    private boolean admitted;

    /**
     * @param recordsFirstToken whether this timer is where time to first token comes from. False on
     *     the engine, which records it into the sink itself; true on the single session, which has
     *     no other producer of it
     */
    RequestTimer(PrometheusMetricsSink metrics, boolean recordsFirstToken) {
        this.metrics = metrics;
        this.recordsFirstToken = recordsFirstToken;
    }

    /** The request got the session — its queue time ends here. Single-session path only. */
    void admitted() {
        admitted = true;
        metrics.record(MetricKey.QUEUE_WAIT_TIME, System.nanoTime() - arrivedNanos);
    }

    boolean wasAdmitted() {
        return admitted;
    }

    /** A token was produced. The first marks time to first token, the rest inter-token gaps. */
    void token() {
        long now = System.nanoTime();
        if (lastTokenNanos == 0) {
            if (recordsFirstToken) {
                metrics.record(MetricKey.TIME_TO_FIRST_TOKEN, now - arrivedNanos);
            }
        } else {
            metrics.observeInterTokenLatency(now - lastTokenNanos);
        }
        lastTokenNanos = now;
    }

    void finished(boolean stopped, int promptTokens, int cachedPromptTokens, int generated) {
        finished(
                stopped ? FinishedReason.STOP : FinishedReason.LENGTH,
                promptTokens,
                cachedPromptTokens,
                generated);
    }

    void finished(FinishedReason reason, int promptTokens, int cachedPromptTokens, int generated) {
        metrics.requestFinished(
                reason,
                System.nanoTime() - arrivedNanos,
                promptTokens,
                cachedPromptTokens,
                generated);
    }

    /** Generation threw: a client that went away is an abort, anything else an error. */
    void failed(Throwable failure) {
        finished(isDisconnect(failure) ? FinishedReason.ABORT : FinishedReason.ERROR, 0, 0, 0);
    }

    /** A streaming write that failed surfaces as an {@link IOException} somewhere in the chain. */
    static boolean isDisconnect(Throwable failure) {
        for (Throwable t = failure; t != null; t = t.getCause()) {
            if (t instanceof IOException) {
                return true;
            }
            if (t.getCause() == t) {
                break;
            }
        }
        return false;
    }
}

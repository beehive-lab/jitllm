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
package org.beehive.jitllm.api;

import java.io.IOException;
import java.nio.file.Path;
import org.beehive.jitllm.runtime.diagnostics.DiagnosticCode;
import org.beehive.jitllm.runtime.memory.ContextFit;
import org.beehive.jitllm.runtime.memory.MemoryPlan;

/**
 * Device memory ran out while loading a model: the configured budget ({@code --gpu-memory}) or the
 * device could not hold an allocation.
 *
 * <p>Carries the memory plan predicted for the configuration when it could be computed, so a caller
 * can see the dominant component without parsing the message. The cause is the backend's own
 * failure, kept so the original byte count and allocation site are not lost.
 */
@Experimental
public class InsufficientDeviceMemoryException extends RuntimeException {

    private final transient MemoryPlan plan;

    InsufficientDeviceMemoryException(String message, Throwable cause, MemoryPlan plan) {
        super(message, cause);
        this.plan = plan;
    }

    /**
     * {@code failure}, memory running out while a GPU session's state, workspace or plan was built
     * for {@code options.contextLength()} tokens of {@code modelFile}, as this public type, with
     * {@code failure} as the cause. The backend's translation keeps its message; a raw failure gets
     * one naming the host's direct memory or the device budget. To it are added the memory plan
     * predicted for the session and, when the budget is what stopped it, the longest context the
     * budget holds. Callers ({@code DelegatingModel.newSession}, the legacy runtime's plan) check
     * {@code DeviceMemoryExhaustedException.isDeviceExhaustion} first and rethrow anything else
     * unchanged.
     *
     * <p>Example: Qwen3.8-27B Q4_0 with a 22GB budget, asked for 65,536 tokens, runs out while its
     * plan is built. The plan predicts 22.96 GiB, and the message ends with the longest context
     * that does fit — where the bare failure named only the size of one allocation.
     */
    static InsufficientDeviceMemoryException buildingSession(
            Throwable failure, Path modelFile, ModelOptions options) {
        StringBuilder message = new StringBuilder(sessionMessage(failure));
        MemoryPlan plan = null;
        try {
            plan = MemoryPreflight.plan(modelFile, options.contextLength(), options);
            message.append("\n\n").append(plan.describe());
            message.append(
                    budgetLine(
                            MemoryPreflight.largestFittingContext(modelFile, options),
                            options.contextLength()));
        } catch (RuntimeException | IOException unavailable) {
            // A prediction is an aid here, not the finding: the exhaustion is already established.
            message.append("\n  (no memory plan available: ").append(unavailable).append(')');
        }
        return new InsufficientDeviceMemoryException(message.toString(), failure, plan);
    }

    /**
     * The line naming the longest context the budget holds, when the budget is what stopped a
     * session that asked for {@code asked} tokens; empty when something else did, or when the
     * request fits.
     */
    static String budgetLine(ContextFit fit, int asked) {
        if (fit.limitedBy() != ContextFit.Limit.MEMORY_BUDGET || fit.contextLength() >= asked) {
            return "";
        }
        return "\n  The longest context this budget holds is "
                + fit.contextLength()
                + " tokens; this session asked for "
                + asked
                + ".";
    }

    /**
     * {@code failure} as this type with its message alone: for a caller with no model file to
     * predict a plan for. {@link #buildingSession(Throwable, Path, ModelOptions)} adds the plan.
     */
    static InsufficientDeviceMemoryException buildingSession(Throwable failure) {
        return new InsufficientDeviceMemoryException(sessionMessage(failure), failure, null);
    }

    private static String sessionMessage(Throwable failure) {
        return failure instanceof org.beehive.jitllm.backend.tornado.DeviceMemoryExhaustedException
                ? failure.getMessage()
                : org.beehive.jitllm.backend.tornado.DeviceMemoryExhaustedException.message(
                        "building a session", failure);
    }

    /** The stable code for this failure: {@code GPUL-MEM-001}. */
    public DiagnosticCode code() {
        return DiagnosticCode.DEVICE_MEMORY_INSUFFICIENT;
    }

    /**
     * The memory plan predicted for this configuration: components, totals and the configured
     * budget; {@code null} when it could not be computed.
     */
    public MemoryPlan plan() {
        return plan;
    }
}

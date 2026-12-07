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
package org.beehive.jitllm.runtime.diagnostics;

import jdk.jfr.Category;
import jdk.jfr.DataAmount;
import jdk.jfr.Description;
import jdk.jfr.Event;
import jdk.jfr.Label;
import jdk.jfr.Name;
import jdk.jfr.Timespan;

/**
 * JDK Flight Recorder events. They cost nothing unless a recording is on ({@code
 * -XX:StartFlightRecording}, or {@code jcmd <pid> JFR.start}), and then put model loads,
 * generations and performance warnings on the same timeline as the JVM's own GC, JIT and I/O
 * events, which is where a slow request is usually explained.
 */
public final class JitllmEvents {

    private JitllmEvents() {}

    /**
     * The finish reason of a {@link Generation} whose call threw, and the outcome of a failed load.
     */
    public static final String ERROR = "ERROR";

    @Name("jitllm.ModelLoad")
    @Label("Model Load")
    @Category({"jitllm"})
    @Description(
            "One LocalModels.load call, from its start, including the memory preflight, to"
                    + " the model it returns or the exception it throws.")
    public static final class ModelLoad extends Event {
        @Label("File")
        public String file;

        @Label("Architecture")
        public String architecture;

        @Label("Weights")
        public String weights;

        @Label("GPU")
        public boolean gpu;

        @Label("Context Length")
        public int contextLength;

        @Label("File Size")
        @DataAmount
        public long fileBytes;

        @Label("Failure")
        @Description("What the load threw, or null if it returned a model.")
        public String failure;
    }

    @Name("jitllm.Generation")
    @Label("Generation")
    @Category({"jitllm"})
    @Description("One GenerationSession.generate call; the event's duration is the call.")
    public static final class Generation extends Event {
        @Label("Architecture")
        public String architecture;

        @Label("GPU")
        public boolean gpu;

        @Label("Prompt Tokens")
        public int promptTokens;

        @Label("Generated Tokens")
        public int generatedTokens;

        @Label("Prefill")
        @Timespan
        public long prefillNanos;

        @Label("Decode")
        @Timespan
        public long decodeNanos;

        @Label("Decode Tokens/s")
        public double decodeTokensPerSecond;

        @Label("Finish Reason")
        @Description("The result's finish reason, or ERROR if the call threw.")
        public String finishReason;

        @Label("Failure")
        @Description("What the call threw, or null if it returned.")
        public String failure;
    }

    @Name("jitllm.PerformanceCliff")
    @Label("Performance Cliff")
    @Category({"jitllm"})
    @Description("A configuration much slower than necessary; reported once per process.")
    public static final class Cliff extends Event {
        @Label("Code")
        public String code;

        @Label("Problem")
        public String problem;

        @Label("Remedy")
        public String remedy;
    }

    static void performanceCliff(PerformanceCliff cliff) {
        Cliff event = new Cliff();
        if (event.isEnabled()) {
            event.code = cliff.code();
            event.problem = cliff.problem();
            event.remedy = cliff.remedy();
            event.commit();
        }
    }
}

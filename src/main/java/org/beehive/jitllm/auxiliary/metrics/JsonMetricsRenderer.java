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
package org.beehive.jitllm.auxiliary.metrics;

import java.util.ArrayList;
import java.util.List;

/**
 * Renders metrics as an Ollama-compatible JSON object. All duration fields are in nanoseconds; rate
 * fields are in tokens per second. The {@code tornadovm} nested object is always included (fields
 * are zero on CPU runs).
 *
 * <p>Enable via system properties:
 *
 * <pre>
 *   -Djitllm.metrics.format=json
 *   -Djitllm.metrics.output=stdout   # pipe to jq or another tool
 * </pre>
 *
 * <p>Or write to a file:
 *
 * <pre>
 *   -Djitllm.metrics.format=json
 *   -Djitllm.metrics.output=file
 *   -Djitllm.metrics.file=/path/to/metrics.json
 * </pre>
 */
public final class JsonMetricsRenderer implements MetricsRenderer {

    @Override
    public String render(RunMetricsSnapshot s) {
        List<String> fields = new ArrayList<>();
        fields.add(field("  ", "total_duration", s.totalDuration()));
        fields.add(field("  ", "load_duration", s.loadDuration()));
        fields.add(field("  ", "prompt_eval_count", s.promptEvalCount()));
        fields.add(field("  ", "prompt_eval_duration", s.promptEvalDuration()));
        fields.add(field("  ", "eval_count", s.evalCount()));
        fields.add(field("  ", "eval_duration", s.evalDuration()));
        fields.add(field("  ", "total_count", s.totalCount()));
        fields.add(field("  ", "prompt_eval_rate", s.promptEvalRate()));
        fields.add(field("  ", "eval_rate", s.evalRate()));
        fields.add(field("  ", "total_rate", s.totalRate()));
        fields.add(field("  ", "has_prefill_phase", s.hasPrefillPhase()));
        if (s.executionPath() != null) {
            fields.add(field("  ", "execution_path", s.executionPath()));
        }
        if (s.executionCombination() != null) {
            fields.add(field("  ", "execution_combination", s.executionCombination()));
        }
        if (s.executionQualified() != null) {
            fields.add(field("  ", "execution_qualified", s.executionQualified().booleanValue()));
        }
        if (s.executionOverride() != null) {
            fields.add(field("  ", "execution_override", s.executionOverride()));
        }
        if (s.speculative() != null) {
            fields.add(speculativeObject(s.speculative()));
        }
        fields.add(tornadoObject(s));
        return "{\n" + String.join(",\n", fields) + "\n}";
    }

    private static String speculativeObject(
            org.beehive.jitllm.inference.speculative.SpeculativeStats spec) {
        List<String> inner = new ArrayList<>();
        inner.add(field("    ", "proposed", spec.proposed()));
        inner.add(field("    ", "accepted", spec.accepted()));
        inner.add(field("    ", "verifications", spec.verifications()));
        inner.add(field("    ", "decodes", spec.decodes()));
        inner.add(field("    ", "acceptance_rate", spec.acceptanceRate()));
        inner.add(field("    ", "tokens_per_pass", spec.tokensPerPass()));
        return "  \"speculative\": {\n" + String.join(",\n", inner) + "\n  }";
    }

    private static String tornadoObject(RunMetricsSnapshot s) {
        List<String> inner = new ArrayList<>();
        inner.add(field("    ", "plan_creation_duration", s.tornadoPlanCreationDuration()));
        inner.add(field("    ", "jit_duration", s.tornadoJitDuration()));
        inner.add(
                field(
                        "    ",
                        "read_only_weights_copy_in_duration",
                        s.tornadoReadOnlyWeightsCopyInDuration()));
        return "  \"tornadovm\": {\n" + String.join(",\n", inner) + "\n  }";
    }

    private static String field(String indent, String key, long value) {
        return indent + "\"" + key + "\": " + value;
    }

    private static String field(String indent, String key, int value) {
        return indent + "\"" + key + "\": " + value;
    }

    private static String field(String indent, String key, double value) {
        return indent + "\"" + key + "\": " + String.format("%.4f", value);
    }

    private static String field(String indent, String key, String value) {
        return indent + "\"" + key + "\": \"" + value + "\"";
    }

    private static String field(String indent, String key, boolean value) {
        return indent + "\"" + key + "\": " + value;
    }
}

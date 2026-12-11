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
import org.beehive.jitllm.runtime.metrics.MetricKey;
import org.beehive.jitllm.runtime.metrics.MetricsSink;

/**
 * Several sinks behind one: every record goes to each enabled one.
 *
 * <p>For a producer that takes a single sink while more than one consumer is listening — the
 * engine, read by both the CLI's run report and the server's {@code /metrics}.
 */
public final class CompositeMetricsSink implements MetricsSink {

    private final MetricsSink[] sinks;

    private CompositeMetricsSink(MetricsSink[] sinks) {
        this.sinks = sinks;
    }

    /**
     * The enabled sinks of {@code sinks} as one. None enabled is {@link MetricsSink#disabled()}, so
     * a producer's {@link #isEnabled()} guard still skips the measurement; exactly one is that sink
     * itself.
     */
    public static MetricsSink of(MetricsSink... sinks) {
        List<MetricsSink> enabled = new ArrayList<>();
        for (MetricsSink sink : sinks) {
            if (sink != null && sink.isEnabled()) {
                enabled.add(sink);
            }
        }
        return switch (enabled.size()) {
            case 0 -> MetricsSink.disabled();
            case 1 -> enabled.get(0);
            default -> new CompositeMetricsSink(enabled.toArray(MetricsSink[]::new));
        };
    }

    @Override
    public void record(MetricKey key, long value) {
        for (MetricsSink sink : sinks) {
            sink.record(key, value);
        }
    }

    @Override
    public String toString() {
        return "CompositeMetricsSink" + List.of(sinks);
    }
}

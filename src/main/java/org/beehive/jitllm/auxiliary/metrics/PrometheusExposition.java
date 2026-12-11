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

/**
 * Writes the Prometheus text exposition format, version 0.0.4, by hand.
 *
 * <p>The format is small and stable enough that a client library would be a dependency for the sake
 * of a few string rules: one {@code # HELP} and one {@code # TYPE} line per family, then its
 * samples; label values escaped for backslash, double quote and newline; help text escaped for
 * backslash and newline. Those rules are all here.
 */
final class PrometheusExposition {

    /** The {@code Content-Type} a scrape of this format is served with. */
    static final String CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8";

    private final StringBuilder out = new StringBuilder(4096);

    /** Opens a family. {@code type} is {@code counter}, {@code gauge} or {@code histogram}. */
    PrometheusExposition family(String name, String type, String help) {
        requireValidName(name);
        out.append("# HELP ").append(name).append(' ').append(escapeHelp(help)).append('\n');
        out.append("# TYPE ").append(name).append(' ').append(type).append('\n');
        return this;
    }

    /**
     * One sample line. {@code labels} is already rendered — {@code {model_name="x"}} or empty — so
     * the per-family label prefix is built once rather than per line.
     */
    PrometheusExposition sample(String name, String labels, double value) {
        out.append(name).append(labels).append(' ').append(formatValue(value)).append('\n');
        return this;
    }

    @Override
    public String toString() {
        return out.toString();
    }

    /** {@code {k1="v1",k2="v2"}} from alternating names and values; empty when there are none. */
    static String labels(String... namesAndValues) {
        if (namesAndValues.length == 0) {
            return "";
        }
        if (namesAndValues.length % 2 != 0) {
            throw new IllegalArgumentException("labels come in name/value pairs");
        }
        StringBuilder labels = new StringBuilder("{");
        for (int i = 0; i < namesAndValues.length; i += 2) {
            if (i > 0) {
                labels.append(',');
            }
            labels.append(namesAndValues[i])
                    .append("=\"")
                    .append(escapeLabelValue(namesAndValues[i + 1]))
                    .append('"');
        }
        return labels.append('}').toString();
    }

    static String escapeLabelValue(String value) {
        StringBuilder escaped = new StringBuilder(value.length());
        for (int i = 0; i < value.length(); i++) {
            char c = value.charAt(i);
            switch (c) {
                case '\\' -> escaped.append("\\\\");
                case '"' -> escaped.append("\\\"");
                case '\n' -> escaped.append("\\n");
                default -> escaped.append(c);
            }
        }
        return escaped.toString();
    }

    static String escapeHelp(String help) {
        return help.replace("\\", "\\\\").replace("\n", "\\n");
    }

    /**
     * Integral values print without a fraction — a counter reads {@code 3}, not {@code 3.0} — and
     * everything else in Java's shortest round-tripping form, which Prometheus parses.
     */
    static String formatValue(double value) {
        if (Double.isNaN(value)) {
            return "NaN";
        }
        if (Double.isInfinite(value)) {
            return value > 0 ? "+Inf" : "-Inf";
        }
        if (value == Math.rint(value) && Math.abs(value) < 1e15) {
            return Long.toString((long) value);
        }
        return Double.toString(value);
    }

    /** A bucket bound as the {@code le} label: the same spelling the Python client uses. */
    static String formatBound(double bound) {
        return Double.isInfinite(bound) ? "+Inf" : Double.toString(bound);
    }

    static void requireValidName(String name) {
        if (!isValidName(name)) {
            throw new IllegalArgumentException("not a valid Prometheus metric name: " + name);
        }
    }

    /** {@code [a-zA-Z_:][a-zA-Z0-9_:]*}. */
    static boolean isValidName(String name) {
        if (name == null || name.isEmpty()) {
            return false;
        }
        for (int i = 0; i < name.length(); i++) {
            char c = name.charAt(i);
            boolean letter =
                    (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c == ':';
            boolean digit = c >= '0' && c <= '9';
            if (!(letter || (i > 0 && digit))) {
                return false;
            }
        }
        return true;
    }
}

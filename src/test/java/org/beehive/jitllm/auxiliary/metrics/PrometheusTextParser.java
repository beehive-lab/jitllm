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
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * A strict reader of the Prometheus text format 0.0.4, for tests: it throws on anything a scraper
 * would reject or that the format forbids — a sample before its {@code # TYPE}, a family declared
 * twice, a counter without {@code _total}, non-cumulative histogram buckets, a {@code _count} that
 * disagrees with {@code +Inf}.
 */
public final class PrometheusTextParser {

    public record Sample(String name, Map<String, String> labels, double value) {}

    public record Family(String name, String type, String help, List<Sample> samples) {}

    private static final Pattern NAME = Pattern.compile("[a-zA-Z_:][a-zA-Z0-9_:]*");
    private static final Pattern SAMPLE =
            Pattern.compile("([a-zA-Z_:][a-zA-Z0-9_:]*)(\\{(.*)\\})? (\\S+)");
    private static final Pattern LABEL =
            Pattern.compile("([a-zA-Z_][a-zA-Z0-9_]*)=\"((?:[^\"\\\\]|\\\\[\\\\\"n])*)\"(,|$)");

    private PrometheusTextParser() {}

    public static Map<String, Family> parse(String text) {
        if (!text.isEmpty() && !text.endsWith("\n")) {
            throw new IllegalArgumentException("the exposition must end with a newline");
        }
        Map<String, Family> families = new LinkedHashMap<>();
        Map<String, String> help = new LinkedHashMap<>();
        Family current = null;
        for (String line : text.split("\n")) {
            if (line.isEmpty()) {
                continue;
            }
            if (line.startsWith("# HELP ")) {
                String[] parts = line.substring(7).split(" ", 2);
                requireName(parts[0]);
                if (help.put(parts[0], parts.length > 1 ? unescapeHelp(parts[1]) : "") != null) {
                    throw new IllegalArgumentException("HELP twice for " + parts[0]);
                }
            } else if (line.startsWith("# TYPE ")) {
                String[] parts = line.substring(7).split(" ");
                if (parts.length != 2) {
                    throw new IllegalArgumentException("malformed TYPE: " + line);
                }
                requireName(parts[0]);
                if (!List.of("counter", "gauge", "histogram", "summary", "untyped")
                        .contains(parts[1])) {
                    throw new IllegalArgumentException("unknown type: " + line);
                }
                if (families.containsKey(parts[0])) {
                    throw new IllegalArgumentException("TYPE twice for " + parts[0]);
                }
                if (parts[1].equals("counter") && !parts[0].endsWith("_total")) {
                    throw new IllegalArgumentException("counter without _total: " + parts[0]);
                }
                current = new Family(parts[0], parts[1], help.get(parts[0]), new ArrayList<>());
                families.put(parts[0], current);
            } else if (line.startsWith("#")) {
                continue; // a comment
            } else {
                Matcher m = SAMPLE.matcher(line);
                if (!m.matches()) {
                    throw new IllegalArgumentException("malformed sample: " + line);
                }
                String name = m.group(1);
                if (current == null || !belongsTo(name, current)) {
                    throw new IllegalArgumentException("sample outside its family: " + line);
                }
                current.samples()
                        .add(new Sample(name, parseLabels(m.group(3)), parseValue(m.group(4))));
            }
        }
        for (Family family : families.values()) {
            if (family.help() == null) {
                throw new IllegalArgumentException("no HELP for " + family.name());
            }
            if (family.type().equals("histogram")) {
                checkHistogram(family);
            }
        }
        return families;
    }

    /** The one sample of {@code family} whose labels include all of {@code labels}. */
    public static double value(
            Map<String, Family> families, String name, String... labelNamesAndValues) {
        String familyName = name;
        for (String suffix : List.of("_bucket", "_sum", "_count")) {
            if (!families.containsKey(familyName) && name.endsWith(suffix)) {
                familyName = name.substring(0, name.length() - suffix.length());
            }
        }
        Family family = families.get(familyName);
        if (family == null) {
            throw new AssertionError("no family " + familyName + " in " + families.keySet());
        }
        List<Sample> matching = new ArrayList<>();
        for (Sample sample : family.samples()) {
            if (!sample.name().equals(name)) {
                continue;
            }
            boolean all = true;
            for (int i = 0; i < labelNamesAndValues.length; i += 2) {
                all &=
                        labelNamesAndValues[i + 1].equals(
                                sample.labels().get(labelNamesAndValues[i]));
            }
            if (all) {
                matching.add(sample);
            }
        }
        if (matching.size() != 1) {
            throw new AssertionError(matching.size() + " samples match " + name);
        }
        return matching.get(0).value();
    }

    private static boolean belongsTo(String sample, Family family) {
        if (family.type().equals("histogram")) {
            return sample.equals(family.name() + "_bucket")
                    || sample.equals(family.name() + "_sum")
                    || sample.equals(family.name() + "_count");
        }
        return sample.equals(family.name());
    }

    private static void checkHistogram(Family family) {
        Map<Map<String, String>, List<Sample>> series = new LinkedHashMap<>();
        Map<Map<String, String>, Double> counts = new LinkedHashMap<>();
        for (Sample sample : family.samples()) {
            if (sample.name().endsWith("_bucket")) {
                Map<String, String> key = new LinkedHashMap<>(sample.labels());
                if (key.remove("le") == null) {
                    throw new IllegalArgumentException("bucket without le in " + family.name());
                }
                series.computeIfAbsent(key, k -> new ArrayList<>()).add(sample);
            } else if (sample.name().endsWith("_count")) {
                counts.put(sample.labels(), sample.value());
            }
        }
        for (var entry : series.entrySet()) {
            double previousBound = Double.NEGATIVE_INFINITY;
            double previousCount = 0;
            List<Sample> buckets = entry.getValue();
            for (Sample bucket : buckets) {
                double bound = parseValue(bucket.labels().get("le"));
                if (bound <= previousBound || bucket.value() < previousCount) {
                    throw new IllegalArgumentException(
                            "buckets not increasing/cumulative in " + family.name());
                }
                previousBound = bound;
                previousCount = bucket.value();
            }
            Sample last = buckets.get(buckets.size() - 1);
            if (!"+Inf".equals(last.labels().get("le"))) {
                throw new IllegalArgumentException("no +Inf bucket in " + family.name());
            }
            Double count = counts.get(entry.getKey());
            if (count == null || count != last.value()) {
                throw new IllegalArgumentException("_count != +Inf bucket in " + family.name());
            }
        }
    }

    private static Map<String, String> parseLabels(String body) {
        Map<String, String> labels = new LinkedHashMap<>();
        if (body == null || body.isEmpty()) {
            return labels;
        }
        Matcher m = LABEL.matcher(body);
        int at = 0;
        while (at < body.length()) {
            if (!m.find(at) || m.start() != at) {
                throw new IllegalArgumentException("malformed labels: " + body);
            }
            String value = unescape(m.group(2));
            if (labels.put(m.group(1), value) != null) {
                throw new IllegalArgumentException("label twice: " + body);
            }
            at = m.end();
        }
        return labels;
    }

    private static double parseValue(String value) {
        return switch (value) {
            case "+Inf" -> Double.POSITIVE_INFINITY;
            case "-Inf" -> Double.NEGATIVE_INFINITY;
            case "NaN" -> Double.NaN;
            default -> Double.parseDouble(value);
        };
    }

    private static String unescapeHelp(String help) {
        return unescape(help);
    }

    /** One pass, so that an escaped backslash followed by {@code n} stays a backslash and n. */
    private static String unescape(String escaped) {
        StringBuilder out = new StringBuilder(escaped.length());
        for (int i = 0; i < escaped.length(); i++) {
            char c = escaped.charAt(i);
            if (c == '\\' && i + 1 < escaped.length()) {
                char next = escaped.charAt(++i);
                out.append(next == 'n' ? '\n' : next);
            } else {
                out.append(c);
            }
        }
        return out.toString();
    }

    private static void requireName(String name) {
        if (!NAME.matcher(name).matches()) {
            throw new IllegalArgumentException("invalid metric name: " + name);
        }
    }
}

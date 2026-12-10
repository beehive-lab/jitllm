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
package org.beehive.jitllm.model.template;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * Every prompt under {@code src/test/resources/chat-templates}, rendered by Python's Jinja2 from
 * the template embedded in each family's GGUF (see {@code render_expected.py}), must come out of
 * {@link ChatTemplate} byte for byte, from the same inputs.
 *
 * <p>The inputs are rebuilt here exactly as the script builds them, including the two families
 * whose templates take tool calls as content in the model's own syntax.
 */
public class ChatTemplateConformanceTest {

    private static final Path DIR = Path.of("src/test/resources/chat-templates");

    private record Family(
            String bos, String eos, String messages, Set<String> skip, boolean chatOnly) {}

    private static final Map<String, Family> FAMILIES = new LinkedHashMap<>();

    static {
        FAMILIES.put(
                "granite-3.2", new Family("", "<|end_of_text|>", "granite32", Set.of(), false));
        FAMILIES.put("granite-4.0", new Family("", "<|end_of_text|>", "openai", Set.of(), false));
        FAMILIES.put("qwen3", new Family("", "<|im_end|>", "openai", Set.of(), false));
        FAMILIES.put("qwen2.5", new Family("", "<|im_end|>", "openai", Set.of(), false));
        FAMILIES.put(
                "llama-3.2",
                new Family(
                        "<|begin_of_text|>",
                        "<|eot_id|>",
                        "openai",
                        Set.of("two_calls_results_answer_user"),
                        false));
        FAMILIES.put(
                "llama-3.1",
                new Family("<|begin_of_text|>", "<|eot_id|>", "openai", Set.of(), true));
        FAMILIES.put("lfm2", new Family("<|startoftext|>", "<|im_end|>", "lfm2", Set.of(), false));
        FAMILIES.put(
                "lfm2.5", new Family("<|startoftext|>", "<|im_end|>", "openai", Set.of(), false));
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> scenarios() throws IOException {
        return (Map<String, Object>)
                ChatTemplate.json(Files.readString(DIR.resolve("scenarios.json")));
    }

    @Test
    @SuppressWarnings("unchecked")
    public void everyFamilyRendersEveryScenarioExactlyAsJinja2Does() throws IOException {
        Map<String, Object> data = scenarios();
        Map<String, Object> tools = (Map<String, Object>) data.get("tools");
        Map<String, Object> scenarios = (Map<String, Object>) data.get("scenarios");
        int rendered = 0;
        List<String> failures = new ArrayList<>();
        for (Map.Entry<String, Family> fam : FAMILIES.entrySet()) {
            String family = fam.getKey();
            Family cfg = fam.getValue();
            ChatTemplate template =
                    ChatTemplate.compile(
                            Files.readString(DIR.resolve(family).resolve("template.jinja")));
            for (Map.Entry<String, Object> sc : scenarios.entrySet()) {
                String name = sc.getKey();
                Map<String, Object> scenario = (Map<String, Object>) sc.getValue();
                if (cfg.skip().contains(name)) {
                    continue;
                }
                if (scenario.get("families") instanceof List<?> only && !only.contains(family)) {
                    continue;
                }
                List<Object> toolNames = (List<Object>) scenario.get("tools");
                if (cfg.chatOnly() && !toolNames.isEmpty()) {
                    continue;
                }
                Path expected = DIR.resolve(family).resolve(name + ".txt");
                assertTrue("missing golden " + expected, Files.exists(expected));
                Map<String, Object> context = new LinkedHashMap<>();
                context.put(
                        "messages",
                        messages(cfg.messages(), (List<Object>) scenario.get("messages")));
                context.put("tools", toolNames.isEmpty() ? null : openaiTools(tools, toolNames));
                context.put("add_generation_prompt", true);
                context.put("bos_token", cfg.bos());
                context.put("eos_token", cfg.eos());
                String got;
                try {
                    got = template.render(context);
                } catch (TemplateException e) {
                    failures.add(family + "/" + name + ": " + e.getMessage());
                    continue;
                }
                String want = Files.readString(expected);
                if (!want.equals(got)) {
                    failures.add(
                            family
                                    + "/"
                                    + name
                                    + ": differs at "
                                    + firstDifference(want, got)
                                    + "\n--- expected\n"
                                    + want
                                    + "\n--- got\n"
                                    + got);
                }
                rendered++;
            }
        }
        assertTrue(String.join("\n\n", failures), failures.isEmpty());
        assertTrue("rendered " + rendered, rendered >= 30);
    }

    /** Qwen3.8 writes a reasoning-effort instruction while thinking is on. */
    @Test
    @SuppressWarnings("unchecked")
    public void qwen38ReasoningVariantsMatch() throws IOException {
        Map<String, Object> data = scenarios();
        Map<String, Object> tools = (Map<String, Object>) data.get("tools");
        Map<String, Object> scenarios = (Map<String, Object>) data.get("scenarios");
        ChatTemplate template =
                ChatTemplate.compile(Files.readString(DIR.resolve("qwen3.8/template.jinja")));
        Map<String, Map<String, Object>> variants = new LinkedHashMap<>();
        variants.put("default", Map.of());
        variants.put("xhigh", Map.of("reasoning_effort", "xhigh"));
        variants.put("medium", Map.of("reasoning_effort", "medium"));
        variants.put("low", Map.of("reasoning_effort", "low"));
        variants.put("thinking-disabled", Map.of("enable_thinking", false));
        List<String> failures = new ArrayList<>();
        int rendered = 0;
        for (String name :
                List.of(
                        "chat_user_only",
                        "chat_system_and_user",
                        "chat_multi_turn",
                        "system_and_tool",
                        "no_system_two_tools")) {
            Map<String, Object> scenario = (Map<String, Object>) scenarios.get(name);
            List<Object> toolNames = (List<Object>) scenario.get("tools");
            for (Map.Entry<String, Map<String, Object>> v : variants.entrySet()) {
                Map<String, Object> context = new LinkedHashMap<>();
                context.put(
                        "messages", messages("openai", (List<Object>) scenario.get("messages")));
                context.put("tools", toolNames.isEmpty() ? null : openaiTools(tools, toolNames));
                context.put("add_generation_prompt", true);
                context.put("bos_token", "");
                context.put("eos_token", "<|im_end|>");
                context.putAll(v.getValue());
                String want =
                        Files.readString(
                                DIR.resolve(
                                        "qwen3.8/reasoning/" + name + "." + v.getKey() + ".txt"));
                String got = template.render(context);
                if (!want.equals(got)) {
                    failures.add(
                            name + "." + v.getKey() + " differs at " + firstDifference(want, got));
                }
                rendered++;
            }
        }
        assertTrue(String.join("\n", failures), failures.isEmpty());
        assertEquals(25, rendered);
    }

    private static String firstDifference(String a, String b) {
        int i = 0;
        while (i < a.length() && i < b.length() && a.charAt(i) == b.charAt(i)) {
            i++;
        }
        return i + ": expected …" + snippet(a, i) + "… got …" + snippet(b, i) + "…";
    }

    private static String snippet(String s, int i) {
        return s.substring(Math.max(0, i - 20), Math.min(s.length(), i + 20)).replace("\n", "\\n");
    }

    // ---- the script's input builders, ported ----

    @SuppressWarnings("unchecked")
    private static List<Object> openaiTools(Map<String, Object> spec, List<Object> names) {
        List<Object> out = new ArrayList<>();
        for (Object n : names) {
            Map<String, Object> s = (Map<String, Object>) spec.get(n);
            Map<String, Object> fn = new LinkedHashMap<>();
            fn.put("name", n);
            fn.put("description", s.get("description"));
            fn.put("parameters", s.get("parameters"));
            Map<String, Object> tool = new LinkedHashMap<>();
            tool.put("type", "function");
            tool.put("function", fn);
            out.add(tool);
        }
        return out;
    }

    @SuppressWarnings("unchecked")
    private static List<Object> messages(String kind, List<Object> raw) {
        List<Object> openai = new ArrayList<>();
        for (Object o : raw) {
            Map<String, Object> m = (Map<String, Object>) o;
            if ("assistant".equals(m.get("role")) && m.containsKey("tool_calls")) {
                List<Object> calls = new ArrayList<>();
                for (Object c : (List<Object>) m.get("tool_calls")) {
                    Map<String, Object> call = (Map<String, Object>) c;
                    Map<String, Object> fn = new LinkedHashMap<>();
                    fn.put("name", call.get("name"));
                    fn.put("arguments", call.get("arguments"));
                    Map<String, Object> wire = new LinkedHashMap<>();
                    wire.put("id", call.get("id"));
                    wire.put("type", "function");
                    wire.put("function", fn);
                    calls.add(wire);
                }
                Map<String, Object> out = new LinkedHashMap<>();
                out.put("role", "assistant");
                out.put("content", m.getOrDefault("content", ""));
                out.put("tool_calls", calls);
                openai.add(out);
            } else {
                openai.add(new LinkedHashMap<>(m));
            }
        }
        return switch (kind) {
            case "openai" -> openai;
            case "granite32" -> granite32(openai);
            case "lfm2" -> lfm2(raw);
            default -> throw new IllegalArgumentException(kind);
        };
    }

    @SuppressWarnings("unchecked")
    private static List<Object> granite32(List<Object> openai) {
        List<Object> out = new ArrayList<>();
        for (Object o : openai) {
            Map<String, Object> m = (Map<String, Object>) o;
            if ("assistant".equals(m.get("role")) && m.containsKey("tool_calls")) {
                List<Object> calls = new ArrayList<>();
                for (Object c : (List<Object>) m.get("tool_calls")) {
                    Map<String, Object> fn =
                            (Map<String, Object>) ((Map<String, Object>) c).get("function");
                    Map<String, Object> call = new LinkedHashMap<>();
                    call.put("name", fn.get("name"));
                    call.put("arguments", fn.get("arguments"));
                    calls.add(call);
                }
                Map<String, Object> msg = new LinkedHashMap<>();
                msg.put("role", "assistant");
                msg.put(
                        "content",
                        "<|tool_call|>" + PyValues.toJson(calls, null, null, null, false));
                out.add(msg);
            } else {
                out.add(m);
            }
        }
        return out;
    }

    @SuppressWarnings("unchecked")
    private static List<Object> lfm2(List<Object> raw) {
        List<Object> out = new ArrayList<>();
        for (Object o : raw) {
            Map<String, Object> m = (Map<String, Object>) o;
            if ("assistant".equals(m.get("role")) && m.containsKey("tool_calls")) {
                List<String> calls = new ArrayList<>();
                for (Object c : (List<Object>) m.get("tool_calls")) {
                    Map<String, Object> call = (Map<String, Object>) c;
                    List<String> args = new ArrayList<>();
                    ((Map<String, Object>) call.get("arguments"))
                            .forEach((k, v) -> args.add(k + "=" + pythonArg(v)));
                    calls.add(call.get("name") + "(" + String.join(", ", args) + ")");
                }
                Map<String, Object> msg = new LinkedHashMap<>();
                msg.put("role", "assistant");
                msg.put(
                        "content",
                        "<|tool_call_start|>[" + String.join(", ", calls) + "]<|tool_call_end|>");
                out.add(msg);
            } else {
                out.add(new LinkedHashMap<>(m));
            }
        }
        return out;
    }

    private static String pythonArg(Object v) {
        if (v instanceof String s) {
            return "'"
                    + s.replace("\\", "\\\\")
                            .replace("'", "\\'")
                            .replace("\n", "\\n")
                            .replace("\r", "\\r")
                    + "'";
        }
        if (v instanceof Map || v instanceof List) {
            return PyValues.toJson(v, null, null, null, false);
        }
        return PyValues.str(v);
    }
}

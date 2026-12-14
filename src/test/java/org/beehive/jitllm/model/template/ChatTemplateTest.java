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
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import org.junit.Test;

/**
 * The engine's semantics, snippet by snippet. {@code engine-snippets.json} holds each snippet, its
 * context, and what Jinja2 3.1 renders under the chat-template settings (trim_blocks,
 * lstrip_blocks, sandbox, tojson = json.dumps(ensure_ascii=False)).
 */
public class ChatTemplateTest {

    @Test
    @SuppressWarnings("unchecked")
    public void snippetsRenderAsJinja2Does() throws IOException {
        List<Object> cases =
                (List<Object>)
                        ChatTemplate.json(
                                Files.readString(
                                        Path.of(
                                                "src/test/resources/chat-templates/engine-snippets.json")));
        List<String> failures = new ArrayList<>();
        for (Object c : cases) {
            Map<String, Object> test = (Map<String, Object>) c;
            String src = (String) test.get("src");
            String expected = (String) test.get("expected");
            try {
                String got =
                        ChatTemplate.compile(src).render((Map<String, Object>) test.get("ctx"));
                if (!expected.equals(got)) {
                    failures.add(src + "\n  expected: " + expected + "\n  got:      " + got);
                }
            } catch (TemplateException e) {
                failures.add(src + "\n  threw: " + e.getMessage());
            }
        }
        assertTrue(String.join("\n", failures), failures.isEmpty());
        assertEquals(24, cases.size());
    }

    @Test
    public void raiseExceptionCarriesTheTemplatesMessage() {
        TemplateException e =
                assertThrows(
                        TemplateException.class,
                        () ->
                                ChatTemplate.compile(
                                                "{{ raise_exception('roles must alternate') }}")
                                        .render(Map.of()));
        assertTrue(e.getMessage(), e.getMessage().contains("roles must alternate"));
    }

    @Test
    public void unsupportedConstructsAreRefusedWithTheirLine() {
        TemplateException tag =
                assertThrows(
                        TemplateException.class,
                        () -> ChatTemplate.compile("ok\n{% include 'x' %}"));
        assertTrue(tag.getMessage(), tag.getMessage().contains("include"));
        assertEquals(2, tag.line());
        TemplateException filter =
                assertThrows(
                        TemplateException.class,
                        () -> ChatTemplate.compile("{{ x | wordwrap }}").render(Map.of("x", "a")));
        assertTrue(filter.getMessage(), filter.getMessage().contains("wordwrap"));
        assertThrows(TemplateException.class, () -> ChatTemplate.compile("{% if x %}never closed"));
        assertThrows(TemplateException.class, () -> ChatTemplate.compile("{{ 'unterminated }}"));
    }

    @Test
    public void strftimeNowIsDefinedOnlyWhenTheContextAsksForIt() {
        ChatTemplate t =
                ChatTemplate.compile(
                        "{% if strftime_now is defined %}{{ strftime_now('%Y') }}{% else %}fixed{% endif %}");
        assertEquals("fixed", t.render(Map.of()));
        assertEquals(
                String.valueOf(LocalDateTime.now().getYear()),
                t.render(Map.of("strftime_now", true)));
        assertEquals(
                "05 Dec 2026",
                ChatTemplate.strftime("%d %b %Y", LocalDateTime.of(2026, 12, 5, 13, 0)));
    }
}

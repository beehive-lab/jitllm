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

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import java.util.List;
import org.beehive.jitllm.api.ChatContent;
import org.beehive.jitllm.api.ChatMessage;
import org.beehive.jitllm.api.ChatRole;
import org.beehive.jitllm.api.GenerationRequest;
import org.junit.Test;

/** The OpenAI request body, read into a generation request: what is honoured, what is refused. */
public class ChatRequestsTest {

    private static ChatRequests.Parsed chat(String json) {
        return ChatRequests.parse(Json.parseObject(json), true);
    }

    private static String refusal(String json) {
        return assertThrows(ChatRequests.BadRequest.class, () -> chat(json)).getMessage();
    }

    private static final String HI = "\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]";

    @Test
    public void aPlainRequestHasNoOptions() {
        ChatRequests.Parsed p = chat("{" + HI + "}");
        assertTrue(p.request().options().isPlain());
        assertEquals(256, p.request().maxTokens());
        assertEquals(0f, p.request().temperature(), 0f);
    }

    @Test
    public void samplingFieldsAreCarried() {
        InferenceService.Options o =
                chat("{"
                                + HI
                                + ",\"top_k\":40,\"min_p\":0.05,\"repeat_penalty\":1.1,"
                                + "\"presence_penalty\":0.5,\"frequency_penalty\":-0.5}")
                        .request()
                        .options();
        assertEquals(40, o.topK());
        assertEquals(0.05f, o.minP(), 1e-6f);
        assertEquals(1.1f, o.repeatPenalty(), 1e-6f);
        assertEquals(0.5f, o.presencePenalty(), 0f);
        assertEquals(-0.5f, o.frequencyPenalty(), 0f);
    }

    @Test
    public void stopIsAStringOrAList() {
        assertEquals(
                List.of("END"), chat("{" + HI + ",\"stop\":\"END\"}").request().options().stop());
        assertEquals(
                List.of("a", "b"),
                chat("{" + HI + ",\"stop\":[\"a\",\"b\"]}").request().options().stop());
        assertTrue(refusal("{" + HI + ",\"stop\":3}").contains("'stop'"));
    }

    @Test
    public void responseFormatsBecomeSchemas() {
        assertNull(
                chat("{" + HI + ",\"response_format\":{\"type\":\"text\"}}")
                        .request()
                        .options()
                        .jsonSchema());
        assertEquals(
                "{\"type\":\"object\"}",
                chat("{" + HI + ",\"response_format\":{\"type\":\"json_object\"}}")
                        .request()
                        .options()
                        .jsonSchema());
        String schema =
                chat("{"
                                + HI
                                + ",\"response_format\":{\"type\":\"json_schema\","
                                + "\"json_schema\":{\"name\":\"x\",\"schema\":{\"type\":\"integer\"}}}}")
                        .request()
                        .options()
                        .jsonSchema();
        assertEquals("{\"type\":\"integer\"}", schema);
        assertTrue(
                refusal("{" + HI + ",\"response_format\":{\"type\":\"json_schema\"}}")
                        .contains("json_schema.schema"));
    }

    @Test
    public void toolsAndToolTurnsRoundTrip() {
        ChatRequests.Parsed p =
                chat(
                        """
                        {"messages":[
                          {"role":"user","content":"Weather in Paris?"},
                          {"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function",
                             "function":{"name":"weather","arguments":"{\\"city\\":\\"Paris\\"}"}}]},
                          {"role":"tool","tool_call_id":"c1","content":"{\\"temp\\":21}"}],
                         "tools":[{"type":"function","function":{"name":"weather","description":"Current weather",
                           "parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}],
                         "tool_choice":"auto"}
                        """);
        List<ChatMessage> messages = p.request().messages();
        assertEquals(3, messages.size());
        ChatContent.ToolCall call = (ChatContent.ToolCall) messages.get(1).content().get(0);
        assertEquals("weather", call.name());
        assertEquals("{\"city\":\"Paris\"}", call.argumentsJson());
        ChatContent.ToolResult result = (ChatContent.ToolResult) messages.get(2).content().get(0);
        assertEquals("c1", result.id());
        assertEquals("weather", result.name());
        assertEquals(ChatRole.TOOL, messages.get(2).role());
        assertEquals("weather", p.request().options().tools().get(0).name());
        assertTrue(p.request().options().tools().get(0).parametersJsonSchema().contains("city"));
    }

    @Test
    public void toolChoiceNoneDropsTheTools() {
        String tools = ",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\"}}]";
        assertTrue(
                chat("{" + HI + tools + ",\"tool_choice\":\"none\"}")
                        .request()
                        .options()
                        .tools()
                        .isEmpty());
        assertEquals(1, chat("{" + HI + tools + "}").request().options().tools().size());
    }

    @Test
    public void textContentPartsAreJoined() {
        ChatMessage m =
                chat("{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"a\"},"
                                + "{\"type\":\"text\",\"text\":\"b\"}]}]}")
                        .request()
                        .messages()
                        .get(0);
        assertEquals("ab", ((ChatContent.Text) m.content().get(0)).text());
        assertEquals(
                ChatRole.SYSTEM,
                chat("{\"messages\":[{\"role\":\"developer\",\"content\":\"x\"}]}")
                        .request()
                        .messages()
                        .get(0)
                        .role());
    }

    @Test
    public void whatCannotBeHonouredIsRefusedByName() {
        assertTrue(refusal("{" + HI + ",\"n\":2}").contains("'n'"));
        assertTrue(refusal("{" + HI + ",\"logit_bias\":{\"5\":1}}").contains("logit_bias"));
        assertTrue(refusal("{" + HI + ",\"logprobs\":true}").contains("logprobs"));
        assertTrue(refusal("{" + HI + ",\"tool_choice\":\"required\"}").contains("tool_choice"));
        assertTrue(
                refusal(
                                "{"
                                        + HI
                                        + ",\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"f\"}}}")
                        .contains("tool_choice"));
        assertTrue(
                refusal(
                                "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\","
                                        + "\"image_url\":{\"url\":\"data:x\"}}]}]}")
                        .contains("image_url"));
        assertTrue(
                refusal("{\"messages\":[{\"role\":\"robot\",\"content\":\"x\"}]}")
                        .contains("robot"));
        assertTrue(
                refusal(
                                "{\"messages\":[{\"role\":\"tool\",\"tool_call_id\":\"zz\",\"content\":\"1\"}]}")
                        .contains("zz"));
        assertTrue(
                refusal(
                                "{"
                                        + HI
                                        + ",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\"}}],"
                                        + "\"response_format\":{\"type\":\"json_object\"}}")
                        .contains("tools"));
        assertTrue(refusal("{" + HI + ",\"functions\":[]}").contains("functions"));
        // n: 1 is what this server does anyway
        chat("{" + HI + ",\"n\":1,\"user\":\"u\",\"parallel_tool_calls\":true}");
    }

    @Test
    public void invalidSamplingValuesAreCaughtBeforeGeneration() {
        InferenceService.Request req = chat("{" + HI + ",\"min_p\":1.5}").request();
        assertThrows(
                IllegalArgumentException.class,
                () -> InferenceService.toGenerationRequest(req, null));
        InferenceService.Request schema =
                chat("{"
                                + HI
                                + ",\"response_format\":{\"type\":\"json_schema\",\"json_schema\":"
                                + "{\"schema\":{\"type\":\"string\",\"pattern\":\"x\"}}}}")
                        .request();
        assertThrows(
                IllegalArgumentException.class,
                () -> InferenceService.toGenerationRequest(schema, null));
        GenerationRequest ok =
                InferenceService.toGenerationRequest(
                        chat("{" + HI + ",\"stop\":[\"x\"],\"top_k\":5}").request(), null);
        assertEquals(List.of("x"), ok.stopSequences());
        assertEquals(5, ok.topK());
    }

    @Test
    public void completionsTakeAPromptAndAGrammar() {
        ChatRequests.Parsed p =
                ChatRequests.parse(
                        Json.parseObject("{\"prompt\":\"Hi\",\"grammar\":\"root ::= \\\"x\\\"\"}"),
                        false);
        assertEquals("root ::= \"x\"", p.request().options().grammar());
        assertThrows(
                ChatRequests.BadRequest.class,
                () -> ChatRequests.parse(Json.parseObject("{\"prompt\":\"\"}"), false));
    }
}

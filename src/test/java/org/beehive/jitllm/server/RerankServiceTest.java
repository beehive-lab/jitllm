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
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import java.util.List;
import org.beehive.jitllm.api.ChatContent;
import org.beehive.jitllm.api.ChatMessage;
import org.beehive.jitllm.api.ChatRole;
import org.junit.Test;

/** The rerank request contract and scoring, without a model. */
public class RerankServiceTest {

    private static RerankService.Parsed parse(String json) {
        return RerankService.parse(Json.parseObject(json));
    }

    private static int refusal(String json) {
        return assertThrows(SystemOneService.BadRequest.class, () -> parse(json)).status;
    }

    @Test
    public void documentsAreStringsOrTextObjects() {
        RerankService.Parsed p =
                parse("{\"query\":\"q\",\"documents\":[\"a\",{\"text\":\"b\"}],\"top_n\":1}");
        assertEquals(List.of("a", "b"), p.documents());
        assertEquals(1, p.topN());
        assertEquals(RerankService.DEFAULT_INSTRUCTION, p.instruction());
        assertFalse(p.returnDocuments());
        assertEquals(2, parse("{\"query\":\"q\",\"documents\":[\"a\",\"b\"],\"top_n\":9}").topN());
        assertEquals(
                "find code",
                parse("{\"query\":\"q\",\"documents\":[\"a\"],\"instruction\":\"find code\"}")
                        .instruction());
    }

    @Test
    public void malformedRequestsAre400() {
        assertEquals(400, refusal("{\"documents\":[\"a\"]}"));
        assertEquals(400, refusal("{\"query\":\"\",\"documents\":[\"a\"]}"));
        assertEquals(400, refusal("{\"query\":\"q\",\"documents\":[]}"));
        assertEquals(400, refusal("{\"query\":\"q\",\"documents\":[3]}"));
        assertEquals(400, refusal("{\"query\":\"q\",\"documents\":[\"a\"],\"top_n\":0}"));
        assertEquals(400, refusal("{\"query\":\"q\",\"documents\":[\"a\"],\"top_n\":1.5}"));
        assertEquals(400, refusal("{\"query\":\"q\",\"documents\":[\"a\"],\"instruction\":4}"));
        StringBuilder many = new StringBuilder("{\"query\":\"q\",\"documents\":[");
        for (int i = 0; i <= RerankService.MAX_DOCUMENTS; i++) {
            many.append(i == 0 ? "" : ",").append("\"d\"");
        }
        assertEquals(400, refusal(many.append("]}").toString()));
    }

    @Test
    public void relevanceIsTheTwoWaySoftmaxOfYes() {
        assertEquals(0.5, RerankService.relevance(1.5f, 1.5f), 1e-12);
        assertEquals(1 / (1 + Math.exp(-2)), RerankService.relevance(3f, 1f), 1e-12);
        assertTrue(RerankService.relevance(-5f, 5f) < 1e-4);
        assertTrue(RerankService.relevance(20f, -20f) > 1 - 1e-12);
    }

    @Test
    public void theQueryPrecedesTheDocumentSoItIsShared() {
        List<ChatMessage> c = RerankService.conversation("inst", "the query", "the doc");
        assertEquals(ChatRole.SYSTEM, c.get(0).role());
        String user = ((ChatContent.Text) c.get(1).content().get(0)).text();
        assertEquals("<Instruct>: inst\n<Query>: the query\n<Document>: the doc", user);
        assertTrue(
                "everything before the document is identical across documents",
                RerankService.conversation("inst", "the query", "x").get(0).equals(c.get(0)));
    }
}

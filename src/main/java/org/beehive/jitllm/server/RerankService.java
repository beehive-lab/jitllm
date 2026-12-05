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

import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.beehive.jitllm.api.ChatMessage;
import org.beehive.jitllm.api.ChatRole;
import org.beehive.jitllm.api.DecisionSession;
import org.beehive.jitllm.tokenizer.Tokenizer;

/**
 * {@code POST /v1/rerank}: how relevant each document is to a query, as the probability that the
 * model answers "yes" when asked whether the document meets the query.
 *
 * <p>This is the scoring a reranker such as Qwen3-Reranker is trained for: a fixed judging prompt,
 * the instruction, query and document in the user turn, thinking off, and the next-token logits of
 * {@code yes} and {@code no}. The relevance is {@code sigmoid(logit(yes) - logit(no))}, the softmax
 * over the two. A general chat model scored the same way gives a usable but weaker ranking.
 *
 * <p>The documents are branches of one {@link DecisionSession#scoreConversations} call: the judging
 * prompt, instruction and query are the shared prefix and are prefilled once, and each document
 * costs only its own tokens.
 *
 * <p>Shares the decision session of {@code /v1/systemone}, and its lock, so it needs no memory of
 * its own.
 */
final class RerankService {

    static final String JUDGE =
            "Judge whether the Document meets the requirements based on the Query and the"
                    + " Instruct provided. Note that the answer can only be \"yes\" or \"no\".";

    static final String DEFAULT_INSTRUCTION =
            "Given a web search query, retrieve relevant passages that answer the query";

    /** More than this is a batch for a vector index, not a reranker. */
    static final int MAX_DOCUMENTS = 256;

    private final DecisionSession decisions;
    private final Object lock;
    private final Tokenizer tokenizer;
    private final String modelName;
    private final int yes;
    private final int no;

    /**
     * @param lock what {@code decisions}' other user synchronizes on
     */
    RerankService(DecisionSession decisions, Object lock, String modelName) {
        this.decisions = decisions;
        this.lock = lock;
        this.tokenizer = decisions.model().tokenizer();
        this.modelName = modelName;
        this.yes = firstToken("yes");
        this.no = firstToken("no");
        if (yes == no) {
            throw new IllegalStateException("'yes' and 'no' encode to the same first token");
        }
    }

    private int firstToken(String word) {
        List<Integer> ids = tokenizer.encodeAsList(word);
        if (ids.isEmpty()) {
            throw new IllegalStateException("'" + word + "' encodes to nothing");
        }
        return ids.get(0);
    }

    /** The request's documents and options, validated. */
    record Parsed(
            String query,
            String instruction,
            List<String> documents,
            int topN,
            boolean returnDocuments) {}

    static Parsed parse(Map<String, Object> body) {
        if (!(body.get("query") instanceof String query) || query.isBlank()) {
            throw new SystemOneService.BadRequest(400, "'query' must be a non-empty string");
        }
        if (!(body.get("documents") instanceof List<?> raw) || raw.isEmpty()) {
            throw new SystemOneService.BadRequest(400, "'documents' must be a non-empty array");
        }
        if (raw.size() > MAX_DOCUMENTS) {
            throw new SystemOneService.BadRequest(
                    400, "at most " + MAX_DOCUMENTS + " documents per request, got " + raw.size());
        }
        List<String> documents = new ArrayList<>();
        for (Object d : raw) {
            if (d instanceof String s) {
                documents.add(s);
            } else if (d instanceof Map<?, ?> m && m.get("text") instanceof String s) {
                documents.add(s);
            } else {
                throw new SystemOneService.BadRequest(
                        400, "each document must be a string or an object with a 'text' string");
            }
        }
        Object instruction = body.get("instruction");
        if (instruction != null && !(instruction instanceof String)) {
            throw new SystemOneService.BadRequest(400, "'instruction' must be a string");
        }
        int topN = documents.size();
        Object top = body.get("top_n");
        if (top != null) {
            if (!(top instanceof Number n)
                    || n.doubleValue() < 1
                    || n.doubleValue() != Math.rint(n.doubleValue())) {
                throw new SystemOneService.BadRequest(400, "'top_n' must be a positive integer");
            }
            topN = Math.min(topN, n.intValue());
        }
        return new Parsed(
                query,
                instruction == null ? DEFAULT_INSTRUCTION : (String) instruction,
                documents,
                topN,
                Boolean.TRUE.equals(body.get("return_documents")));
    }

    /** The conversation whose next token answers whether {@code document} meets the query. */
    static List<ChatMessage> conversation(String instruction, String query, String document) {
        return List.of(
                ChatMessage.of(ChatRole.SYSTEM, JUDGE),
                ChatMessage.of(
                        ChatRole.USER,
                        "<Instruct>: "
                                + instruction
                                + "\n<Query>: "
                                + query
                                + "\n<Document>: "
                                + document));
    }

    /** {@code sigmoid(yes - no)}: the probability of "yes" when only the two are possible. */
    static double relevance(float yesLogit, float noLogit) {
        return 1.0 / (1.0 + Math.exp(noLogit - yesLogit));
    }

    Map<String, Object> rerank(Map<String, Object> body) {
        Parsed p = parse(body);
        List<List<ChatMessage>> conversations = new ArrayList<>(p.documents().size());
        int[][] candidates = new int[p.documents().size()][];
        for (int i = 0; i < p.documents().size(); i++) {
            conversations.add(conversation(p.instruction(), p.query(), p.documents().get(i)));
            candidates[i] = new int[] {yes, no};
        }
        DecisionSession.Scored scored;
        synchronized (lock) {
            try {
                scored = decisions.scoreConversations(conversations, candidates);
            } catch (IllegalArgumentException tooLong) {
                throw new SystemOneService.BadRequest(400, tooLong.getMessage());
            }
        }
        List<Map<String, Object>> results = new ArrayList<>();
        for (int i = 0; i < p.documents().size(); i++) {
            Map<String, Object> r = new LinkedHashMap<>();
            r.put("index", i);
            r.put("relevance_score", relevance(scored.logits()[i][0], scored.logits()[i][1]));
            if (p.returnDocuments()) {
                r.put("document", Map.of("text", p.documents().get(i)));
            }
            results.add(r);
        }
        results.sort(
                Comparator.comparingDouble(
                                (Map<String, Object> r) -> (Double) r.get("relevance_score"))
                        .reversed()
                        .thenComparingInt(r -> (Integer) r.get("index")));
        int tokens = scored.sharedTokens() + scored.branchTokens();
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("object", "list");
        out.put("model", modelName);
        out.put("results", results.subList(0, p.topN()));
        out.put("usage", Map.of("prompt_tokens", tokens, "total_tokens", tokens));
        return out;
    }
}

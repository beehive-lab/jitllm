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

import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpHandler;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.beehive.jitllm.api.ChatContent;
import org.beehive.jitllm.api.ChatMessage;

/**
 * The flow every text-generating endpoint shares: read and parse the body, validate it against the
 * served model, then answer with one JSON object or a Server-Sent Events stream.
 *
 * <p>A subclass supplies the endpoint's own parts: how its body parses into a {@link
 * GenerationRequest}, and the shape of its response objects ({@code message} versus {@code text},
 * chat deltas versus text chunks).
 */
abstract class GenerationHandler<R extends GenerationRequest> implements HttpHandler {

    /**
     * Characters per token assumed when checking a prompt against the window.
     *
     * <p>An exact count needs the tokenizer, and this package cannot reach one: the facade path
     * holds a {@link org.beehive.jitllm.api.LocalModel}, whose surface is identity and
     * configuration only. Four is deliberately generous — real text, and code especially, tokenizes
     * to *more* tokens than this predicts — so the estimate errs toward accepting. It therefore
     * catches a prompt that is grossly over the window and lets a marginal one through to the
     * engine, which is the right way round for a guard that must never refuse a request that would
     * have worked.
     */
    static final int ESTIMATED_CHARS_PER_TOKEN = 4;

    protected final ServerContext context;

    GenerationHandler(ServerContext context) {
        this.context = context;
    }

    // ── What a subclass supplies ──────────────────────────────────────────────

    /**
     * The typed request, or an {@link InvalidRequestException} whose message is the 400's.
     *
     * @param body the request body as a JSON object
     */
    abstract R parse(Map<String, Object> body);

    /** The method and path, for the request log: {@code POST /v1/...}. */
    abstract String logPath();

    /** Prefix of the response {@code id}, before the shared sequence number. */
    abstract String idPrefix();

    /** {@code object} of a non-streamed reply. */
    abstract String object();

    /** {@code object} of each streamed chunk. */
    abstract String chunkObject();

    /** The fields a non-streamed choice carries between {@code index} and {@code finish_reason}. */
    abstract Map<String, Object> fullChoice(String text);

    /** The choice fields of the chunk sent before any token, or {@code null} for none. */
    abstract Map<String, Object> openingChoice();

    /** The choice fields of the chunk carrying one decoded piece of text. */
    abstract Map<String, Object> pieceChoice(String piece);

    /** The choice fields of the chunk that carries {@code finish_reason}. */
    abstract Map<String, Object> finishChoice();

    /**
     * A non-streamed choice: the fields between {@code index} and {@code finish_reason}, and the
     * reason.
     */
    record Choice(Map<String, Object> fields, String finishReason) {}

    /** The non-streamed choice for a finished generation. By default the text as it came. */
    Choice fullChoice(R request, InferenceService.Result result) {
        return new Choice(fullChoice(result.text()), finishReason(result.stopped()));
    }

    /**
     * Turns one streamed generation's pieces into chunks. A shaper may hold text back (a tool call
     * is not content) and release it later, so a piece can make no chunk or several.
     */
    interface StreamShaper {

        /** Choice fields of the chunks this piece makes, in order. */
        List<Map<String, Object>> piece(String piece);

        /** Choice fields of the chunks for anything held back, once generation has ended. */
        List<Map<String, Object>> end(boolean stopped);

        /** The {@code finish_reason} of the final chunk. */
        String finishReason(boolean stopped);
    }

    /** The shaper for one streamed request. By default one chunk per piece. */
    StreamShaper streamShaper(R request) {
        return new StreamShaper() {
            @Override
            public List<Map<String, Object>> piece(String piece) {
                return List.of(pieceChoice(piece));
            }

            @Override
            public List<Map<String, Object>> end(boolean stopped) {
                return List.of();
            }

            @Override
            public String finishReason(boolean stopped) {
                return GenerationHandler.finishReason(stopped);
            }
        };
    }

    /** {@code stop} when the model ended the reply, {@code length} when the budget did. */
    static String finishReason(boolean stopped) {
        return stopped ? "stop" : "length";
    }

    // ── The shared flow ───────────────────────────────────────────────────────

    @Override
    public void handle(HttpExchange ex) throws IOException {
        if (!HttpExchanges.requirePost(ex)) {
            return;
        }
        Map<String, Object> body = HttpExchanges.readJsonObject(ex);
        if (body == null) {
            return;
        }
        R request;
        try {
            request = parse(body);
        } catch (InvalidRequestException invalid) {
            HttpExchanges.sendError(ex, 400, invalid.getMessage());
            return;
        }

        int promptChars = promptCharacters(request.messages());
        String id = idPrefix() + context.responseIds().incrementAndGet();
        long created = System.currentTimeMillis() / 1000;
        String summary =
                requestSummary(
                        id,
                        logPath(),
                        request.model(),
                        promptChars,
                        request.maxTokens(),
                        request.stream());

        String rejection = rejection(request, promptChars);
        if (rejection != null) {
            System.err.println(summary + " -> 400 " + rejection);
            HttpExchanges.sendError(ex, 400, rejection);
            return;
        }

        System.err.println(summary);
        long startNanos = System.nanoTime();
        try {
            if (request.stream()) {
                streamResponse(ex, request, id, created);
            } else {
                fullResponse(ex, request, id, created);
            }
        } finally {
            // Generation is serialized, so this covers queue wait as well as the work itself —
            // which is the number that explains a slow reply in a client.
            System.err.printf(
                    "[req %s] done in %.1fs%n", id, (System.nanoTime() - startNanos) / 1e9);
        }
    }

    /** Why the served model cannot take this request, or {@code null} when it can. */
    String rejection(R request, int promptChars) {
        String rejection =
                validationError(
                        request.model(),
                        context.servedModel(),
                        request.maxTokens(),
                        promptChars,
                        context.contextLength());
        if (rejection == null
                && context.generator().greedyOnly()
                && request.temperature() != 0.0f) {
            rejection = "Continuous batching currently requires temperature=0 (greedy sampling)";
        }
        return rejection;
    }

    // ── Non-streaming ─────────────────────────────────────────────────────────

    private void fullResponse(HttpExchange ex, R request, String id, long created)
            throws IOException {
        InferenceService.Result r;
        try {
            r = context.generator().generate(request.toInferenceRequest(), null);
        } catch (Exception e) {
            HttpExchanges.sendError(ex, 500, "Generation failed: " + e);
            return;
        }
        Choice full = fullChoice(request, r);
        Map<String, Object> choice = new LinkedHashMap<>();
        choice.put("index", 0);
        choice.putAll(full.fields());
        choice.put("finish_reason", full.finishReason());

        Map<String, Object> resp = new LinkedHashMap<>();
        resp.put("id", id);
        resp.put("object", object());
        resp.put("created", created);
        resp.put("model", context.servedModel());
        resp.put("choices", List.of(choice));
        resp.put("usage", usage(r.promptTokens(), r.completionTokens(), r.cachedPromptTokens()));
        HttpExchanges.sendJson(ex, 200, resp);
    }

    // ── Streaming (Server-Sent Events) ────────────────────────────────────────

    private void streamResponse(HttpExchange ex, R request, String id, long created)
            throws IOException {
        ex.getResponseHeaders().set("Content-Type", "text/event-stream; charset=utf-8");
        ex.getResponseHeaders().set("Cache-Control", "no-cache");
        ex.getResponseHeaders().set("Connection", "keep-alive");
        ex.sendResponseHeaders(200, 0);
        OutputStream os = ex.getResponseBody();

        boolean includeUsage = request.includeUsage();
        StreamShaper shaper = streamShaper(request);
        try {
            Map<String, Object> opening = openingChoice();
            if (opening != null) {
                writeSse(os, chunk(id, created, opening, null, includeUsage));
            }
            InferenceService.Result r =
                    context.generator()
                            .generate(
                                    request.toInferenceRequest(),
                                    piece -> {
                                        try {
                                            for (Map<String, Object> fields : shaper.piece(piece)) {
                                                writeSse(
                                                        os,
                                                        chunk(
                                                                id,
                                                                created,
                                                                fields,
                                                                null,
                                                                includeUsage));
                                            }
                                        } catch (IOException io) {
                                            throw new RuntimeException(
                                                    io); // client disconnected — abort generation
                                        }
                                    });
            for (Map<String, Object> fields : shaper.end(r.stopped())) {
                writeSse(os, chunk(id, created, fields, null, includeUsage));
            }
            String finish = shaper.finishReason(r.stopped());
            writeSse(os, chunk(id, created, finishChoice(), finish, includeUsage));
            if (includeUsage) {
                writeSse(
                        os,
                        Json.write(
                                usageChunk(
                                        id,
                                        chunkObject(),
                                        created,
                                        context.servedModel(),
                                        r.promptTokens(),
                                        r.completionTokens(),
                                        r.cachedPromptTokens())));
            }
            os.write("data: [DONE]\n\n".getBytes(StandardCharsets.UTF_8));
            os.flush();
        } catch (Exception e) {
            // Best-effort: nothing more we can send on a half-written SSE stream.
        } finally {
            os.close();
        }
    }

    /**
     * One SSE data object around {@code choiceFields}. When the client asked for usage, every
     * ordinary chunk carries {@code "usage": null}, as OpenAI's do; only the final usage chunk has
     * the counts.
     */
    private String chunk(
            String id,
            long created,
            Map<String, Object> choiceFields,
            String finish,
            boolean includeUsage) {
        Map<String, Object> choice = new LinkedHashMap<>();
        choice.put("index", 0);
        choice.putAll(choiceFields);
        choice.put("finish_reason", finish);
        Map<String, Object> obj = new LinkedHashMap<>();
        obj.put("id", id);
        obj.put("object", chunkObject());
        obj.put("created", created);
        obj.put("model", context.servedModel());
        obj.put("choices", List.of(choice));
        if (includeUsage) {
            obj.put("usage", null);
        }
        return Json.write(obj);
    }

    private static void writeSse(OutputStream os, String jsonData) throws IOException {
        os.write(("data: " + jsonData + "\n\n").getBytes(StandardCharsets.UTF_8));
        os.flush();
    }

    // ── Wire shapes and checks, shared and testable without a server ─────────

    /**
     * The OpenAI usage object; {@code prompt_tokens_details.cached_tokens} says how much of the
     * prompt came from the session's cache, as OpenAI reports prompt caching.
     */
    static Map<String, Object> usage(int promptTokens, int completionTokens, int cachedTokens) {
        Map<String, Object> u = new LinkedHashMap<>();
        u.put("prompt_tokens", promptTokens);
        u.put("completion_tokens", completionTokens);
        u.put("total_tokens", promptTokens + completionTokens);
        if (cachedTokens > 0) {
            u.put("prompt_tokens_details", Map.of("cached_tokens", cachedTokens));
        }
        return u;
    }

    /**
     * The OpenAI usage chunk: sent after the finish chunk and before {@code [DONE]}, with empty
     * {@code choices}, so a client that does not read usage ignores it.
     */
    static Map<String, Object> usageChunk(
            String id,
            String object,
            long created,
            String model,
            int promptTokens,
            int completionTokens,
            int cachedTokens) {
        Map<String, Object> obj = new LinkedHashMap<>();
        obj.put("id", id);
        obj.put("object", object);
        obj.put("created", created);
        obj.put("model", model);
        obj.put("choices", List.of());
        obj.put("usage", usage(promptTokens, completionTokens, cachedTokens));
        return obj;
    }

    /**
     * Why this request cannot be served, or {@code null} when it can.
     *
     * <p>Every check here is one that used to be absent, and each absence produced a failure that
     * looked like something else: a model name nobody validated meant a client asking for model A
     * was answered by model B with no indication; a prompt past the window was accepted, ground for
     * hours, and returned a successful response with an empty completion.
     *
     * @param requestedModel the request's {@code model} field, or {@code null} when absent
     * @param servedModel the one model this server loaded
     * @param maxTokens the request's output cap
     * @param promptChars total characters of prompt content
     * @param contextLength the window, or 0 when unknown (every context check is then skipped)
     */
    static String validationError(
            String requestedModel,
            String servedModel,
            int maxTokens,
            int promptChars,
            int contextLength) {
        if (requestedModel != null
                && !requestedModel.isBlank()
                && !requestedModel.equals(servedModel)) {
            return "This server serves '"
                    + servedModel
                    + "', not '"
                    + requestedModel
                    + "'. One model is loaded per process; GET /v1/models reports which.";
        }
        if (contextLength <= 0) {
            return null;
        }
        if (maxTokens >= contextLength) {
            return "max_tokens "
                    + maxTokens
                    + " leaves no room for a prompt in a context of "
                    + contextLength
                    + " tokens.";
        }
        int estimatedPromptTokens = promptChars / ESTIMATED_CHARS_PER_TOKEN;
        if (estimatedPromptTokens >= contextLength) {
            return "prompt is about "
                    + estimatedPromptTokens
                    + " tokens ("
                    + promptChars
                    + " characters), which does not fit a context of "
                    + contextLength
                    + " tokens.";
        }
        if (estimatedPromptTokens + maxTokens >= contextLength) {
            return "prompt (about "
                    + estimatedPromptTokens
                    + " tokens) plus max_tokens "
                    + maxTokens
                    + " exceeds the context of "
                    + contextLength
                    + " tokens.";
        }
        return null;
    }

    /**
     * One line describing an inbound completion request.
     *
     * <p>The server used to log nothing per request, which made a client's behaviour invisible:
     * whether a prompt ever arrived, which model name it asked for, how large it was, and whether a
     * reply was a rejection or a real generation all had to be inferred from the outside.
     *
     * @param id the response id this request will carry, so a log line and a reply can be paired
     */
    static String requestSummary(
            String id, String path, String model, int promptChars, int maxTokens, boolean stream) {
        return "[req "
                + id
                + "] "
                + path
                + " model="
                + (model == null || model.isBlank() ? "(unset)" : model)
                + " promptChars="
                + promptChars
                + " maxTokens="
                + maxTokens
                + (stream ? " stream" : "");
    }

    /**
     * Total characters of message text, the input to the prompt-size estimate.
     *
     * <p>Only {@link ChatContent.Text} carries characters a tokenizer would see here; a tool call
     * or result contributes its JSON through a different path and is not counted.
     */
    static int promptCharacters(List<ChatMessage> messages) {
        int total = 0;
        for (ChatMessage m : messages) {
            if (m == null) {
                continue;
            }
            for (ChatContent piece : m.content()) {
                if (piece instanceof ChatContent.Text t && t.text() != null) {
                    total += t.text().length();
                }
            }
        }
        return total;
    }
}

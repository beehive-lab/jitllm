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
package org.beehive.jitllm.bench.serve;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.FutureTask;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.stream.Stream;

/**
 * Sends one streamed OpenAI request and times it, like vLLM's {@code endpoint_request_func}: TTFT
 * at the first chunk that carries text (the role-only first chunk of a chat stream does not count),
 * ITL between consecutive text chunks, end-to-end at {@code [DONE]}.
 */
final class OpenAiStreamClient {

    private final HttpClient http;
    private final URI uri;
    private final boolean chat;
    private final String model;
    private final boolean ignoreEos;
    private final Duration timeout;

    OpenAiStreamClient(
            HttpClient http,
            URI uri,
            boolean chat,
            String model,
            boolean ignoreEos,
            Duration timeout) {
        this.http = http;
        this.uri = uri;
        this.chat = chat;
        this.model = model;
        this.ignoreEos = ignoreEos;
        this.timeout = timeout;
    }

    /** The request body: greedy, streamed, with usage, capped at the request's output length. */
    Map<String, Object> body(SampleRequest r) {
        Map<String, Object> body = new LinkedHashMap<>();
        if (model != null) {
            body.put("model", model);
        }
        if (chat) {
            List<Object> messages = new ArrayList<>();
            if (r.sharedPrefix() != null) {
                messages.add(Map.of("role", "system", "content", r.sharedPrefix()));
            }
            messages.add(Map.of("role", "user", "content", r.prompt()));
            body.put("messages", messages);
        } else {
            body.put(
                    "prompt",
                    r.sharedPrefix() == null ? r.prompt() : r.sharedPrefix() + "\n\n" + r.prompt());
        }
        body.put("max_tokens", r.outputLen());
        body.put("temperature", 0.0);
        body.put("stream", true);
        body.put("stream_options", Map.of("include_usage", true));
        if (ignoreEos) {
            body.put("ignore_eos", true);
        }
        return body;
    }

    /**
     * Send {@code r} and block until its stream ends.
     *
     * @param runStartNanos {@link System#nanoTime()} at the start of the run
     */
    RequestOutput send(SampleRequest r, long runStartNanos) {
        long start = System.nanoTime();
        double startSeconds = (start - runStartNanos) / 1e9;
        HttpRequest request =
                HttpRequest.newBuilder(uri)
                        .timeout(timeout)
                        .header("Content-Type", "application/json")
                        .header("Accept", "text/event-stream")
                        .POST(HttpRequest.BodyPublishers.ofString(BenchJson.write(body(r))))
                        .build();
        HttpResponse<Stream<String>> response = null;
        FutureTask<RequestOutput> bodyTask = null;
        try {
            response = http.send(request, HttpResponse.BodyHandlers.ofLines());
            HttpResponse<Stream<String>> received = response;
            bodyTask =
                    new FutureTask<>(
                            () -> {
                                try (Stream<String> lines = received.body()) {
                                    if (received.statusCode() != 200) {
                                        String text = String.join("\n", lines.limit(20).toList());
                                        return RequestOutput.failed(
                                                "HTTP " + received.statusCode() + ": " + text,
                                                r.estimatedPromptTokens(),
                                                startSeconds,
                                                seconds(start));
                                    }
                                    return read(lines.iterator(), r, start, startSeconds);
                                }
                            });
            Thread.ofVirtual().start(bodyTask);
            long remainingNanos = timeout.toNanos() - (System.nanoTime() - start);
            return bodyTask.get(Math.max(0, remainingNanos), TimeUnit.NANOSECONDS);
        } catch (TimeoutException e) {
            if (bodyTask != null) {
                bodyTask.cancel(true);
            }
            if (response != null) {
                try {
                    response.body().close();
                } catch (RuntimeException ignored) {
                    // Closing a timed-out body is best effort; the timeout is the request result.
                }
            }
            return RequestOutput.failed(
                    "request exceeded --timeout of " + timeout,
                    r.estimatedPromptTokens(),
                    startSeconds,
                    seconds(start));
        } catch (InterruptedException e) {
            if (bodyTask != null) {
                bodyTask.cancel(true);
            }
            if (response != null) {
                response.body().close();
            }
            Thread.currentThread().interrupt();
            return RequestOutput.failed(
                    "interrupted while reading the response body",
                    r.estimatedPromptTokens(),
                    startSeconds,
                    seconds(start));
        } catch (ExecutionException e) {
            Throwable cause = e.getCause();
            return RequestOutput.failed(
                    cause == null ? e.toString() : cause.toString(),
                    r.estimatedPromptTokens(),
                    startSeconds,
                    seconds(start));
        } catch (Exception e) {
            return RequestOutput.failed(
                    e.getMessage() == null
                            ? e.getClass().getSimpleName()
                            : e.getClass().getSimpleName() + ": " + e.getMessage(),
                    r.estimatedPromptTokens(),
                    startSeconds,
                    seconds(start));
        }
    }

    private RequestOutput read(
            Iterator<String> lines, SampleRequest r, long start, double startSeconds) {
        SseParser sse = new SseParser();
        StringBuilder text = new StringBuilder();
        List<Double> itl = new ArrayList<>();
        long firstText = -1;
        long lastText = -1;
        int textChunks = 0;
        int promptTokens = -1;
        int completionTokens = -1;
        boolean done = false;
        String error = null;
        while (!done) {
            String event;
            if (lines.hasNext()) {
                event = sse.accept(lines.next());
                if (event == null) {
                    continue;
                }
            } else {
                // End of stream: an event the server did not close with a blank line.
                event = sse.flush();
                if (event == null) {
                    break;
                }
            }
            long now = System.nanoTime();
            if (event.equals("[DONE]")) {
                done = true;
                break;
            }
            Chunk c = parseChunk(event, chat);
            if (c.error() != null) {
                error = c.error();
                continue;
            }
            if (c.promptTokens() >= 0) {
                promptTokens = c.promptTokens();
            }
            if (c.completionTokens() >= 0) {
                completionTokens = c.completionTokens();
            }
            if (c.text() != null && !c.text().isEmpty()) {
                if (firstText < 0) {
                    firstText = now;
                } else {
                    itl.add((now - lastText) / 1e9);
                }
                lastText = now;
                textChunks++;
                text.append(c.text());
            }
        }
        double e2e = seconds(start);
        int prompt = promptTokens >= 0 ? promptTokens : r.estimatedPromptTokens();
        if (!done || error != null) {
            String why = error != null ? error : "stream ended without [DONE]";
            return RequestOutput.failed(why, prompt, startSeconds, e2e);
        }
        boolean usage = completionTokens >= 0;
        double ttft = firstText < 0 ? e2e : (firstText - start) / 1e9;
        return new RequestOutput(
                true,
                null,
                prompt,
                usage ? completionTokens : textChunks,
                usage,
                ttft,
                List.copyOf(itl),
                e2e,
                startSeconds,
                text.toString());
    }

    /** What one stream event says: text, usage counts (-1 when absent), or an error. */
    record Chunk(String text, int promptTokens, int completionTokens, String error) {}

    @SuppressWarnings("unchecked")
    static Chunk parseChunk(String data, boolean chat) {
        Map<String, Object> obj;
        try {
            obj = BenchJson.parseObject(data);
        } catch (RuntimeException e) {
            return new Chunk(null, -1, -1, "unparseable chunk: " + data);
        }
        if (obj.get("error") != null) {
            Object err = obj.get("error");
            String msg =
                    err instanceof Map<?, ?> m && m.get("message") != null
                            ? String.valueOf(m.get("message"))
                            : String.valueOf(err);
            return new Chunk(null, -1, -1, msg);
        }
        String text = null;
        if (obj.get("choices") instanceof List<?> choices
                && !choices.isEmpty()
                && choices.get(0) instanceof Map<?, ?> choice) {
            if (chat) {
                if (choice.get("delta") instanceof Map<?, ?> delta) {
                    StringBuilder content = new StringBuilder();
                    appendString(content, delta.get("content"));
                    appendString(content, delta.get("reasoning_content"));
                    appendString(content, delta.get("reasoning"));
                    if (!content.isEmpty()) {
                        text = content.toString();
                    }
                }
            } else if (choice.get("text") instanceof String s) {
                text = s;
            }
        }
        int prompt = -1;
        int completion = -1;
        if (obj.get("usage") instanceof Map<?, ?> usage) {
            if (usage.get("prompt_tokens") instanceof Number n) {
                prompt = n.intValue();
            }
            if (usage.get("completion_tokens") instanceof Number n) {
                completion = n.intValue();
            }
        }
        return new Chunk(text, prompt, completion, null);
    }

    private static void appendString(StringBuilder target, Object value) {
        if (value instanceof String text && !text.isEmpty()) {
            target.append(text);
        }
    }

    private static double seconds(long start) {
        return (System.nanoTime() - start) / 1e9;
    }
}

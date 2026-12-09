/*
 * Copyright 2023-present the original author or authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package org.beehive.jitllm.springai;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.io.UncheckedIOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.time.Duration;
import java.util.HexFormat;
import java.util.Objects;
import java.util.Set;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;
import org.jspecify.annotations.Nullable;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.util.Assert;
import org.springframework.util.StringUtils;

/**
 * Downloads a GGUF model into a local cache, once.
 *
 * <p>A model is named by an {@code https} URL or by a Hugging Face reference, {@code
 * hf://<owner>/<repository>/<file>.gguf}, which resolves to the file on the repository's {@code
 * main} branch. A file already in the cache is used as it is; a download is written to a temporary
 * file next to its destination and moved into place only once complete, so an interrupted download
 * never leaves a partial model behind, and two processes fetching the same model do not share a
 * file.
 *
 * <p>The Hugging Face token is sent only to Hugging Face, for an {@code hf://} reference: not to
 * the host an {@code https} URL names, and not to the host a redirect leads to.
 *
 * @author Michalis Papadimitriou
 * @since 3.2.0
 */
final class JitLlmModelDownloader {

    static final String HUGGING_FACE_SCHEME = "hf";

    static final Duration DEFAULT_STALL_TIMEOUT = Duration.ofSeconds(60);

    private static final Logger logger = LoggerFactory.getLogger(JitLlmModelDownloader.class);

    private static final String HUGGING_FACE_BASE_URL = "https://huggingface.co";

    private static final Duration CONNECT_TIMEOUT = Duration.ofSeconds(30);

    private static final Set<Integer> REDIRECTS = Set.of(301, 302, 303, 307, 308);

    private static final int MAX_REDIRECTS = 10;

    private final Path cacheDirectory;

    private final @Nullable String token;

    private final URI huggingFaceBaseUri;

    private final Duration stallTimeout;

    private final HttpClient httpClient;

    JitLlmModelDownloader(Path cacheDirectory, @Nullable String token) {
        this(cacheDirectory, token, HUGGING_FACE_BASE_URL, DEFAULT_STALL_TIMEOUT);
    }

    JitLlmModelDownloader(
            Path cacheDirectory,
            @Nullable String token,
            String huggingFaceBaseUrl,
            Duration stallTimeout) {
        this.cacheDirectory = cacheDirectory;
        this.token = token;
        this.huggingFaceBaseUri = URI.create(huggingFaceBaseUrl);
        this.stallTimeout = stallTimeout;
        // Redirects are followed here, so that the token never follows one to another host.
        this.httpClient =
                HttpClient.newBuilder()
                        .followRedirects(HttpClient.Redirect.NEVER)
                        .connectTimeout(CONNECT_TIMEOUT)
                        .build();
    }

    /**
     * The local copy of the model, downloading it first if it is not in the cache.
     *
     * @param model an {@code https} URL or an {@code hf://} reference
     * @return the model file
     */
    Path resolve(String model) {
        URI source = sourceUri(model);
        Path target = cachePath(model);
        if (Files.isRegularFile(target)) {
            logger.info("Using cached model {}", target);
            return target;
        }
        boolean huggingFace = HUGGING_FACE_SCHEME.equals(URI.create(model).getScheme());
        download(source, target, huggingFace);
        return target;
    }

    /** Where a model reference is fetched from. */
    URI sourceUri(String model) {
        URI uri = URI.create(model);
        if (HUGGING_FACE_SCHEME.equals(uri.getScheme())) {
            return URI.create(
                    this.huggingFaceBaseUri
                            + "/"
                            + huggingFaceRepository(uri)
                            + "/resolve/main/"
                            + huggingFaceFile(uri));
        }
        Assert.isTrue(
                "https".equals(uri.getScheme()),
                () ->
                        "model URL must be https://... or hf://<owner>/<repository>/<file>.gguf, but was "
                                + model);
        return uri;
    }

    /**
     * Where a model reference is cached: {@code <cache>/<owner>/<repository>/<file>} for Hugging
     * Face, {@code <cache>/<host>[_<port>]/<path>} otherwise, with a directory named after a hash
     * of the query string, when there is one, before the file.
     */
    Path cachePath(String model) {
        URI uri = URI.create(model);
        Path path;
        if (HUGGING_FACE_SCHEME.equals(uri.getScheme())) {
            path =
                    this.cacheDirectory
                            .resolve(huggingFaceRepository(uri))
                            .resolve(huggingFaceFile(uri));
        } else {
            Assert.hasText(uri.getHost(), () -> "model URL has no host: " + model);
            Assert.isTrue(
                    StringUtils.hasText(uri.getPath()) && !uri.getPath().endsWith("/"),
                    () -> "model URL has no file: " + model);
            String host =
                    (uri.getPort() != -1) ? uri.getHost() + "_" + uri.getPort() : uri.getHost();
            path = this.cacheDirectory.resolve(host).resolve(uri.getPath().substring(1));
            if (uri.getRawQuery() != null) {
                path =
                        path.resolveSibling("q-" + shortHash(uri.getRawQuery()))
                                .resolve(path.getFileName());
            }
        }
        Path normalized = path.normalize();
        Assert.isTrue(
                normalized.startsWith(this.cacheDirectory.normalize()),
                () -> "model reference escapes the cache directory: " + model);
        return normalized;
    }

    private static String shortHash(String text) {
        try {
            byte[] digest =
                    MessageDigest.getInstance("SHA-256")
                            .digest(text.getBytes(StandardCharsets.UTF_8));
            return HexFormat.of().formatHex(digest, 0, 8);
        } catch (NoSuchAlgorithmException ex) {
            throw new IllegalStateException(ex);
        }
    }

    private static String huggingFaceRepository(URI uri) {
        String file = huggingFacePath(uri);
        int slash = file.indexOf('/');
        Assert.isTrue(
                slash > 0, () -> "expected hf://<owner>/<repository>/<file>.gguf, but was " + uri);
        return uri.getHost() + "/" + file.substring(0, slash);
    }

    private static String huggingFaceFile(URI uri) {
        String file = huggingFacePath(uri);
        return file.substring(file.indexOf('/') + 1);
    }

    private static String huggingFacePath(URI uri) {
        String path = uri.getPath();
        Assert.isTrue(
                StringUtils.hasText(uri.getHost())
                        && path != null
                        && path.length() > 1
                        && path.indexOf('/', 1) > 1
                        && !path.endsWith("/"),
                () -> "expected hf://<owner>/<repository>/<file>.gguf, but was " + uri);
        return path.substring(1);
    }

    private void download(URI source, Path target, boolean huggingFace) {
        Path partial = null;
        try {
            Files.createDirectories(target.getParent());
            partial = Files.createTempFile(target.getParent(), target.getFileName() + ".", ".part");
            logger.info("Downloading model {} to {}", source, target);
            HttpResponse<InputStream> response = send(source, huggingFace);
            try (InputStream body = response.body()) {
                if (response.statusCode() != 200) {
                    throw new IllegalStateException(
                            "Downloading "
                                    + source
                                    + " failed with HTTP "
                                    + response.statusCode()
                                    + (response.statusCode() == 401 || response.statusCode() == 403
                                            ? "; a gated or private model needs a Hugging Face token"
                                            : ""));
                }
                long total = response.headers().firstValueAsLong("Content-Length").orElse(-1);
                copy(body, partial, total, this.stallTimeout);
            }
            Files.move(
                    partial,
                    target,
                    StandardCopyOption.REPLACE_EXISTING,
                    StandardCopyOption.ATOMIC_MOVE);
            logger.info("Downloaded model {} ({} MiB)", target, Files.size(target) / (1024 * 1024));
        } catch (IOException ex) {
            throw new UncheckedIOException("Downloading " + source + " failed", ex);
        } catch (InterruptedException ex) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException("Downloading " + source + " was interrupted", ex);
        } finally {
            if (partial != null) {
                try {
                    Files.deleteIfExists(partial);
                } catch (IOException ex) {
                    logger.debug("Could not delete {}", partial, ex);
                }
            }
        }
    }

    /**
     * Sends the request, following redirects. The token goes only to the Hugging Face host, and a
     * redirect may not leave {@code https}.
     */
    private HttpResponse<InputStream> send(URI source, boolean huggingFace)
            throws IOException, InterruptedException {
        URI uri = source;
        for (int redirects = 0; ; redirects++) {
            HttpRequest.Builder request =
                    HttpRequest.newBuilder(uri).GET().timeout(this.stallTimeout);
            if (huggingFace && StringUtils.hasText(this.token) && isHuggingFaceHost(uri)) {
                request.header("Authorization", "Bearer " + this.token);
            }
            HttpResponse<InputStream> response =
                    this.httpClient.send(
                            request.build(), HttpResponse.BodyHandlers.ofInputStream());
            if (!REDIRECTS.contains(response.statusCode())) {
                return response;
            }
            response.body().close();
            String location = response.headers().firstValue("Location").orElse(null);
            if (location == null) {
                throw new IOException(
                        "HTTP " + response.statusCode() + " without a Location from " + uri);
            }
            URI next = uri.resolve(location);
            if ("https".equals(uri.getScheme()) && !"https".equals(next.getScheme())) {
                throw new IOException("Refusing a redirect from " + uri + " to " + next);
            }
            if (redirects >= MAX_REDIRECTS) {
                throw new IOException("Too many redirects downloading " + source);
            }
            uri = next;
        }
    }

    private boolean isHuggingFaceHost(URI uri) {
        URI base = this.huggingFaceBaseUri;
        return Objects.equals(base.getScheme(), uri.getScheme())
                && base.getHost() != null
                && base.getHost().equalsIgnoreCase(uri.getHost())
                && base.getPort() == uri.getPort();
    }

    /**
     * Copies the body, failing when no data arrives for {@code stallTimeout}: a request timeout
     * covers only the response headers, not a body that stops mid-stream.
     */
    private static void copy(InputStream body, Path partial, long total, Duration stallTimeout)
            throws IOException {
        AtomicLong lastProgress = new AtomicLong(System.nanoTime());
        AtomicBoolean stalled = new AtomicBoolean();
        ScheduledExecutorService watchdog =
                Executors.newSingleThreadScheduledExecutor(
                        runnable -> {
                            Thread thread = new Thread(runnable, "jitllm-download-watchdog");
                            thread.setDaemon(true);
                            return thread;
                        });
        long period = Math.max(1, stallTimeout.toMillis() / 4);
        watchdog.scheduleAtFixedRate(
                () -> {
                    if (System.nanoTime() - lastProgress.get() > stallTimeout.toNanos()
                            && stalled.compareAndSet(false, true)) {
                        try {
                            body.close();
                        } catch (IOException ex) {
                            logger.debug("Could not close a stalled download", ex);
                        }
                    }
                },
                period,
                period,
                TimeUnit.MILLISECONDS);
        byte[] buffer = new byte[1 << 20];
        long copied = 0;
        int reportedDecile = 0;
        try (OutputStream out = Files.newOutputStream(partial)) {
            for (int read = body.read(buffer); read >= 0; read = body.read(buffer)) {
                lastProgress.set(System.nanoTime());
                out.write(buffer, 0, read);
                copied += read;
                if (total > 0 && copied * 10 / total > reportedDecile) {
                    reportedDecile = (int) (copied * 10 / total);
                    logger.info(
                            "Downloaded {}% ({} of {} MiB)",
                            reportedDecile * 10, copied / (1024 * 1024), total / (1024 * 1024));
                }
            }
        } catch (IOException ex) {
            if (stalled.get()) {
                throw new IOException(
                        "No data received for " + stallTimeout.toSeconds() + " s; giving up", ex);
            }
            throw ex;
        } finally {
            watchdog.shutdownNow();
        }
        if (stalled.get()) {
            throw new IOException(
                    "No data received for " + stallTimeout.toSeconds() + " s; giving up");
        }
        if (total > 0 && copied != total) {
            throw new IOException("Expected " + total + " bytes but received " + copied);
        }
    }
}

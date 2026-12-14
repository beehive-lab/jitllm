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
import java.util.Map;

/** {@code POST /v1/rerank} (also {@code /rerank}): see {@link RerankService}. */
final class RerankHandler implements HttpHandler {

    /** Null when the serving mode cannot host a decision session. */
    private final RerankService rerank;

    private final String servedModel;

    RerankHandler(RerankService rerank, String servedModel) {
        this.rerank = rerank;
        this.servedModel = servedModel;
    }

    @Override
    public void handle(HttpExchange ex) throws IOException {
        if (!HttpExchanges.requirePost(ex)) {
            return;
        }
        if (rerank == null) {
            HttpExchanges.sendError(
                    ex,
                    501,
                    "/v1/rerank is not available in this serving mode"
                            + " (it needs the per-request session path, not --continuous-batching)");
            return;
        }
        Map<String, Object> body = HttpExchanges.readJsonObject(ex);
        if (body == null) {
            return;
        }
        String model = Json.str(body, "model", null);
        if (model != null && !model.isBlank() && !model.equals(servedModel)) {
            HttpExchanges.sendError(
                    ex, 400, "This server serves '" + servedModel + "', not '" + model + "'.");
            return;
        }
        try {
            HttpExchanges.sendJson(ex, 200, rerank.rerank(body));
        } catch (SystemOneService.BadRequest bad) {
            HttpExchanges.sendError(ex, bad.status, bad.getMessage());
        } catch (RuntimeException failure) {
            HttpExchanges.sendError(ex, 500, "rerank failed: " + failure.getMessage());
        }
    }
}

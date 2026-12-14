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

/**
 * {@code POST /v1/systemone}: a state plus typed questions, answered with probabilities. See {@link
 * SystemOneService}.
 */
final class SystemOneHandler implements HttpHandler {

    /** Null when the serving mode cannot host a decision session. */
    private final SystemOneService systemOne;

    SystemOneHandler(SystemOneService systemOne) {
        this.systemOne = systemOne;
    }

    @Override
    public void handle(HttpExchange ex) throws IOException {
        if (!HttpExchanges.requirePost(ex)) {
            return;
        }
        if (systemOne == null) {
            HttpExchanges.sendError(
                    ex,
                    501,
                    "/v1/systemone is not available in this serving mode"
                            + " (it needs the per-request session path, not --batch)");
            return;
        }
        Map<String, Object> body = HttpExchanges.readJsonObject(ex);
        if (body == null) {
            return;
        }
        try {
            HttpExchanges.sendJson(ex, 200, systemOne.evaluate(body));
        } catch (SystemOneService.BadRequest bad) {
            HttpExchanges.sendError(ex, bad.status, bad.getMessage());
        } catch (RuntimeException failure) {
            HttpExchanges.sendError(ex, 500, "decision failed: " + failure.getMessage());
        }
    }
}

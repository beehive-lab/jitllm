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

import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

import java.util.Map;
import org.junit.Test;

/** Continuous batching samples on the device: temperature is accepted, penalties are a 400. */
public class OpenAIServerDeviceSamplingTest {

    @Test
    public void temperatureAndNeutralPenaltiesAreAccepted() {
        assertNull(OpenAIServer.deviceSamplingError(Map.of(), 0.8f));
        assertNull(OpenAIServer.deviceSamplingError(Map.of(), 0f));
        assertNull(
                OpenAIServer.deviceSamplingError(
                        Map.of(
                                "frequency_penalty", 0,
                                "presence_penalty", 0.0,
                                "repetition_penalty", 1.0),
                        1.2f));
    }

    @Test
    public void penaltiesAreRefusedByName() {
        for (String penalty : new String[] {"frequency_penalty", "presence_penalty"}) {
            String error = OpenAIServer.deviceSamplingError(Map.of(penalty, 0.5), 0.8f);
            assertTrue(error, error != null && error.contains(penalty));
        }
        String error = OpenAIServer.deviceSamplingError(Map.of("repetition_penalty", 1.1), 0f);
        assertTrue(error, error != null && error.contains("repetition_penalty"));
    }

    @Test
    public void aNegativeTemperatureIsRefused() {
        assertTrue(OpenAIServer.deviceSamplingError(Map.of(), -0.1f) != null);
    }
}

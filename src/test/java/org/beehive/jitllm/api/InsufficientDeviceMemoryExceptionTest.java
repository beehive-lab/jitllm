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
package org.beehive.jitllm.api;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertSame;
import static org.junit.Assert.assertTrue;

import java.nio.file.Path;
import org.beehive.jitllm.backend.tornado.DeviceMemoryExhaustedException;
import org.beehive.jitllm.runtime.diagnostics.DiagnosticCode;
import org.beehive.jitllm.runtime.memory.ContextFit;
import org.junit.Test;
import uk.ac.manchester.tornado.api.exceptions.TornadoOutOfMemoryException;

/**
 * What a GPU session's construction reports when memory runs out ({@link
 * InsufficientDeviceMemoryException#buildingSession}, which {@code DelegatingModel.newSession} and
 * the legacy runtime's lazy plan throw for a failure {@code
 * DeviceMemoryExhaustedException.isDeviceExhaustion} recognises): this API's exception with {@code
 * GPUL-MEM-001} and the original failure as cause, worded for the host's direct memory or the
 * device budget. Anything else is rethrown unchanged by those callers.
 */
public class InsufficientDeviceMemoryExceptionTest {

    private static final OutOfMemoryError DIRECT =
            new OutOfMemoryError(
                    "Cannot reserve 117440528 bytes of direct buffer memory (allocated 6328288900,"
                            + " limit 6442450944)");

    @Test
    public void rawDirectMemoryExhaustionNamesTheHostLimit() {
        InsufficientDeviceMemoryException failure =
                InsufficientDeviceMemoryException.buildingSession(DIRECT);
        assertSame(DIRECT, failure.getCause());
        assertEquals(DiagnosticCode.DEVICE_MEMORY_INSUFFICIENT, failure.code());
        assertTrue(failure.getMessage(), failure.getMessage().startsWith("[GPUL-MEM-001]"));
        assertTrue(failure.getMessage(), failure.getMessage().contains("direct memory"));
        assertTrue(failure.getMessage(), failure.getMessage().contains("MaxDirectMemorySize"));
        assertFalse(failure.getMessage(), failure.getMessage().contains("Raise --gpu-memory"));
        assertNull(failure.plan());
    }

    @Test
    public void rawDeviceExhaustionNamesGpuMemory() {
        TornadoOutOfMemoryException device =
                new TornadoOutOfMemoryException("Unable to allocate 33554448 bytes of memory.");
        InsufficientDeviceMemoryException failure =
                InsufficientDeviceMemoryException.buildingSession(device);
        assertSame(device, failure.getCause());
        assertTrue(failure.getMessage(), failure.getMessage().contains("Raise --gpu-memory"));
    }

    @Test
    public void theBackendsTranslationKeepsItsMessageAndBecomesTheCause() {
        DeviceMemoryExhaustedException backend =
                DeviceMemoryExhaustedException.buildingPlan(DIRECT);
        InsufficientDeviceMemoryException failure =
                InsufficientDeviceMemoryException.buildingSession(backend);
        assertSame(backend, failure.getCause());
        assertEquals(backend.getMessage(), failure.getMessage());
    }

    /**
     * Qwen3.8-27B with a 22GB budget asked for 65,536 tokens: the session path named only the
     * allocation that failed, so nothing said a shorter context would have fitted.
     */
    @Test
    public void aBudgetThatStoppedTheSessionNamesTheLongestContextItHolds() {
        String line =
                InsufficientDeviceMemoryException.budgetLine(
                        new ContextFit(61_440, 262_144, 174_720, ContextFit.Limit.MEMORY_BUDGET),
                        65_536);
        assertTrue(line, line.contains("longest context this budget holds is 61440 tokens"));
        assertTrue(line, line.contains("asked for 65536"));
    }

    @Test
    public void noBudgetLineWhenTheBudgetDidNotStopIt() {
        assertEquals(
                "",
                InsufficientDeviceMemoryException.budgetLine(
                        new ContextFit(123_360, 262_144, 123_360, ContextFit.Limit.ADDRESSING),
                        131_072));
        assertEquals(
                "",
                InsufficientDeviceMemoryException.budgetLine(
                        new ContextFit(65_536, 262_144, 174_720, ContextFit.Limit.MEMORY_BUDGET),
                        32_768));
    }

    /** A plan that cannot be predicted leaves the finding intact and says so. */
    @Test
    public void aSessionWhosePlanCannotBePredictedStillReportsTheExhaustion() {
        TornadoOutOfMemoryException device =
                new TornadoOutOfMemoryException("Unable to allocate 1042944128 bytes of memory.");
        InsufficientDeviceMemoryException failure =
                InsufficientDeviceMemoryException.buildingSession(
                        device,
                        Path.of("no-such-model.gguf"),
                        ModelOptions.builder().contextLength(65_536).build());
        assertSame(device, failure.getCause());
        assertTrue(failure.getMessage(), failure.getMessage().startsWith("[GPUL-MEM-001]"));
        assertTrue(failure.getMessage(), failure.getMessage().contains("no memory plan available"));
        assertNull(failure.plan());
    }

    @Test
    public void heapExhaustionAndOtherFailuresAreNotTranslated() {
        // The callers translate only what this recognises, and rethrow the rest unchanged.
        assertFalse(
                DeviceMemoryExhaustedException.isDeviceExhaustion(
                        new OutOfMemoryError("Java heap space")));
        assertFalse(
                DeviceMemoryExhaustedException.isDeviceExhaustion(
                        new IllegalStateException("not memory")));
    }
}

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
package org.beehive.jitllm.inference.speculative;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertSame;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import org.junit.After;
import org.junit.Test;

public class SpeculativeConfigTest {

    @After
    public void clear() {
        System.clearProperty(SpeculativeConfig.TOKENS_PROPERTY);
        System.clearProperty(SpeculativeConfig.LOOKUP_MIN_PROPERTY);
        System.clearProperty(SpeculativeConfig.LOOKUP_MAX_PROPERTY);
    }

    @Test
    public void offUnlessAsked() {
        assertSame(SpeculativeConfig.OFF, SpeculativeConfig.fromSystemProperties());
        assertFalse(SpeculativeConfig.OFF.enabled());
    }

    @Test
    public void theLauncherPropertiesConfigureIt() {
        System.setProperty(SpeculativeConfig.TOKENS_PROPERTY, "3");
        SpeculativeConfig config = SpeculativeConfig.fromSystemProperties();
        assertTrue(config.enabled());
        assertEquals(3, config.tokens());
        assertEquals(4, config.verifyRows());
        assertEquals(2, config.lookupMin());
        assertEquals(4, config.lookupMax());
        System.setProperty(SpeculativeConfig.LOOKUP_MIN_PROPERTY, "1");
        System.setProperty(SpeculativeConfig.LOOKUP_MAX_PROPERTY, "6");
        config = SpeculativeConfig.fromSystemProperties();
        assertEquals(1, config.lookupMin());
        assertEquals(6, config.lookupMax());
    }

    @Test
    public void aPolicyCarriesIt() {
        assertSame(
                SpeculativeConfig.OFF,
                SpeculativeConfig.of(
                        org.beehive.jitllm.runtime.policy.ExecutionPolicy.builder().build()));
        SpeculativeConfig config =
                SpeculativeConfig.of(
                        org.beehive.jitllm.runtime.policy.ExecutionPolicy.builder()
                                .speculativeTokens(5)
                                .promptLookup(3, 3)
                                .build());
        assertEquals(new SpeculativeConfig(5, 3, 3), config);
    }

    @Test
    public void theVerifierBoundsTheTokens() {
        assertThrows(IllegalArgumentException.class, () -> new SpeculativeConfig(8, 2, 4));
        assertThrows(IllegalArgumentException.class, () -> new SpeculativeConfig(-1, 2, 4));
        assertThrows(IllegalArgumentException.class, () -> new SpeculativeConfig(3, 3, 2));
        assertEquals(8, new SpeculativeConfig(7, 1, 1).verifyRows());
    }

    @Test
    public void statsCountTokensPerPass() {
        SpeculativeStats stats = new SpeculativeStats(120, 84, 40, 30);
        assertEquals(0.70, stats.acceptanceRate(), 1e-9);
        assertEquals(70, stats.passes());
        assertEquals(154.0 / 70, stats.tokensPerPass(), 1e-9);
        assertEquals(0.0, SpeculativeStats.NONE.tokensPerPass(), 0.0);
    }
}

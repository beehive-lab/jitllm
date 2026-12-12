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
import static org.junit.Assert.assertNotEquals;
import static org.junit.Assert.assertSame;
import static org.junit.Assert.assertTrue;
import static org.junit.Assert.fail;

import java.util.OptionalInt;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy.Overrides;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy.PhaseStrategy;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy.SamplingResidency;
import org.junit.Test;

public class ExecutionPolicyTest {

    @Test
    public void structuralEqualityOverEveryField() {
        ExecutionPolicy base = ExecutionPolicy.builder().build();

        assertEquals(
                "two default policies are the same policy",
                base,
                ExecutionPolicy.builder().build());
        assertEquals(base.hashCode(), ExecutionPolicy.builder().build().hashCode());

        assertNotEquals(
                "phase strategy",
                base,
                ExecutionPolicy.builder().phaseStrategy(PhaseStrategy.PREFILL_DECODE).build());
        assertNotEquals(
                "prefill batch",
                ExecutionPolicy.builder()
                        .phaseStrategy(PhaseStrategy.PREFILL_DECODE)
                        .prefillBatchSize(4)
                        .build(),
                ExecutionPolicy.builder().phaseStrategy(PhaseStrategy.PREFILL_DECODE).build());
        assertNotEquals(
                "sampling residency",
                base,
                ExecutionPolicy.builder().samplingResidency(SamplingResidency.DEVICE).build());
        assertNotEquals(
                "split-KV partitions",
                base,
                ExecutionPolicy.builder().splitKvPartitions(8).build());
    }

    @Test
    public void anOverrideChangesOnlyTheFieldsItNames() {
        ExecutionPolicy model =
                ExecutionPolicy.builder()
                        .phaseStrategy(PhaseStrategy.PREFILL_DECODE)
                        .prefillBatchSize(8)
                        .samplingResidency(SamplingResidency.DEVICE)
                        .splitKvPartitions(4)
                        .build();

        ExecutionPolicy session =
                Overrides.builder()
                        .samplingResidency(SamplingResidency.HOST)
                        .build()
                        .applyTo(model);

        assertEquals(SamplingResidency.HOST, session.samplingResidency());
        assertEquals(
                "the phase strategy is the model's",
                PhaseStrategy.PREFILL_DECODE,
                session.phaseStrategy());
        assertEquals("so is the batch", 8, session.prefillBatchSize());
        assertEquals("and the partition count", OptionalInt.of(4), session.splitKvPartitions());
        assertNotEquals("and the session is not running the model's policy", model, session);
    }

    /** An empty override is not "a policy equal to the model's" — it is the model's, unchanged. */
    @Test
    public void anEmptyOverrideReturnsTheBaseItself() {
        ExecutionPolicy model =
                ExecutionPolicy.builder().samplingResidency(SamplingResidency.DEVICE).build();
        assertSame(model, Overrides.none().applyTo(model));
        assertTrue(Overrides.none().isEmpty());
    }

    /**
     * Switching to single-token drops the inherited batch rather than inheriting a contradiction.
     *
     * <p>Without this the override would build a policy that construction rejects, and the caller
     * would see a validation error for a field they never set.
     */
    @Test
    public void switchingToSingleTokenDropsTheInheritedPrefillBatch() {
        ExecutionPolicy model =
                ExecutionPolicy.builder()
                        .phaseStrategy(PhaseStrategy.PREFILL_DECODE)
                        .prefillBatchSize(8)
                        .build();

        ExecutionPolicy session =
                Overrides.builder()
                        .phaseStrategy(PhaseStrategy.SINGLE_TOKEN)
                        .build()
                        .applyTo(model);

        assertEquals(PhaseStrategy.SINGLE_TOKEN, session.phaseStrategy());
        assertEquals(1, session.prefillBatchSize());
    }

    @Test
    public void aPolicyThatCouldNotBeExecutedIsRejectedAtConstruction() {
        try {
            ExecutionPolicy.builder().prefillBatchSize(4).build(); // single-token by default
            fail("a single-token policy naming a prefill batch must be refused");
        } catch (IllegalArgumentException expected) {
            assertTrue(expected.getMessage(), expected.getMessage().contains("prefill batch"));
        }
        try {
            ExecutionPolicy.builder().prefillBatchSize(0).build();
            fail("a prefill batch below one must be refused");
        } catch (IllegalArgumentException expected) {
            assertTrue(expected.getMessage().contains("at least 1"));
        }
    }

    @Test
    public void theDefaultsMatchTodaysPropertyDerivedValues() {
        String[] properties = {
            "jitllm.withPrefillDecode",
            "jitllm.prefillBatchSize",
            "jitllm.deviceSample",
            "jitllm.attention.splitKv",
            "jitllm.attention.splitKv.count"
        };
        String[] saved = new String[properties.length];
        for (int i = 0; i < properties.length; i++) {
            saved[i] = System.getProperty(properties[i]);
            System.clearProperty(properties[i]);
        }
        try {
            ExecutionPolicy fromProperties = ExecutionPolicy.fromSystemProperties();
            assertEquals(
                    "with no properties set, the default is the plain single-token policy",
                    ExecutionPolicy.builder().build(),
                    fromProperties);

            System.setProperty("jitllm.withPrefillDecode", "true");
            System.setProperty("jitllm.prefillBatchSize", "8");
            System.setProperty("jitllm.deviceSample", "true");
            System.setProperty("jitllm.attention.splitKv", "true");
            System.setProperty("jitllm.attention.splitKv.count", "16");
            assertEquals(
                    ExecutionPolicy.builder()
                            .phaseStrategy(PhaseStrategy.PREFILL_DECODE)
                            .prefillBatchSize(8)
                            .samplingResidency(SamplingResidency.DEVICE)
                            .splitKvPartitions(16)
                            .build(),
                    ExecutionPolicy.fromSystemProperties());

            // And it is read per call, not folded: a second read sees the change. That is the
            // defect this whole task removes, so reproducing it in the resolver would be
            // self-defeating.
            System.setProperty("jitllm.deviceSample", "false");
            assertEquals(
                    SamplingResidency.HOST,
                    ExecutionPolicy.fromSystemProperties().samplingResidency());
        } finally {
            for (int i = 0; i < properties.length; i++) {
                if (saved[i] == null) {
                    System.clearProperty(properties[i]);
                } else {
                    System.setProperty(properties[i], saved[i]);
                }
            }
        }
    }

    /** The model default is resolved at load, and the session's override applies on top of it. */
    @Test
    public void modelOptionsCarryTheDefaultAndSessionOptionsCarryTheOverride() {
        ExecutionPolicy policy =
                ExecutionPolicy.builder().samplingResidency(SamplingResidency.DEVICE).build();

        assertEquals(
                policy, ModelOptions.builder().executionPolicy(policy).build().executionPolicy());
        assertEquals(
                "an unset policy resolves at build, never later",
                ExecutionPolicy.fromSystemProperties(),
                ModelOptions.builder().build().executionPolicy());

        Overrides overrides = Overrides.builder().splitKvPartitions(2).build();
        assertEquals(
                overrides,
                SessionOptions.builder().executionPolicy(overrides).build().executionPolicy());
        assertTrue(SessionOptions.defaults().executionPolicy().isEmpty());
    }

    /**
     * The hidden-state copy is part of a policy's identity, and adding it keeps every other
     * override.
     */
    @Test
    public void hiddenStateToHostIsAFieldAndWithKeepsTheRest() {
        ExecutionPolicy base = ExecutionPolicy.builder().build();
        assertNotEquals(
                "hidden state to host",
                base,
                ExecutionPolicy.builder().hiddenStateToHost(true).build());
        assertTrue(
                ExecutionPolicy.from(ExecutionPolicy.builder().hiddenStateToHost(true).build())
                        .build()
                        .hiddenStateToHost());

        Overrides overrides =
                Overrides.builder()
                        .phaseStrategy(PhaseStrategy.PREFILL_DECODE)
                        .prefillBatchSize(4)
                        .splitKvPartitions(2)
                        .build();
        ExecutionPolicy applied = overrides.withHiddenStateToHost(true).applyTo(base);
        assertTrue(applied.hiddenStateToHost());
        assertEquals(
                "every other field as the original override sets it",
                ExecutionPolicy.from(overrides.applyTo(base)).hiddenStateToHost(true).build(),
                applied);
        assertTrue(!Overrides.none().withHiddenStateToHost(true).isEmpty());
        assertTrue(!Overrides.none().applyTo(base).hiddenStateToHost());
    }

    /**
     * Speculation is a policy field the builder, {@code from} and the properties all carry, and
     * {@code ModelOptions.speculativeTokens} sets it on top of whatever policy the options resolve,
     * so a caller that only asks for speculation keeps the unchosen default (the device may still
     * replace it with batched prefill).
     */
    @Test
    public void speculationIsAFieldAndModelOptionsSetItOnTopOfTheDefault() {
        ExecutionPolicy base = ExecutionPolicy.builder().build();
        assertEquals(0, base.speculativeTokens());
        ExecutionPolicy speculative =
                ExecutionPolicy.builder().speculativeTokens(3).promptLookup(1, 5).build();
        assertNotEquals(base, speculative);
        assertEquals(speculative, ExecutionPolicy.from(speculative).build());
        assertEquals(3, speculative.speculativeTokens());
        assertEquals(1, speculative.promptLookupMin());
        assertEquals(5, speculative.promptLookupMax());
        assertThrows(() -> ExecutionPolicy.builder().speculativeTokens(8).build());
        assertThrows(() -> ExecutionPolicy.builder().promptLookup(3, 2).build());

        String saved = System.getProperty(ExecutionPolicy.SPECULATIVE_TOKENS_PROPERTY);
        System.setProperty(ExecutionPolicy.SPECULATIVE_TOKENS_PROPERTY, "4");
        try {
            assertEquals(4, ExecutionPolicy.fromSystemProperties().speculativeTokens());
        } finally {
            if (saved == null) {
                System.clearProperty(ExecutionPolicy.SPECULATIVE_TOKENS_PROPERTY);
            } else {
                System.setProperty(ExecutionPolicy.SPECULATIVE_TOKENS_PROPERTY, saved);
            }
        }

        ModelOptions options = ModelOptions.builder().speculativeTokens(2).build();
        assertEquals(2, options.executionPolicy().speculativeTokens());
        assertEquals(
                "every other field is the properties-derived default",
                ExecutionPolicy.from(ExecutionPolicy.fromSystemProperties())
                        .speculativeTokens(2)
                        .build(),
                options.executionPolicy());
        assertTrue(
                "asking for speculation alone leaves the device free to choose batching",
                options.usesDefaultExecutionPolicy());
        ExecutionPolicy chosen =
                ExecutionPolicy.builder().samplingResidency(SamplingResidency.DEVICE).build();
        assertEquals(
                ExecutionPolicy.from(chosen).speculativeTokens(5).build(),
                ModelOptions.builder()
                        .executionPolicy(chosen)
                        .speculativeTokens(5)
                        .build()
                        .executionPolicy());
        assertThrows(() -> ModelOptions.builder().speculativeTokens(8));
        assertThrows(() -> ModelOptions.builder().promptLookup(0, 4));
    }

    private static void assertThrows(Runnable runnable) {
        try {
            runnable.run();
            fail("expected an IllegalArgumentException");
        } catch (IllegalArgumentException expected) {
            // what the bound says
        }
    }
}

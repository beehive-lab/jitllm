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
package org.beehive.jitllm.golden;

import static org.junit.Assume.assumeTrue;

import java.nio.file.Path;
import java.util.List;
import org.beehive.jitllm.golden.GoldenFixture.Fixture;
import org.beehive.jitllm.model.Model;

/**
 * The GPU's FP16 key/value cache against its FP32 one, for every supported (family, weights, mode)
 * row with a fixture here: a prompt that crosses several 128-token prefill chunks, then a
 * multi-step decode that reads what prefill wrote.
 *
 * <p>The rows live in one small test class per family and weight type (the surefire fork is per
 * class, and TornadoVM keeps device memory resident across the plans of one JVM), and call {@link
 * #check}.
 *
 * <p>The FP32 and FP16 runs may take different attention kernels, so the bound covers the kernels'
 * accumulation order as well as the rounding of each cached value; the thresholds are set from
 * measurement with margin. A row whose FP16 run is identical to FP32 fails: that path never read
 * the FP16 cache.
 */
public final class GpuFp16KvPrecision {

    private GpuFp16KvPrecision() {}

    private static final int CONTEXT = 1024;
    private static final int PROMPT_TOKENS = 300;
    private static final int DECODE_STEPS = 24;
    private static final int CHUNK = 128;

    public enum Mode {
        SINGLE_TOKEN("single-token"),
        PREFILL_DECODE("prefill-decode"),
        BATCHED("batch-prefill-decode");

        /** What the plan's execution info must report for this mode. */
        final String planMode;

        Mode(String planMode) {
            this.planMode = planMode;
        }
    }

    public static void check(Fixture fixture, Mode mode) throws Exception {
        check(fixture, mode, 0.9999, 0.01);
    }

    /**
     * {@link #check(Fixture, Mode)} with the family's own bounds, for a model whose logits move
     * more than the cache's rounding under any small change (Qwen2-MoE: its CPU FP16 cache moves
     * them as much).
     */
    public static void check(Fixture fixture, Mode mode, double minCosine, double maxRelativeL2)
            throws Exception {
        Path file = GoldenFixture.locate(fixture);
        assumeTrue("environment absent: " + GoldenFixture.absentMessage(fixture), file != null);
        check(file, fixture.toString(), mode, minCosine, maxRelativeL2);
    }

    /**
     * A model without a pinned fixture, by file name under the fixture directory: the larger
     * models, which are here to show the result does not depend on size.
     */
    public static void check(String fileName, Mode mode) throws Exception {
        Path file = GoldenFixture.modelsRoot().resolve(fileName);
        assumeTrue("environment absent: " + file, java.nio.file.Files.isRegularFile(file));
        check(file, fileName, mode, 0.9999, 0.01);
    }

    /** A model its family's tests locate themselves, by path. */
    public static void check(Path file, Mode mode) throws Exception {
        check(file, mode, 0.9999, 0.01);
    }

    /** {@link #check(Path, Mode)} with the family's own bounds. */
    public static void check(Path file, Mode mode, double minCosine, double maxRelativeL2)
            throws Exception {
        assumeTrue("environment absent: " + file, java.nio.file.Files.isRegularFile(file));
        check(file, file.getFileName().toString(), mode, minCosine, maxRelativeL2);
    }

    // @formatter:off
    /**
     * The batched row of a family whose batched prefill runs on the Metal SIMD-group kernels only:
     * qwen2, deepseek-r1-distill-qwen, mistral, phi3, granite and llama Q4_0. Elsewhere the plan is
     * refused ({@code BatchPrefillSupport}) or keeps its FP16 refusal ({@code
     * Fp16KeyValueSupport}), which are those classes' tests, not this comparison.
     */
    // @formatter:on
    public static void checkBatchedOnMetal(Fixture fixture) throws Exception {
        checkBatchedOnMetal(fixture, 0.9999, 0.01);
    }

    /** {@link #checkBatchedOnMetal(Fixture)} with the family's own bounds. */
    public static void checkBatchedOnMetal(Fixture fixture, double minCosine, double maxRelativeL2)
            throws Exception {
        assumeTrue("batched FP16 prefill of this family runs on Metal only", metal());
        check(fixture, Mode.BATCHED, minCosine, maxRelativeL2);
    }

    /** {@link #checkBatchedOnMetal(Fixture)} for a model without a pinned fixture. */
    public static void checkBatchedOnMetal(String fileName) throws Exception {
        assumeTrue("batched FP16 prefill of this family runs on Metal only", metal());
        check(fileName, Mode.BATCHED);
    }

    private static boolean metal() {
        return TupleInfo.acceleratorPresent()
                && org.beehive.jitllm.backend.tornado.device.TornadoDevices.current()
                        .backend()
                        .equals(org.beehive.jitllm.runtime.backend.BackendId.METAL);
    }

    private static void check(
            Path file, String fixture, Mode mode, double minCosine, double maxRelativeL2)
            throws Exception {
        assumeTrue("no TornadoVM device", TupleInfo.acceleratorPresent());
        String[] keys = {"use.tornadovm", "jitllm.withPrefillDecode", "jitllm.prefillBatchSize"};
        String[] previous = new String[keys.length];
        for (int i = 0; i < keys.length; i++) {
            previous[i] = System.getProperty(keys[i]);
        }
        System.setProperty("use.tornadovm", "true");
        System.setProperty("jitllm.withPrefillDecode", Boolean.toString(mode != Mode.SINGLE_TOKEN));
        int width = mode == Mode.BATCHED ? CHUNK : 1;
        System.setProperty("jitllm.prefillBatchSize", Integer.toString(width));
        try {
            Model model = KvPrecisionHarness.load(file, CONTEXT, true);
            if (mode == Mode.BATCHED) {
                // A plan this device cannot build is refused by name at plan build; that refusal is
                // BatchPrefillSupportTest's subject, not this comparison's.
                var refused =
                        org.beehive.jitllm.backend.tornado.BatchPrefillSupport
                                .unsupportedOnCurrentDevice(model);
                refused.ifPresent(r -> System.out.println("[SKIP] " + fixture + " batched: " + r));
                assumeTrue("batched prefill not built here", refused.isEmpty());
            }
            List<Integer> prompt = KvPrecisionHarness.longPrompt(model, PROMPT_TOKENS);
            var comparison =
                    KvPrecisionHarness.compareFp16AgainstFp32(
                            model, true, width, prompt, DECODE_STEPS, mode.planMode);
            System.out.println(
                    "[kv-precision] gpu "
                            + fixture
                            + " "
                            + mode
                            + " promptTokens="
                            + prompt.size()
                            + " "
                            + comparison);
            comparison.assertWithin(fixture + " " + mode, minCosine, maxRelativeL2, 0.95);
        } finally {
            for (int i = 0; i < keys.length; i++) {
                if (previous[i] == null) {
                    System.clearProperty(keys[i]);
                } else {
                    System.setProperty(keys[i], previous[i]);
                }
            }
        }
    }
}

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
package org.beehive.jitllm.runtime.diagnostics;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.function.Function;
import org.beehive.jitllm.runtime.backend.ExecutionInfo;
import org.beehive.jitllm.runtime.policy.StorageOptions;
import org.beehive.jitllm.runtime.tensor.DataType;

/**
 * Finds the {@link PerformanceCliff}s a prepared plan and the running JVM fall into, and reports
 * each one once per process: as a logged warning (unless {@code
 * -Djitllm.performanceWarnings=false}) and as a {@code jitllm.PerformanceCliff} JFR event.
 *
 * <p>Detection is a pure function of {@link Facts}, so every rule is testable without a device.
 */
public final class PerformanceCliffs {

    public static final String PROPERTY = "jitllm.performanceWarnings";

    private static final Set<PerformanceCliff> REPORTED = ConcurrentHashMap.newKeySet();

    private PerformanceCliffs() {}

    /**
     * What the rules look at.
     *
     * @param gpu the plan runs on a device rather than the host path
     * @param backend {@link ExecutionInfo#backend()}, e.g. {@code CUDA}, {@code OpenCL}, {@code
     *     Metal}, {@code CPU}
     * @param prefillBatchSize {@link ExecutionInfo#prefillBatchSize()}
     * @param batchPrefillDeclined batched prefill was turned off explicitly ({@code
     *     --no-batch-prefill}, or {@code -Djitllm.withPrefillDecode=false}); a single-token prefill
     *     the device default chose, because the family does not build a batched one or because it
     *     was predicted not to fit, is not a cliff the caller can remove
     * @param cudaGraphs {@link ExecutionInfo#cudaGraphs()}
     * @param kvCache {@link ExecutionInfo#kvCache()}
     * @param fp32KvRequested the FP32 key/value cache was asked for explicitly, by property or by
     *     the model's {@link StorageOptions}
     * @param jitDisabled the JVM's effective flags leave it without its optimising compiler
     * @param vectorApi {@code jdk.incubator.vector} is in the boot layer
     * @param nativeImage running as a GraalVM native image
     */
    public record Facts(
            boolean gpu,
            String backend,
            int prefillBatchSize,
            boolean batchPrefillDeclined,
            boolean cudaGraphs,
            String kvCache,
            boolean fp32KvRequested,
            boolean jitDisabled,
            boolean vectorApi,
            boolean nativeImage) {}

    public static List<PerformanceCliff> detect(Facts f) {
        List<PerformanceCliff> out = new ArrayList<>();
        if (f.jitDisabled()) {
            out.add(PerformanceCliff.JIT_DISABLED);
        }
        String backend = f.backend() == null ? "" : f.backend().toUpperCase(Locale.ROOT);
        boolean cuda = backend.contains("CUDA") || backend.contains("PTX");
        boolean metal = backend.contains("METAL");
        if (!f.gpu()) {
            if (f.nativeImage()) {
                out.add(PerformanceCliff.NATIVE_IMAGE_CPU);
            } else if (!f.vectorApi()) {
                out.add(PerformanceCliff.VECTOR_API_MISSING);
            }
            return out;
        }
        if (f.batchPrefillDeclined() && f.prefillBatchSize() <= 1) {
            out.add(PerformanceCliff.BATCH_PREFILL_OFF);
        }
        if (cuda && !f.cudaGraphs()) {
            out.add(PerformanceCliff.CUDA_GRAPHS_OFF);
        }
        if (f.fp32KvRequested() && f.kvCache() != null && f.kvCache().contains("FP32")) {
            out.add(PerformanceCliff.FP32_KV_FORCED);
        }
        if (metal && f.nativeImage()) {
            out.add(PerformanceCliff.NATIVE_IMAGE_METAL);
        }
        return out;
    }

    /** The facts for {@code info}, run with {@code storage}, in this process. */
    public static Facts factsOf(ExecutionInfo info, boolean gpu, StorageOptions storage) {
        boolean fp32Requested =
                Boolean.getBoolean(StorageOptions.FP32_PROPERTY)
                        || storage != null && storage.keyValueRepresentation() == DataType.F32;
        return new Facts(
                gpu,
                info.backend(),
                info.prefillBatchSize(),
                "false".equalsIgnoreCase(System.getProperty(PREFILL_DECODE_PROPERTY)),
                info.cudaGraphs(),
                info.kvCache(),
                fp32Requested,
                jitDisabled(PerformanceCliffs::vmOption),
                ModuleLayer.boot().findModule("jdk.incubator.vector").isPresent(),
                System.getProperty("org.graalvm.nativeimage.imagecode") != null);
    }

    /** The property {@code --no-batch-prefill} sets to {@code false}. */
    static final String PREFILL_DECODE_PROPERTY = "jitllm.withPrefillDecode";

    /**
     * Whether the effective VM flags leave the JVM without its optimising compiler: {@code -Xint}
     * and {@code -XX:-UseCompiler} turn {@code UseCompiler} off, and a tiered VM stopped below
     * level 4 never reaches C2. {@code TieredStopAtLevel} means nothing without tiered compilation.
     * Effective values, not the command line, so a later override or an ignored option counts as
     * what the VM actually runs.
     *
     * @param flag a VM flag's effective value, or {@code null} where flags cannot be read (a native
     *     image, a VM without the HotSpot diagnostic bean)
     */
    static boolean jitDisabled(Function<String, String> flag) {
        String useCompiler = flag.apply("UseCompiler");
        if (useCompiler == null) {
            return false;
        }
        if (!Boolean.parseBoolean(useCompiler)) {
            return true;
        }
        if (!Boolean.parseBoolean(flag.apply("TieredCompilation"))) {
            return false;
        }
        String stop = flag.apply("TieredStopAtLevel");
        try {
            return stop != null && Integer.parseInt(stop) < 4;
        } catch (NumberFormatException unknown) {
            return false;
        }
    }

    private static String vmOption(String name) {
        try {
            return java.lang.management.ManagementFactory.getPlatformMXBean(
                            com.sun.management.HotSpotDiagnosticMXBean.class)
                    .getVMOption(name)
                    .getValue();
        } catch (RuntimeException | LinkageError unavailable) {
            return null; // native images, VMs without the HotSpot diagnostic bean
        }
    }

    private static final System.Logger LOG = System.getLogger(PerformanceCliffs.class.getName());

    /**
     * Reports each cliff in {@code found} that this process has not reported yet: as a warning on
     * this class's {@link System.Logger}, which goes wherever the application sends its logging
     * (stderr by default), and as a JFR event.
     */
    public static void report(List<PerformanceCliff> found) {
        report(found, message -> LOG.log(System.Logger.Level.WARNING, message));
    }

    static void report(List<PerformanceCliff> found, java.util.function.Consumer<String> warn) {
        boolean print = !"false".equalsIgnoreCase(System.getProperty(PROPERTY));
        for (PerformanceCliff cliff : found) {
            if (!REPORTED.add(cliff)) {
                continue;
            }
            JitllmEvents.performanceCliff(cliff);
            if (print && warn != null) {
                warn.accept(cliff.message());
            }
        }
    }

    /** Forgets what was reported; for tests. */
    static void resetForTests() {
        REPORTED.clear();
    }
}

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
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import org.beehive.jitllm.runtime.backend.ExecutionInfo;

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
     * @param cudaGraphs {@link ExecutionInfo#cudaGraphs()}
     * @param kvCache {@link ExecutionInfo#kvCache()}
     * @param fp32KvRequested the FP32 key/value cache was asked for explicitly
     * @param jvmArguments the JVM's input arguments
     * @param vectorApi {@code jdk.incubator.vector} is in the boot layer
     * @param nativeImage running as a GraalVM native image
     */
    public record Facts(
            boolean gpu,
            String backend,
            int prefillBatchSize,
            boolean cudaGraphs,
            String kvCache,
            boolean fp32KvRequested,
            List<String> jvmArguments,
            boolean vectorApi,
            boolean nativeImage) {}

    public static List<PerformanceCliff> detect(Facts f) {
        List<PerformanceCliff> out = new ArrayList<>();
        for (String arg : f.jvmArguments()) {
            if (arg.equals("-Xint")
                    || arg.startsWith("-XX:TieredStopAtLevel=") && !arg.endsWith("=4")
                    || arg.equals("-XX:-UseCompiler")) {
                out.add(PerformanceCliff.JIT_DISABLED);
                break;
            }
        }
        String backend = f.backend() == null ? "" : f.backend();
        boolean cuda =
                backend.toUpperCase(java.util.Locale.ROOT).contains("CUDA")
                        || backend.toUpperCase(java.util.Locale.ROOT).contains("PTX");
        boolean metal = backend.toUpperCase(java.util.Locale.ROOT).contains("METAL");
        if (!f.gpu()) {
            if (f.nativeImage()) {
                out.add(PerformanceCliff.NATIVE_IMAGE_CPU);
            } else if (!f.vectorApi()) {
                out.add(PerformanceCliff.VECTOR_API_MISSING);
            }
            return out;
        }
        if (f.prefillBatchSize() <= 1) {
            out.add(PerformanceCliff.BATCH_PREFILL_OFF);
        }
        if (cuda && !f.cudaGraphs()) {
            out.add(PerformanceCliff.CUDA_GRAPHS_OFF);
        }
        if (cuda && f.fp32KvRequested() && f.kvCache() != null && f.kvCache().contains("FP32")) {
            out.add(PerformanceCliff.FP32_KV_FORCED);
        }
        if (metal && f.nativeImage()) {
            out.add(PerformanceCliff.NATIVE_IMAGE_METAL);
        }
        return out;
    }

    /** The facts for {@code info} in this process. */
    public static Facts factsOf(ExecutionInfo info, boolean gpu) {
        List<String> args;
        try {
            args = java.lang.management.ManagementFactory.getRuntimeMXBean().getInputArguments();
        } catch (RuntimeException | LinkageError unavailable) {
            args = List.of(); // native images without the management service
        }
        return new Facts(
                gpu,
                info.backend(),
                info.prefillBatchSize(),
                info.cudaGraphs(),
                info.kvCache(),
                Boolean.getBoolean(org.beehive.jitllm.runtime.policy.StorageOptions.FP32_PROPERTY),
                args,
                ModuleLayer.boot().findModule("jdk.incubator.vector").isPresent(),
                System.getProperty("org.graalvm.nativeimage.imagecode") != null);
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

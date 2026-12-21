///usr/bin/env jbang "$0" "$@" ; exit $?
//JAVA 22+
//DEPS io.github.beehive-lab:jitllm:3.3.0-jdk22plus
//DEPS io.github.beehive-lab:tornado-runtime:8.3.1-jdk22plus
//DEPS io.github.beehive-lab:tornado-drivers-cuda:8.3.1-jdk22plus
//DEPS io.github.beehive-lab:tornado-drivers-opencl:8.3.1-jdk22plus
//DEPS io.github.beehive-lab:tornado-drivers-metal:8.3.1-jdk22plus
//DEPS io.github.beehive-lab:tornado-cublas:8.3.1-jdk22plus
//DEPS io.github.beehive-lab:tornado-cudnn:8.3.1-jdk22plus
//DEPS io.github.beehive-lab:tornado-mlx:8.3.1-jdk22plus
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

// TornadoVM comes from Maven Central like jitllm: its runtime and the CUDA, OpenCL and Metal
// drivers reach each vendor's driver through the foreign-function API, so no TornadoVM SDK is
// needed. A driver whose vendor library is absent finds no devices. The cuBLAS, cuDNN and MLX
// bindings are used where those libraries are installed; otherwise jitllm keeps its own kernels.
//JAVA_OPTIONS --enable-native-access=ALL-UNNAMED

// The `jitllm` launcher's JVM settings.
//JAVA_OPTIONS --add-modules jdk.incubator.vector
//JAVA_OPTIONS -Dtornado.tvm.maxbytecodesize=65536
//JAVA_OPTIONS -Duse.tornadovm=true
//JAVA_OPTIONS -Dtornado.enable.fastMathOptimizations=true
//JAVA_OPTIONS -Dtornado.enable.mathOptimizations=false
//JAVA_OPTIONS -Dtornado.enable.nativeFunctions=true
//JAVA_OPTIONS -Dtornado.loop.interchange=true
//JAVA_OPTIONS -Dtornado.device.memory=14GB
//JAVA_OPTIONS -Dtornado.eventpool.maxwaitevents=32000
//JAVA_OPTIONS -Xmx20g

// Same package as JitllmApp, whose main is package-private.
package org.beehive.jitllm;

import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.SymbolLookup;
import java.nio.file.DirectoryStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * JBang entry point for jitllm.
 *
 * <pre>
 *   jbang jitllm@beehive-lab -m model.gguf -p "Tell me a joke"
 *   jbang app install jitllm@beehive-lab &amp;&amp; jitllm -m model.gguf -p "Hello!"
 *   jbang jitllm@beehive-lab --opencl -m model.gguf -p "Hello!"     # another backend
 * </pre>
 *
 * Needs JDK 22 or newer and a GPU driver (CUDA, OpenCL or Metal); no TornadoVM SDK.
 */
public class JitllmCli {
    public static void main(String[] args) throws Exception {
        // Launcher flags that are not JitllmApp options: turn them into their properties.
        List<String> rest = new ArrayList<>();
        String backend = defaultBackend(System.getenv());
        for (String arg : args) {
            switch (arg) {
                case "--fp32-kv-cache" -> System.setProperty("jitllm.kvcache.fp32", "true");
                case "--cuda", "--opencl", "--metal" -> backend = arg.substring(2);
                default -> rest.add(arg);
            }
        }
        // All three drivers are on the class path, and TornadoVM ranks OpenCL first by default.
        // Rank the chosen backend first, then CUDA, OpenCL, Metal. TornadoVM runs on the backend
        // ranked first and does not fall back from it: ranking CUDA first on a machine without
        // libcuda fails at the first kernel launch. Hence the default from defaultBackend.
        List<String> order = new ArrayList<>(List.of("cuda", "opencl", "metal"));
        order.remove(backend);
        order.addFirst(backend);
        for (int i = 0; i < order.size(); i++) {
            String property = "tornado." + order.get(i) + ".priority";
            if (System.getProperty(property) == null) {
                System.setProperty(property, String.valueOf(order.size() - i));
            }
        }
        if (System.getProperty("tornado.opencl.compiler.flags") == null) {
            System.setProperty("tornado.opencl.compiler.flags",
                    "-cl-denorms-are-zero -cl-no-signed-zeros -cl-finite-math-only");
        }
        boolean metal = backend.equals("metal");
        // MLX prefill on Metal: dispatch its library tasks asynchronously, as the `jitllm` launcher
        // does (safe from the TornadoVM release after 7.3.1; the version above is 8.1.0).
        if (System.getProperty("tornado.mlx.async") == null && metal) {
            System.setProperty("tornado.mlx.async", "true");
        }
        // Sampling defaults belong to run/chat. In particular, serve rejects --temperature.
        if (JitllmApp.entryPoint(rest.toArray(String[]::new)) == JitllmApp.EntryPoint.RUN) {
            defaultArg(rest, "--temperature", "0.1", "--temp", "-temp");
            defaultArg(rest, "--top-p", "0.95");
            defaultArg(rest, "--stream", "true");
        }
        JitllmApp.main(rest.toArray(String[]::new));
    }

    private static void defaultArg(List<String> args, String name, String value, String... aliases) {
        for (String arg : args) {
            String option = arg.split("=", 2)[0];
            if (option.equals(name) || List.of(aliases).contains(option)) {
                return;
            }
        }
        args.add(name);
        args.add(value);
    }

    /**
     * The backend to rank first when no --cuda/--opencl/--metal is given, by the `jitllm`
     * launcher's rule: Metal on Apple silicon; CUDA where its driver library and NVRTC can both
     * be found; OpenCL otherwise.
     */
    static String defaultBackend(Map<String, String> env) {
        if (isAppleSilicon()) {
            return "metal";
        }
        return cudaAvailable(env) ? "cuda" : "opencl";
    }

    /**
     * Whether TornadoVM's CUDA driver can run here: it needs the driver library (libcuda,
     * nvcuda.dll) and NVRTC, which compiles its kernels. NVRTC comes with the CUDA toolkit, not
     * the driver, so a machine can have libcuda and still be unable to run the CUDA backend.
     */
    static boolean cudaAvailable(Map<String, String> env) {
        boolean windows = System.getProperty("os.name", "").toLowerCase().contains("win");
        return loads(windows ? List.of("nvcuda.dll") : List.of("libcuda.so.1", "libcuda.so"))
                && nvrtcPresent(env, windows);
    }

    // Where the `jitllm` launcher looks for NVRTC (nvrtc_present): the system library path, then
    // these roots and subdirectories.
    private static final List<String> NVRTC_ROOT_VARIABLES = List.of("CUDA_PATH", "CUDA_HOME", "CUDA_ROOT");
    private static final List<String> NVRTC_SUBDIRECTORIES = List.of("lib64", "lib", "lib/x64", "bin",
            "bin/x64", "lib/x86_64-linux-gnu", "lib/aarch64-linux-gnu");

    private static boolean nvrtcPresent(Map<String, String> env, boolean windows) {
        // The unversioned name exists only with the toolkit's development files; the system
        // loader finds versioned ones too.
        if (!windows && loads(List.of("libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so.11"))) {
            return true;
        }
        List<Path> roots = new ArrayList<>();
        for (String variable : NVRTC_ROOT_VARIABLES) {
            String value = env.get(variable);
            if (value != null && !value.isEmpty()) {
                roots.add(Path.of(value));
            }
        }
        roots.add(Path.of("/usr/local/cuda"));
        roots.addAll(children(Path.of("/usr/local"), "cuda-*"));
        roots.add(Path.of("/usr"));
        String programFiles = env.get("ProgramFiles");
        if (programFiles != null && !programFiles.isEmpty()) {
            roots.addAll(children(Path.of(programFiles, "NVIDIA GPU Computing Toolkit", "CUDA"), "v*"));
        }
        for (Path root : roots) {
            for (String sub : NVRTC_SUBDIRECTORIES) {
                Path dir = root.resolve(sub);
                if (!children(dir, "libnvrtc.so*").isEmpty() || !children(dir, "nvrtc64_*.dll").isEmpty()) {
                    return true;
                }
            }
        }
        // Also the CUDA toolkit's targets/<arch>/lib layout.
        for (Path root : roots) {
            for (Path target : children(root.resolve("targets"), "*")) {
                if (!children(target.resolve("lib"), "libnvrtc.so*").isEmpty()) {
                    return true;
                }
            }
        }
        return false;
    }

    /** Whether the system loader can load any of these libraries. */
    private static boolean loads(List<String> names) {
        for (String name : names) {
            try {
                SymbolLookup.libraryLookup(name, Arena.global());
                return true;
            } catch (IllegalArgumentException notFound) {
                // try the next name
            }
        }
        return false;
    }

    private static List<Path> children(Path dir, String glob) {
        List<Path> found = new ArrayList<>();
        if (Files.isDirectory(dir)) {
            try (DirectoryStream<Path> entries = Files.newDirectoryStream(dir, glob)) {
                entries.forEach(found::add);
            } catch (IOException | SecurityException ignored) {
                // unreadable: nothing found there
            }
        }
        found.sort(null);
        return found;
    }

    /** macOS on an arm64 processor, where Metal is the GPU backend. */
    private static boolean isAppleSilicon() {
        String os = System.getProperty("os.name", "").toLowerCase();
        String arch = System.getProperty("os.arch", "");
        return os.contains("mac") && (arch.equals("aarch64") || arch.equals("arm64"));
    }
}

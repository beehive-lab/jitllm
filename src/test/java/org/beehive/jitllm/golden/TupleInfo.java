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

import uk.ac.manchester.tornado.api.TornadoDeviceMap;
import uk.ac.manchester.tornado.api.common.TornadoDevice;

/**
 * The pinned tuple a golden is valid on: device, driver, TornadoVM version, backend and the build
 * flags that change numerics. Recorded into every golden's metadata and re-read when comparing, so
 * a run on a different machine downgrades instead of producing a false failure.
 */
public final class TupleInfo {

    private TupleInfo() {}

    /**
     * Whether this JVM was started with TornadoVM on the module path, as -Paccel-tests does from a
     * TornadoVM argument file (target/tornadovm's, or an SDK's tornado-argfile): every such file
     * sets the runtime implementation TornadoVM loads. GPU cases need it; TORNADOVM_HOME is no
     * longer a sign of it, since TornadoVM now comes from Maven Central by default.
     */
    public static boolean tornadoVmStarted() {
        return System.getProperty("tornado.load.runtime.implementation") != null
                && ModuleLayer.boot().findModule("tornado.runtime").isPresent();
    }

    /**
     * The version of the TornadoVM this JVM runs. {@code Package.getImplementationVersion()} is
     * null when TornadoVM is loaded from the module path. An SDK's authoritative source is {@code
     * $TORNADOVM_HOME/etc/tornado.release}, which is what {@code tornado --version} reads; it is
     * used when the loaded tornado.runtime module comes from that SDK. Otherwise (TornadoVM from
     * Maven Central) it is the module's version without its JDK-line suffix, {@code
     * 8.2.0-jdk22plus} recorded as {@code 8.2.0}, the form an SDK's release file uses, so the same
     * release compares equal whichever way it was installed.
     */
    public static String tornadoVmVersion() {
        String home = System.getenv("TORNADOVM_HOME");
        java.util.Optional<Module> runtime = ModuleLayer.boot().findModule("tornado.runtime");
        if (runtime.isPresent() && !loadedFrom(runtime.get(), home)) {
            java.util.Optional<String> version =
                    runtime.get().getDescriptor().rawVersion().filter(v -> !v.isBlank());
            if (version.isPresent()) {
                return version.get().replaceFirst("-jdk(21|22plus)(?=$|-)", "");
            }
        }
        if (home != null && !home.isBlank()) {
            java.nio.file.Path release = java.nio.file.Paths.get(home, "etc", "tornado.release");
            if (java.nio.file.Files.isRegularFile(release)) {
                try {
                    for (String line : java.nio.file.Files.readAllLines(release)) {
                        if (line.startsWith("version=")) {
                            return line.substring("version=".length()).trim();
                        }
                    }
                } catch (java.io.IOException ignored) {
                    // fall through to the package/property fallbacks
                }
            }
        }
        Package p = TornadoDeviceMap.class.getPackage();
        String v = p == null ? null : p.getImplementationVersion();
        if (v != null && !v.isBlank()) {
            return v;
        }
        return System.getProperty("tornado.version", "unknown");
    }

    /** Whether module was loaded from a jar under the SDK at home (symlinks resolved). */
    private static boolean loadedFrom(Module module, String home) {
        if (home == null || home.isBlank() || module.getLayer() == null) {
            return false;
        }
        return module.getLayer()
                .configuration()
                .findModule(module.getName())
                .flatMap(resolved -> resolved.reference().location())
                .map(
                        location -> {
                            try {
                                java.nio.file.Path jar =
                                        java.nio.file.Path.of(location).toRealPath();
                                return jar.startsWith(java.nio.file.Path.of(home).toRealPath());
                            } catch (java.io.IOException | RuntimeException e) {
                                return false;
                            }
                        })
                .orElse(false);
    }

    public static TornadoDevice defaultDevice() {
        try {
            TornadoDeviceMap map = new TornadoDeviceMap();
            if (map.getNumBackends() == 0) {
                return null;
            }
            return map.getAllBackends().get(0).getDevice(0);
        } catch (RuntimeException | Error e) {
            return null;
        }
    }

    /**
     * The physical GPU name. {@code TornadoDevice.getDeviceName()} returns the Tornado device id
     * ("cuda-0-0"), which is identical on different hardware and so useless for pinning a tuple.
     */
    public static String deviceName() {
        TornadoDevice d = defaultDevice();
        return d == null ? "" : d.getPhysicalDevice().getDeviceName();
    }

    public static String backend() {
        TornadoDevice d = defaultDevice();
        return d == null ? "" : d.getTornadoVMBackend().name();
    }

    /**
     * There is no driver-version accessor on {@code TornadoDevice}, so the platform name plus the
     * device's OpenCL C version stand in as the driver half of the tuple.
     */
    public static String driver() {
        TornadoDevice d = defaultDevice();
        return d == null ? "" : d.getPlatformName() + " / " + d.getDeviceOpenCLCVersion();
    }

    /** True when a TornadoVM device is actually usable in this JVM. */
    public static boolean acceleratorPresent() {
        return defaultDevice() != null;
    }
}

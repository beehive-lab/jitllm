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
package org.beehive.jitllm.backend.tornado.layers;

import org.beehive.jitllm.backend.tornado.device.TornadoDevices;
import org.beehive.jitllm.backend.tornado.kernels.FragmentGemmKernels;
import org.beehive.jitllm.runtime.backend.BackendId;
import uk.ac.manchester.tornado.api.runtime.TornadoRuntimeProvider;
import uk.ac.manchester.tornado.api.types.matrix.MatrixFragmentCaps;

// @formatter:off
/**
 * Whether the batched-prefill GEMMs run on matrix fragments ({@link FragmentGemmKernels}) rather
 * than on the {@code mma} kernels.
 *
 * <p>On HIP, where the device's fragments run on its matrix units in groups of 32 lanes (RDNA),
 * unless {@code -Djitllm.prefill.fragments=false}. A Q8_0 weight is then decoded into plain rows,
 * not the {@code mma} kernels' tile order.
 */
// @formatter:on
public final class PrefillFragments {

    private static final boolean ENABLED = decide();

    private PrefillFragments() {}

    /** Whether the prefill GEMMs of this process run on fragments. */
    public static boolean enabled() {
        return ENABLED;
    }

    private static boolean decide() {
        if ("false".equalsIgnoreCase(System.getProperty("jitllm.prefill.fragments"))) {
            return false;
        }
        try {
            if (!BackendId.of("hip").equals(TornadoDevices.target().backend())) {
                return false;
            }
            MatrixFragmentCaps caps =
                    TornadoRuntimeProvider.getTornadoRuntime()
                            .getBackend(0)
                            .getDefaultDevice()
                            .getMatrixFragmentCaps();
            return caps.matrixUnits() && caps.groupSize() == 32;
        } catch (RuntimeException | LinkageError e) {
            return false;
        }
    }
}

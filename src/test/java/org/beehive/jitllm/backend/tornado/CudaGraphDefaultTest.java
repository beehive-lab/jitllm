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
package org.beehive.jitllm.backend.tornado;

import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import org.junit.Test;

/**
 * Graph replay: on by default on CUDA, off when declined, opt-in on HIP, never on another backend.
 */
public class CudaGraphDefaultTest {

    @Test
    public void onByDefaultOnCuda() {
        assertTrue(CudaGraphDefault.enabled(null, true));
        assertTrue(CudaGraphDefault.enabled("true", true));
    }

    @Test
    public void offWhenDeclined() {
        assertFalse(CudaGraphDefault.enabled("false", true));
    }

    @Test
    public void neverOnWithoutCuda() {
        assertFalse(CudaGraphDefault.enabled(null, false));
        assertFalse(CudaGraphDefault.enabled("true", false));
    }

    @Test
    public void onByDefaultOnRdna4() {
        assertTrue(CudaGraphDefault.enabledOnHip(null, true));
        assertFalse(CudaGraphDefault.enabledOnHip("false", true));
        assertTrue(CudaGraphDefault.enabledOnHip("true", true));
    }

    @Test
    public void optInOnOtherAmdGpus() {
        assertFalse(CudaGraphDefault.enabledOnHip(null, false));
        assertFalse(CudaGraphDefault.enabledOnHip("false", false));
        assertTrue(CudaGraphDefault.enabledOnHip("true", false));
    }
}

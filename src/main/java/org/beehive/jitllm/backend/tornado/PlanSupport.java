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

import java.util.ArrayList;
import java.util.List;
import java.util.Optional;
import org.beehive.jitllm.backend.tornado.device.TornadoDevices;
import org.beehive.jitllm.backend.tornado.plan.ExecutionMode;
import org.beehive.jitllm.backend.tornado.plan.TornadoPlanRegistry;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.runtime.backend.BackendId;
import org.beehive.jitllm.runtime.backend.DeviceSplit;
import org.beehive.jitllm.runtime.diagnostics.DiagnosticCode;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.beehive.jitllm.runtime.policy.StorageOptions;
import org.beehive.jitllm.runtime.tensor.DataType;
import uk.ac.manchester.tornado.api.common.TornadoDevice;

/**
 * Where a family's plan cannot run at all, whatever the key/value cache precision: on a device its
 * kernels are not written for, or split across devices in a mode a split has no plan for or that
 * the family's stages cannot build.
 *
 * <p>Asked before the cache and batched-prefill checks, which assume the plan can run, and before
 * any device buffer exists. Each family's plan provider names its own devices and splits ({@code
 * TornadoPlanProvider.deviceUnsupported}, {@code splitUnsupported}); this class names no family.
 */
public final class PlanSupport {

    private PlanSupport() {}

    /**
     * Why {@code architecture}'s plan for {@code weights} cannot run under {@code policy} on {@code
     * devices} — one device, or each stage's of a split — or empty when it can.
     */
    public static Optional<String> unsupported(
            String architecture,
            DataType weights,
            ExecutionPolicy policy,
            List<BackendId> devices,
            boolean split) {
        if (split) {
            Optional<String> mode = splitUnsupported(policy);
            if (mode.isPresent()) {
                return mode;
            }
        }
        for (BackendId backend : devices) {
            Optional<String> device = deviceUnsupported(architecture, backend);
            if (device.isPresent()) {
                return device;
            }
        }
        if (split) {
            return TornadoPlanRegistry.provider(architecture)
                    .flatMap(p -> p.splitUnsupported(weights, policy, devices.size()));
        }
        return Optional.empty();
    }

    /** Why a model split across devices cannot run {@code policy}, if it cannot. */
    static Optional<String> splitUnsupported(ExecutionPolicy policy) {
        return ExecutionMode.of(policy) == ExecutionMode.PREFILL_DECODE
                ? Optional.of(
                        "a model split across devices (--devices) runs single-token or with"
                                + " batched prefill (--batch-prefill-size N, N > 1), not"
                                + " sequential prefill/decode; choose one of them or drop"
                                + " --devices")
                : Optional.empty();
    }

    /** Why {@code architecture}'s plans cannot run on a {@code backend} device, if they cannot. */
    static Optional<String> deviceUnsupported(String architecture, BackendId backend) {
        if (BackendId.CPU.equals(backend)) {
            return Optional.empty();
        }
        return TornadoPlanRegistry.provider(architecture)
                .flatMap(provider -> provider.deviceUnsupported(backend))
                .map(reason -> "on " + backend + ", " + reason);
    }

    /**
     * Refuses a plan {@code model} cannot run under {@code policy}: on the device it would build
     * for, on each stage's device of a split, or in a mode a split cannot run.
     *
     * @throws UnsupportedOperationException naming the model and the reason
     */
    // @formatter:off
    /**
     * Refuses a configuration that any plan check refuses, before any device buffer exists. The one
     * list of checks every entry point runs, in this order:
     *
     * <ol>
     *   <li>the family's device and split support;
     *   <li>the FP16 key/value cache, which checks batched prefill first itself;
     *   <li>native libraries;
     *   <li>batched prefill;
     *   <li>the provider's weight type and execution mode.
     * </ol>
     *
     * @throws UnsupportedOperationException or, from the FP16 cache check, {@link
     *     IllegalArgumentException}, naming the reason
     */
    // @formatter:on
    public static void require(
            Model model, ExecutionPolicy policy, StorageOptions storage, boolean gpu) {
        requireDevices(model, policy, gpu);
        Fp16KeyValueSupport.require(model, policy, storage, gpu);
        NativeLibrarySupport.require(model, policy, gpu);
        BatchPrefillSupport.require(model, policy, gpu);
        if (gpu) {
            TornadoPlanRegistry.unsupported(
                            model, model.weights().dataType(), ExecutionMode.of(policy))
                    .ifPresent(
                            reason -> {
                                throw new UnsupportedOperationException(reason);
                            });
        }
    }

    private static void requireDevices(Model model, ExecutionPolicy policy, boolean gpu) {
        if (!gpu) {
            return;
        }
        Optional<DeviceSplit> split = DeviceSplit.fromSystemProperties();
        List<BackendId> devices = new ArrayList<>();
        if (split.isPresent()) {
            for (TornadoDevice device : TornadoVMMasterPlanPipeline.stageDevices(split.get())) {
                devices.add(TornadoDevices.of(device).backend());
            }
        } else {
            devices.add(TornadoDevices.target().backend());
        }
        String architecture = model.architectureId().toString();
        if (split.isPresent() && split.get().mode() == DeviceSplit.Mode.TENSOR) {
            throw new UnsupportedOperationException(
                    refusal(architecture, model, "--split-mode tensor has no plan yet"));
        }
        unsupported(architecture, model.weights().dataType(), policy, devices, split.isPresent())
                .ifPresent(
                        reason -> {
                            throw new UnsupportedOperationException(
                                    refusal(architecture, model, reason));
                        });
    }

    static String refusal(String architecture, Model model, String reason) {
        return DiagnosticCode.COMBINATION_UNSUPPORTED.message(
                architecture + " / " + model.weights().dataType() + " cannot run: " + reason);
    }
}

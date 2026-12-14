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

import java.io.IOException;
import java.nio.file.Path;
import java.util.Objects;
import org.beehive.jitllm.backend.tornado.DeviceDefaultPolicy;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.model.loader.ModelLoader;
import org.beehive.jitllm.runtime.backend.BackendId;
import org.beehive.jitllm.runtime.backend.Device;
import org.beehive.jitllm.runtime.backend.DeviceResolver;
import org.beehive.jitllm.runtime.backend.DeviceResolvers;
import org.beehive.jitllm.runtime.diagnostics.DiagnosticCode;
import org.beehive.jitllm.runtime.memory.ContextFit;
import org.beehive.jitllm.runtime.memory.MemoryPlan;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;

/**
 * Where a caller starts: load a model file, get a {@link LocalModel}.
 *
 * <p>Thread-safe; it holds no state.
 *
 * <pre>{@code
 * try (LocalModel model = LocalModels.load(Path.of("Llama-3.2-1B-Instruct-Q8_0.gguf"))) {
 *     TextGenerationModel generator = (TextGenerationModel) model;
 *     try (GenerationSession session = generator.newSession()) {
 *         System.out.println(session.generate(GenerationRequest.of("Why is the sky blue?")).text());
 *     }
 * }
 * }</pre>
 *
 * <p>No backend or device argument in v1 — see {@link ModelOptions}.
 */
public final class LocalModels {

    private LocalModels() {}

    /** Loads with the model file's own settings. */
    public static LocalModel load(Path modelFile) throws IOException {
        return load(modelFile, ModelOptions.defaults());
    }

    /**
     * Loads with the given options.
     *
     * @throws IOException if the file cannot be read or is not a model this build understands
     */
    public static LocalModel load(Path modelFile, ModelOptions options) throws IOException {
        Objects.requireNonNull(modelFile, "modelFile");
        Objects.requireNonNull(options, "options");
        // The event spans the whole call, the memory preflight's parse included, and is committed
        // whether the load returns or throws.
        org.beehive.jitllm.runtime.diagnostics.JitllmEvents.ModelLoad loadEvent =
                new org.beehive.jitllm.runtime.diagnostics.JitllmEvents.ModelLoad();
        loadEvent.begin();
        DelegatingModel loaded = null;
        Throwable failure = null;
        try {
            loaded = loadUnrecorded(modelFile, options);
            return loaded;
        } catch (IOException | RuntimeException | Error thrown) {
            failure = thrown;
            throw thrown;
        } finally {
            loadEvent.end();
            if (loadEvent.shouldCommit()) {
                loadEvent.file = modelFile.toString();
                loadEvent.gpu = useGpu(options);
                if (loaded != null) {
                    Model model = loaded.delegate();
                    loadEvent.architecture = model.getModelType().name();
                    loadEvent.weights = String.valueOf(model.weights().dataType());
                    loadEvent.contextLength = model.configuration().contextLength();
                } else {
                    loadEvent.failure = String.valueOf(failure);
                }
                try {
                    loadEvent.fileBytes = java.nio.file.Files.size(modelFile);
                } catch (IOException unknown) {
                    loadEvent.fileBytes = -1;
                }
                loadEvent.commit();
            }
        }
    }

    private static DelegatingModel loadUnrecorded(Path modelFile, ModelOptions options)
            throws IOException {

        // A context length of 0 means "whatever the model says"; the loader reads a negative
        // value as "no override", which is the same intent spelled differently.
        int contextLength = options.contextLength() > 0 ? options.contextLength() : -1;
        boolean gpu = useGpu(options);

        // Where a batched prefill keeps its decoded weights, chosen against the budget the
        // preflight predicts, so the layers build what was chosen. Nothing is refused on a
        // prediction: a load that does not fit fails while allocating, below.
        ExecutionPolicy.DecodedProjections decodedProjections =
                options.executionPolicy().decodedProjections();
        if (gpu) {
            decodedProjections =
                    MemoryPreflight.resolveDecodedProjections(
                                    modelFile, contextLength, options, options.executionPolicy())
                            .decodedProjections();
        }
        Model model;
        try {
            model = ModelLoader.loadModel(modelFile, contextLength, true, gpu);
        } catch (RuntimeException | OutOfMemoryError exhaustion) {
            if (gpu
                    && org.beehive.jitllm.backend.tornado.DeviceMemoryExhaustedException
                            .isDeviceExhaustion(exhaustion)) {
                throw deviceMemoryExhausted(modelFile, options, exhaustion);
            }
            throw exhaustion;
        }
        ExecutionPolicy policy =
                gpu
                        ? deviceDefault(model, modelFile, contextLength, options)
                        : options.executionPolicy();
        if (gpu) {
            // Resident or per chunk is decided for the policy the session runs. The device's
            // default can turn native libraries on after the check above, and cuBLAS's copies of
            // F16 weights exist only then.
            policy =
                    policy.equals(options.executionPolicy())
                            ? ExecutionPolicy.from(policy)
                                    .decodedProjections(decodedProjections)
                                    .build()
                            : MemoryPreflight.resolveDecodedProjections(
                                    modelFile, contextLength, options, policy);
        }
        return new DelegatingModel(
                model,
                modelFile,
                gpu,
                policy,
                options.storageOptions(),
                options.thinkingMode(),
                options.reasoningEffort(),
                options.maxConcurrentSessions());
    }

    /**
     * A policy nobody chose takes the device's default, which needs the loaded model, and which
     * must be predicted to fit as the chosen one was before the load.
     */
    private static ExecutionPolicy deviceDefault(
            Model model, Path modelFile, int contextLength, ModelOptions options) {
        return DeviceDefaultPolicy.resolve(
                model,
                options.executionPolicy(),
                options.usesDefaultExecutionPolicy(),
                options.usesDefaultNativeLibraries(),
                options.storageOptions(),
                candidate -> MemoryPreflight.fits(modelFile, contextLength, options, candidate));
    }

    /**
     * The same failure, told in this project's own terms.
     *
     * <p>What the caller saw before was the backend's message — a byte count and an instruction to
     * raise {@code -Dtornado.device.memory}, a TornadoVM-internal property rather than the {@code
     * --gpu-memory} flag this project exposes. The prediction is included, and attached, when it
     * can still be produced, because it names the dominant component, which a byte count does not.
     */
    private static InsufficientDeviceMemoryException deviceMemoryExhausted(
            Path modelFile, ModelOptions options, Throwable cause) {
        StringBuilder message =
                new StringBuilder(
                        org.beehive.jitllm.backend.tornado.DeviceMemoryExhaustedException.message(
                                "loading " + modelFile.getFileName(), cause));
        MemoryPlan plan = null;
        try {
            plan = preflight(modelFile, options);
            message.append("\n\n").append(plan.describe());
        } catch (RuntimeException | java.io.IOException unavailable) {
            // A prediction is an aid here, not the finding — the exhaustion is already established.
            message.append("\n  (no memory plan available: ").append(unavailable).append(')');
        }
        return new InsufficientDeviceMemoryException(message.toString(), cause, plan);
    }

    /**
     * What this configuration is predicted to need on the device, <b>without loading it</b>.
     *
     * <p>Reads the model's descriptors, not its tensors, so it costs a metadata parse rather than a
     * multi-gigabyte upload — the point is to answer "will this fit" before finding out the
     * expensive way.
     *
     * <p><b>Three quantities, kept apart</b>, and the report says which is which: the logical bytes
     * the buffers occupy; the predicted budget consumption, which is larger whenever the backend
     * binds one buffer into more than one allocation domain; and physical free device memory, which
     * is <b>not reported</b> and is not part of this contract.
     *
     * <p>No backend or device type appears in the result. A {@link MemoryPlan} names components,
     * byte counts and a confidence — never a task graph.
     *
     * @throws IOException if the file cannot be read or is not a model this build understands
     */
    @Experimental
    public static MemoryPlan preflight(Path modelFile, ModelOptions options) throws IOException {
        Objects.requireNonNull(modelFile, "modelFile");
        Objects.requireNonNull(options, "options");
        int contextLength = options.contextLength() > 0 ? options.contextLength() : -1;
        return MemoryPreflight.plan(modelFile, contextLength, options);
    }

    /**
     * Whether {@code policy} is predicted to fit the configured memory budget for this file: the
     * check a load makes before it takes the device's default. With no budget set, every policy
     * fits.
     */
    @Experimental
    public static boolean fitsMemoryBudget(
            Path modelFile, ModelOptions options, ExecutionPolicy policy) {
        Objects.requireNonNull(modelFile, "modelFile");
        Objects.requireNonNull(options, "options");
        int contextLength = options.contextLength() > 0 ? options.contextLength() : -1;
        return MemoryPreflight.fits(modelFile, contextLength, options, policy);
    }

    /**
     * {@code policy} with its projection copies settled as a load settles them: kept for the whole
     * session where they fit the budget, one shared scratch refilled per chunk where they do not.
     */
    @Experimental
    public static ExecutionPolicy resolveDecodedProjections(
            Path modelFile, ModelOptions options, ExecutionPolicy policy) {
        Objects.requireNonNull(modelFile, "modelFile");
        Objects.requireNonNull(options, "options");
        int contextLength = options.contextLength() > 0 ? options.contextLength() : -1;
        return MemoryPreflight.resolveDecodedProjections(modelFile, contextLength, options, policy);
    }

    /**
     * The longest context {@code modelFile} can be loaded with under {@code options} (whose own
     * context length is ignored), from metadata alone: the model's window, unless one sequence's
     * key/value array cannot address it or the configured memory budget cannot hold it. Load with
     * {@code ModelOptions.builder().contextLength(fit.contextLength())} to use it.
     *
     * @throws IOException if the file cannot be read or is not a model this build understands
     */
    @Experimental
    public static ContextFit largestFittingContext(Path modelFile, ModelOptions options)
            throws IOException {
        Objects.requireNonNull(modelFile, "modelFile");
        Objects.requireNonNull(options, "options");
        return MemoryPreflight.largestFittingContext(modelFile, options);
    }

    /** Preflights with the model file's own settings. */
    @Experimental
    public static MemoryPlan preflight(Path modelFile) throws IOException {
        return preflight(modelFile, ModelOptions.defaults());
    }

    /** Whether to run on an accelerator. */
    private static boolean useGpu(ModelOptions options) {
        BackendId backend = options.resolvedBackend();
        if (backend == null) {
            return Boolean.parseBoolean(System.getProperty("use.tornadovm", "false"));
        }
        if (BackendId.CPU.equals(backend)) {
            return false;
        }
        verifyAcceleratorHonoured(backend, DeviceResolvers.discovered().orElse(null));
        return true;
    }

    /**
     * Confirms an explicit accelerator request is the one this process actually resolves.
     *
     * <p>Package-private and taking the resolver as a parameter — rather than reading {@link
     * DeviceResolvers#discovered()} itself — so every mismatch shape (no resolver at all, a
     * resolved backend that disagrees) is exercised with a fake {@link DeviceResolver} in a unit
     * test, deterministically, with no real accelerator and no competing {@code ServiceLoader}
     * provider installed.
     *
     * @throws UnsupportedOperationException naming both identities, before any allocation — no
     *     silent fallback to whichever backend TornadoVM actually picked [this corrects a request
     *     that was never honoured, it does not change what already worked]
     */
    static void verifyAcceleratorHonoured(BackendId requested, DeviceResolver resolver) {
        if (resolver == null) {
            throw new UnsupportedOperationException(
                    DiagnosticCode.DEVICE_SELECTOR_UNSUPPORTED.message(
                            "backend("
                                    + requested
                                    + ") was requested, but no accelerator backend is available in"
                                    + " this build — no device resolver was discovered. Requesting"
                                    + " an accelerator where none can be provided is rejected"
                                    + " rather than silently run on the host"));
        }
        Device resolved = resolver.resolve();
        BackendId resolvedBackend = resolved.id().backend();
        if (!requested.equals(resolvedBackend)) {
            throw new UnsupportedOperationException(
                    DiagnosticCode.DEVICE_SELECTOR_UNSUPPORTED.message(
                            "backend("
                                    + requested
                                    + ") was requested, but this process's TornadoVM"
                                    + " configuration resolves "
                                    + resolved.id()
                                    + " (\""
                                    + resolved.displayName()
                                    + "\"). Selecting a different backend requires configuring"
                                    + " TornadoVM's own priority/device properties before this"
                                    + " process starts; a request that disagrees with the"
                                    + " already-resolved device is rejected rather than silently"
                                    + " run on it"));
        }
    }
}

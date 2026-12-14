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
import java.util.Set;
import org.beehive.jitllm.backend.tornado.device.TornadoDevices;
import org.beehive.jitllm.backend.tornado.memory.TornadoMemoryModel;
import org.beehive.jitllm.backend.tornado.plan.TornadoPlanRegistry;
import org.beehive.jitllm.backend.tornado.plan.prepacking.WeightPrepacking;
import org.beehive.jitllm.model.Configuration;
import org.beehive.jitllm.model.loader.ModelLoader;
import org.beehive.jitllm.runtime.memory.ContextFit;
import org.beehive.jitllm.runtime.memory.KeyValueAddressing;
import org.beehive.jitllm.runtime.memory.KeyValueReservation;
import org.beehive.jitllm.runtime.memory.MemoryPlan;
import org.beehive.jitllm.runtime.model.ArchitectureId;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.beehive.jitllm.runtime.tensor.DataType;

/**
 * Builds a {@link MemoryPlan} from a model file. A load asks it which device default and which
 * residency of decoded projections fit the configured budget; it never refuses a load: one that
 * does not fit fails while allocating, with {@link InsufficientDeviceMemoryException}.
 *
 * <p>Package-private machinery behind {@link LocalModels#preflight}. It exists as its own type so
 * the facade stays a facade: this is where the backend is asked, and {@code LocalModels} does not
 * name {@code TornadoMemoryModel} or a device.
 */
final class MemoryPreflight {

    private MemoryPreflight() {}

    /**
     * The longest context this file can be loaded with under {@code options}: the model's own
     * window, unless one sequence's key/value array cannot address it, or the plan for it does not
     * fit the configured memory budget. Metadata only, like the plan: nothing is loaded.
     *
     * <p>The budget bound is a search over whole key/value blocks for the longest context whose
     * plan {@link #fits}; with no budget set every context fits and only the other two bounds
     * apply. {@code options.maxConcurrentSessions()} counts: every session holds its own cache.
     */
    static ContextFit largestFittingContext(Path modelFile, ModelOptions options)
            throws IOException {
        Configuration config = ModelLoader.describe(modelFile, -1).configuration();
        int block = KeyValueReservation.BLOCK_SIZE_TOKENS;
        // The window the file declares, not the context the loader resolved without a request:
        // several families (qwen35, deepseek2, glm5-next, kimi-linear, lfm2) resolve "no request"
        // to a short default, 8,192 tokens, so the search never looked past it. Qwen3.8-27B
        // declares 262,144.
        int own = config.contextLengthModel();
        int addressable =
                KeyValueAddressing.largestPrivateContext(
                        config.keyValueLayerCount(), config.keyValueAddressingWidth(), block);
        int ceiling = Math.min(own, addressable);
        var limit = ceiling < own ? ContextFit.Limit.ADDRESSING : ContextFit.Limit.MODEL;
        ExecutionPolicy policy = options.executionPolicy();
        if (configuredBudgetBytes() > 0 && !fits(modelFile, ceiling, options, policy)) {
            // The largest whole number of blocks that fits; at least one block, so a model that
            // cannot fit at all still loads and fails with the allocator's own message.
            int lo = 1;
            int hi = Math.max(1, ceiling / block);
            while (lo < hi) {
                int mid = lo + (hi - lo + 1) / 2;
                if (fits(modelFile, mid * block, options, policy)) {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            ceiling = lo * block;
            limit = ContextFit.Limit.MEMORY_BUDGET;
        }
        // Round long contexts down to whole thousands of tokens: 74,880 reads as 74k, and nothing
        // is lost that a person would choose.
        int chosen = ceiling >= 4096 && ceiling < own ? ceiling / 1024 * 1024 : ceiling;
        return new ContextFit(chosen, own, addressable, limit);
    }

    /** The predicted plan for this file and these options. Reads descriptors, not tensor data. */
    static MemoryPlan plan(Path modelFile, int contextLength, ModelOptions options)
            throws IOException {
        return plan(modelFile, contextLength, options, options.executionPolicy(), true);
    }

    /**
     * The plan for {@code policy}, with or without the family's batched-prefill workspace: without
     * it, what everything else costs, which the residency of decoded projections is decided
     * against.
     */
    private static MemoryPlan plan(
            Path modelFile,
            int contextLength,
            ModelOptions options,
            ExecutionPolicy policy,
            boolean withWorkspace)
            throws IOException {
        // The identity and configuration come from metadata: no tokenizer, tensor or weight is
        // built, on the host or the device. That is what makes this a *pre*flight.
        ModelLoader.Description model = ModelLoader.describe(modelFile, contextLength);
        Configuration config = model.configuration();
        // Descriptors only. The loader owns the format types (Rule 4 permits it there and forbids
        // them here), and what comes back is a neutral footprint: every tensor at the size the
        // loader keeps it, which is the file's own.
        var weights = ModelLoader.weightFootprint(modelFile);
        return TornadoMemoryModel.predict(
                weights,
                config,
                policy,
                TornadoDevices.current(),
                configuredBudgetBytes(),
                keyValueReservation(model, modelFile, options),
                withWorkspace
                        ? workspace(model, modelFile, options, policy)
                        : java.util.Optional.empty(),
                prepackScratchBytes(modelFile, model.architecture(), policy));
    }

    /**
     * The scratch a plan under {@code policy} prepacks its projections through, or 0 when it
     * prepacks none: the same rule a plan applies ({@link WeightPrepacking#prepackedTypes}), asked
     * of the file's descriptors.
     */
    private static long prepackScratchBytes(
            Path modelFile, ArchitectureId architecture, ExecutionPolicy policy)
            throws IOException {
        Set<DataType> prepacked =
                TornadoPlanRegistry.provider(architecture)
                        .map(provider -> WeightPrepacking.prepackedTypes(provider, policy))
                        .orElse(Set.of());
        return ModelLoader.prepackedProjectionBytes(modelFile, prepacked);
    }

    private static KeyValueReservation keyValueReservation(
            ModelLoader.Description model, Path modelFile, ModelOptions options) {
        return new KeyValueReservation(
                options.maxConcurrentSessions(),
                DelegatingModel.attachesSharedPool(
                        model.configuration().supportsSharedKvStorage(),
                        options.storageOptions(),
                        org.beehive.jitllm.backend.tornado.lowering.LoweredPlanSelection.mayHandle(
                                model.architecture(),
                                loadedWeightType(modelFile),
                                options.executionPolicy())),
                KeyValueReservation.BLOCK_SIZE_TOKENS,
                options.storageOptions().usesFp16KeyValueCache());
    }

    /** What the family's batched prefill layers would allocate per session, if anything. */
    private static java.util.Optional<
                    org.beehive.jitllm.backend.tornado.memory.BatchPrefillWorkspace>
            workspace(
                    ModelLoader.Description model,
                    Path modelFile,
                    ModelOptions options,
                    ExecutionPolicy policy) {
        var weightType = loadedWeightType(modelFile);
        if (weightType == null || policy.prefillBatchSize() <= 1) {
            return java.util.Optional.empty();
        }
        return TornadoPlanRegistry.provider(model.architecture())
                .flatMap(
                        provider ->
                                provider.batchPrefillWorkspace(
                                        weightType,
                                        model.configuration(),
                                        policy.prefillBatchSize(),
                                        policy,
                                        options.storageOptions().usesFp16KeyValueCache()));
    }

    /**
     * {@code policy} with where its batched prefill keeps decoded projections settled for this
     * load: resident only when one copy per session fits beside everything else predicted,
     * otherwise one per-chunk scratch, the smaller, even where that is predicted not to fit either:
     * the allocation then decides. The layers build what was chosen. A policy that pins the
     * residency is kept as it is.
     */
    static ExecutionPolicy resolveDecodedProjections(
            Path modelFile, int contextLength, ModelOptions options, ExecutionPolicy policy) {
        try {
            var model = ModelLoader.describe(modelFile, contextLength);
            var workspace = workspace(model, modelFile, options, policy);
            if (workspace.isEmpty() || !workspace.get().hasResidencyChoice()) {
                return policy;
            }
            if (policy.decodedProjections() != ExecutionPolicy.DecodedProjections.BACKEND) {
                return policy;
            }
            MemoryPlan others = plan(modelFile, contextLength, options, policy, false);
            boolean resident =
                    TornadoMemoryModel.residentDecodedProjections(
                            policy,
                            workspace.get(),
                            others.predictedBudgetBytes(),
                            configuredBudgetBytes(),
                            options.maxConcurrentSessions());
            return withDecodedProjections(
                    policy,
                    resident
                            ? ExecutionPolicy.DecodedProjections.RESIDENT
                            : ExecutionPolicy.DecodedProjections.PER_CHUNK);
        } catch (IOException | RuntimeException unpredictable) {
            // A prediction that cannot be made leaves the backend's own rule.
            return policy;
        }
    }

    private static ExecutionPolicy withDecodedProjections(
            ExecutionPolicy policy, ExecutionPolicy.DecodedProjections decodedProjections) {
        return ExecutionPolicy.from(policy).decodedProjections(decodedProjections).build();
    }

    /**
     * The weight type a load reports, when the file's type determines it: F16 and Q8_0 files report
     * themselves. Any other reports its projections' first type other than Q8_0, which the file's
     * type alone does not tell, so it is left unknown rather than guessed.
     */
    private static org.beehive.jitllm.runtime.tensor.DataType loadedWeightType(Path modelFile) {
        try {
            return switch (org.beehive.jitllm.format.GgufModelFacts.read(modelFile).quant()) {
                case "F16" -> org.beehive.jitllm.runtime.tensor.DataType.F16;
                case "Q8_0" -> org.beehive.jitllm.runtime.tensor.DataType.Q8_0;
                default -> null;
            };
        } catch (IOException | RuntimeException unreadable) {
            return null;
        }
    }

    // @formatter:off
    /**
     * Whether a load under {@code policy} is predicted to fit the configured budget: not when an
     * exact plan exceeds it, nor when even the plan's lower bound does, at any confidence. Asked of
     * the device's default policy, which is resolved only once the model is loaded, to choose
     * between its candidates; it refuses nothing. A prediction that cannot be computed does not
     * count against a policy.
     *
     * <p>Example: Mistral-7B Q8_0 on Metal under a 14 GB budget: MLX's copies of the projections do
     * not fit beside the weights, so the default runs the JIT kernels.
     */
    // @formatter:on
    static boolean fits(
            Path modelFile, int contextLength, ModelOptions options, ExecutionPolicy policy) {
        try {
            MemoryPlan plan = plan(modelFile, contextLength, options, policy, true);
            boolean exactOver =
                    plan.confidence() == MemoryPlan.Confidence.EXACT
                            && !plan.fitsConfiguredBudget();
            return !exactOver && !plan.exceedsConfiguredBudgetAtLowerBound();
        } catch (IOException | RuntimeException e) {
            return true;
        }
    }

    /**
     * The backend's configured budget, or 0 when it is not set.
     *
     * <p>Read from the same property the backend charges against, so the preflight and the
     * allocator are talking about one number. The budget is per device, so a model split across
     * several devices gets it once per device.
     */
    private static long configuredBudgetBytes() {
        return perDeviceBudgetBytes()
                * org.beehive.jitllm.runtime.backend.DeviceSplit.requestedDeviceCount();
    }

    private static long perDeviceBudgetBytes() {
        String configured = System.getProperty("tornado.device.memory");
        if (configured == null || configured.isBlank()) {
            return 0;
        }
        try {
            String value = configured.trim().toUpperCase(java.util.Locale.ROOT);
            if (value.endsWith("B") && value.length() > 2) {
                int prefix = "KMGTPE".indexOf(value.charAt(value.length() - 2));
                if (prefix >= 0) {
                    long unit = (long) Math.pow(1024, prefix + 1);
                    return Long.parseLong(value.substring(0, value.length() - 2)) * unit;
                }
                return Long.parseLong(value.substring(0, value.length() - 1));
            }
            return Long.parseLong(value);
        } catch (NumberFormatException e) {
            // The backend rejects this value too, and its own message is the clearer one.
            return 0;
        }
    }
}

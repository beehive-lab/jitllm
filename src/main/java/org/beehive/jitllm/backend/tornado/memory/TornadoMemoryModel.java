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
package org.beehive.jitllm.backend.tornado.memory;

import java.util.ArrayList;
import java.util.List;
import org.beehive.jitllm.backend.tornado.layers.FP16Projections;
import org.beehive.jitllm.backend.tornado.ops.Target;
import org.beehive.jitllm.backend.tornado.plan.ExecutionMode;
import org.beehive.jitllm.backend.tornado.plan.layout.TornadoGraphTopology;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.model.Configuration;
import org.beehive.jitllm.runtime.backend.BackendId;
import org.beehive.jitllm.runtime.backend.Device;
import org.beehive.jitllm.runtime.memory.BufferClass;
import org.beehive.jitllm.runtime.memory.KeyValueReservation;
import org.beehive.jitllm.runtime.memory.MemoryComponent;
import org.beehive.jitllm.runtime.memory.MemoryPlan;
import org.beehive.jitllm.runtime.memory.WeightFootprint;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.beehive.jitllm.runtime.policy.StorageOptions;

/**
 * The Tornado backend's memory-plan model — <b>the only place that knows what a task graph
 * costs</b>.
 *
 * <p>The neutral layer describes logical buffers and who owns them. Everything Tornado-specific
 * lives here: the native-array header, the per-graph allocation rule, and which execution modes
 * build which graph families.
 *
 * <h2>Multiplicity is derived, not assumed</h2>
 *
 * <p>{@code LocalObjectState} is held on {@code TornadoExecutionContext}, which is per task graph,
 * so the same Java array bound into two graphs is allocated twice. <b>Graph count alone is not the
 * rule</b> — sequential prefill lays out N+2 graphs with <b>one</b> layer family, the same shape
 * single-token uses, and costs the same as single-token. Batched prefill lays out 2N+3 with
 * <b>two</b>. The families are what differ, and the layouts already record it.
 *
 * <p>What matters is the number of distinct <b>layer graph families</b>: batched prefill is the
 * only mode that builds a second one (`…LayersBatchPrefill…` alongside the decode layers), and both
 * bind the per-layer weights with {@code FIRST_EXECUTION}.
 *
 * <h2>Measured, not asserted</h2>
 *
 * <p>Minimum successful {@code -Dtornado.device.memory}, bisected in a fresh JVM per probe, {@code
 * Llama-3.2-1B-Instruct}, ctx 512, FP32 cache, CUDA, TornadoVM 7.0.1-dev (2026-09-23):
 *
 * <pre>
 *   F16  single-token         2375 MiB      Q8_0 single-token   1277 MiB
 *   F16  sequential prefill   2390 MiB
 *   F16  batched prefill (8)  2399 MiB      Q8_0 batched (8)    1298 MiB
 * </pre>
 *
 * <p>Batched prefill used to cost a second copy of the per-layer weights (4234 MiB for F16 when
 * this table was first bisected). Its decode graphs now consume the copy the prefill graphs
 * uploaded, so the families that <b>bind</b> weights is one, not two — {@code
 * Configuration.weightBindingFamilies} — and what batched prefill adds is its staging, padded to
 * 128-row tensor-core tiles. A native (library) prefill family also needs copies of its projection
 * weights beside the originals, kept for the session or refilled per chunk; they are part of the
 * batched prefill workspace.
 */
public final class TornadoMemoryModel {

    /** Layer graph families for this policy — <b>read from the layout, not declared here</b>. */
    private static int layerGraphFamilies(ExecutionPolicy policy, int layers) {
        return TornadoGraphTopology.layerGraphFamilies(ExecutionMode.of(policy), layers);
    }

    private TornadoMemoryModel() {}

    // @formatter:off
    /**
     * Whether this session will resolve to a native batch-prefill family.
     *
     * <p>The same answer the planner asks for, so the prediction and the plan cannot disagree about
     * which buffers exist. It reaches the capability probe, which dlopens cuBLAS — on a host that
     * is about to build exactly that plan, and behind the tensor-core gate that makes it a no-op
     * everywhere else.
     *
     * <p><b>The fallback family is deliberately not consulted.</b> It is a third layer graph family
     * and it allocates three carriers and copies nothing: every weight, workspace and cache it
     * touches is bound from the primary family's buffers. Letting a family count raise any
     * multiplicity here would charge the session a second copy of the weights for graphs that share
     * one.
     *
     * <p>Only the projections are consulted, not the fused attention. The attention probe needs a
     * device and a batch width resolved, and the staging it would add is at most 8 MiB at the
     * widest supported chunk — not worth threading a second capability question through the
     * preflight to shave.
     */
    // @formatter:on
    private static boolean nativePrefillSelected(ExecutionPolicy policy) {
        return ExecutionMode.of(policy) == ExecutionMode.BATCH_PREFILL_DECODE
                && Target.of(policy).cublas();
    }

    /**
     * Predicts the device budget a configuration will consume, before anything is allocated.
     *
     * @param weights the model's weight footprint, split per-layer and global
     * @param config the resolved model configuration
     * @param policy the session's execution policy, which selects the graph topology
     * @param device the resolved device, for its native-array header width
     * @param configuredBudgetBytes the backend's configured budget, or 0 when unknown
     */
    public static MemoryPlan predict(
            WeightFootprint weights,
            Configuration config,
            ExecutionPolicy policy,
            Device device,
            long configuredBudgetBytes) {
        return predict(
                weights,
                config,
                policy,
                device,
                configuredBudgetBytes,
                KeyValueReservation.singlePrivate(
                        StorageOptions.fromSystemProperties().usesFp16KeyValueCache()));
    }

    /**
     * {@link #predict(WeightFootprint, Configuration, ExecutionPolicy, Device, long)} for a stated
     * key/value provisioning: a pool reserved at load for several sessions costs what it reserves,
     * not what one session would.
     *
     * @param keyValue how the key/value storage is provisioned
     */
    public static MemoryPlan predict(
            WeightFootprint weights,
            Configuration config,
            ExecutionPolicy policy,
            Device device,
            long configuredBudgetBytes,
            KeyValueReservation keyValue) {
        return predict(
                weights,
                config,
                policy,
                device,
                configuredBudgetBytes,
                keyValue,
                java.util.Optional.empty());
    }

    /**
     * {@link #predict(WeightFootprint, Configuration, ExecutionPolicy, Device, long,
     * KeyValueReservation)} with what the family's batched prefill layers allocate per session
     * ({@code TornadoPlanProvider.batchPrefillWorkspace}), charged once per session — each session
     * builds its own plan, and with it its own layer buffers.
     *
     * @param prefill the family's batched-prefill workspace, empty when it adds nothing
     */
    public static MemoryPlan predict(
            WeightFootprint weights,
            Configuration config,
            ExecutionPolicy policy,
            Device device,
            long configuredBudgetBytes,
            KeyValueReservation keyValue,
            java.util.Optional<BatchPrefillWorkspace> prefill) {
        return predict(
                weights, config, policy, device, configuredBudgetBytes, keyValue, prefill, 0);
    }

    /**
     * {@link #predict(WeightFootprint, Configuration, ExecutionPolicy, Device, long,
     * KeyValueReservation, java.util.Optional)} for a model whose plans prepack projections: each
     * session's plan prepacks them on the device through one scratch buffer as large as the largest
     * ({@code WeightPrepacker}), and keeps it for the plan's lifetime.
     *
     * @param prepackScratchBytes the largest prepacked projection's bytes, or 0 when the plan
     *     prepacks none
     */
    public static MemoryPlan predict(
            WeightFootprint weights,
            Configuration config,
            ExecutionPolicy policy,
            Device device,
            long configuredBudgetBytes,
            KeyValueReservation keyValue,
            java.util.Optional<BatchPrefillWorkspace> prefill,
            long prepackScratchBytes) {
        long header = device.nativeArrayHeaderBytes();
        int layoutFamilies = layerGraphFamilies(policy, config.numberOfLayers());
        // How many of those families upload the weights, which is what costs memory. A family
        // that consumes another's copy costs graphs and not gigabytes.
        int families = config.weightBindingFamilies(layoutFamilies);
        List<MemoryComponent> components = new ArrayList<>();

        // ── weights, classified by whether a layer graph binds them ──────────
        long perLayer = weights.perLayerBytes();
        long global = weights.globalBytes();
        components.add(
                new MemoryComponent(
                        "weights (per-layer)",
                        BufferClass.WEIGHTS_PER_LAYER,
                        perLayer,
                        families,
                        (long) weights.perLayerTensors() * header * families));
        // Global weights include the tied embedding/output pair. Llama-3.2-1B ties them and the two
        // wrappers share ONE segment — verified by segment address — so this counts the storage
        // once, which is what the descriptor set already does.
        components.add(
                new MemoryComponent(
                        "weights (embeddings, output, RoPE)",
                        BufferClass.WEIGHTS_GLOBAL,
                        global,
                        1,
                        (long) weights.globalTensors() * header));

        // ── key/value cache ──────────────────────────────────────────────────
        // The layers that actually hold key/value entries, which is every layer for every family
        // but qwen35 — where it is one in four, and the layer count would predict four times the
        // store that is allocated. Gemma 4's layers differ in width and some share a cache, so the
        // configuration states what one position stores across them.
        // Block-rounded, and for a shared pool sized for every session plus its scratch block:
        // the pool is what the device holds, and it is reserved whether or not the sessions open.
        long kvElements =
                keyValue.elementsPerArray(config.contextLength(), 1, 1)
                        * config.keyValueElementsPerPosition();
        // FP16 KV is a storage choice, so it must be read rather than assumed FP32 — assuming
        // FP32 would over-predict a configured FP16 cache by exactly its own size.
        int kvElementBytes = keyValue.bytesPerElement();
        components.add(
                new MemoryComponent(
                        keyValueComponentName(keyValue),
                        BufferClass.KV_CACHE,
                        kvElements * 2L * kvElementBytes,
                        1,
                        2 * header));

        // ── fixed activation and attention workspace ─────────────────────────
        components.add(
                new MemoryComponent(
                        "activation workspace",
                        BufferClass.ACTIVATION_WORKSPACE,
                        activationWorkspaceBytes(config),
                        1,
                        24 * header));

        // ── recurrent state, for a family that keeps one ─────────────────────
        // Zero for every attention-only stack, and 151 MiB for Qwen3.8-27B. It is neither cache
        // nor scratch: fixed-size per layer, updated in place, and independent of the context
        // length, so neither of the two components above accounts for it.
        if (config.recurrentStateBytes() > 0) {
            components.add(
                    new MemoryComponent(
                            "recurrent state",
                            BufferClass.ACTIVATION_WORKSPACE,
                            config.recurrentStateBytes(),
                            1,
                            2 * header));
        }

        // ── the prepack scratch, for a plan that prepacks its projections ────
        // One per session, because each session's plan appends its own prepacking graphs; the
        // scratch
        // and the flag that makes a second prepack a no-op stay on the device with the plan.
        if (prepackScratchBytes > 0) {
            components.add(
                    new MemoryComponent(
                            "weight prepack scratch",
                            BufferClass.ACTIVATION_WORKSPACE,
                            prepackScratchBytes + Integer.BYTES,
                            keyValue.sessions(),
                            2L * keyValue.sessions() * header));
        }

        // ── batch staging, only when a batched capacity is configured ────────
        if (ExecutionMode.of(policy) == ExecutionMode.BATCH_PREFILL_DECODE) {
            components.add(
                    new MemoryComponent(
                            "batch staging",
                            BufferClass.BATCH_STAGING,
                            batchStagingBytes(config, policy.prefillBatchSize())
                                    + config.additionalBatchWorkspaceBytes(
                                            policy.prefillBatchSize()),
                            1,
                            11 * header));
        }

        // ── what a native batch-prefill family adds ──────────────────────────
        // Measured rather than reasoned, from -Dtornado.print.bytecodes on Qwen3-0.6B FP16 at
        // width 128, native on against native off:
        //
        //   batch-prefill graphs   914.5 -> 916.5 MiB   (+2.0, the staging quartet)
        //   decode layer graphs      0.1 -> 560.1 MiB   (+560.0, five weights x 28 layers)
        //   fallback family         absent -> 0.0 MiB   (three carriers, nothing uploaded)
        //
        // Kept copies do not show up as growth in the prefill family because they displace
        // exactly the five originals it stopped reading. Those five reappear in the decode family,
        // which now uploads them itself -- so the cost of the native path is one extra copy of the
        // projection weights, plus the staging. The copies are the family's batched-prefill
        // workspace (kept for the session, or one scratch refilled per chunk); the staging is here.
        boolean nativePrefill = nativePrefillSelected(policy);
        long staging =
                nativePrefill ? config.nativeAttentionStagingBytes(policy.prefillBatchSize()) : 0;
        if (staging > 0) {
            components.add(
                    new MemoryComponent(
                            "fused attention staging (native prefill)",
                            BufferClass.BATCH_STAGING,
                            staging,
                            1,
                            4 * header));
        }

        // ── control and result carriers ──────────────────────────────────────
        components.add(
                new MemoryComponent(
                        "control carriers",
                        BufferClass.CONTROL,
                        4L * Integer.BYTES * 8,
                        1,
                        4 * header));
        components.add(
                new MemoryComponent(
                        "logits and sampling",
                        BufferClass.RESULT,
                        (long) config.vocabularySize() * Float.BYTES + Integer.BYTES,
                        1,
                        2 * header));

        // ── what the family's batched prefill layers add, per session ────────
        // Tensor-core attention operands, split-K partial products and the FP16 projections a
        // Q8_0 (or native F16) prefill decodes: a resident copy of every one, or one scratch
        // decoded again for each chunk, whichever the residency resolves to.
        boolean batched = ExecutionMode.of(policy) == ExecutionMode.BATCH_PREFILL_DECODE;
        java.util.Optional<BatchPrefillWorkspace> workspace =
                batched ? prefill : java.util.Optional.empty();
        if (workspace.isPresent()) {
            long others = 0;
            for (MemoryComponent component : components) {
                others += component.predictedBytes();
            }
            boolean resident =
                    residentDecodedProjections(
                            policy,
                            workspace.get(),
                            others,
                            configuredBudgetBytes,
                            keyValue.sessions());
            BatchPrefillWorkspace ws = workspace.get();
            components.add(
                    new MemoryComponent(
                            ws.hasResidencyChoice()
                                    ? (resident
                                            ? "batched prefill workspace (decoded projections"
                                                    + " resident)"
                                            : "batched prefill workspace (decoded projections"
                                                    + " per chunk)")
                                    : "batched prefill workspace",
                            BufferClass.BATCH_STAGING,
                            ws.bytes(resident),
                            keyValue.sessions(),
                            8L * keyValue.sessions() * header));
        }

        // EXACT only when the topology agrees with its own layout arithmetic. A layout that grew
        // a layer family without saying so downgrades the plan instead of keeping a stale EXACT,
        // and admission does not enforce on anything but EXACT.
        //
        // The multiplicity model and the per-array header counts above were bisected against
        // measurement on CUDA only. Nothing has measured whether Metal's unified memory charges
        // the same quantity, so Metal is capped at CONSERVATIVE rather than claiming EXACT from
        // CUDA-derived assumptions; every other backend keeps the topology-only rule.
        boolean measuredOnThisBackend = device.backend() != BackendId.METAL;
        // A native batch-prefill family is NOT covered by the bisected multiplicity model above.
        // Its two components are sized from direct allocation evidence, but the driver reservation
        // that evidence sits inside has not been bisected for this path, and the per-layer rule it
        // is added to over-counts a family whose decode graphs consume rather than upload. Both
        // errors are in the safe direction, and an over-prediction that kept EXACT would be acted
        // on: an exact plan over budget sets a device default aside. So this path reports what it
        // is -- conservative.
        // The tensor-core layers' workspace is sized from their own allocation arithmetic, not
        // bisected against measurement, so a plan carrying it is conservative as well.
        MemoryPlan.Confidence confidence =
                (measuredOnThisBackend
                                && !nativePrefill
                                && workspace.isEmpty()
                                && TornadoGraphTopology.verify(
                                        ExecutionMode.of(policy), config.numberOfLayers()))
                        ? MemoryPlan.Confidence.EXACT
                        : MemoryPlan.Confidence.CONSERVATIVE;
        return new MemoryPlan(
                components,
                configuredBudgetBytes,
                confidence,
                "tornado backend; "
                        + families
                        + " layer graph "
                        + (families == 1 ? "family" : "families")
                        + "; context "
                        + config.contextLength()
                        + "; kv "
                        + (keyValue.fp16() ? "FP16" : "FP32")
                        + keyValueAssumption(keyValue)
                        + (staging > 0 ? "; native prefill" : "")
                        + "; native-array header "
                        + header
                        + " B");
    }

    private static String keyValueComponentName(KeyValueReservation keyValue) {
        if (keyValue.pooled()) {
            return "key/value pool ("
                    + keyValue.sessions()
                    + (keyValue.sessions() == 1 ? " session" : " sessions")
                    + ", reserved at load)";
        }
        return keyValue.sessions() == 1 ? "key/value cache" : "key/value cache (per session)";
    }

    private static String keyValueAssumption(KeyValueReservation keyValue) {
        if (keyValue.pooled()) {
            return " pool for " + keyValue.sessions() + " session(s)";
        }
        return keyValue.sessions() == 1
                ? ""
                : " per session; each of up to "
                        + keyValue.sessions()
                        + " open sessions allocates its own session state";
    }

    /**
     * The fixed per-session activation and attention scratch.
     *
     * <p>Derived from the transformer's own dimensions rather than from a table of field names, so
     * a family that adds a buffer is under-counted rather than mis-counted — and the components are
     * gated individually so that under-count is visible instead of being absorbed by the weights.
     */
    private static long activationWorkspaceBytes(Configuration config) {
        long dim = config.dim();
        // The widest layer's sizes: these buffers are shared by every layer.
        long hidden = config.widestFeedForwardLength();
        long kvDim = config.keyValueAddressingWidth();
        // Two attention buffers where a family decodes with the split-KV decomposition: the
        // scalar scratch of heads x context, and the split scratch holding per head nSplits
        // partial numerators of headSize plus nSplits maxima and sums. The term below counted the
        // second as another copy of the first; at a wide head and a short context the split
        // scratch is the larger, so it is now sized from what is actually allocated.
        long scalarAttention = (long) config.numberOfHeads() * config.contextLength();
        long splitKvAttention =
                (long) config.numberOfHeads() * State.SPLIT_KV * (config.widestHeadSize() + 2L);
        long floats =
                dim * 6 // x, xb, xb2, q, and two spare dim-sized activations
                        + hidden * 2 // hb, hb2
                        + kvDim * 2 // k, v
                        + scalarAttention // att
                        + splitKvAttention // the split-KV partials
                        + dim * 2; // FP16 staging mirrors, counted as floats for headroom
        // The packed-integer projections' activation, in Q8 blocks: four quants per int plus a
        // scale and a sum of quants per block of 32, sized for the widest activation any of them
        // reads. About 22 KiB at Qwen3.8-27B's shape, which is why it changes no prediction here
        // -- it is counted so the term stays a description of what is allocated.
        long widest = Math.max(dim, hidden);
        long quantizationBytes =
                widest / 4 * Integer.BYTES
                        + widest / 32 * Float.BYTES
                        + widest / 32 * Integer.BYTES;
        return floats * Float.BYTES + quantizationBytes;
    }

    /** Staging for a batched prefill chunk: embeddings and per-row activations. */
    private static long batchStagingBytes(Configuration config, int batchSize) {
        // Mirrors what State allocates for a batched plan. The tensor-core GEMM operands and
        // results are padded to whole 128-row tiles, so a small batch still pays for 128 rows of
        // them — sizing those by the requested batch under-predicted batch 8 by ~24 MiB on
        // Llama-3.2-1B. The per-row inputs and scales are the requested width.
        long padded = (batchSize + 127L) & ~127L;
        long dim = config.dim();
        long hidden = config.widestFeedForwardLength();
        long kv = config.keyValueAddressingWidth();
        long q = config.queryWidth();
        long paddedBytes =
                padded
                        * (dim * Short.BYTES // xb (FP16)
                                + (q + 2 * kv) * Float.BYTES // fused QKV result
                                + dim * Short.BYTES // FFN-normed x (FP16)
                                + 2 * hidden * Float.BYTES // fused gate/up result
                                + q * Short.BYTES // attention output (FP16)
                                + dim * Float.BYTES // Wo result
                                + hidden * Short.BYTES // hb (FP16)
                                + dim * Float.BYTES); // W2 result
        long rowBytes =
                (long) batchSize
                        * (dim * Float.BYTES // x
                                + dim * Short.BYTES // embeddings (FP16)
                                + 2 * Float.BYTES); // attention and FFN scales
        return paddedBytes + rowBytes;
    }

    /**
     * Whether a batched prefill keeps every decoded projection resident: what the policy pins, or
     * where the backend decides, room for one resident copy per session beside everything else
     * predicted. Only without a known budget does the backend's fixed allowance ({@code
     * FP16Projections.resident}) decide: a model whose copies pass it, such as a 4B Q8_0 one, would
     * otherwise decode every weight again on every prefill chunk on a device with room to spare.
     *
     * <p>Decoding a Q8_0 projection again on every chunk costs Qwen3-8B Q8_0 on an A100 (pp512,
     * {@code --gpu-memory 60GB}) 42% of its prefill kernel time: 4450 tok/s per chunk against 6414
     * resident.
     *
     * @param others the bytes predicted for everything but the workspace
     */
    public static boolean residentDecodedProjections(
            ExecutionPolicy policy,
            BatchPrefillWorkspace workspace,
            long others,
            long configuredBudgetBytes,
            int sessions) {
        if (!workspace.hasResidencyChoice()) {
            return false;
        }
        if (policy.decodedProjections() != ExecutionPolicy.DecodedProjections.BACKEND
                || configuredBudgetBytes <= 0) {
            return FP16Projections.resident(policy, workspace.residentContiguousSize());
        }
        return others + workspace.residentBytes() * sessions <= configuredBudgetBytes;
    }
}

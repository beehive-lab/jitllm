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
package org.beehive.jitllm.backend.tornado.layers.type.q8_0;

import org.beehive.jitllm.backend.tornado.kernels.Gemma4Kernels;
import org.beehive.jitllm.backend.tornado.kernels.Qwen4ExpKernels;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernels;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsLayered;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsQ4_0;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsQ4_1;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsQ4_K;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsQ5_0;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsQ5_K;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsQ6_K;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsQ8_0DP4A;
import org.beehive.jitllm.backend.tornado.layers.AbstractLogitsTaskGraph;
import org.beehive.jitllm.backend.tornado.layers.GraphNames;
import org.beehive.jitllm.backend.tornado.layers.PackedActivationTasks;
import org.beehive.jitllm.backend.tornado.plan.UnifiedMemoryWeights;
import org.beehive.jitllm.backend.tornado.scheduling.LogitsWorkgroupPolicy;
import org.beehive.jitllm.backend.tornado.scheduling.SchedulerType;
import org.beehive.jitllm.backend.tornado.scheduling.WorkerGridFactory;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.inference.weights.Weights;
import org.beehive.jitllm.inference.weights.tornado.TornadoWeights;
import org.beehive.jitllm.model.Configuration;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.beehive.jitllm.runtime.tensor.DataType;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.WorkerGrid;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;

public class LogitsQ8_0Layer extends AbstractLogitsTaskGraph {

    // @formatter:off
    public LogitsQ8_0Layer(
            State state,
            Weights weights,
            Configuration config,
            String lastTaskGraphID,
            SchedulerType schedulerType) {
        super(state, weights, config, lastTaskGraphID, schedulerType);
    }

    // @formatter:on

    protected void configureAdditionalConsumes(TaskGraph logits) {}

    protected void configureAdditionalPersists(TaskGraph logits) {}

    // @formatter:off
    @Override
    protected TaskGraph setupLogitsTaskGraph(TornadoWeights weights, Configuration config) {
        var logits = new TaskGraph(GraphNames.LOGITS);

        // === Data Setup ===
        configureAdditionalConsumes(logits);
        logits.consumeFromDevice(lastTaskGraphID, state.workspace.wrapX);
        logits.transferToDevice(DataTransferMode.EVERY_EXECUTION, state.workspace.tempLogits);
        logits.transferToDevice(
                DataTransferMode.FIRST_EXECUTION, context, state.workspace.wrapLogits);
        UnifiedMemoryWeights.upload(
                logits,
                state.workspace,
                weights.wclsByteArray.deviceArray(),
                weights.rms_final_weight_as_floatArray);
        // === Final RMS Normalization ===
        logits.task(
                "rms_reduce",
                rmsReduceKernel(),
                context,
                state.workspace.tempLogits, // output: partial sums + final scale factor
                state.workspace.wrapX, // input: hidden state
                config.dim(),
                config.rmsNormEps(),
                state.localSize);

        if (schedulerType == SchedulerType.NON_NVIDIA) {
            logits.task(
                    "rms_finalize",
                    TransformerComputeKernelsLayered::reductionFinalNormalization,
                    context,
                    state.workspace.tempLogits,
                    config.dim(),
                    config.rmsNormEps());
        }

        logits.task(
                "mapContextLogits",
                TransformerComputeKernels::reductionOneBlock2WithLogits,
                context,
                state.workspace.wrapX,
                weights.rms_final_weight_as_floatArray.asFloatArray(),
                state.workspace.tempLogits);

        // === Vocabulary Projection ===
        // By the projection's own representation, not the plan's. A mixed file keeps its output
        // projection in whatever the quantizer chose -- Qwen3.5's is Q6_K where its layers are
        // Q4_0 -- and reading one block layout as another produces plausible logits and wrong
        // tokens. A representation with no kernel is refused here rather than converted.
        addVocabularyProjection(logits, weights, config);

        if (deviceSample()) {
            // Greedy argmax on the device: only the token id crosses to the host, not the
            // vocabulary row, and the host scans nothing.
            logits.transferToDevice(DataTransferMode.FIRST_EXECUTION, state.workspace.sampledToken);
            logits.task(
                    "argmax_sample",
                    TransformerComputeKernels::argmaxLogits,
                    context,
                    state.workspace.wrapLogits,
                    state.workspace.sampledToken,
                    config.vocabularySize(),
                    SAMPLE_LOCAL);
            logits.transferToHost(DataTransferMode.EVERY_EXECUTION, state.workspace.sampledToken);
        } else {
            logits.transferToHost(DataTransferMode.EVERY_EXECUTION, state.workspace.wrapLogits);
        }
        if (state.executionPolicy().hiddenStateToHost()) {
            // mapContextLogits normalised wrapX in place (final RMS norm times its weight): this is
            // the hidden state an embedding model's vector is read from.
            logits.transferToHost(DataTransferMode.EVERY_EXECUTION, state.workspace.wrapX);
        }
        configureAdditionalPersists(logits);
        return logits;
    }

    /** Local size of the single-workgroup on-device argmax. */
    private static final int SAMPLE_LOCAL = 256;

    /** Whether this session samples greedily on the device. Asked at each use, not cached. */
    private boolean deviceSample() {
        return state.executionPolicy().samplingResidency()
                == ExecutionPolicy.SamplingResidency.DEVICE;
    }

    // @formatter:off
    /**
     * Whether the vocabulary projection reads a quantized activation and a packed integer dot
     * product.
     *
     * <p>Three facts, none of them a preference: the output projection is {@code Q6_K}, the device
     * lowers {@code dp4a}, and this session's state carries the quantization scratch -- which is a
     * family's choice, so a family without it keeps the kernel it had, as does any other
     * representation and any other device.
     *
     * <p>It also honours the escape hatch the exact-comparison tests use to pin themselves to the
     * floating-point path. Leaving it out is what made six of them fail: their subject is
     * addressing, they compare the device against the host exactly, and this projection is as
     * unable to be exact as the layer ones are.
     *
     * <p>This is the only call site. The activation it quantizes is the final normalized one,
     * quantized in this graph immediately before the projection reads it and read by nothing else,
     * which is why it needs no provenance flag: there is no second consumer to confuse it with.
     */
    // @formatter:on
    protected boolean packedVocabulary(TornadoWeights weights) {
        return PackedActivationTasks.enabled()
                && (weights.wclsByteArray.dataType() == DataType.Q6_K
                        || weights.wclsByteArray.dataType() == DataType.Q4_K
                        || packedQ8_0Vocabulary(weights))
                && state.workspace.wrapXbQuants != null;
    }

    /**
     * A Q8_0 output projection read with the packed-integer kernel. Only where the family's own
     * layers already run their Q8_0 projections that way ({@link #familyProjectsQ8_0Packed}), so a
     * family whose layers read Q8_0 in floating point keeps logits computed the same way as before.
     */
    private boolean packedQ8_0Vocabulary(TornadoWeights weights) {
        return weights.wclsByteArray.dataType() == DataType.Q8_0 && familyProjectsQ8_0Packed();
    }

    /**
     * Whether the family's layers run their Q8_0 projections as packed integer dot products. Asked
     * while the graph is built, from the constructor: an override answers a constant.
     */
    protected boolean familyProjectsQ8_0Packed() {
        return false;
    }

    /**
     * Whether a Q8_0 output projection read in floating point runs the SIMD-group kernel ({@code
     * TransformerComputeKernelsLayered.matrixVectorQ8_0Simdgroup}), four rows per SIMD group: a
     * family whose layers verified the 32-lane shuffle on this device. Example: LFM2's 128000-row
     * tied output on Metal.
     */
    protected boolean simdgroupQ8_0Vocabulary() {
        return false;
    }

    /** Whether {@link #addVocabularyProjection} took the SIMD-group kernel; read by the grid. */
    private boolean simdgroupVocabularyTaken;

    /**
     * Whether a Q8_0 output projection read in floating point runs one warp per row ({@code
     * Gemma4Kernels.matrixVectorQ8_0Warp}). Example: LFM2's 128000-row tied output on CUDA.
     */
    protected boolean warpQ8_0Vocabulary() {
        return false;
    }

    /**
     * Whether a Q6_K output projection runs one warp per row ({@code
     * TransformerComputeKernelsQ6_K.matrixVectorQ6_KWarp}). Example: LFM2-8B-A1B's 65536-row output
     * on CUDA.
     */
    protected boolean warpQ6_KVocabulary() {
        return false;
    }

    /**
     * Whether a Q8_0 output projection read in floating point runs one warp per row with four lanes
     * to a block ({@code Qwen4ExpKernels.matVecQ8_0WarpQuarter}), eight blocks a warp step.
     * Example: Qwen4's 248320-row output on CUDA.
     */
    protected boolean quarterQ8_0Vocabulary() {
        return false;
    }

    /** Whether {@link #addVocabularyProjection} took a warp kernel; read by the grid. */
    private boolean warpVocabularyTaken;

    /**
     * The vocabulary projection, by the output tensor's own representation.
     *
     * <p>Visible to subclasses because a family that overrides {@link #setupLogitsTaskGraph} still
     * has to dispatch this the same way. Hardcoding a kernel here reads one block layout as another
     * -- 34-byte Q8_0 blocks over a 144-byte Q4_K super-block tensor walks off the end of the
     * buffer, which surfaces as an illegal address rather than as wrong numbers.
     */
    protected void addVocabularyProjection(
            TaskGraph logits, TornadoWeights weights, Configuration config) {
        int localSize = LogitsWorkgroupPolicy.q8Threads();
        var w = weights.wclsByteArray;
        if (packedVocabulary(weights)) {
            // Emitted here rather than by the caller, because the projection below is the only
            // reader of this triple and a graph that has one without the other reads a buffer
            // nothing wrote. A family that overrides setupLogitsTaskGraph — Gemma 4 does, for its
            // logit soft-cap — would otherwise have to remember to bring the quantize with it, and
            // one that forgot would get plausible logits off uninitialized quants.
            PackedActivationTasks.quantize(
                    logits, "vocab_quantize", context, state.workspace, state.workspace.wrapX);
            if (packedQ8_0Vocabulary(weights)) {
                logits.task(
                        "vocab_proj",
                        TransformerComputeKernelsQ8_0DP4A::matrixVectorGenericQ8_0DP4A,
                        context,
                        state.workspace.wrapXbQuants,
                        state.workspace.wrapXbScales,
                        state.workspace.wrapLogits,
                        w.asByteArray(),
                        config.dim(),
                        config.vocabularySize(),
                        localSize);
                return;
            }
            if (w.dataType() == DataType.Q4_K) {
                logits.task(
                        "vocab_proj",
                        TransformerComputeKernelsQ4_K::matrixVectorGenericQ4_KDP4A,
                        context,
                        state.workspace.wrapXbQuants,
                        state.workspace.wrapXbScales,
                        state.workspace.wrapXbSums,
                        state.workspace.wrapLogits,
                        w.asByteArray(),
                        config.dim(),
                        config.vocabularySize(),
                        localSize);
                return;
            }
            logits.task(
                    "vocab_proj",
                    TransformerComputeKernelsQ6_K::matrixVectorGenericQ6_KDP4A,
                    context,
                    state.workspace.wrapXbQuants,
                    state.workspace.wrapXbScales,
                    state.workspace.wrapXbSums,
                    state.workspace.wrapLogits,
                    w.asByteArray(),
                    config.dim(),
                    config.vocabularySize(),
                    localSize);
            return;
        }
        switch (w.dataType()) {
            case Q8_0 -> {
                if (quarterQ8_0Vocabulary()) {
                    warpVocabularyTaken = true;
                    logits.task(
                            "vocab_proj",
                            Qwen4ExpKernels::matVecQ8_0WarpQuarter,
                            context,
                            state.workspace.wrapX,
                            state.workspace.wrapLogits,
                            w.asByteArray(),
                            config.dim(),
                            config.vocabularySize());
                } else if (warpQ8_0Vocabulary()) {
                    warpVocabularyTaken = true;
                    logits.task(
                            "vocab_proj",
                            Gemma4Kernels::matrixVectorQ8_0Warp,
                            context,
                            state.workspace.wrapX,
                            state.workspace.wrapLogits,
                            w.asByteArray(),
                            config.dim(),
                            config.vocabularySize());
                } else if (simdgroupQ8_0Vocabulary()) {
                    simdgroupVocabularyTaken = true;
                    logits.task(
                            "vocab_proj",
                            TransformerComputeKernelsLayered::matrixVectorQ8_0Simdgroup,
                            context,
                            state.workspace.wrapX,
                            state.workspace.wrapLogits,
                            w.asByteArray(),
                            config.dim(),
                            config.vocabularySize());
                } else {
                    logits.task(
                            "vocab_proj",
                            TransformerComputeKernelsLayered::matrixVectorGenericQ8Byte,
                            context,
                            state.workspace.wrapX,
                            state.workspace.wrapLogits,
                            w.asByteArray(),
                            config.dim(),
                            config.vocabularySize(),
                            localSize);
                }
            }
            case F16 ->
                    // A UD-Q8_K_XL file: Q8_0 layers, the output projection (tied to the
                    // embeddings) F16.
                    logits.task(
                            "vocab_proj",
                            TransformerComputeKernelsLayered::matrixVectorGeneric,
                            context,
                            state.workspace.wrapX,
                            state.workspace.wrapLogits,
                            w.asHalfFloatArray(),
                            config.dim(),
                            config.vocabularySize(),
                            localSize);
            case Q4_0 ->
                    logits.task(
                            "vocab_proj",
                            TransformerComputeKernelsQ4_0::matrixVectorGenericQ4_0,
                            context,
                            state.workspace.wrapX,
                            state.workspace.wrapLogits,
                            w.asByteArray(),
                            config.dim(),
                            config.vocabularySize(),
                            localSize);
            case Q4_1 ->
                    logits.task(
                            "vocab_proj",
                            TransformerComputeKernelsQ4_1::matrixVectorGenericQ4_1,
                            context,
                            state.workspace.wrapX,
                            state.workspace.wrapLogits,
                            w.asByteArray(),
                            config.dim(),
                            config.vocabularySize(),
                            localSize);
            case Q5_0 ->
                    logits.task(
                            "vocab_proj",
                            TransformerComputeKernelsQ5_0::matrixVectorGenericQ5_0,
                            context,
                            state.workspace.wrapX,
                            state.workspace.wrapLogits,
                            w.asByteArray(),
                            config.dim(),
                            config.vocabularySize(),
                            localSize);
            case Q4_K ->
                    logits.task(
                            "vocab_proj",
                            TransformerComputeKernelsQ4_K::matrixVectorGenericQ4_K,
                            context,
                            state.workspace.wrapX,
                            state.workspace.wrapLogits,
                            w.asByteArray(),
                            config.dim(),
                            config.vocabularySize(),
                            localSize);
            case Q5_K ->
                    logits.task(
                            "vocab_proj",
                            TransformerComputeKernelsQ5_K::matrixVectorGenericQ5_K,
                            context,
                            state.workspace.wrapX,
                            state.workspace.wrapLogits,
                            w.asByteArray(),
                            config.dim(),
                            config.vocabularySize(),
                            localSize);
            case Q6_K -> {
                if (warpQ6_KVocabulary()) {
                    warpVocabularyTaken = true;
                    logits.task(
                            "vocab_proj",
                            TransformerComputeKernelsQ6_K::matrixVectorQ6_KWarp,
                            context,
                            state.workspace.wrapX,
                            state.workspace.wrapLogits,
                            w.asByteArray(),
                            config.dim(),
                            config.vocabularySize());
                } else {
                    logits.task(
                            "vocab_proj",
                            TransformerComputeKernelsQ6_K::matrixVectorGenericQ6_K,
                            context,
                            state.workspace.wrapX,
                            state.workspace.wrapLogits,
                            w.asByteArray(),
                            config.dim(),
                            config.vocabularySize(),
                            localSize);
                }
            }
            default ->
                    throw new UnsupportedOperationException(
                            "the vocabulary projection is "
                                    + w.dataType()
                                    + ", for which there is no device kernel. It is not converted"
                                    + " to Q8_0 to get one: that would double what it occupies and"
                                    + " hide a missing kernel behind a memory cost.");
        }
    }

    // @formatter:on

    @Override
    public GridScheduler updateGridScheduler(GridScheduler tornadoForwardScheduler) {
        var logitsRMS = WorkerGridFactory.createRmsNormWorker(config.dim(), rmsLocalSize());
        int vocabThreads = LogitsWorkgroupPolicy.q8Threads();
        var vocabSizeRowMajor = config.vocabularySize() * vocabThreads;
        WorkerGrid vocabWorker =
                warpVocabularyTaken
                        ? WorkerGridFactory.genericWorker(
                                (config.vocabularySize() + Gemma4Kernels.WARP_ROWS_PER_GROUP - 1)
                                        / Gemma4Kernels.WARP_ROWS_PER_GROUP
                                        * 256,
                                256)
                        : simdgroupVocabularyTaken
                                ? WorkerGridFactory.genericWorker(
                                        (config.vocabularySize()
                                                        + TransformerComputeKernelsQ4_K
                                                                .SIMDGROUP_GROUP_ROWS
                                                        - 1)
                                                / TransformerComputeKernelsQ4_K.SIMDGROUP_GROUP_ROWS
                                                * 32
                                                * TransformerComputeKernelsQ4_K.SIMDGROUPS,
                                        32 * TransformerComputeKernelsQ4_K.SIMDGROUPS)
                                : WorkerGridFactory.genericWorker(vocabSizeRowMajor, vocabThreads);
        tornadoForwardScheduler.addWorkerGrid("logits.vocab_proj", vocabWorker);
        tornadoForwardScheduler.addWorkerGrid("logits.rms_reduce", rmsReduceWorker(logitsRMS));
        if (schedulerType == SchedulerType.NON_NVIDIA) {
            tornadoForwardScheduler.addWorkerGrid(
                    "logits.rms_finalize", WorkerGridFactory.createSingleWorker());
        }
        tornadoForwardScheduler.addWorkerGrid("logits.mapContextLogits", logitsRMS);
        if (deviceSample()) {
            WorkerGrid argmaxWorker = WorkerGridFactory.genericWorker(SAMPLE_LOCAL, SAMPLE_LOCAL);
            tornadoForwardScheduler.addWorkerGrid("logits.argmax_sample", argmaxWorker);
        }
        if (weights instanceof TornadoWeights tornadoWeights && packedVocabulary(tornadoWeights)) {
            tornadoForwardScheduler.addWorkerGrid(
                    "logits.vocab_quantize", PackedActivationTasks.quantizeWorker(config.dim()));
        }
        return tornadoForwardScheduler;
    }

    /** Local workgroup size for RMS norm: the weights' own ({@code Qwen2} needs a smaller one). */
    protected int rmsLocalSize() {
        return ((TornadoWeights) weights).logitsRmsLocalSize();
    }
}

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

import org.beehive.jitllm.backend.tornado.kernels.Qwen4ExpKernels;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernels;
import org.beehive.jitllm.backend.tornado.plan.UnifiedMemoryWeights;
import org.beehive.jitllm.backend.tornado.scheduling.SchedulerType;
import org.beehive.jitllm.backend.tornado.scheduling.WorkerGridFactory;
import org.beehive.jitllm.inference.state.Qwen4ExpState;
import org.beehive.jitllm.inference.weights.tornado.Qwen4ExpTornadoWeights;
import org.beehive.jitllm.inference.weights.tornado.TornadoWeights;
import org.beehive.jitllm.model.Configuration;
import org.beehive.jitllm.model.qwen4exp.Qwen4ExpHyperparameters;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;

// @formatter:off
/**
 * The {@code qwen4exp} logits: the output hyper-connection mixer collapses the wide residual the
 * last layer graph left into {@code wrapX}, and the vocabulary projection reads it as it is. There
 * is no final RMSNorm; the mixer's grouped norm is the model's last normalization.
 */
// @formatter:on
public class Qwen4ExpLogitsLayer extends PackedQ8_0LogitsLayer {

    private static final int SAMPLE_LOCAL = 256;

    public Qwen4ExpLogitsLayer(
            Qwen4ExpState state,
            Qwen4ExpTornadoWeights weights,
            Configuration config,
            String lastTaskGraphID,
            SchedulerType schedulerType) {
        super(state, weights, config, lastTaskGraphID, schedulerType);
    }

    /** The head's hyper-connection weights, whose types pick its projections' grids. */
    private Qwen4ExpTornadoWeights.HyperConnection head;

    /**
     * A Q8_0 output projection runs {@code Qwen4ExpKernels.matVecQ8_0WarpQuarter} on the FP32
     * activation, not the packed kernel's workgroup per row: 248320 rows of eight warp steps each.
     */
    @Override
    protected boolean familyProjectsQ8_0Packed() {
        return false;
    }

    @Override
    protected boolean quarterQ8_0Vocabulary() {
        return true;
    }

    private boolean deviceSample() {
        return state.executionPolicy().samplingResidency()
                == ExecutionPolicy.SamplingResidency.DEVICE;
    }

    @Override
    protected TaskGraph setupLogitsTaskGraph(TornadoWeights tornadoWeights, Configuration config) {
        var ws = state.workspace;
        Qwen4ExpHyperparameters hp = ((Qwen4ExpState) state).hyperparameters;
        Qwen4ExpTornadoWeights.HyperConnection head =
                ((Qwen4ExpTornadoWeights) tornadoWeights).hcHead;
        this.head = head;
        int dim = config.dim();
        int hc = hp.hcCount();
        int hcDim = hp.hcDim(dim);
        int lowRank = hp.hcLowRank();

        var logits = new TaskGraph(GraphNames.LOGITS);
        configureAdditionalConsumes(logits);
        logits.consumeFromDevice(
                lastTaskGraphID,
                ws.wrapX,
                ws.wrapHcResidual,
                ws.wrapHcNormed,
                ws.wrapHcLow,
                ws.wrapHcGate,
                ws.wrapQwen4TokenInfo);
        logits.transferToDevice(DataTransferMode.FIRST_EXECUTION, context, ws.wrapLogits);
        UnifiedMemoryWeights.upload(
                logits,
                ws,
                tornadoWeights.wclsByteArray.deviceArray(),
                head.norm().asFloatArray(),
                head.down(),
                head.up());

        logits.task(
                "head_norm",
                Qwen4ExpKernels::groupedRmsNorm,
                context,
                ws.wrapHcResidual,
                head.norm().asFloatArray(),
                ws.wrapHcNormed,
                dim,
                hc,
                config.rmsNormEps(),
                ws.wrapQwen4TokenInfo,
                Qwen4ExpTasks.NORM_LOCAL);
        Qwen4ExpTasks.matVec(
                logits,
                "head_down",
                context,
                head.down(),
                ws.wrapHcNormed,
                ws.wrapHcLow,
                hcDim,
                lowRank);
        logits.task(
                "head_act",
                Qwen4ExpKernels::lowActivate,
                context,
                ws.wrapHcLow,
                lowRank,
                1f / hc,
                ws.wrapQwen4TokenInfo);
        Qwen4ExpTasks.matVec(
                logits, "head_up", context, head.up(), ws.wrapHcLow, ws.wrapHcGate, lowRank, hcDim);
        logits.task(
                "head_collapse",
                Qwen4ExpKernels::collapseHead,
                context,
                ws.wrapHcNormed,
                ws.wrapHcGate,
                ws.wrapX,
                dim,
                hc);

        addVocabularyProjection(logits, tornadoWeights, config);

        if (deviceSample()) {
            logits.transferToDevice(DataTransferMode.FIRST_EXECUTION, ws.sampledToken);
            logits.task(
                    "argmax_sample",
                    TransformerComputeKernels::argmaxLogits,
                    context,
                    ws.wrapLogits,
                    ws.sampledToken,
                    config.vocabularySize(),
                    SAMPLE_LOCAL);
            logits.transferToHost(DataTransferMode.EVERY_EXECUTION, ws.sampledToken);
        } else {
            logits.transferToHost(DataTransferMode.EVERY_EXECUTION, ws.wrapLogits);
        }
        if (state.executionPolicy().hiddenStateToHost()) {
            logits.transferToHost(DataTransferMode.EVERY_EXECUTION, ws.wrapX);
        }
        configureAdditionalPersists(logits);
        return logits;
    }

    @Override
    public GridScheduler updateGridScheduler(GridScheduler scheduler) {
        super.updateGridScheduler(scheduler);
        Qwen4ExpHyperparameters hp = ((Qwen4ExpState) state).hyperparameters;
        int hc = hp.hcCount();
        Qwen4ExpTornadoWeights.HyperConnection head = this.head;
        scheduler.addWorkerGrid(
                "logits.head_norm", Qwen4ExpTasks.normGroups(hc, Qwen4ExpTasks.NORM_LOCAL));
        scheduler.addWorkerGrid(
                "logits.head_down",
                Qwen4ExpTasks.matVecGrid(head.down(), hp.hcDim(config.dim()), hp.hcLowRank()));
        scheduler.addWorkerGrid("logits.head_act", Qwen4ExpTasks.elementwise(hp.hcLowRank()));
        scheduler.addWorkerGrid(
                "logits.head_up",
                Qwen4ExpTasks.matVecGrid(head.up(), hp.hcLowRank(), hp.hcDim(config.dim())));
        scheduler.addWorkerGrid("logits.head_collapse", Qwen4ExpTasks.elementwise(config.dim()));
        if (deviceSample()) {
            scheduler.addWorkerGrid(
                    "logits.argmax_sample",
                    WorkerGridFactory.genericWorker(SAMPLE_LOCAL, SAMPLE_LOCAL));
        }
        return scheduler;
    }
}

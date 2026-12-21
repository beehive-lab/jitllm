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
package org.beehive.jitllm.backend.tornado.layers.museglimmer;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import org.beehive.jitllm.backend.tornado.kernels.MuseGlimmerKernels;
import org.beehive.jitllm.backend.tornado.layers.LlamaPrefillRegions;
import org.beehive.jitllm.backend.tornado.layers.TensorCoreBatchAttention;
import org.beehive.jitllm.backend.tornado.layers.type.fp16.prefill.LlamaFP16LayersBatchPrefillMMA;
import org.beehive.jitllm.backend.tornado.memory.BatchPrefillWorkspace;
import org.beehive.jitllm.backend.tornado.ops.Implementation;
import org.beehive.jitllm.backend.tornado.ops.Implementations;
import org.beehive.jitllm.backend.tornado.ops.Region;
import org.beehive.jitllm.backend.tornado.ops.Target;
import org.beehive.jitllm.backend.tornado.ops.WorkPlan;
import org.beehive.jitllm.backend.tornado.scheduling.WorkerGridFactory;
import org.beehive.jitllm.backend.tornado.tensor.TornadoTensor;
import org.beehive.jitllm.inference.state.MuseGlimmerState;
import org.beehive.jitllm.inference.weights.MuseGlimmerLayerWeights;
import org.beehive.jitllm.inference.weights.tornado.MuseGlimmerTornadoWeights;
import org.beehive.jitllm.model.museglimmer.MuseGlimmerConfiguration;
import org.beehive.jitllm.program.op.MatMul;
import org.beehive.jitllm.program.op.OperandRef;
import org.beehive.jitllm.program.op.Operation;
import org.beehive.jitllm.runtime.backend.DeviceCapabilities;
import org.beehive.jitllm.runtime.backend.DeviceCapability;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.beehive.jitllm.runtime.tensor.TensorRole;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.WorkerGrid;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;

// @formatter:off
/**
 * Muse Glimmer's batched prefill where the device has tensor cores (CUDA) or matrix fragments
 * (HIP): Llama's layer graphs, each projection decoded into FP16 before its GEMM, with the family's
 * own steps between them. Those are the embedding norm, the output gate's projection and its
 * sigmoid, the query and key norms, rotation on the sliding-window layers only, the attention
 * window, and the norm on each sub-layer's output.
 */
// @formatter:on
public final class MuseGlimmerLayersBatchPrefillMMA extends LlamaFP16LayersBatchPrefillMMA {

    private static final String GATE = "attnGate";

    public MuseGlimmerLayersBatchPrefillMMA(
            MuseGlimmerState state,
            MuseGlimmerTornadoWeights weights,
            MuseGlimmerConfiguration config,
            int batchSize) {
        super(state, weights, config, batchSize);
    }

    /** What these layers allocate for one session beyond the shared batch staging. */
    public static BatchPrefillWorkspace workspace(
            MuseGlimmerConfiguration config,
            DataType weights,
            int batchSize,
            ExecutionPolicy policy) {
        int rows = (batchSize + 127) & ~127;
        List<Region> regions =
                new ArrayList<>(
                        LlamaPrefillRegions.all(
                                LlamaPrefillRegions.of(
                                        config,
                                        batchSize,
                                        rows,
                                        false,
                                        true,
                                        (role, layer) -> weights)));
        for (int l = 0; l < config.numberOfLayers(); l++) {
            regions.add(new Region(l, "family", batchSize, List.of(gate(config, rows, weights))));
        }
        return WorkPlan.needs(
                        regions,
                        Implementations.dequantizingTensorCorePrefill(),
                        new Target(policy, DeviceCapabilities.of(DeviceCapability.TENSOR_CORE_MMA)))
                .plus(
                        TensorCoreBatchAttention.bytes(
                                config.queryDim(),
                                config.kvDim(),
                                config.headSize(),
                                config.numberOfHeads(),
                                rows,
                                config.contextLength()));
    }

    private static Operation gate(MuseGlimmerConfiguration config, int rows, DataType type) {
        return new MatMul(
                new OperandRef.Weight(GATE, TensorRole.OTHER),
                new OperandRef.Activation("attnIn"),
                new OperandRef.Activation(GATE),
                config.queryDim(),
                config.dim(),
                rows,
                type);
    }

    private MuseGlimmerConfiguration config() {
        return (MuseGlimmerConfiguration) config;
    }

    private MuseGlimmerLayerWeights<TornadoTensor> extra() {
        return ((MuseGlimmerTornadoWeights) weights).layers();
    }

    @Override
    protected List<Implementation> candidates() {
        return Implementations.dequantizingTensorCorePrefill();
    }

    @Override
    protected List<Operation> familyOperations(int l) {
        return List.of(gate(config(), paddedBatch, weights.tensor(TensorRole.OTHER, l).dataType()));
    }

    @Override
    protected Map<String, Object> familyActivations() {
        return Map.of(GATE, state.workspace.wrapAttnGateBatch);
    }

    @Override
    protected Object[] extraLayerWeights(int l) {
        var extra = extra();
        return new Object[] {
            extra.outputGate()[l].deviceArray(),
            extra.queryNorm()[l].asFloatArray(),
            extra.keyNorm()[l].asFloatArray(),
            extra.postAttentionNorm()[l].asFloatArray(),
            extra.postFeedForwardNorm()[l].asFloatArray()
        };
    }

    @Override
    protected int attentionWindow(int l) {
        return config().window(l);
    }

    @Override
    protected void atLayerStart(TaskGraph graph, int l) {
        if (l == 0) {
            graph.transferToDevice(
                    DataTransferMode.FIRST_EXECUTION, state.workspace.wrapAttnGateBatch);
            graph.task(
                    "batch_embedding_norm",
                    MuseGlimmerKernels::normalizeEmbedding,
                    context,
                    state.workspace.wrapXBatch,
                    batchSize,
                    config.dim(),
                    config.rmsNormEps());
        } else {
            graph.consumeFromDevice(
                    family.batchPrefillLayer(l - 1), state.workspace.wrapAttnGateBatch);
        }
    }

    @Override
    protected void afterQkvProjection(TaskGraph graph, int l) {
        emitFamilyOperations(graph, l);
    }

    @Override
    protected boolean familyRopeAndCache(TaskGraph graph, int l, int kvLayer) {
        var ws = state.workspace;
        var extra = extra();
        graph.task(
                "batch_rope_kv",
                MuseGlimmerKernels::normRotateCacheRows,
                context,
                ws.batchStartPosHolder,
                ws.qkvResultBatch,
                ws.qkvResultBatch,
                ws.qkvResultBatch,
                extra.queryNorm()[l].asFloatArray(),
                extra.keyNorm()[l].asFloatArray(),
                weights.freq_cis_realFlat.asFloatArray(),
                weights.freq_cis_imagFlat.asFloatArray(),
                ws.wrapKeyCacheFP16,
                ws.wrapValueCacheFP16,
                config.numberOfHeads() | config.numberOfKeyValueHeads() << 16,
                config.headSize(),
                config.queryDim() + 2 * config.kvDim(),
                config.rmsNormEps(),
                config().isSlidingWindowLayer(l) ? 1 : 0,
                kvLayer,
                ws.wrapBlockTable,
                state.kvBlockCfg,
                state.kvBlockStride);
        return true;
    }

    @Override
    protected void beforeAttentionOutputProjection(TaskGraph graph, int l) {
        graph.task(
                "batch_attn_gated",
                MuseGlimmerKernels::gateRowsFP16,
                context,
                state.workspace.attnOutFP16,
                state.workspace.wrapAttnGateBatch,
                batchSize * config.queryDim());
    }

    private void normalizeBranch(
            TaskGraph graph, String name, FloatArray branch, FloatArray weight) {
        graph.task(
                name,
                MuseGlimmerKernels::normalizeBranchRows,
                context,
                state.workspace.batchStartPosHolder,
                branch,
                state.workspace.wrapXBatch,
                weight,
                config.dim(),
                MuseGlimmerConfiguration.POST_NORM_EPS,
                0);
    }

    @Override
    protected void afterAttentionOutputProjection(TaskGraph graph, int l) {
        normalizeBranch(
                graph,
                "batch_attn_post_norm",
                state.workspace.woOut,
                extra().postAttentionNorm()[l].asFloatArray());
    }

    @Override
    protected void afterDownProjection(TaskGraph graph, int l) {
        normalizeBranch(
                graph,
                "batch_ffn_post_norm",
                state.workspace.w2Out,
                extra().postFeedForwardNorm()[l].asFloatArray());
    }

    @Override
    protected void addFamilyTaskGrids(GridScheduler scheduler, String p, int l) {
        int norm = MuseGlimmerKernels.NORM_LOCAL;
        int head = MuseGlimmerKernels.HEAD_LOCAL;
        WorkerGrid rows = WorkerGridFactory.genericWorker(batchSize * norm, norm);
        if (l == 0) {
            scheduler.addWorkerGrid(p + "batch_embedding_norm", rows);
        }
        scheduler.addWorkerGrid(
                p + "batch_rope_kv",
                WorkerGridFactory.genericWorker(
                        batchSize
                                * (config.numberOfHeads() + config.numberOfKeyValueHeads())
                                * head,
                        head));
        scheduler.addWorkerGrid(
                p + "batch_attn_gated",
                WorkerGridFactory.genericWorker(batchSize * config.queryDim(), norm));
        scheduler.addWorkerGrid(p + "batch_attn_post_norm", rows);
        scheduler.addWorkerGrid(p + "batch_ffn_post_norm", rows);
    }
}

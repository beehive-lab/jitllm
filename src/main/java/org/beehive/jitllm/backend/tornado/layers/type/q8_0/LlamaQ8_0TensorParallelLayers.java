package org.beehive.jitllm.backend.tornado.layers.type.q8_0;

import org.beehive.jitllm.backend.tornado.kernels.TensorParallelKernels;
import org.beehive.jitllm.backend.tornado.kernels.TransformerComputeKernelsLayered;
import org.beehive.jitllm.backend.tornado.layers.PackedActivationTasks;
import org.beehive.jitllm.backend.tornado.plan.UnifiedMemoryWeights;
import org.beehive.jitllm.backend.tornado.plan.prepacking.WeightPrepacker;
import org.beehive.jitllm.backend.tornado.scheduling.SchedulerType;
import org.beehive.jitllm.backend.tornado.scheduling.WorkerGridFactory;
import org.beehive.jitllm.backend.tornado.tensorparallel.TensorParallelCollectives;
import org.beehive.jitllm.inference.state.LlamaState;
import org.beehive.jitllm.inference.weights.tornado.LlamaTornadoWeights;
import org.beehive.jitllm.model.llama.LlamaConfiguration;
import org.beehive.jitllm.runtime.backend.TensorShard;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.WorkerGrid;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;

// @formatter:off
/**
 * One device's decode layers of a Llama model split by tensor ({@code --split-mode tensor}).
 *
 * <p>Built on the shard's configuration ({@code LlamaTensorShards.configuration}), so the RoPE,
 * key/value cache and attention tasks inherited from {@link LlamaQ8_0FFNLayers} run over the
 * device's own heads unchanged. The residual stream, its norms and the input of every projection
 * are the model's full width, taken from the model's configuration. A layer:
 *
 * <pre>
 *   x ── norm ──┬── q, k, v (own heads) ── RoPE, cache, attention ── wo (own columns) ──┐
 *               └── zero x, except on the first device ─────────────────── x += ───────┤
 *                                                                     all-reduce x ◀───┘
 *   x ── norm ──┬── gate, up (own hidden units) ── down (own columns) ─────────────────┐
 *               └── zero x, except on the first device ─────────────────── x += ───────┤
 *                                                                     all-reduce x ◀───┘
 * </pre>
 *
 * <p>The output projections add into the residual stream as they always do; every device but the
 * first zeroes its copy first, once the norm has read it, so the all-reduce gives each device the
 * stream plus every device's partial update, the stream counted once.
 *
 * <p>Every projection goes through {@code QuantizedProjections}, which takes the input and output
 * widths of each one explicitly; the fused all-Q8_0 kernels read both from one width.
 */
// @formatter:on
public final class LlamaQ8_0TensorParallelLayers extends LlamaQ8_0FFNLayers {

    /** The residual stream's width: the model's, not the shard's. */
    private final int fullDim;

    private final TensorShard shard;

    private final TensorParallelCollectives collectives;

    public LlamaQ8_0TensorParallelLayers(
            LlamaState state,
            LlamaTornadoWeights shardWeights,
            LlamaConfiguration shardConfig,
            LlamaConfiguration model,
            SchedulerType schedulerType,
            TensorShard shard,
            TensorParallelCollectives collectives) {
        super(
                state,
                shardWeights,
                shardConfig,
                schedulerType,
                0,
                shardConfig.numberOfLayers(),
                false);
        this.fullDim = model.dim();
        this.shard = shard;
        this.collectives = collectives;
        setupFFNLayers();
    }

    @Override
    protected boolean nativeLayer(int layerIndex) {
        return true;
    }

    // @formatter:off
    @Override
    protected TaskGraph appendFFNLayer(TaskGraph existing, int layerIndex) {
        boolean firstInGraph = existing == null;
        String tp = layerTaskPrefix(layerIndex);
        TaskGraph layer = firstInGraph ? new TaskGraph(layerGraphName(layerIndex)) : existing;

        // === Data setup, as LlamaQ8_0FFNLayers does it ===
        if (firstInGraph) {
            String wrapXSrc = predecessorGraphName(layerIndex);
            if (wrapXSrc != null) {
                layer.consumeFromDevice(wrapXSrc, state.workspace.wrapX);
            } else {
                layer.consumeFromDevice(state.workspace.wrapX);
            }
        }
        Object[] layerWeights = {
            weights.rms_att_weightLayered[layerIndex].asFloatArray(),
            weights.wqLayered[layerIndex],
            weights.wkLayered[layerIndex],
            weights.wvLayered[layerIndex],
            weights.woLayered[layerIndex],
            weights.rms_ffn_weightLayered[layerIndex].asFloatArray(),
            weights.w1Layered[layerIndex],
            weights.w2Layered[layerIndex],
            weights.w3Layered[layerIndex]
        };
        String weightSrc = weightSourceGraphName(layerIndex);
        layerWeights = UnifiedMemoryWeights.consume(layer, state.workspace, layerWeights);
        Object[][] binding = weightBinding(weightSrc, layerIndex, layerWeights);
        if (binding[0].length > 0) {
            layer.consumeFromDevice(weightSrc, WeightPrepacker.deviceArrays(binding[0]));
        }
        if (binding[1].length > 0) {
            state.workspace.prepacker.configureGraphInputs(
                    layer, state.workspace.prepacking, binding[1]);
        }
        if (firstInGraph) {
            layer = configureLayerDataTransfers(layer, layerIndex);
            bindAttentionScratch(layer, layerIndex);
            if (projections.packed()) {
                Object[] buffers = PackedActivationTasks.buffers(state.workspace);
                if (layerIndex == firstLayer) {
                    layer.transferToDevice(DataTransferMode.FIRST_EXECUTION, buffers);
                } else {
                    consume(layer, predecessorGraphName(layerIndex), buffers);
                }
            }
        }

        // === Attention: own heads ===
        rmsNorm(layer, tp + "attn_rms", state.workspace.temp);
        projections.rmsApply(
                layer,
                tp + "attn_rms_apply",
                weights.rms_att_weightLayered[layerIndex].asFloatArray(),
                state.workspace.temp);
        shareResidual(layer, tp + "attn_residual_share");
        projections.matvec(
                layer,
                tp + "q_proj",
                state.workspace.wrapQ,
                weights.wqLayered[layerIndex],
                fullDim,
                config.dim());
        projections.matvec(
                layer,
                tp + "k_proj",
                state.workspace.wrapK,
                weights.wkLayered[layerIndex],
                fullDim,
                config.kvDim());
        projections.matvec(
                layer,
                tp + "v_proj",
                state.workspace.wrapV,
                weights.wvLayered[layerIndex],
                fullDim,
                config.kvDim());
        ropeAndKeyValueCache(layer, layerIndex);
        configureAttention(layer, layerIndex);
        projections.residualMatvec(
                layer,
                tp + "attn_out_quantize",
                tp + "attn_output_proj",
                state.workspace.wrapXb,
                weights.woLayered[layerIndex],
                config.dim(),
                fullDim);
        collectives.addAllReduce(layer, tp + "attn_all_reduce", state.workspace.wrapX);

        // === FFN: own hidden units ===
        rmsNorm(layer, tp + "ffn_rms", state.workspace.tempFFN);
        projections.rmsApply(
                layer,
                tp + "ffn_rms_apply",
                weights.rms_ffn_weightLayered[layerIndex].asFloatArray(),
                state.workspace.tempFFN);
        shareResidual(layer, tp + "ffn_residual_share");
        projections.gateUp(
                layer,
                tp + "ffn_gate_up",
                weights.w1Layered[layerIndex],
                weights.w3Layered[layerIndex],
                fullDim,
                config.hiddenDim());
        projections.residualMatvec(
                layer,
                tp + "ffn_down_quantize",
                tp + "ffn_down_proj",
                state.workspace.wrapHb,
                weights.w2Layered[layerIndex],
                config.hiddenDim(),
                fullDim);
        collectives.addAllReduce(layer, tp + "ffn_all_reduce", state.workspace.wrapX);

        layer.persistOnDevice(state.workspace.wrapX);
        return layer;
    }

    // @formatter:on

    /** The RMS reduction of the full residual stream into {@code temp}. */
    private void rmsNorm(TaskGraph layer, String name, FloatArray temp) {
        layer.task(
                name + "_reduce",
                rmsReduceKernel(),
                context,
                temp,
                state.workspace.wrapX,
                fullDim,
                config.rmsNormEps(),
                state.localSize);
        if (shouldUseFinalNormalization()) {
            layer.task(
                    name + "_finalize",
                    TransformerComputeKernelsLayered::reductionFinalNormalization,
                    context,
                    temp,
                    fullDim,
                    config.rmsNormEps());
        }
    }

    /** All devices but the first zero their copy of the stream, once the norm has read it. */
    private void shareResidual(TaskGraph layer, String name) {
        if (!shard.leads()) {
            layer.task(name, TensorParallelKernels::zero, context, state.workspace.wrapX, fullDim);
        }
    }

    @Override
    public GridScheduler updateGridScheduler(GridScheduler scheduler) {
        WorkerGrid rmsReduceWorker =
                rmsReduceWorker(WorkerGridFactory.createRmsNormWorker(fullDim, 256));
        WorkerGrid rmsApplyWorker = projections.rmsApplyWorker(fullDim);
        int ropeThreads = config.dim() / 2;
        WorkerGrid ropeWorker =
                WorkerGridFactory.genericWorker(ropeThreads, Math.min(512, ropeThreads));
        int zeroLocal = 256;
        WorkerGrid zeroWorker =
                WorkerGridFactory.genericWorker(
                        (fullDim + zeroLocal - 1) / zeroLocal * zeroLocal, zeroLocal);
        for (int i = firstLayer; i < endLayer(config.numberOfLayers()); i++) {
            String l = layerGraphName(i) + "." + layerTaskPrefix(i);
            scheduler.addWorkerGrid(l + "attn_rms_reduce", rmsReduceWorker);
            scheduler.addWorkerGrid(l + "attn_rms_apply", rmsApplyWorker);
            scheduler.addWorkerGrid(l + "q_proj", projections.worker(config.dim()));
            scheduler.addWorkerGrid(l + "k_proj", projections.worker(config.kvDim()));
            scheduler.addWorkerGrid(l + "v_proj", projections.worker(config.kvDim()));
            scheduler.addWorkerGrid(l + "rope_and_kv_cache", ropeWorker);
            addAttentionWorkerGrids(scheduler, i);
            scheduler.addWorkerGrid(l + "attn_output_proj", projections.worker(fullDim));
            scheduler.addWorkerGrid(l + "ffn_rms_reduce", rmsReduceWorker);
            scheduler.addWorkerGrid(l + "ffn_rms_apply", rmsApplyWorker);
            projections.addGateUpGrids(
                    scheduler,
                    l,
                    "ffn_gate_up",
                    weights.w1Layered[i],
                    weights.w3Layered[i],
                    config.hiddenDim());
            scheduler.addWorkerGrid(l + "ffn_down_proj", projections.worker(fullDim));
            if (projections.packed()) {
                scheduler.addWorkerGrid(
                        l + "attn_out_quantize",
                        PackedActivationTasks.quantizeWorker(config.dim()));
                scheduler.addWorkerGrid(
                        l + "ffn_down_quantize",
                        PackedActivationTasks.quantizeWorker(config.hiddenDim()));
            }
            if (!shard.leads()) {
                scheduler.addWorkerGrid(l + "attn_residual_share", zeroWorker);
                scheduler.addWorkerGrid(l + "ffn_residual_share", zeroWorker);
            }
            addRmsFinalizeWorkers(scheduler, l);
        }
        projections.addGrids(scheduler);
        return scheduler;
    }
}

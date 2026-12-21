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
package org.beehive.jitllm.inference.state;

import org.beehive.jitllm.model.Configuration;
import org.beehive.jitllm.model.nemochonk.NemochonkConfiguration;
import org.beehive.jitllm.tensor.standard.ArrayFloatTensor;
import org.beehive.jitllm.tensor.standard.FloatTensor;

// @formatter:off
/**
 * A {@code nemochonk} session's host state.
 *
 * <p>Three kinds of memory, with three lifetimes:
 *
 * <ul>
 *   <li><b>Key/value caches</b>, for the attention blocks only and {@code null} on the recurrent
 *       ones, indexed by block. One 256-wide head per block, so they are small at any context.
 *   <li><b>Recurrent state</b>, for the delta-product blocks only: a convolution window and the
 *       delta-rule matrices, fixed in size and updated in place every token. {@link
 *       #resetSequenceState()} zeroes them; rewinding the position is not enough for these.
 *   <li><b>Scratch</b>, rewritten every token: the residual streams and every intermediate.
 * </ul>
 *
 * <p>The inherited fields are used as their names say: {@code x} is a sub-layer's normalized input,
 * {@code xb} the attention readout, {@code xb2} a sub-layer's output, {@code hb} a dense or shared
 * expert's hidden vector.
 */
// @formatter:on
public final class NemochonkState extends State {

    /** The residual streams, {@code streams × dim}, stream-major. */
    public final FloatTensor streams;

    /** The streams after a write, before they replace {@link #streams}. */
    public final FloatTensor streamsNext;

    /** The expert router's input, read from the streams before the mixer writes to them. */
    public final FloatTensor shortcut;

    public final FloatTensor[] convState;
    public final FloatTensor[] deltaState;

    /** The concatenated query, key and value projections, before the convolution. */
    public final FloatTensor recurrentQkv;

    public final FloatTensor recurrentConvOut;
    public final FloatTensor recurrentQuery;
    public final FloatTensor recurrentKeys;
    public final FloatTensor recurrentValues;
    public final FloatTensor recurrentGate;
    public final FloatTensor recurrentAlpha;
    public final FloatTensor recurrentBeta;
    public final FloatTensor recurrentOut;

    /** One update step's keys, values and betas, sliced out for the delta rule. */
    public final FloatTensor stepKey;

    public final FloatTensor stepValue;
    public final FloatTensor stepBeta;

    /** What the delta rule reads on steps that neither decay nor read out. */
    public final FloatTensor unitDecay;

    public final FloatTensor zeroQuery;

    public final FloatTensor routerScores;
    public final FloatTensor latent;
    public final FloatTensor latentSum;
    public final FloatTensor expertHidden;
    public final FloatTensor expertOut;
    public final FloatTensor sharedOut;
    public final int[] selectedExperts;
    public final float[] selectedExpertWeights;

    /**
     * Whether the state under construction allocates its device arrays: set around the constructor
     * by {@link #withDeviceArrays}, because {@code createStateFields} runs inside the {@code State}
     * constructor, before any field of this class is assigned.
     */
    private static final ThreadLocal<Boolean> DEVICE_FOR_CONSTRUCTION = new ThreadLocal<>();

    // @formatter:off
    /**
     * Builds a state that allocates its device arrays, or does not.
     *
     * @param device whether a device plan will be built for this session: whether the model's
     *     weights are device weights
     */
    // @formatter:on
    public static <T> T withDeviceArrays(boolean device, java.util.function.Supplier<T> build) {
        Boolean previous = DEVICE_FOR_CONSTRUCTION.get();
        DEVICE_FOR_CONSTRUCTION.set(device);
        try {
            return build.get();
        } finally {
            if (previous == null) {
                DEVICE_FOR_CONSTRUCTION.remove();
            } else {
                DEVICE_FOR_CONSTRUCTION.set(previous);
            }
        }
    }

    /**
     * Whether the device arrays are allocated: as the model handed in, and only otherwise from the
     * property the facade defaults its backend from.
     */
    private static boolean deviceInPlay() {
        Boolean handedIn = DEVICE_FOR_CONSTRUCTION.get();
        return handedIn != null
                ? handedIn
                : Boolean.parseBoolean(System.getProperty("use.tornadovm", "false"));
    }

    public NemochonkState(NemochonkConfiguration c, int batchsize) {
        super(c, batchsize);
        int dim = c.dim();
        this.streams = ArrayFloatTensor.allocate(c.streams() * dim);
        this.streamsNext = ArrayFloatTensor.allocate(c.streams() * dim);
        this.shortcut = ArrayFloatTensor.allocate(dim);

        int blocks = c.numberOfLayers();
        this.convState = new FloatTensor[blocks];
        this.deltaState = new FloatTensor[blocks];
        for (int b = 0; b < blocks; b++) {
            if (c.isRecurrent(b)) {
                convState[b] = ArrayFloatTensor.allocate(c.convStateSize());
                deltaState[b] = ArrayFloatTensor.allocate(c.deltaStateSize());
            }
        }
        int keyWidth = c.recurrentKeyWidth();
        int valueWidth = c.recurrentValueWidth();
        int steps = c.householderSteps();
        this.recurrentQkv = ArrayFloatTensor.allocate(c.recurrentConvChannels());
        this.recurrentConvOut = ArrayFloatTensor.allocate(c.recurrentConvChannels());
        this.recurrentQuery = ArrayFloatTensor.allocate(keyWidth);
        this.recurrentKeys = ArrayFloatTensor.allocate(steps * keyWidth);
        this.recurrentValues = ArrayFloatTensor.allocate(steps * valueWidth);
        this.recurrentGate = ArrayFloatTensor.allocate(valueWidth);
        this.recurrentAlpha = ArrayFloatTensor.allocate(c.recurrentHeads());
        this.recurrentBeta = ArrayFloatTensor.allocate(steps * c.recurrentHeads());
        this.recurrentOut = ArrayFloatTensor.allocate(valueWidth);
        this.stepKey = ArrayFloatTensor.allocate(keyWidth);
        this.stepValue = ArrayFloatTensor.allocate(valueWidth);
        this.stepBeta = ArrayFloatTensor.allocate(c.recurrentHeads());
        this.unitDecay = ArrayFloatTensor.allocate(c.recurrentHeads());
        unitDecay.fillInPlace(0, c.recurrentHeads(), 1f);
        this.zeroQuery = ArrayFloatTensor.allocate(keyWidth);

        this.routerScores = ArrayFloatTensor.allocate(Math.max(1, c.numberOfExperts()));
        this.latent = ArrayFloatTensor.allocate(Math.max(1, c.expertLatentDim()));
        this.latentSum = ArrayFloatTensor.allocate(Math.max(1, c.expertLatentDim()));
        // One slice per selected expert, so all of them can be computed in one parallel group.
        int used = Math.max(1, c.numberOfExpertsUsed());
        this.expertHidden = ArrayFloatTensor.allocate(Math.max(1, used * c.expertHiddenDim()));
        this.expertOut = ArrayFloatTensor.allocate(Math.max(1, used * c.expertLatentDim()));
        this.sharedOut = ArrayFloatTensor.allocate(dim);
        this.selectedExperts = new int[c.numberOfExpertsUsed()];
        this.selectedExpertWeights = new float[c.numberOfExpertsUsed()];
    }

    /**
     * Zeroes the recurrent state so a reused session does not continue the previous sequence.
     *
     * <p>The key/value caches are left alone: attention reads only up to the current position.
     */
    @Override
    public void resetSequenceState() {
        for (int b = 0; b < convState.length; b++) {
            if (convState[b] != null) {
                convState[b].fillInPlace(0, convState[b].size(), 0f);
                deltaState[b].fillInPlace(0, deltaState[b].size(), 0f);
            }
        }
        org.beehive.jitllm.backend.tornado.workspace.TornadoWorkspaces.zeroRecurrentState(
                workspace);
    }

    /** The convolution windows and delta-rule matrices, which a reset uploads after zeroing. */
    @Override
    public Object[] recurrentDeviceBuffers() {
        if (workspace.wrapConvState == null || workspace.wrapDeltaState == null) {
            return new Object[0];
        }
        return new Object[] {workspace.wrapConvState, workspace.wrapDeltaState};
    }

    @Override
    protected int batchQDim(Configuration config) {
        return config.queryDim();
    }

    @Override
    protected int batchKvDim(Configuration config) {
        return config.kvDim();
    }

    @Override
    protected StateFields createStateFields(Configuration configuration) {
        NemochonkConfiguration config = (NemochonkConfiguration) configuration;
        StateFields fields = new StateFields();
        int kvDim = config.kvDim();

        fields.x = ArrayFloatTensor.allocate(config.dim());
        fields.xb = ArrayFloatTensor.allocate(Math.max(config.queryDim(), config.dim()));
        fields.xb2 = ArrayFloatTensor.allocate(config.dim());
        fields.hb = ArrayFloatTensor.allocate(config.hiddenDim());
        fields.hb2 = ArrayFloatTensor.allocate(config.hiddenDim());
        fields.q = ArrayFloatTensor.allocate(config.queryDim());
        fields.k = ArrayFloatTensor.allocate(kvDim);
        fields.v = ArrayFloatTensor.allocate(kvDim);
        fields.att = ArrayFloatTensor.allocate(config.numberOfHeads(), config.contextLength());
        fields.logits = ArrayFloatTensor.allocate(config.vocabularySize());

        boolean device = deviceInPlay();
        int blocks = config.numberOfLayers();
        fields.keyCache = new FloatTensor[blocks];
        fields.valueCache = new FloatTensor[blocks];
        for (int b = 0; b < blocks; b++) {
            if (!config.isRecurrent(b)) {
                // The host cache only where the host runs; a device session keeps its own.
                int positions = device ? 1 : config.contextLength();
                fields.keyCache[b] = allocateKeyValue(positions, kvDim);
                fields.valueCache[b] = allocateKeyValue(positions, kvDim);
            }
        }
        if (device) {
            NemochonkDeviceWorkspace.allocate(this, config);
            // Sized by the attention blocks, addressed by their dense index. FP16 when the
            // storage options ask for it: the layers have kernels for both.
            fillKvFields(fields, config, kvDim, config.keyValueLayerCount(), true);
        }
        return fields;
    }
}

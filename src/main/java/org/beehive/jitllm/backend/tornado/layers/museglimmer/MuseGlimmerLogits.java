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

import org.beehive.jitllm.backend.tornado.kernels.MuseGlimmerKernels;
import org.beehive.jitllm.backend.tornado.layers.PackedActivationTasks;
import org.beehive.jitllm.backend.tornado.layers.QuantizedProjections;
import org.beehive.jitllm.backend.tornado.layers.type.q8_0.LogitsQ8_0Layer;
import org.beehive.jitllm.backend.tornado.layers.type.q8_0.decode.LogitsQ8_0LayerDecode;
import org.beehive.jitllm.backend.tornado.scheduling.SchedulerType;
import org.beehive.jitllm.backend.tornado.scheduling.WorkerGridFactory;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.inference.weights.Weights;
import org.beehive.jitllm.inference.weights.tornado.TornadoWeights;
import org.beehive.jitllm.model.Configuration;
import org.beehive.jitllm.model.museglimmer.MuseGlimmerConfiguration;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;

/**
 * Muse Glimmer's logits: the final norm and the vocabulary projection, then the logit scale and the
 * soft cap {@code cap * tanh(x / cap)}.
 */
public final class MuseGlimmerLogits {

    private static final String CAP_TASK = "logit_scale_cap";
    private static final int CAP_LOCAL = 64;

    private MuseGlimmerLogits() {}

    private static QuantizedProjections project(
            TaskGraph logits,
            KernelContext context,
            State state,
            TornadoWeights weights,
            MuseGlimmerConfiguration config) {
        QuantizedProjections projections =
                new QuantizedProjections(context, state.workspace, MuseGlimmerLayers.FLOAT_LOCAL)
                        .wide();
        projections.floatMatvec(
                logits,
                "vocab_proj",
                state.workspace.wrapX,
                state.workspace.wrapLogits,
                weights.wclsByteArray,
                config.dim(),
                config.vocabularySize());
        return projections;
    }

    private static void cap(
            TaskGraph logits, KernelContext context, State state, MuseGlimmerConfiguration config) {
        logits.task(
                CAP_TASK,
                MuseGlimmerKernels::scaleAndCapLogits,
                context,
                state.workspace.wrapLogits,
                config.logitScale(),
                config.finalLogitSoftcapping(),
                config.vocabularySize());
    }

    private static void grids(
            GridScheduler scheduler, QuantizedProjections projections, int vocabulary) {
        if (projections != null) {
            scheduler.addWorkerGrid("logits.vocab_proj", projections.worker(vocabulary));
            projections.addGrids(scheduler);
        }
        scheduler.addWorkerGrid(
                "logits." + CAP_TASK,
                WorkerGridFactory.genericWorker(
                        (vocabulary + CAP_LOCAL - 1) / CAP_LOCAL * CAP_LOCAL, CAP_LOCAL));
    }

    /** The single-token plan's logits. */
    public static final class Single extends LogitsQ8_0Layer {

        /** Set while the superclass builds the graph, so it has no initializer. */
        private QuantizedProjections projections;

        public Single(
                State state,
                Weights weights,
                Configuration config,
                String lastTaskGraphID,
                SchedulerType schedulerType) {
            super(state, weights, config, lastTaskGraphID, schedulerType);
        }

        @Override
        protected boolean familyProjectsQ8_0Packed() {
            return true;
        }

        @Override
        protected void configureAdditionalConsumes(TaskGraph logits) {
            if (packedVocabulary((TornadoWeights) weights)) {
                logits.consumeFromDevice(
                        lastTaskGraphID, PackedActivationTasks.buffers(state.workspace));
            }
        }

        @Override
        protected void addVocabularyProjection(
                TaskGraph logits, TornadoWeights weights, Configuration config) {
            MuseGlimmerConfiguration c = (MuseGlimmerConfiguration) config;
            if (packedVocabulary(weights)) {
                super.addVocabularyProjection(logits, weights, config);
            } else {
                projections = project(logits, context, state, weights, c);
            }
            cap(logits, context, state, c);
        }

        @Override
        public GridScheduler updateGridScheduler(GridScheduler scheduler) {
            super.updateGridScheduler(scheduler);
            grids(scheduler, projections, config.vocabularySize());
            return scheduler;
        }
    }

    /** The logits of the decode that follows a batched prefill, which pass the caches along. */
    public static final class Decode extends LogitsQ8_0LayerDecode {

        /** Set while the superclass builds the graph, so it has no initializer. */
        private QuantizedProjections projections;

        public Decode(
                State state,
                Weights weights,
                Configuration config,
                String lastTaskGraphID,
                SchedulerType schedulerType) {
            super(state, weights, config, lastTaskGraphID, schedulerType);
        }

        @Override
        protected boolean familyProjectsQ8_0Packed() {
            return true;
        }

        @Override
        protected void configureAdditionalConsumes(TaskGraph logits) {
            super.configureAdditionalConsumes(logits);
            if (packedVocabulary((TornadoWeights) weights)) {
                logits.consumeFromDevice(
                        lastTaskGraphID, PackedActivationTasks.buffers(state.workspace));
            }
        }

        @Override
        protected void addVocabularyProjection(
                TaskGraph logits, TornadoWeights weights, Configuration config) {
            MuseGlimmerConfiguration c = (MuseGlimmerConfiguration) config;
            if (packedVocabulary(weights)) {
                super.addVocabularyProjection(logits, weights, config);
            } else {
                projections = project(logits, context, state, weights, c);
            }
            cap(logits, context, state, c);
        }

        @Override
        public GridScheduler updateGridScheduler(GridScheduler scheduler) {
            super.updateGridScheduler(scheduler);
            grids(scheduler, projections, config.vocabularySize());
            return scheduler;
        }
    }
}

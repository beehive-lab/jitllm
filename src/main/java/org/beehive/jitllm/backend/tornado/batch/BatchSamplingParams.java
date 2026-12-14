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
package org.beehive.jitllm.backend.tornado.batch;

import org.beehive.jitllm.backend.tornado.kernels.BatchedSamplingKernels;
import org.beehive.jitllm.runtime.batch.BatchSlots;
import org.beehive.jitllm.runtime.batch.SlotSampling;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

/**
 * The per-slot sampling parameters the device sampler reads, as two small arrays bound once into
 * the batched plan and rewritten in place every step: a few hundred bytes cross to the device, and
 * the compiled kernel never changes.
 *
 * <p>Layout per slot, matching {@link BatchedSamplingKernels}: floats {@code [temperature, topP,
 * minP, 0]}, ints {@code [topK, seed low word, seed high word, step]}. An inactive slot is written
 * as greedy, so the sampler skips it and leaves the argmax.
 */
public final class BatchSamplingParams {

    private final int batchSize;
    private final FloatArray floats;
    private final IntArray ints;

    public BatchSamplingParams(int batchSize) {
        this.batchSize = batchSize;
        this.floats = new FloatArray(batchSize * BatchedSamplingKernels.FLOATS_PER_SLOT);
        this.ints = new IntArray(batchSize * BatchedSamplingKernels.INTS_PER_SLOT);
        for (int slot = 0; slot < batchSize; slot++) {
            write(slot, SlotSampling.GREEDY);
        }
    }

    /** Writes this step's parameters for every slot; inactive slots become greedy. */
    public void stage(BatchSlots batch) {
        if (batch.width() != batchSize) {
            throw new IllegalArgumentException(
                    "the batch is fixed at "
                            + batchSize
                            + " slots but "
                            + batch.width()
                            + " were given");
        }
        for (int slot = 0; slot < batchSize; slot++) {
            write(slot, batch.active()[slot] ? batch.sampling()[slot] : SlotSampling.GREEDY);
        }
    }

    private void write(int slot, SlotSampling s) {
        int f = slot * BatchedSamplingKernels.FLOATS_PER_SLOT;
        floats.set(f, s.temperature());
        floats.set(f + 1, s.topP());
        floats.set(f + 2, s.minP());
        floats.set(f + 3, 0f);
        int i = slot * BatchedSamplingKernels.INTS_PER_SLOT;
        ints.set(i, s.topK());
        ints.set(i + 1, (int) s.seed());
        ints.set(i + 2, (int) (s.seed() >>> 32));
        ints.set(i + 3, s.step());
    }

    public FloatArray floats() {
        return floats;
    }

    public IntArray ints() {
        return ints;
    }
}

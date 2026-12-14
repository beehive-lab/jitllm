/*
 * Copyright (c) 2024-2026, APT Group, Department of Computer Science,
 * The University of Manchester.
 *
 * Portions of this file are derived from Llama3.java
 * (https://github.com/mukel/llama3.java),
 * Copyright (c) 2024 Alfonso² Peterssen and Copyright (c) 2024 Andrej Karpathy.
 * Used under the MIT License; see the LICENSE file.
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
package org.beehive.jitllm.model.loader;

import org.beehive.jitllm.auxiliary.Pair;

/**
 * Precomputed rotary position frequencies, built once per model at load.
 *
 * <p><b>Load-time work, not an operation.</b> These tables are computed from the model's
 * configuration before any forward pass runs and are then read as an ordinary weight, in the {@code
 * ROPE_FREQUENCIES} role. The rotation itself is {@code program.op.RoPE}; this is the table it
 * reads.
 */
public final class RopeFrequencies {
    /** The plain table: pair {@code i} of a head rotates at {@code theta^(-2i/headSize)}. */
    public static Pair<float[], float[]> precomputeFreqsCis(
            int contextLength, int headSize, double theta) {
        return precomputeFreqsCis(contextLength, headSize, theta, null);
    }

    /**
     * The table with each pair's base frequency divided by its entry in {@code freqFactors}, as
     * llama.cpp applies a GGUF's {@code rope_freqs.weight} tensor ({@code ggml_rope_ext}'s {@code
     * freq_factors}). That tensor is how a GGUF carries Llama 3.1/3.2's "llama3" long-context
     * scaling (factors of 1 for the high-frequency pairs, the scale factor - 32 - for the
     * low-frequency ones, and a smooth ramp between) and Gemma 4's partial rotation (factors of
     * 1e30, which stop a pair rotating).
     *
     * @param freqFactors one divisor per rotated pair ({@code headSize / 2} of them), or {@code
     *     null} for none
     */
    public static Pair<float[], float[]> precomputeFreqsCis(
            int contextLength, int headSize, double theta, float[] freqFactors) {
        assert headSize % 2 == 0;
        if (freqFactors != null && freqFactors.length != headSize / 2) {
            throw new IllegalArgumentException(
                    "rope frequency factors: expected "
                            + headSize / 2
                            + " (one per rotated pair of a "
                            + headSize
                            + "-wide head), got "
                            + freqFactors.length);
        }
        float[] cr = new float[contextLength * (headSize / 2)];
        float[] ci = new float[contextLength * (headSize / 2)];
        int n = 0;
        for (int pos = 0; pos < contextLength; ++pos) {
            for (int i = 0; i < headSize; i += 2) {
                float freq = (float) (1.0 / Math.pow(theta, i / (double) headSize));
                if (freqFactors != null) {
                    freq = freq / freqFactors[i / 2];
                }
                float val = pos * freq;
                cr[n] = (float) Math.cos(val);
                ci[n] = (float) Math.sin(val);
                n++;
            }
        }
        assert contextLength * (headSize / 2) == n;
        return new Pair<>(cr, ci);
    }

    public static Pair<float[], float[]> precomputeFreqsCisYaRN(
            int contextLength,
            int headSize,
            double theta,
            float factor,
            float betaFast,
            float betaSlow,
            float logMultiplier,
            int originalContextLength) {
        assert headSize % 2 == 0;
        float[] cr = new float[contextLength * (headSize / 2)];
        float[] ci = new float[contextLength * (headSize / 2)];

        float freqScale = 1.0f / factor;

        // Compute correlation dimensions for ramp interpolation
        float corrDim0 = yarnCorrDim(headSize, originalContextLength, betaFast, (float) theta);
        float corrDim1 = yarnCorrDim(headSize, originalContextLength, betaSlow, (float) theta);

        // Compute mscale (attention scaling for extended context)
        // Formula: mscale = 0.1 * logMultiplier * log(factor) + 1.0
        float mscale =
                logMultiplier > 0
                        ? 1.0f + 0.1f * logMultiplier * (float) Math.log(1.0f / freqScale)
                        : 1.0f;

        int n = 0;
        for (int pos = 0; pos < contextLength; ++pos) {
            for (int i = 0; i < headSize; i += 2) {
                float freqExtrap = (float) (1.0 / Math.pow(theta, i / (double) headSize));
                float freqInterp = freqScale * freqExtrap;

                float rampMix = yarnRamp(corrDim0, corrDim1, i / 2);
                float freq = freqInterp * (1.0f - rampMix) + freqExtrap * rampMix;

                float val = pos * freq;
                cr[n] = (float) Math.cos(val) * mscale;
                ci[n] = (float) Math.sin(val) * mscale;
                n++;
            }
        }
        assert contextLength * (headSize / 2) == n;
        return new Pair<>(cr, ci);
    }

    private static float yarnCorrDim(int nDims, int nCtxOrig, float nRot, float base) {
        return nDims
                * (float) Math.log(nCtxOrig / (nRot * 2.0f * (float) Math.PI))
                / (2.0f * (float) Math.log(base));
    }

    private static float yarnRamp(float low, float high, int i0) {
        float y = (i0 - low) / Math.max(0.001f, high - low);
        return 1.0f - Math.min(1.0f, Math.max(0.0f, y));
    }
}

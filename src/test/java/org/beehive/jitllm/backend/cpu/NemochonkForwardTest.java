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
package org.beehive.jitllm.backend.cpu;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import org.beehive.jitllm.inference.state.NemochonkState;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.inference.weights.standard.NemochonkStandardWeights;
import org.beehive.jitllm.inference.weights.standard.NemochonkStandardWeights.Attention;
import org.beehive.jitllm.inference.weights.standard.NemochonkStandardWeights.Block;
import org.beehive.jitllm.inference.weights.standard.NemochonkStandardWeights.DeltaProduct;
import org.beehive.jitllm.inference.weights.standard.NemochonkStandardWeights.Dense;
import org.beehive.jitllm.inference.weights.standard.NemochonkStandardWeights.Experts;
import org.beehive.jitllm.inference.weights.standard.NemochonkStandardWeights.StreamConnection;
import org.beehive.jitllm.model.nemochonk.NemochonkConfiguration;
import org.beehive.jitllm.model.nemochonk.NemochonkConfiguration.FeedForward;
import org.beehive.jitllm.model.nemochonk.NemochonkConfiguration.Mixer;
import org.beehive.jitllm.runtime.policy.StorageOptions;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.beehive.jitllm.tensor.standard.ArrayFloatTensor;
import org.beehive.jitllm.tensor.standard.FloatTensor;
import org.junit.Test;

/**
 * Mistral 5's host forward pass on a tiny synthetic model, against a reference written here from
 * the equations alone: plain double arrays, no {@code CpuOperations}.
 *
 * <p>The model has every block kind the real one has — a delta-product block with no feed-forward,
 * attention with experts, a delta-product block with experts, one with a dense feed-forward — and a
 * second attention block, so each attention block is seen to keep its own cache. The query is wider
 * than the model, the delta-product keys wider than its values, and the squared ReLU's clamp and
 * the decay's floor are both low enough to be reached.
 */
public class NemochonkForwardTest {

    private static final Mixer M = Mixer.DELTA_PRODUCT;
    private static final Mixer A = Mixer.ATTENTION;

    static NemochonkConfiguration tinyConfiguration() {
        return new NemochonkConfiguration(
                "FP16",
                24,
                new Mixer[] {M, A, M, M, A},
                new FeedForward[] {
                    FeedForward.NONE,
                    FeedForward.EXPERTS,
                    FeedForward.EXPERTS,
                    FeedForward.DENSE,
                    FeedForward.EXPERTS
                },
                4,
                8,
                20,
                6,
                2,
                10,
                12,
                2.5f,
                true,
                2,
                8,
                4,
                4,
                3,
                -0.4f,
                3,
                3f,
                16,
                32,
                1 << 20,
                16,
                1e-5f);
    }

    /** The synthetic weights, kept as plain arrays for the reference and wrapped for the engine. */
    static final class Fixture {
        final NemochonkConfiguration c;
        final Random random;
        final List<float[]> all = new ArrayList<>();
        float[] embeddings, headRead, outputNorm, output;
        float[][] attnNorm, attnRead, attnWrite, attnMix;
        float[][] ffnNorm, ffnRead, ffnWrite, ffnMix;
        float[][] wq, wk, wv, wg, wo, conv, alpha, beta, a, dtBias, ssmNorm;
        float[][] aq, ak, av, ao;
        float[][] denseUp, denseDown;
        float[][] moeRead, preExpNorm, router, bias, latentDown, latentUp, routedNorm;
        float[][] expUp, expDown, shUp, shDown;

        Fixture(NemochonkConfiguration c, long seed) {
            this.c = c;
            this.random = new Random(seed);
            int n = c.numberOfLayers();
            int dim = c.dim();
            int s = c.streams();
            embeddings = gaussian(c.vocabularySize() * dim, 1.0);
            headRead = uniform(s, 0.1, 1.0);
            outputNorm = uniform(dim, 0.5, 1.5);
            output = gaussian(c.vocabularySize() * dim, 0.3);
            attnNorm = new float[n][];
            attnRead = new float[n][];
            attnWrite = new float[n][];
            attnMix = new float[n][];
            ffnNorm = new float[n][];
            ffnRead = new float[n][];
            ffnWrite = new float[n][];
            ffnMix = new float[n][];
            wq = new float[n][];
            wk = new float[n][];
            wv = new float[n][];
            wg = new float[n][];
            wo = new float[n][];
            conv = new float[n][];
            alpha = new float[n][];
            beta = new float[n][];
            a = new float[n][];
            dtBias = new float[n][];
            ssmNorm = new float[n][];
            aq = new float[n][];
            ak = new float[n][];
            av = new float[n][];
            ao = new float[n][];
            denseUp = new float[n][];
            denseDown = new float[n][];
            moeRead = new float[n][];
            preExpNorm = new float[n][];
            router = new float[n][];
            bias = new float[n][];
            latentDown = new float[n][];
            latentUp = new float[n][];
            routedNorm = new float[n][];
            expUp = new float[n][];
            expDown = new float[n][];
            shUp = new float[n][];
            shDown = new float[n][];
            for (int b = 0; b < n; b++) {
                attnNorm[b] = uniform(dim, 0.5, 1.5);
                attnRead[b] = uniform(s, 0.1, 1.0);
                attnWrite[b] = uniform(s, 0.2, 1.8);
                attnMix[b] = mix(s);
                if (c.isRecurrent(b)) {
                    int keyW = c.recurrentKeyWidth();
                    int valueW = c.recurrentValueWidth();
                    int steps = c.householderSteps();
                    int heads = c.recurrentHeads();
                    wq[b] = gaussian(keyW * dim, 0.3);
                    wk[b] = gaussian(steps * keyW * dim, 0.3);
                    wv[b] = gaussian(steps * valueW * dim, 0.3);
                    wg[b] = gaussian(valueW * dim, 0.3);
                    wo[b] = gaussian(dim * valueW, 0.3);
                    conv[b] = gaussian(c.recurrentConvChannels() * c.convKernel(), 0.5);
                    alpha[b] = gaussian(heads * dim, 0.3);
                    beta[b] = gaussian(steps * heads * dim, 0.3);
                    a[b] = uniform(heads, -2.0, -0.05);
                    dtBias[b] = gaussian(heads, 0.5);
                    ssmNorm[b] = uniform(valueW, 0.5, 1.5);
                } else {
                    aq[b] = gaussian(c.queryDim() * dim, 0.3);
                    ak[b] = gaussian(c.headSize() * dim, 0.3);
                    av[b] = gaussian(c.headSize() * dim, 0.3);
                    ao[b] = gaussian(dim * c.queryDim(), 0.3);
                }
                if (c.feedForward(b) != FeedForward.NONE) {
                    ffnNorm[b] = uniform(dim, 0.5, 1.5);
                    ffnRead[b] = uniform(s, 0.1, 1.0);
                    ffnWrite[b] = uniform(s, 0.2, 1.8);
                    ffnMix[b] = mix(s);
                }
                if (c.feedForward(b) == FeedForward.DENSE) {
                    denseUp[b] = gaussian(c.denseHiddenDim() * dim, 0.4);
                    denseDown[b] = gaussian(dim * c.denseHiddenDim(), 0.3);
                } else if (c.feedForward(b) == FeedForward.EXPERTS) {
                    int e = c.numberOfExperts();
                    int hidden = c.expertHiddenDim();
                    int latent = c.expertLatentDim();
                    moeRead[b] = uniform(s, 0.1, 1.0);
                    preExpNorm[b] = uniform(dim, 0.5, 1.5);
                    router[b] = gaussian(e * dim, 0.4);
                    bias[b] = gaussian(e, 0.2);
                    latentDown[b] = gaussian(latent * dim, 0.3);
                    latentUp[b] = gaussian(dim * latent, 0.3);
                    routedNorm[b] = uniform(latent, 0.5, 1.5);
                    expUp[b] = gaussian(e * hidden * latent, 0.4);
                    expDown[b] = gaussian(e * latent * hidden, 0.3);
                    shUp[b] = gaussian(hidden * dim, 0.4);
                    shDown[b] = gaussian(dim * hidden, 0.3);
                }
            }
        }

        private float[] gaussian(int size, double scale) {
            float[] v = new float[size];
            for (int i = 0; i < size; i++) {
                v[i] = (float) (random.nextGaussian() * scale);
            }
            return v;
        }

        private float[] uniform(int size, double lo, double hi) {
            float[] v = new float[size];
            for (int i = 0; i < size; i++) {
                v[i] = (float) (lo + (hi - lo) * random.nextDouble());
            }
            return v;
        }

        /** Near the identity but not diagonal, so every stream reads every other. */
        private float[] mix(int s) {
            float[] m = new float[s * s];
            for (int i = 0; i < s; i++) {
                for (int k = 0; k < s; k++) {
                    m[i * s + k] = (float) ((i == k ? 0.9 : 0.0) + 0.05 * random.nextGaussian());
                }
            }
            return m;
        }

        private static FloatTensor t(float[] values) {
            return values == null ? null : new ArrayFloatTensor(values.clone());
        }

        NemochonkStandardWeights weights() {
            Block[] blocks = new Block[c.numberOfLayers()];
            for (int b = 0; b < blocks.length; b++) {
                DeltaProduct deltaProduct =
                        c.isRecurrent(b)
                                ? new DeltaProduct(
                                        t(wq[b]),
                                        t(wk[b]),
                                        t(wv[b]),
                                        t(wg[b]),
                                        t(wo[b]),
                                        t(conv[b]),
                                        t(alpha[b]),
                                        t(beta[b]),
                                        t(a[b]),
                                        t(dtBias[b]),
                                        t(ssmNorm[b]))
                                : null;
                Attention attention =
                        c.isRecurrent(b)
                                ? null
                                : new Attention(t(aq[b]), t(ak[b]), t(av[b]), t(ao[b]));
                boolean ffn = c.feedForward(b) != FeedForward.NONE;
                Dense dense =
                        c.feedForward(b) == FeedForward.DENSE
                                ? new Dense(t(denseUp[b]), t(denseDown[b]))
                                : null;
                Experts experts =
                        c.feedForward(b) == FeedForward.EXPERTS
                                ? new Experts(
                                        t(moeRead[b]),
                                        t(preExpNorm[b]),
                                        t(router[b]),
                                        t(bias[b]),
                                        t(latentDown[b]),
                                        t(latentUp[b]),
                                        t(routedNorm[b]),
                                        t(expUp[b]),
                                        t(expDown[b]),
                                        t(shUp[b]),
                                        t(shDown[b]))
                                : null;
                blocks[b] =
                        new Block(
                                t(attnNorm[b]),
                                new StreamConnection(
                                        t(attnRead[b]), t(attnWrite[b]), t(attnMix[b])),
                                deltaProduct,
                                attention,
                                ffn ? t(ffnNorm[b]) : null,
                                ffn
                                        ? new StreamConnection(
                                                t(ffnRead[b]), t(ffnWrite[b]), t(ffnMix[b]))
                                        : null,
                                dense,
                                experts);
            }
            return new NemochonkStandardWeights(
                    t(embeddings), blocks, t(headRead), t(outputNorm), t(output), DataType.F32);
        }
    }

    // ---------------------------------------------------------------------------------------
    // The reference: the equations, in double precision, with nothing shared with the engine.
    // ---------------------------------------------------------------------------------------

    static final class Reference {
        final Fixture f;
        final NemochonkConfiguration c;
        final double[][] streams;
        final double[][][] window;
        final double[][][][] state;
        final List<List<double[]>> keys = new ArrayList<>();
        final List<List<double[]>> values = new ArrayList<>();
        int decaysFloored;
        int activationsClamped;

        Reference(Fixture f) {
            this.f = f;
            this.c = f.c;
            int n = c.numberOfLayers();
            streams = new double[c.streams()][c.dim()];
            window = new double[n][][];
            state = new double[n][][][];
            for (int b = 0; b < n; b++) {
                keys.add(new ArrayList<>());
                values.add(new ArrayList<>());
                if (c.isRecurrent(b)) {
                    window[b] = new double[c.recurrentConvChannels()][c.convKernel() - 1];
                    state[b] =
                            new double[c.recurrentHeads()][c.recurrentKeyDim()]
                                    [c.recurrentValueDim()];
                }
            }
        }

        static double[] matVec(float[] w, double[] x, int rows, int cols, int base) {
            double[] out = new double[rows];
            for (int r = 0; r < rows; r++) {
                double sum = 0;
                for (int k = 0; k < cols; k++) {
                    sum += w[base + r * cols + k] * x[k];
                }
                out[r] = sum;
            }
            return out;
        }

        static double[] matVec(float[] w, double[] x, int rows, int cols) {
            return matVec(w, x, rows, cols, 0);
        }

        double[] rmsNorm(double[] x, float[] weight) {
            double ss = 0;
            for (double v : x) {
                ss += v * v;
            }
            double inv = 1 / Math.sqrt(ss / x.length + c.rmsNormEps());
            double[] out = new double[x.length];
            for (int i = 0; i < x.length; i++) {
                out[i] = weight[i] * x[i] * inv;
            }
            return out;
        }

        static double sigmoid(double x) {
            return 1 / (1 + Math.exp(-x));
        }

        static double silu(double x) {
            return x * sigmoid(x);
        }

        double squaredRelu(double x) {
            if (x > c.reluClamp()) {
                activationsClamped++;
            }
            double clamped = c.reluClamp() * Math.tanh(x / c.reluClamp());
            double r = Math.max(clamped, 0);
            return r * r;
        }

        double[] read(float[] w, float[] norm) {
            double[] sum = new double[c.dim()];
            for (int s = 0; s < c.streams(); s++) {
                for (int i = 0; i < c.dim(); i++) {
                    sum[i] += w[s] * streams[s][i];
                }
            }
            return rmsNorm(sum, norm);
        }

        void write(float[] w, float[] mix, double[] y) {
            int n = c.streams();
            double[][] next = new double[n][c.dim()];
            for (int m = 0; m < n; m++) {
                for (int i = 0; i < c.dim(); i++) {
                    double v = w[m] * y[i];
                    for (int k = 0; k < n; k++) {
                        v += mix[m * n + k] * streams[k][i];
                    }
                    next[m][i] = v;
                }
            }
            for (int m = 0; m < n; m++) {
                streams[m] = next[m];
            }
        }

        double[] forward(int token, int position) {
            int dim = c.dim();
            for (int s = 0; s < c.streams(); s++) {
                for (int i = 0; i < dim; i++) {
                    streams[s][i] = f.embeddings[token * dim + i];
                }
            }
            for (int b = 0; b < c.numberOfLayers(); b++) {
                double[] x = read(f.attnRead[b], f.attnNorm[b]);
                double[] shortcut =
                        c.feedForward(b) == FeedForward.EXPERTS
                                ? read(f.moeRead[b], f.preExpNorm[b])
                                : null;
                double[] y = c.isRecurrent(b) ? deltaProduct(b, x) : attention(b, x, position);
                write(f.attnWrite[b], f.attnMix[b], y);
                if (c.feedForward(b) != FeedForward.NONE) {
                    double[] x2 = read(f.ffnRead[b], f.ffnNorm[b]);
                    double[] y2 =
                            c.feedForward(b) == FeedForward.EXPERTS
                                    ? experts(b, x2, shortcut)
                                    : dense(b, x2);
                    write(f.ffnWrite[b], f.ffnMix[b], y2);
                }
            }
            double[] h = read(f.headRead, f.outputNorm);
            return matVec(f.output, h, c.vocabularySize(), dim);
        }

        double[] deltaProduct(int b, double[] x) {
            int dim = c.dim();
            int heads = c.recurrentHeads();
            int keyDim = c.recurrentKeyDim();
            int valueDim = c.recurrentValueDim();
            int keyW = c.recurrentKeyWidth();
            int valueW = c.recurrentValueWidth();
            int steps = c.householderSteps();
            int kernel = c.convKernel();

            double[] q = matVec(f.wq[b], x, keyW, dim);
            double[] k = matVec(f.wk[b], x, steps * keyW, dim);
            double[] v = matVec(f.wv[b], x, steps * valueW, dim);
            double[] qkv = new double[c.recurrentConvChannels()];
            System.arraycopy(q, 0, qkv, 0, keyW);
            System.arraycopy(k, 0, qkv, keyW, steps * keyW);
            System.arraycopy(v, 0, qkv, keyW + steps * keyW, steps * valueW);

            double[] conv = new double[qkv.length];
            for (int ch = 0; ch < qkv.length; ch++) {
                double sum = 0;
                for (int t = 0; t < kernel - 1; t++) {
                    sum += f.conv[b][ch * kernel + t] * window[b][ch][t];
                }
                sum += f.conv[b][ch * kernel + kernel - 1] * qkv[ch];
                conv[ch] = silu(sum);
                for (int t = 0; t + 1 < kernel - 1; t++) {
                    window[b][ch][t] = window[b][ch][t + 1];
                }
                window[b][ch][kernel - 2] = qkv[ch];
            }

            double[][] qh = new double[heads][keyDim];
            double[][][] kh = new double[steps][heads][keyDim];
            double[][][] vh = new double[steps][heads][valueDim];
            for (int h = 0; h < heads; h++) {
                for (int i = 0; i < keyDim; i++) {
                    qh[h][i] = conv[h * keyDim + i];
                }
                l2Normalize(qh[h]);
                for (int i = 0; i < keyDim; i++) {
                    qh[h][i] /= Math.sqrt(keyDim);
                }
            }
            for (int j = 0; j < steps; j++) {
                for (int h = 0; h < heads; h++) {
                    for (int i = 0; i < keyDim; i++) {
                        kh[j][h][i] = conv[keyW + j * keyW + h * keyDim + i];
                    }
                    l2Normalize(kh[j][h]);
                    for (int i = 0; i < valueDim; i++) {
                        vh[j][h][i] = conv[keyW * (1 + steps) + j * valueW + h * valueDim + i];
                    }
                }
            }

            double[] betaLogits = matVec(f.beta[b], x, steps * heads, dim);
            double[] alphaLogits = matVec(f.alpha[b], x, heads, dim);
            double[] gate = matVec(f.wg[b], x, valueW, dim);
            double[] o = new double[valueW];
            for (int h = 0; h < heads; h++) {
                double sp = Math.log1p(Math.exp(alphaLogits[h] + f.dtBias[b][h]));
                double g = sp * f.a[b][h];
                if (c.decayMin() < 0) {
                    if (g < c.decayMin()) {
                        decaysFloored++;
                    }
                    g = Math.min(Math.max(g, c.decayMin()), 0);
                }
                double decay = Math.exp(g);
                double[][] s = state[b][h];
                for (int j = 0; j < steps; j++) {
                    double bt = sigmoid(betaLogits[j * heads + h]);
                    double d = j == 0 ? decay : 1;
                    double[] predicted = new double[valueDim];
                    for (int i = 0; i < keyDim; i++) {
                        for (int m = 0; m < valueDim; m++) {
                            s[i][m] *= d;
                            predicted[m] += s[i][m] * kh[j][h][i];
                        }
                    }
                    for (int i = 0; i < keyDim; i++) {
                        for (int m = 0; m < valueDim; m++) {
                            s[i][m] += kh[j][h][i] * (vh[j][h][m] - predicted[m]) * bt;
                        }
                    }
                }
                double ss = 0;
                for (int m = 0; m < valueDim; m++) {
                    double read = 0;
                    for (int i = 0; i < keyDim; i++) {
                        read += s[i][m] * qh[h][i];
                    }
                    double gated = read * silu(gate[h * valueDim + m]);
                    o[h * valueDim + m] = gated;
                    ss += gated * gated;
                }
                double inv = 1 / Math.sqrt(ss / valueDim + c.rmsNormEps());
                for (int m = 0; m < valueDim; m++) {
                    o[h * valueDim + m] *= inv * f.ssmNorm[b][h * valueDim + m];
                }
            }
            return matVec(f.wo[b], o, dim, valueW);
        }

        static void l2Normalize(double[] v) {
            double ss = 0;
            for (double e : v) {
                ss += e * e;
            }
            double inv = 1 / Math.sqrt(ss + NemochonkForward.L2_NORM_EPS);
            for (int i = 0; i < v.length; i++) {
                v[i] *= inv;
            }
        }

        double[] attention(int b, double[] x, int position) {
            int dim = c.dim();
            int headSize = c.headSize();
            double[] q = matVec(f.aq[b], x, c.queryDim(), dim);
            double[] k = matVec(f.ak[b], x, headSize, dim);
            double[] v = matVec(f.av[b], x, headSize, dim);
            List<double[]> kc = keys.get(b);
            List<double[]> vc = values.get(b);
            while (kc.size() <= position) {
                kc.add(null);
                vc.add(null);
            }
            kc.set(position, k);
            vc.set(position, v);
            double[] out = new double[c.queryDim()];
            for (int h = 0; h < c.numberOfHeads(); h++) {
                double[] scores = new double[position + 1];
                double max = Double.NEGATIVE_INFINITY;
                for (int t = 0; t <= position; t++) {
                    double dot = 0;
                    for (int i = 0; i < headSize; i++) {
                        dot += q[h * headSize + i] * kc.get(t)[i];
                    }
                    scores[t] = dot / Math.sqrt(headSize);
                    max = Math.max(max, scores[t]);
                }
                double sum = 0;
                for (int t = 0; t <= position; t++) {
                    scores[t] = Math.exp(scores[t] - max);
                    sum += scores[t];
                }
                for (int t = 0; t <= position; t++) {
                    for (int i = 0; i < headSize; i++) {
                        out[h * headSize + i] += scores[t] / sum * vc.get(t)[i];
                    }
                }
            }
            return matVec(f.ao[b], out, dim, c.queryDim());
        }

        double[] experts(int b, double[] x, double[] shortcut) {
            int dim = c.dim();
            int e = c.numberOfExperts();
            int used = c.numberOfExpertsUsed();
            int hidden = c.expertHiddenDim();
            int latentDim = c.expertLatentDim();

            double[] p = matVec(f.router[b], shortcut, e, dim);
            for (int i = 0; i < e; i++) {
                p[i] = sigmoid(p[i]);
            }
            boolean[] taken = new boolean[e];
            int[] ids = new int[used];
            double total = 0;
            for (int i = 0; i < used; i++) {
                int best = -1;
                for (int j = 0; j < e; j++) {
                    if (!taken[j]
                            && (best < 0 || p[j] + f.bias[b][j] > p[best] + f.bias[b][best])) {
                        best = j;
                    }
                }
                taken[best] = true;
                ids[i] = best;
                total += p[best];
            }

            double[] latent = matVec(f.latentDown[b], shortcut, latentDim, dim);
            double[] acc = new double[latentDim];
            for (int i = 0; i < used; i++) {
                double w = p[ids[i]] / Math.max(total, 6.103515625e-5) * c.expertWeightsScale();
                double[] h =
                        matVec(f.expUp[b], latent, hidden, latentDim, ids[i] * hidden * latentDim);
                for (int j = 0; j < hidden; j++) {
                    h[j] = squaredRelu(h[j]);
                }
                double[] o =
                        matVec(f.expDown[b], h, latentDim, hidden, ids[i] * latentDim * hidden);
                for (int j = 0; j < latentDim; j++) {
                    acc[j] += w * o[j];
                }
            }
            double[] routed = matVec(f.latentUp[b], rmsNorm(acc, f.routedNorm[b]), dim, latentDim);

            double[] h = matVec(f.shUp[b], x, hidden, dim);
            for (int j = 0; j < hidden; j++) {
                h[j] = squaredRelu(h[j]);
            }
            double[] out = matVec(f.shDown[b], h, dim, hidden);
            for (int i = 0; i < dim; i++) {
                out[i] += routed[i];
            }
            return out;
        }

        double[] dense(int b, double[] x) {
            double[] h = matVec(f.denseUp[b], x, c.denseHiddenDim(), c.dim());
            for (int j = 0; j < h.length; j++) {
                h[j] = squaredRelu(h[j]);
            }
            return matVec(f.denseDown[b], h, c.dim(), c.denseHiddenDim());
        }
    }

    private static final int[] TOKENS = {3, 17, 5, 29, 0, 11, 11, 8};

    private static float[] logits(FloatTensor logits, int vocabulary) {
        float[] out = new float[vocabulary];
        for (int i = 0; i < vocabulary; i++) {
            out[i] = logits.getFloat(i);
        }
        return out;
    }

    /**
     * A state with a single-precision key/value cache: the cache stores what the reference holds.
     */
    static NemochonkState exactState(NemochonkConfiguration c) {
        return State.withStorageOptions(StorageOptions.fp32(), () -> new NemochonkState(c, -1));
    }

    private static float[][] run(
            NemochonkConfiguration c, NemochonkStandardWeights w, NemochonkState s) {
        float[][] out = new float[TOKENS.length][];
        for (int p = 0; p < TOKENS.length; p++) {
            out[p] = logits(NemochonkForward.forward(c, w, s, TOKENS[p], p), c.vocabularySize());
        }
        return out;
    }

    @Test
    public void matchesTheReferenceAtEveryPosition() {
        NemochonkConfiguration c = tinyConfiguration();
        Fixture fixture = new Fixture(c, 5L);
        float[][] engine = run(c, fixture.weights(), exactState(c));
        Reference reference = new Reference(fixture);
        for (int p = 0; p < TOKENS.length; p++) {
            double[] expected = reference.forward(TOKENS[p], p);
            double scale = 0;
            for (double v : expected) {
                scale = Math.max(scale, Math.abs(v));
            }
            assertTrue("logits are not degenerate at " + p, scale > 1e-2);
            for (int i = 0; i < expected.length; i++) {
                assertEquals(
                        "position " + p + " logit " + i,
                        expected[i],
                        engine[p][i],
                        2e-4 * Math.max(1, scale));
            }
        }
        assertTrue("the fixture never reaches the decay floor", reference.decaysFloored > 0);
        assertTrue("the fixture never reaches the clamp", reference.activationsClamped > 0);
    }

    /**
     * The default half-precision cache rounds keys and values, and stays close to the reference.
     */
    @Test
    public void theDefaultHalfPrecisionCacheStaysCloseToTheReference() {
        NemochonkConfiguration c = tinyConfiguration();
        Fixture fixture = new Fixture(c, 5L);
        NemochonkState state =
                State.withStorageOptions(StorageOptions.fp16(), () -> new NemochonkState(c, -1));
        float[][] engine = run(c, fixture.weights(), state);
        Reference reference = new Reference(fixture);
        for (int p = 0; p < TOKENS.length; p++) {
            double[] expected = reference.forward(TOKENS[p], p);
            double scale = 0;
            for (double v : expected) {
                scale = Math.max(scale, Math.abs(v));
            }
            for (int i = 0; i < expected.length; i++) {
                assertEquals(
                        "position " + p + " logit " + i,
                        expected[i],
                        engine[p][i],
                        1e-2 * Math.max(1, scale));
            }
        }
    }

    @Test
    public void twoRunsAreBitIdentical() {
        NemochonkConfiguration c = tinyConfiguration();
        Fixture fixture = new Fixture(c, 9L);
        NemochonkStandardWeights w = fixture.weights();
        float[][] first = run(c, w, new NemochonkState(c, -1));
        float[][] second = run(c, w, new NemochonkState(c, -1));
        for (int p = 0; p < TOKENS.length; p++) {
            for (int i = 0; i < first[p].length; i++) {
                assertEquals(first[p][i], second[p][i], 0f);
            }
        }
    }

    /** A reset sequence is a fresh one: the recurrences forget, the caches are overwritten. */
    @Test
    public void aResetStateRunsAsAFreshOne() {
        NemochonkConfiguration c = tinyConfiguration();
        Fixture fixture = new Fixture(c, 13L);
        NemochonkStandardWeights w = fixture.weights();
        NemochonkState reused = new NemochonkState(c, -1);
        run(c, w, reused);
        reused.resetSequenceState();
        float[][] again = run(c, w, reused);
        float[][] fresh = run(c, w, new NemochonkState(c, -1));
        for (int p = 0; p < TOKENS.length; p++) {
            for (int i = 0; i < fresh[p].length; i++) {
                assertEquals(fresh[p][i], again[p][i], 0f);
            }
        }
    }
}

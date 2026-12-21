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
package org.beehive.jitllm.golden;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.security.MessageDigest;
import java.util.HexFormat;

/**
 * Locates and verifies the pinned model fixtures for the golden and parity gates.
 *
 * <p>The GGUF files are far too large to commit, so only their SHA-256 is pinned here. The file
 * itself is resolved from {@code $JITLLM_TEST_MODELS} or {@code ~/.jitllm/test-models/} (falling
 * back to the pre-rename cache, see {@link #modelsRoot()}), and an absent fixture produces a fetch
 * instruction rather than a mysterious failure.
 *
 * <p>Per {@code verification-gates.md}, a missing fixture or absent accelerator causes the Class B
 * tests to <b>skip with an explicit marker</b> — never to pass.
 */
public final class GoldenFixture {

    public enum Fixture {
        LLAMA_3_2_1B_F16(
                "Llama-3.2-1B-Instruct-F16.gguf",
                "F16",
                "d4efb14e1eee8d5d9de41211cabd6e81030f79e8070176a3843f6e4e9ecc84da"),
        LLAMA_3_2_1B_Q8_0(
                "Llama-3.2-1B-Instruct-Q8_0.gguf",
                "Q8_0",
                "3f87a880027e7b9ea8e0da9e4009584336f352af444a0e6e5c20721ac4c7ffd1"),

        /**
         * <b>No recorded golden logits.</b> The checks that use it compare the lowered path against
         * the legacy one <i>in one process on one file</i>, which is a stronger statement than a
         * recorded row and needs no committed data. Recording goldens is a reviewed action; adding
         * a fixture is not the same thing, and conflating them would have made this slice wait on a
         * decision it does not need.
         */
        /**
         * Quantized locally from {@link #LLAMA_3_2_1B_F16} with llama.cpp's {@code llama-quantize},
         * because the corpus had no Q4_0 file that any family could run on a device — and Q4_0
         * device residency could not be verified without one.
         *
         * <p>Its {@code blk.*} weights are all Q4_0; {@code token_embd}, which is also the output
         * projection here, is Q6_K. That mix is the normal shape of a Q4_0 file and is why the
         * layers read Q4_0 while the logits layer reads a Q8_0 materialization.
         */
        LLAMA_3_2_1B_Q4_0(
                "Llama-3.2-1B-Instruct-Q4_0.gguf",
                "Q4_0",
                "4b90b1d7ae7324676194755a6dfce11cb6e457982c4c01a1db2857be1ed064ad"),
        /**
         * unsloth's Llama-3.2-1B quantizations, each kept as it is on CUDA and Metal, under {@code
         * llama-unsloth/} because unsloth's Q4_0 file has the name of {@link #LLAMA_3_2_1B_Q4_0}:
         * Q4_0 (Q4_1 {@code ffn_down} in two layers), Q4_1, Q4_K_M and Q5_K_M (Q6_K {@code attn_v}
         * and {@code ffn_down} in half the layers), Q4_K_S, Q6_K and UD-Q6_K_XL (Q8_0 mixed into
         * Q6_K layers). Every one has a Q6_K or Q8_0 embedding that is also the output projection.
         */
        LLAMA_3_2_1B_UNSLOTH_Q4_0(
                "llama-unsloth/Llama-3.2-1B-Instruct-Q4_0.gguf",
                "Q4_0",
                "66bfbb2d48bdb77cd56bd03ef820deff3c4a74b1a09de3b917ae13e72c1a70c2",
                "llama-3.2-1b-unsloth"),
        LLAMA_3_2_1B_UNSLOTH_Q4_K_M(
                "llama-unsloth/Llama-3.2-1B-Instruct-Q4_K_M.gguf",
                "Q4_K_M",
                "3f5a22426976ab26cfe84dba63c1d08391717abb1af893e10f1b2968d862dcc1",
                "llama-3.2-1b-unsloth"),
        LLAMA_3_2_1B_UNSLOTH_Q4_1(
                "llama-unsloth/Llama-3.2-1B-Instruct-Q4_1.gguf",
                "Q4_1",
                "a8bfc798acebfbadf78fb90f21ab5e6464f652dca08f32e188ef03c8b96003e9",
                "llama-3.2-1b-unsloth"),
        LLAMA_3_2_1B_UNSLOTH_Q4_K_S(
                "llama-unsloth/Llama-3.2-1B-Instruct-Q4_K_S.gguf",
                "Q4_K_S",
                "bedf466e28a9a54769a24457bc5ee8526421c9d2653ae52b4bfd56a059fbccf0",
                "llama-3.2-1b-unsloth"),
        LLAMA_3_2_1B_UNSLOTH_Q5_K_M(
                "llama-unsloth/Llama-3.2-1B-Instruct-Q5_K_M.gguf",
                "Q5_K_M",
                "69dce91345442121eb3195370337eefa02cf076c7d84bd39adc0ce9552ccdfef",
                "llama-3.2-1b-unsloth"),
        LLAMA_3_2_1B_UNSLOTH_Q6_K(
                "llama-unsloth/Llama-3.2-1B-Instruct-Q6_K.gguf",
                "Q6_K",
                "663ac8413e6d64a1412840c76bd1300ac19293454ae6802ff3c9b5543f93b531",
                "llama-3.2-1b-unsloth"),
        LLAMA_3_2_1B_UNSLOTH_UD_Q6_K_XL(
                "llama-unsloth/Llama-3.2-1B-Instruct-UD-Q6_K_XL.gguf",
                "UD-Q6_K_XL",
                "c4b735094c603d9f76f533c6721da2c65d942c6275163948ee622b9c6eec6482",
                "llama-3.2-1b-unsloth"),

        QWEN2_5_0_5B_F16(
                "Qwen2.5-0.5B-Instruct-f16.gguf",
                "F16",
                "f1ad9d1174ce6ab47b584d522634c47e411b75bffdffd9a4e106e21e882392e5",
                "qwen2.5-0.5b"),
        QWEN2_5_0_5B_Q8_0(
                "Qwen2.5-0.5B-Instruct-Q8_0.gguf",
                "Q8_0",
                "25130a98aa782284a7dabea0c23245b2fd371ed47244e79d78b8ec23245fdf96",
                "qwen2.5-0.5b"),
        /**
         * The K-quant fixtures of the families after Llama, under {@code kquant/}, each kept as it
         * is on CUDA and Metal: Q4_K projections with Q6_K {@code attn_v} and {@code ffn_down} in
         * half the layers (Phi-3's fused {@code attn_qkv} is Q5_K). Qwen2.5-1.5B rather than the
         * 0.5B, whose 896-wide rows are no multiple of a K-quant super-block, so its Q4_K_M file
         * falls back to Q5_0, which no family reads.
         */
        QWEN2_5_1_5B_Q4_K_M(
                "kquant/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
                "Q4_K_M",
                "1adf0b11065d8ad2e8123ea110d1ec956dab4ab038eab665614adba04b6c3370",
                "qwen2.5-1.5b"),

        MISTRAL_7B_Q8_0(
                "Mistral-7B-Instruct-v0.3.Q8_0.gguf",
                "Q8_0",
                "24df553dc0e725196fe8a3c7be1edfe6ff17a0fe855f508b3f4a0e444e2e4281",
                "mistral-7b"),
        MISTRAL_7B_Q4_K_M(
                "kquant/Mistral-7B-Instruct-v0.3.Q4_K_M.gguf",
                "Q4_K_M",
                "14850c84ff9f06e9b51d505d64815d5cc0cea0257380353ac0b3d21b21f6e024",
                "mistral-7b"),

        GRANITE_3_2_2B_F16(
                "granite-3.2-2b-instruct-f16.gguf",
                "F16",
                "000535b376c11e1eeb27231d85f19523db42f66d175b0e7cccb704610ae129ce",
                "granite-3.2-2b"),
        GRANITE_3_2_2B_Q8_0(
                "granite-3.2-2b-instruct-Q8_0.gguf",
                "Q8_0",
                "7ffbd0fe17ac37775c3758464aa9a09773a3a162b9459eb9094278a7a809682a",
                "granite-3.2-2b"),
        GRANITE_3_2_2B_Q4_K_M(
                "kquant/ibm-granite_granite-3.2-2b-instruct-Q4_K_M.gguf",
                "Q4_K_M",
                "e1b915b0849becf4fdda188dee7b09cbebbfabd71c6f3f2b75dd3eca0a8fded1",
                "granite-3.2-2b"),

        QWEN3_0_6B_F16(
                "Qwen3-0.6B-f16.gguf",
                "F16",
                "ab9004daf660cd6a6ba1c07556e74fcceb2b756063ccce3f9c69d3a637b361cc",
                "qwen3-0.6b"),
        QWEN3_0_6B_Q8_0(
                "Qwen3-0.6B-Q8_0.gguf",
                "Q8_0",
                "84c0dbe606526d5907251d88ea88b41457f46ce456e9a333d5d2b6245a95cafe",
                "qwen3-0.6b"),
        QWEN3_0_6B_Q4_K_M(
                "Qwen3-0.6B-Q4_K_M.gguf",
                "Q4_K_M",
                "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a",
                "qwen3-0.6b"),
        QWEN3_1_7B_Q4_K_M(
                "Qwen3-1.7B-Q4_K_M.gguf",
                "Q4_K_M",
                "d2387ca2dbfee2ffabce7120d3770dadca0b293052bc2f0e138fdc940d9bc7b5",
                "qwen3-1.7b"),
        /**
         * unsloth's Qwen3-0.6B quantizations, each kept as it is on CUDA and Metal: Q4_0 (with Q4_1
         * {@code ffn_down} in three layers), Q4_1, Q4_K_S (Q5_K {@code attn_v} and {@code ffn_down}
         * in a few layers), Q5_K_M (Q6_K in half the layers), Q5_K_S, Q6_K, and UD-Q6_K_XL (Q8_0
         * {@code attn_q/k/v} and embedding with Q6_K elsewhere). Every one has a Q6_K or Q8_0
         * embedding.
         */
        QWEN3_0_6B_Q4_0(
                "Qwen3-0.6B-Q4_0.gguf",
                "Q4_0",
                "33bcc57074ec7b6eada5a90651ee546ec0c2b271002c22baf9f1b2dd1e8f75cb",
                "qwen3-0.6b"),
        QWEN3_0_6B_Q4_1(
                "Qwen3-0.6B-Q4_1.gguf",
                "Q4_1",
                "ddaf05402c668540464a91efc607d732f41f108401533fe69de874bfc9653688",
                "qwen3-0.6b"),
        QWEN3_0_6B_Q4_K_S(
                "Qwen3-0.6B-Q4_K_S.gguf",
                "Q4_K_S",
                "3e5495288a45c7891d32afeb4e7a1ed58a9a22fab83f8903b561204a89aae363",
                "qwen3-0.6b"),
        QWEN3_0_6B_Q5_K_M(
                "Qwen3-0.6B-Q5_K_M.gguf",
                "Q5_K_M",
                "03c6e2127d155b89c21a512954010486b1e00e1a9eebdfad650d03b53ab4c74a",
                "qwen3-0.6b"),
        QWEN3_0_6B_Q5_K_S(
                "Qwen3-0.6B-Q5_K_S.gguf",
                "Q5_K_S",
                "222acaa0376ffd371c5673a98ff896d7aa82428a4fab92e4b858e7eb281467ad",
                "qwen3-0.6b"),
        QWEN3_0_6B_Q6_K(
                "Qwen3-0.6B-Q6_K.gguf",
                "Q6_K",
                "1c15a88244c9e852516e5ba0e394fc97f2182f1f2757413fb99fe6a9214c033b",
                "qwen3-0.6b"),
        QWEN3_0_6B_UD_Q6_K_XL(
                "Qwen3-0.6B-UD-Q6_K_XL.gguf",
                "UD-Q6_K_XL",
                "d7df206be8dfac0267b24b97b6f062b31a8655ef770a74e82a38c262efb570ba",
                "qwen3-0.6b"),

        PHI3_MINI_4K_F16(
                "Phi-3-mini-4k-instruct-fp16.gguf",
                "F16",
                "5d99003e395775659b0dde3f941d88ff378b2837a8dc3a2ea94222ab1420fad3",
                "phi3-mini-4k"),
        PHI3_MINI_4K_Q8_0(
                "Phi-3-mini-4k-instruct-Q8_0.gguf",
                "Q8_0",
                "0ac8ee48aeebf7d1b354691fd1e29e91c32ad88bbad10ad45ac880dcd4372a47",
                "phi3-mini-4k"),
        PHI3_MINI_4K_Q4_K_M(
                "kquant/Phi-3-mini-4k-instruct-Q4_K_M.gguf",
                "Q4_K_M",
                "28a89b4ddb5766355f24e362ae4078b4c35b9ca9568df5fc9e6d9aeee4dee834",
                "phi3-mini-4k"),

        /**
         * The {@code qwen35} hybrid architecture, and the only fixture here that is not a small
         * model: 27B in 16 GB. Host-only, because no accelerator claims the architecture and the
         * device would need roughly 28 GB once its Q4_0 weights were materialized as Q8_0.
         *
         * <p>Quantization is recorded as the file's own {@code Q4_0} rather than the {@code Q8_0}
         * every quantized model reports for its activations, because what distinguishes this
         * fixture is what the weights are, and it also mixes Q4_1, Q5_K, Q6_K and Q8_0 tensors.
         */
        /**
         * Gemma 4 E2B, the family's first device fixture. Three representations of one checkpoint,
         * from {@code unsloth/gemma-4-E2B-it-GGUF}.
         *
         * <p>The fp16 leg is the file's own <b>BF16</b>: upstream publishes no F16 build of this
         * model, and {@code general.file_type} 32 reports FP16 activations for it, so it runs the
         * FP16 plan against BF16 weights.
         *
         * <p>The Q4_0 leg is mixed, which is the normal shape of a Q4_0 file and the reason this
         * family cannot use Llama's all-or-nothing retention: 241 Q4_0 tensors, {@code ffn_down}
         * Q4_1 on blocks 0-3 only, a Q4_K {@code token_embd} that is also the output projection,
         * and a Q5_K {@code per_layer_token_embd} that never reaches the device.
         *
         * <p>Both quantized files are pinned at upstream revision {@code 0314792d}. The Q8_0 hash
         * moved there from {@code 0a8488b1} with the repository's chat-template update; the Q4_0
         * file at that revision is the one pinned before.
         */
        GEMMA_4_E2B_BF16(
                "gemma-4-E2B-it-BF16.gguf",
                "BF16",
                "1eafd61d010ce8ca09db38f370aadd64c6d792db269c365ad0d9ea2709701890",
                "gemma-4-e2b"),
        GEMMA_4_E2B_Q8_0(
                "gemma-4-E2B-it-Q8_0.gguf",
                "Q8_0",
                "605d3c2647d7c58c1e4b5375ccb5702acf94c2611b4c8d4877812f8fdd32d053",
                "gemma-4-e2b"),
        GEMMA_4_E2B_Q4_0(
                "gemma-4-E2B-it-Q4_0.gguf",
                "Q4_0",
                "31d3a3c630d4e71a7416498c42660dd3805066948acaec76a47e1ffac7010132",
                "gemma-4-e2b"),
        /**
         * unsloth's Q4_K_M, kept as it is on CUDA and Metal, under {@code kquant/}: Q4_K
         * projections with Q6_K {@code attn_v} and {@code ffn_down} in 17 of 35 layers, and a Q4_K
         * {@code token_embd} that is also the output projection. Refused before native loading: its
         * projections disagree, and the converting loader required them to agree.
         */
        GEMMA_4_E2B_Q4_K_M(
                "kquant/gemma-4-E2B-it-Q4_K_M.gguf",
                "Q4_K_M",
                "740185b21d22ceb83a11c3aa62ad5842ef32c70f6096d756bbee85a1e4ec34b8",
                "gemma-4-e2b"),

        /**
         * Qwen1.5-MoE-A2.7B-Chat, the Qwen2-MoE fixtures, under {@code qwen2moe/} (RichardErkhov's
         * GGUFs). Q4_0 holds every projection and expert in Q4_0 with a Q6_K output; Q6_K holds
         * Q6_K but for Q8_0 routed down projections, whose 1408-wide rows a K-quant cannot hold.
         * The Q8_0 one is made from the Q6_K file with {@code llama-quantize --allow-requantize}:
         * the Q8_0 layers' file for the before-and-after comparisons.
         */
        QWEN1_5_MOE_A2_7B_Q4_0(
                "qwen2moe/Qwen1.5-MoE-A2.7B-Chat.Q4_0.gguf",
                "Q4_0",
                "1ab9d2c1bf004d342526fd90f95d9aab934bbcd9200d75e78a4eaeffe6f56628",
                "qwen1.5-moe-a2.7b"),
        QWEN1_5_MOE_A2_7B_Q6_K(
                "qwen2moe/Qwen1.5-MoE-A2.7B-Chat.Q6_K.gguf",
                "Q6_K",
                "fb6e1a0807e03a1c368b3b2935541f24510d1078db4cb676aa84cb179302ff50",
                "qwen1.5-moe-a2.7b"),
        QWEN1_5_MOE_A2_7B_Q8_0(
                "qwen2moe/Qwen1.5-MoE-A2.7B-Chat.Q8_0.gguf",
                "Q8_0",
                "0fd02f5077054c1131437b50bca65d430a3d36cb57ce51950ace349791be355d",
                "qwen1.5-moe-a2.7b"),

        QWEN3_8_27B_Q4_0(
                "Qwen3.8-27B-Q4_0.gguf",
                "Q4_0",
                "ede16c7b36e578ca87a8c70e011e4b4633a32c831c0ce76d0f474582384e671d",
                "qwen3.8-27b"),

        /**
         * The {@code lfm2moe} architecture: LFM2.5-24B-A2B, from {@code
         * unsloth/LFM2.5-24B-A2B-GGUF} at revision {@code faa77113}. 14.9 GB.
         *
         * <p>Mixed by construction: Q4_K, Q5_K and Q6_K stacked experts, Q8_0 attention, dense
         * layers and token embeddings (also the output projection), F32 norms, routers and
         * convolution taps. Quantization is recorded as the file's dominant {@code Q4_K}.
         */
        LFM2_5_24B_A2B_Q4_K_XL(
                "LFM2.5-24B-A2B-UD-Q4_K_XL.gguf",
                "Q4_K",
                "a235d23638cc5549cb1ff61da7522c8a7e97f056f27093462a1e56f35aba91d8",
                "lfm2.5-24b-a2b"),

        /**
         * LFM2-8B-A1B, the same {@code lfm2moe} architecture at 4.7 GB, from {@code
         * unsloth/LFM2-8B-A1B-GGUF}. Its token embedding, which is also the output projection, is
         * Q6_K rather than the 24B's Q8_0. The fixture that fits a 24 GB unified-memory device with
         * room to spare.
         */
        LFM2_8B_A1B_Q4_K_XL(
                "LFM2-8B-A1B-UD-Q4_K_XL.gguf",
                "Q4_K",
                "3d802eb863d99a34c41b4f016faa2786d37dcff0bf15b626766d5be0fc20e14a",
                "lfm2-8b-a1b"),

        /**
         * Muse Glimmer 1.5 30B, from {@code meta-models/Muse-Glimmer-1.5-30B-GGUF} at revision
         * {@code 916bf4e6}. 15.7 GB: Q4_K projections, embedding and output, F32 norms.
         */
        MUSE_GLIMMER_1_5_30B_Q4_K(
                "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
                "Q4_K",
                "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91",
                "muse-glimmer-1.5-30b");

        public final String fileName;
        public final String quantization;
        public final String sha256;
        private final String modelDirName;

        Fixture(String fileName, String quantization, String sha256) {
            this(fileName, quantization, sha256, "llama-3.2-1b");
        }

        Fixture(String fileName, String quantization, String sha256, String modelDirName) {
            this.fileName = fileName;
            this.quantization = quantization;
            this.sha256 = sha256;
            this.modelDirName = modelDirName;
        }

        /**
         * Directory name used for this fixture's committed goldens.
         *
         * <p>Derived from the model rather than hardcoded to Llama's, which is what it was until a
         * second model needed a fixture. A fixture with no recorded goldens still answers this —
         * the name is well-defined whether or not the directory exists.
         */
        public String goldenDirName() {
            return modelDirName + "-" + quantization.toLowerCase();
        }
    }

    private GoldenFixture() {}

    /**
     * Root of the local fixture cache.
     *
     * <p>The renames from GPULlama3.java to jllm to jitllm moved this from {@code
     * $GPULLAMA_TEST_MODELS} / {@code ~/.gpullama3/test-models}, then {@code $JLLM_TEST_MODELS} /
     * {@code ~/.jllm/test-models}, to {@code $JITLLM_TEST_MODELS} / {@code ~/.jitllm/test-models}.
     * Falling back to the old locations matters more than it looks: an unresolved fixture makes the
     * Class B gates <b>skip</b>, not fail, so a developer or runner that still has the old cache
     * would silently stop running every golden and accelerator correctness check while the build
     * stayed green. The fallback closes that window; it can go once no machine has the old cache.
     */
    public static Path modelsRoot() {
        String env = System.getenv("JITLLM_TEST_MODELS");
        if (env != null && !env.isBlank()) {
            return Paths.get(env);
        }
        for (String legacyVar : new String[] {"JLLM_TEST_MODELS", "GPULLAMA_TEST_MODELS"}) {
            String legacyEnv = System.getenv(legacyVar);
            if (legacyEnv != null && !legacyEnv.isBlank()) {
                return Paths.get(legacyEnv);
            }
        }
        Path home = Paths.get(System.getProperty("user.home"));
        Path current = home.resolve(".jitllm").resolve("test-models");
        if (Files.isDirectory(current)) {
            return current;
        }
        for (String legacyDir : new String[] {".jllm", ".gpullama3"}) {
            Path legacy = home.resolve(legacyDir).resolve("test-models");
            if (Files.isDirectory(legacy)) {
                return legacy;
            }
        }
        return current;
    }

    /**
     * @return the fixture path, or {@code null} when it is not present locally.
     */
    public static Path locate(Fixture fixture) {
        Path p = modelsRoot().resolve(fixture.fileName);
        return Files.isRegularFile(p) ? p : null;
    }

    public static String absentMessage(Fixture fixture) {
        return "Model fixture absent: "
                + fixture.fileName
                + "\n  expected under: "
                + modelsRoot()
                + "\n  sha256: "
                + fixture.sha256
                + "\n  Set JITLLM_TEST_MODELS to a directory containing it, or place/symlink the"
                + " file there. It is intentionally not committed.";
    }

    /** Full SHA-256 of the fixture; used to prove the golden was produced from this exact file. */
    public static String sha256(Path file) throws IOException {
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            byte[] buf = new byte[1 << 20];
            try (InputStream in = Files.newInputStream(file)) {
                int n;
                while ((n = in.read(buf)) > 0) {
                    md.update(buf, 0, n);
                }
            }
            return HexFormat.of().formatHex(md.digest());
        } catch (java.security.NoSuchAlgorithmException e) {
            throw new IllegalStateException("SHA-256 unavailable", e);
        }
    }
}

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
package org.beehive.jitllm.model.loader;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import java.util.HashMap;
import java.util.Map;
import org.beehive.jitllm.model.nemochonk.NemochonkConfiguration;
import org.beehive.jitllm.model.nemochonk.NemochonkConfiguration.FeedForward;
import org.beehive.jitllm.model.nemochonk.NemochonkConfiguration.Mixer;
import org.junit.Test;

/** What a Mistral 5 file's metadata configures, and what it is refused for, before any weight. */
public class NemochonkModelLoaderTest {

    private static final String P = NemochonkModelLoader.ARCH;

    /** The per-block arrays of {@code NemoChonk-Nano-95B-A7B-Preview-BF16-MXFP4}, as stated. */
    static final int[] KEY_VALUE_HEADS = {
        0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0,
        0, 1, 0, 0, 0, 1, 0, 0, 0
    };

    static final int[] DENSE_LENGTH = {
        12288, 12288, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 12288, 12288
    };

    static final int[] EXPERT_LENGTH = {
        0, 0, 0, 4096, 4096, 4096, 0, 4096, 4096, 4096, 4096, 0, 4096, 4096, 4096, 4096, 0, 4096,
        4096, 4096, 4096, 0, 4096, 4096, 4096, 4096, 0, 4096, 4096, 4096, 4096, 0, 4096, 4096, 4096,
        0, 4096, 4096, 0, 0
    };

    /** The real model's metadata block, as the file states it. */
    static Map<String, Object> mistral5NanoMetadata() {
        int blocks = KEY_VALUE_HEADS.length;
        int[] kv = KEY_VALUE_HEADS.clone();
        int[] denseLength = DENSE_LENGTH.clone();
        int[] expertLength = EXPERT_LENGTH.clone();
        Map<String, Object> m = new HashMap<>();
        m.put("general.file_type", 32);
        m.put("tokenizer.ggml.tokens", new String[262144]);
        m.put(P + "block_count", blocks);
        m.put(P + "embedding_length", 3072);
        m.put(P + "context_length", 1048576);
        m.put(P + "attention.head_count", 16);
        m.put(P + "attention.head_count_kv", kv);
        m.put(P + "attention.key_length", 256);
        m.put(P + "attention.value_length", 256);
        m.put(P + "attention.layer_norm_rms_epsilon", 1e-5f);
        m.put(P + "attention.indexer.top_k", 2048);
        m.put(P + "feed_forward_length", denseLength);
        m.put(P + "expert_feed_forward_length", expertLength);
        m.put(P + "expert_count", 512);
        m.put(P + "expert_used_count", 10);
        m.put(P + "expert_shared_count", 1);
        m.put(P + "expert_weights_scale", 3.16f);
        m.put(P + "expert_weights_norm", true);
        m.put(P + "expert_gating_func", 2);
        m.put(P + "router_bias_space", "score");
        m.put(P + "moe_latent_size", 768);
        m.put(P + "ssm.conv_kernel", 4);
        m.put(P + "ssm.group_count", 24);
        m.put(P + "ssm.state_size", 128);
        m.put(P + "ssm.time_step_rank", 24);
        m.put(P + "ssm.inner_size", 1536);
        m.put(P + "hyper_connection.count", 3);
        return m;
    }

    @Test
    public void readsTheBlockKindsAndGeometryOfTheRealModel() {
        NemochonkConfiguration c = NemochonkModelLoader.configuration(mistral5NanoMetadata(), -1);
        assertEquals(40, c.numberOfLayers());
        assertEquals(8, c.attentionBlockCount());
        assertEquals(32, c.recurrentBlockCount());
        assertEquals(Mixer.DELTA_PRODUCT, c.mixer(0));
        assertEquals(FeedForward.DENSE, c.feedForward(0));
        assertEquals(FeedForward.NONE, c.feedForward(2));
        assertEquals(Mixer.ATTENTION, c.mixer(3));
        assertEquals(FeedForward.EXPERTS, c.feedForward(3));
        assertEquals(FeedForward.EXPERTS, c.feedForward(4));
        assertEquals(FeedForward.DENSE, c.feedForward(39));
        assertEquals(8, countOf(c, Mixer.ATTENTION, FeedForward.EXPERTS));
        assertEquals(20, countOf(c, Mixer.DELTA_PRODUCT, FeedForward.EXPERTS));
        assertEquals(4, countOf(c, Mixer.DELTA_PRODUCT, FeedForward.DENSE));
        assertEquals(8, countOf(c, Mixer.DELTA_PRODUCT, FeedForward.NONE));
        assertEquals(12288, c.denseHiddenDim());
        assertEquals(4096, c.expertHiddenDim());
        assertEquals(12288, c.hiddenDim());
        assertEquals(4096, c.queryDim());
        assertEquals(256, c.kvDim());
        assertEquals(128, c.recurrentKeyDim());
        assertEquals(64, c.recurrentValueDim());
        assertEquals(3072 + 3 * (3072 + 1536), c.recurrentConvChannels());
        assertEquals(768, c.expertLatentDim());
        assertEquals(3, c.streams());
        assertEquals(3, c.householderSteps());
        assertEquals(16f, c.reluClamp(), 0f);
        assertEquals(262144, c.vocabularySize());
        assertEquals("the longest exact context", 2048, c.contextLength());
    }

    private static int countOf(NemochonkConfiguration c, Mixer mixer, FeedForward feedForward) {
        int n = 0;
        for (int b = 0; b < c.numberOfLayers(); b++) {
            if (c.mixer(b) == mixer && c.feedForward(b) == feedForward) {
                n++;
            }
        }
        return n;
    }

    /** A file that carries the prediction-ahead block states it; the trunk excludes it. */
    @Test
    public void thePredictionBlockIsNotPartOfTheTrunk() {
        Map<String, Object> m = mistral5NanoMetadata();
        m.put(P + "block_count", 41);
        m.put(P + "nextn_predict_layers", 1);
        m.put(P + "attention.head_count_kv", java.util.Arrays.copyOf(KEY_VALUE_HEADS, 41));
        m.put(P + "feed_forward_length", java.util.Arrays.copyOf(DENSE_LENGTH, 41));
        m.put(P + "expert_feed_forward_length", java.util.Arrays.copyOf(EXPERT_LENGTH, 41));
        assertEquals(40, NemochonkModelLoader.configuration(m, -1).numberOfLayers());
    }

    @Test
    public void theContextIsExactUpToTheIndexersTopKAndRefusedBeyond() {
        assertEquals(2048, NemochonkModelLoader.contextFor(-1, 1048576, 2048));
        assertEquals(512, NemochonkModelLoader.contextFor(512, 1048576, 2048));
        assertEquals(2048, NemochonkModelLoader.contextFor(2048, 1048576, 2048));
        assertEquals(1024, NemochonkModelLoader.contextFor(-1, 1024, 2048));
        ModelLoadException e =
                assertThrows(
                        ModelLoadException.class,
                        () -> NemochonkModelLoader.contextFor(4096, 1048576, 2048));
        assertTrue(e.getMessage(), e.getMessage().contains("GPUL-MEM-002"));
        assertTrue(e.getMessage(), e.getMessage().contains("indexer"));
    }

    private static void assertRefused(Map<String, Object> metadata, String fragment) {
        ModelLoadException e =
                assertThrows(
                        ModelLoadException.class,
                        () -> NemochonkModelLoader.configuration(metadata, -1));
        assertTrue(e.getMessage(), e.getMessage().contains("GPUL-MOD-001"));
        assertTrue(e.getMessage(), e.getMessage().contains(fragment));
    }

    @Test
    public void refusesARouterBiasInLogitSpace() {
        Map<String, Object> m = mistral5NanoMetadata();
        m.put(P + "router_bias_space", "logit");
        assertRefused(m, "logit space");
    }

    @Test
    public void refusesSoftmaxGating() {
        Map<String, Object> m = mistral5NanoMetadata();
        m.put(P + "expert_gating_func", 1);
        assertRefused(m, "gating function 1");
    }

    @Test
    public void refusesUnnormalizedRoutingWeights() {
        Map<String, Object> m = mistral5NanoMetadata();
        m.put(P + "expert_weights_norm", false);
        assertRefused(m, "unnormalized");
    }

    @Test
    public void refusesMoreThanOneSharedExpert() {
        Map<String, Object> m = mistral5NanoMetadata();
        m.put(P + "expert_shared_count", 2);
        assertRefused(m, "2 shared experts");
    }

    @Test
    public void refusesAttentionWithMoreThanOneKeyValueHead() {
        Map<String, Object> m = mistral5NanoMetadata();
        int[] kv = ((int[]) m.get(P + "attention.head_count_kv")).clone();
        kv[3] = 2;
        m.put(P + "attention.head_count_kv", kv);
        assertRefused(m, "block 3 with 2 key/value heads");
    }

    @Test
    public void refusesAPerBlockArrayShorterThanTheBlocks() {
        Map<String, Object> m = mistral5NanoMetadata();
        m.put(P + "feed_forward_length", new int[] {0, 0, 4096});
        assertRefused(m, "feed_forward_length holds 3 values");
    }

    @Test
    public void refusesAMissingKeyByName() {
        Map<String, Object> m = mistral5NanoMetadata();
        m.remove(P + "attention.indexer.top_k");
        assertRefused(m, "attention.indexer.top_k");
    }

    @Test
    public void aScalarPerBlockValueAppliesToEveryBlock() {
        int[] all = NemochonkModelLoader.perBlock(Map.of(P + "x", 7), "x", 4);
        assertArrayEquals(new int[] {7, 7, 7, 7}, all);
        assertArrayEquals(new int[3], NemochonkModelLoader.perBlock(Map.of(), "x", 3));
    }

    /** A device load reads the same configuration a host load does. */
    @Test
    public void aDeviceLoadReadsTheHostConfiguration() {
        NemochonkConfiguration host =
                new NemochonkModelLoader(null, null, -1, false)
                        .createConfiguration(mistral5NanoMetadata());
        NemochonkConfiguration device =
                new NemochonkModelLoader(null, null, -1, true)
                        .createConfiguration(mistral5NanoMetadata());
        assertEquals(host.quantization(), device.quantization());
        assertEquals(host.dim(), device.dim());
        assertEquals(host.contextLength(), device.contextLength());
        assertArrayEquals(host.mixers(), device.mixers());
        assertArrayEquals(host.feedForwards(), device.feedForwards());
    }
}

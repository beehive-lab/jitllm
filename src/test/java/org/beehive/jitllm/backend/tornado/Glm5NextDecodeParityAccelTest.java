package org.beehive.jitllm.backend.tornado;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import java.lang.foreign.MemorySegment;
import java.net.URISyntaxException;
import java.nio.file.Path;
import java.util.List;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorSpecies;
import org.beehive.jitllm.backend.cpu.Glm5NextForward;
import org.beehive.jitllm.format.GGMLType;
import org.beehive.jitllm.format.GGUF;
import org.beehive.jitllm.inference.Logits;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.inference.weights.standard.Glm5NextStandardWeights;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.model.loader.Glm5NextModelLoader;
import org.beehive.jitllm.model.loader.ModelLoader;
import org.beehive.jitllm.runtime.backend.DeviceSplit;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy;
import org.beehive.jitllm.runtime.policy.StorageOptions;
import org.beehive.jitllm.tensor.standard.FloatTensor;
import org.junit.Test;

/**
 * The {@code glm5next} decode plan against the host forward pass over the tiny reference model's
 * Q8_0 files — the whole model, and one-layer slices of it — for 40 tokens, long enough for the
 * indexer to drop pools.
 *
 * <p>The latent cache is FP32, which the plan requires. The device projections quantize their
 * activations to int8; the host here is made to round them the same way, so a position agrees to
 * float rounding unless a value upstream sat on an int8 rounding boundary, where the two paths'
 * last-bit differences can round it apart. That moves one element by 1/127 of its block and the
 * logits by about a percent, and it fades within a few positions as the convolution window and the
 * decaying KDA state forget it. The slices are therefore held to exactness at most positions, and
 * the whole model to its first token and its greedy choices.
 */
public class Glm5NextDecodeParityAccelTest {

    private static final int CONTEXT = 64;

    /**
     * One KDA layer with a dense feed-forward. Where no rounding flipped, the device equals the
     * host to float rounding, which is most positions.
     */
    @Test
    public void aKdaLayerMatchesTheHost() throws Exception {
        float[] errors = run("model-Q8_0-layer0.gguf").errors;
        assertTrue("exact at too few positions", exactPositions(errors, 0) >= errors.length / 4);
        assertTrue("worst " + max(errors), max(errors) < 0.05f);
    }

    /**
     * One sparse-attention layer with the mixture of experts, exact at some position after the
     * indexer has started dropping pools (position 11 on, with a budget of two pools of four).
     */
    @Test
    public void aSparseAttentionLayerMatchesTheHost() throws Exception {
        float[] errors = run("model-Q8_0-layer3.gguf").errors;
        assertTrue("exact at too few positions", exactPositions(errors, 0) >= errors.length / 4);
        assertTrue("never exact once pools are dropped", exactPositions(errors, 12) > 0);
        assertTrue("worst " + max(errors), max(errors) < 0.05f);
    }

    /**
     * The whole tiny model: close to the host from the first token, and the same greedy choices.
     * Not exact: its routers have near ties a rounding difference can flip from the first token on;
     * the single-layer models check exactness.
     */
    @Test
    public void theWholeModelDecodesLikeTheHost() throws Exception {
        Result r = run("model-Q8_0.gguf");
        assertTrue("first token " + r.errors[0], r.errors[0] < 0.05f);
        assertTrue("greedy choices agree at " + r.agree, r.agree >= r.errors.length * 9 / 10);
    }

    /** Prefilled in chunks of eight (two whole, one partial), then decoded token by token. */
    private static final int PREFILL = 17;

    private static final int CHUNK = 8;

    /** A KDA layer after a batched prefill: the state the chunks leave is the one decode needs. */
    @Test
    public void aKdaLayerDecodesLikeTheHostAfterABatchedPrefill() throws Exception {
        float[] errors = run("model-Q8_0-layer0.gguf", PREFILL, CHUNK).errors;
        assertTrue("exact at too few positions", exactPositions(errors, PREFILL) >= 3);
        assertTrue("worst " + max(errors), max(errors) < 0.05f);
    }

    /** A sparse-attention layer after a batched prefill: the chunks' latents and pool keys. */
    @Test
    public void aSparseAttentionLayerDecodesLikeTheHostAfterABatchedPrefill() throws Exception {
        float[] errors = run("model-Q8_0-layer3.gguf", PREFILL, CHUNK).errors;
        assertTrue("exact at too few positions", exactPositions(errors, PREFILL) >= 3);
        assertTrue("worst " + max(errors), max(errors) < 0.05f);
    }

    /** The whole tiny model after a batched prefill: the same greedy choices. */
    @Test
    public void theWholeModelDecodesLikeTheHostAfterABatchedPrefill() throws Exception {
        Result r = run("model-Q8_0.gguf", PREFILL, CHUNK);
        int decoded = r.errors.length - PREFILL;
        assertTrue("greedy choices agree at " + r.agree, r.agree >= decoded * 8 / 10);
    }

    /**
     * The sequential prefill/decode plan, whose layers are one task graph for the whole trunk: it
     * must run every graph the layers built, not one per layer.
     */
    @Test
    public void theWholeModelDecodesLikeTheHostInPrefillDecodeMode() throws Exception {
        Result r = run("model-Q8_0.gguf", 0, 1, true);
        assertTrue("first token " + r.errors[0], r.errors[0] < 0.05f);
        assertTrue("greedy choices agree at " + r.agree, r.agree >= r.errors.length * 9 / 10);
    }

    /**
     * The medium model, whose widths are whole GEMM tiles, so its batched prefill runs the int8
     * tensor-core GEMMs and the tensor-core attention: decoded after the prefill, it must track the
     * host as closely as decoding every token one at a time does. The two need not agree position
     * for position: a rounding flip in the prefilled positions stays in the cache.
     */
    @Test
    public void theMediumModelDecodesTheSameAfterABatchedPrefill() throws Exception {
        float[] single = run("model-medium-Q8_0.gguf").errors;
        Result batched = run("model-medium-Q8_0.gguf", PREFILL, CHUNK);
        float singleMedian = median(single, PREFILL);
        float batchedMedian = median(batched.errors, PREFILL);
        assertTrue(
                "median error " + batchedMedian + " against " + singleMedian + " token by token",
                batchedMedian <= 1.25f * singleMedian);
        int decoded = single.length - PREFILL;
        assertTrue("greedy choices agree at " + batched.agree, batched.agree >= decoded * 8 / 10);
    }

    /** The tiny model with its routed experts in Q4_0 and everything else in Q8_0. */
    @Test
    public void theModelWithQ4_0ExpertsDecodesLikeTheHost() throws Exception {
        Result r = run(Q4_0_EXPERTS);
        assertTrue("first token " + r.errors[0], r.errors[0] < 0.05f);
        assertTrue("greedy choices agree at " + r.agree, r.agree >= r.errors.length * 9 / 10);
    }

    /** The same after a batched prefill, which reads the Q4_0 experts through its own kernels. */
    @Test
    public void theModelWithQ4_0ExpertsDecodesLikeTheHostAfterABatchedPrefill() throws Exception {
        Result r = run(Q4_0_EXPERTS, PREFILL, CHUNK);
        int decoded = r.errors.length - PREFILL;
        assertTrue("greedy choices agree at " + r.agree, r.agree >= decoded * 8 / 10);
    }

    /**
     * The medium model with Q4_0 routed experts, whose batched prefill stages them for the int8
     * tensor-core GEMMs: it must track the host as closely as decoding token by token does.
     */
    @Test
    public void theMediumModelWithQ4_0ExpertsDecodesTheSameAfterABatchedPrefill() throws Exception {
        float[] single = run(MEDIUM_Q4_0_EXPERTS).errors;
        Result batched = run(MEDIUM_Q4_0_EXPERTS, PREFILL, CHUNK);
        float singleMedian = median(single, PREFILL);
        float batchedMedian = median(batched.errors, PREFILL);
        assertTrue(
                "median error " + batchedMedian + " against " + singleMedian + " token by token",
                batchedMedian <= 1.25f * singleMedian);
        int decoded = single.length - PREFILL;
        assertTrue("greedy choices agree at " + batched.agree, batched.agree >= decoded * 8 / 10);
    }

    private static final String Q4_0_EXPERTS = "model-Q8_0-experts-Q4_0.gguf";

    private static final String MEDIUM_Q4_0_EXPERTS = "model-medium-Q8_0-experts-Q4_0.gguf";

    private static float median(float[] errors, int from) {
        float[] tail = java.util.Arrays.copyOfRange(errors, from, errors.length);
        java.util.Arrays.sort(tail);
        return tail[tail.length / 2];
    }

    /**
     * The whole tiny model split into three stages on one device: the residual streams cross two
     * stage boundaries every token, and every logit must be what the plan on one stage computes.
     */
    @Test
    public void theWholeModelDecodesTheSameSplitIntoStages() throws Exception {
        Result one = run("model-Q8_0.gguf");
        Result three = run("model-Q8_0.gguf", 0, 1, false, "0:0,0:0,0:0");
        assertArrayEquals("errors against the host", one.errors, three.errors, 0f);
        assertEquals("greedy agreement", one.agree, three.agree);
    }

    /**
     * The medium model's batched prefill and decode split into two stages on one device: the
     * chunks' streams and the decoded tokens' streams cross the boundary, and every logit must be
     * what the plan on one stage computes.
     */
    @Test
    public void theMediumModelPrefillsAndDecodesTheSameSplitIntoStages() throws Exception {
        Result one = run("model-medium-Q8_0.gguf", PREFILL, CHUNK);
        Result two = run("model-medium-Q8_0.gguf", PREFILL, CHUNK, true, "0:0,0:0");
        assertArrayEquals("errors against the host", one.errors, two.errors, 0f);
        assertEquals("greedy agreement", one.agree, two.agree);
    }

    /**
     * The devices of the tensor-split tests: {@code -Djitllm.test.tp.devices}, by default one
     * device, which needs no NCCL and must decode exactly as the plan without a split.
     */
    private static final String TP_DEVICES = System.getProperty("jitllm.test.tp.devices", "0:0");

    /**
     * One KDA layer with a dense feed-forward split by tensor: the KDA heads and the hidden units
     * across the devices, as close to the host as the plan on one device.
     */
    @Test
    public void aKdaLayerSplitByTensorDecodesLikeTheHost() throws Exception {
        assertSplitByTensorAsCloseAsOneDevice("model-Q8_0-layer0.gguf");
    }

    /**
     * One sparse-attention layer with the mixture of experts split by tensor: the attention heads
     * and the routed experts across the devices.
     */
    @Test
    public void aSparseAttentionLayerSplitByTensorDecodesLikeTheHost() throws Exception {
        assertSplitByTensorAsCloseAsOneDevice("model-Q8_0-layer3.gguf");
    }

    /**
     * The whole tiny model split by tensor: close from the first token, the same greedy choices.
     */
    @Test
    public void theWholeModelSplitByTensorDecodesLikeTheHost() throws Exception {
        Result r = runSplitByTensor("model-Q8_0.gguf");
        assertTrue("first token " + r.errors[0], r.errors[0] < 0.05f);
        assertTrue("greedy choices agree at " + r.agree, r.agree >= r.errors.length * 9 / 10);
    }

    /**
     * The medium model with Q4_0 experts in two stacks, split by tensor: each device's run of
     * experts cut out of the stacks.
     */
    @Test
    public void theMediumModelWithQ4_0ExpertsSplitByTensorDecodesLikeTheHost() throws Exception {
        Result r = runSplitByTensor(MEDIUM_Q4_0_EXPERTS);
        assertTrue("first token " + r.errors[0], r.errors[0] < 0.05f);
        assertTrue("greedy choices agree at " + r.agree, r.agree >= r.errors.length * 9 / 10);
    }

    // @formatter:off
    /**
     * The model split by tensor is as close to the host as the plan on one device: the devices add
     * their partial sums in another order, which can flip an int8 rounding the way the host and the
     * device already differ. On one device the split must decode exactly as the plan without one.
     */
    // @formatter:on
    private static void assertSplitByTensorAsCloseAsOneDevice(String modelFile) throws Exception {
        Result one = run(modelFile);
        Result split = runSplitByTensor(modelFile);
        if (!TP_DEVICES.contains(",")) {
            assertArrayEquals("errors against the host", one.errors, split.errors, 0f);
            return;
        }
        assertTrue(
                "split " + max(split.errors) + " against one device " + max(one.errors),
                max(split.errors) <= 2 * max(one.errors) + 0.01f);
        assertTrue("worst " + max(split.errors), max(split.errors) < 0.05f);
    }

    /** A KDA layer split by tensor, prefilled in chunks, then decoded. */
    @Test
    public void aKdaLayerSplitByTensorPrefillsAndDecodesLikeTheHost() throws Exception {
        assertSplitByTensorPrefillAsCloseAsOneDevice("model-Q8_0-layer0.gguf");
    }

    /** A sparse-attention layer with the experts split by tensor, prefilled in chunks. */
    @Test
    public void aSparseAttentionLayerSplitByTensorPrefillsAndDecodesLikeTheHost() throws Exception {
        assertSplitByTensorPrefillAsCloseAsOneDevice("model-Q8_0-layer3.gguf");
    }

    /** The whole tiny model split by tensor, prefilled in chunks: the same greedy choices. */
    @Test
    public void theWholeModelSplitByTensorPrefillsAndDecodesLikeTheHost() throws Exception {
        assertSplitByTensorPrefillChoosesLikeTheHost("model-Q8_0.gguf");
    }

    /**
     * The medium model split by tensor, prefilled in chunks: its experts grouped by expert on the
     * int8 tensor cores, each device's own only, the others' assignments skipped.
     */
    @Test
    public void theMediumModelSplitByTensorPrefillsAndDecodesLikeTheHost() throws Exception {
        assertSplitByTensorPrefillChoosesLikeTheHost("model-medium-Q8_0.gguf");
    }

    /** The medium model with Q4_0 experts in two stacks, split by tensor, prefilled in chunks. */
    @Test
    public void theMediumModelWithQ4_0ExpertsSplitByTensorPrefillsAndDecodesLikeTheHost()
            throws Exception {
        assertSplitByTensorPrefillChoosesLikeTheHost(MEDIUM_Q4_0_EXPERTS);
    }

    // @formatter:off
    /**
     * {@link #assertSplitByTensorAsCloseAsOneDevice} with the first {@link #PREFILL} tokens
     * prefilled in chunks of {@link #CHUNK}: exactly the batched plan on one device, and as close
     * to the host as it on several.
     */
    // @formatter:on
    private static void assertSplitByTensorPrefillAsCloseAsOneDevice(String modelFile)
            throws Exception {
        Result one = run(modelFile, PREFILL, CHUNK);
        Result split = run(modelFile, PREFILL, CHUNK, true, TP_DEVICES, true);
        if (!TP_DEVICES.contains(",")) {
            assertArrayEquals("errors against the host", one.errors, split.errors, 0f);
            return;
        }
        assertTrue(
                "split " + max(split.errors) + " against one device " + max(one.errors),
                max(split.errors) <= 2 * max(one.errors) + 0.01f);
        assertTrue("worst " + max(split.errors), max(split.errors) < 0.05f);
    }

    /**
     * A whole model split by tensor and prefilled in chunks: exactly the batched plan on one
     * device; on several, the host's greedy choices at most decoded positions.
     */
    private static void assertSplitByTensorPrefillChoosesLikeTheHost(String modelFile)
            throws Exception {
        Result split = run(modelFile, PREFILL, CHUNK, true, TP_DEVICES, true);
        if (!TP_DEVICES.contains(",")) {
            Result one = run(modelFile, PREFILL, CHUNK);
            assertArrayEquals("errors against the host", one.errors, split.errors, 0f);
            return;
        }
        int decoded = split.errors.length - PREFILL;
        assertTrue(
                "greedy choices agree at " + split.agree + " of " + decoded,
                split.agree >= decoded * 4 / 5);
    }

    private static Result runSplitByTensor(String modelFile) throws Exception {
        return run(modelFile, 0, 1, false, TP_DEVICES, true);
    }

    private record Result(float[] errors, int agree) {}

    /** Positions from {@code from} whose logits agree with the host to float rounding. */
    private static int exactPositions(float[] errors, int from) {
        int n = 0;
        for (int t = from; t < errors.length; t++) {
            n += errors[t] < 1e-4f ? 1 : 0;
        }
        return n;
    }

    private static float max(float[] errors) {
        float m = 0f;
        for (float e : errors) {
            m = Math.max(m, e);
        }
        return m;
    }

    private static Result run(String modelFile) throws Exception {
        return run(modelFile, 0, 1, false);
    }

    private static Result run(String modelFile, int prefill, int chunk) throws Exception {
        return run(modelFile, prefill, chunk, chunk > 1);
    }

    // @formatter:off
    /**
     * Runs the golden tokens on the device and on the int8-emulating host. The device prefills the
     * first {@code prefill} in chunks of {@code chunk} through the batched plan when {@code chunk >
     * 1}, then decodes the rest; the errors before {@code prefill} are zero, since a prefill
     * produces no logits.
     */
    // @formatter:on
    private static Result run(String modelFile, int prefill, int chunk, boolean prefillDecode)
            throws Exception {
        return run(modelFile, prefill, chunk, prefillDecode, null);
    }

    /** {@link #run(String, int, int, boolean)} with the plan split across {@code devices}. */
    private static Result run(
            String modelFile, int prefill, int chunk, boolean prefillDecode, String devices)
            throws Exception {
        return run(modelFile, prefill, chunk, prefillDecode, devices, false);
    }

    /**
     * {@link #run(String, int, int, boolean, String)}, the split by layer or, with {@code
     * byTensor}, by tensor over NCCL.
     */
    private static Result run(
            String modelFile,
            int prefill,
            int chunk,
            boolean prefillDecode,
            String devices,
            boolean byTensor)
            throws Exception {
        Path file = resource(modelFile);
        int[] tokens =
                (int[])
                        GGUF.loadGGUFMetadata(resource("goldens.gguf"))
                                .getMetadata()
                                .get("golden.tokens");

        // The medium model's experts load as two stacks of eight, as the full model's 288 do
        // as two of 144; the tiny models' fit one.
        System.setProperty(Glm5NextModelLoader.STACK_BYTES_PROPERTY, "300000");
        Model host;
        Model device;
        try {
            host = ModelLoader.loadModel(file, CONTEXT, true, false);
            System.setProperty("use.tornadovm", "true");
            device = ModelLoader.loadModel(file, CONTEXT, true, true);
        } finally {
            System.clearProperty(Glm5NextModelLoader.STACK_BYTES_PROPERTY);
        }
        emulateInt8Activations((Glm5NextStandardWeights) host.weights());
        State hostState = host.createNewState();

        // The latent cache is FP32; the default FP16 cache is refused.
        State deviceState =
                State.withPrefillBatchSize(
                        chunk,
                        () ->
                                State.withStorageOptions(
                                        StorageOptions.fp32(), device::createNewState));
        if (prefillDecode) {
            deviceState.resolveExecutionPolicy(
                    ExecutionPolicy.builder()
                            .phaseStrategy(ExecutionPolicy.PhaseStrategy.PREFILL_DECODE)
                            .prefillBatchSize(chunk)
                            .build());
        }
        if (devices != null) {
            System.setProperty(DeviceSplit.DEVICES_PROPERTY, devices);
            System.setProperty(DeviceSplit.TRANSPORT_PROPERTY, byTensor ? "nccl" : "host");
            if (byTensor) {
                System.setProperty(DeviceSplit.MODE_PROPERTY, "tensor");
            }
        }
        TornadoVMMasterPlan plan;
        try {
            plan = TornadoVMMasterPlan.initializeTornadoVMPlan(deviceState, device);
        } finally {
            System.clearProperty(DeviceSplit.DEVICES_PROPERTY);
            System.clearProperty(DeviceSplit.TRANSPORT_PROPERTY);
            System.clearProperty(DeviceSplit.MODE_PROPERTY);
        }

        float[] errors = new float[tokens.length];
        int agree = 0;
        try {
            if (prefill > 0) {
                TornadoBatchPrefillPass.batchPrefillAll(
                        device,
                        deviceState,
                        java.util.Arrays.copyOf(tokens, prefill),
                        0,
                        prefill,
                        chunk,
                        (BatchPrefillDecodePlan) plan);
            }
            for (int t = 0; t < tokens.length; t++) {
                FloatTensor expected = Glm5NextForward.forward(host, hostState, tokens[t], t);
                if (t < prefill) {
                    continue;
                }
                Logits actual = TornadoForwardPass.forward(device, deviceState, tokens[t], t, plan);
                float scale = 0f;
                float diff = 0f;
                int bestHost = 0;
                int bestDevice = 0;
                for (int i = 0; i < actual.size(); i++) {
                    scale = Math.max(scale, Math.abs(expected.getFloat(i)));
                    diff = Math.max(diff, Math.abs(expected.getFloat(i) - actual.get(i)));
                    bestHost = expected.getFloat(i) > expected.getFloat(bestHost) ? i : bestHost;
                    bestDevice = actual.get(i) > actual.get(bestDevice) ? i : bestDevice;
                }
                errors[t] = diff / scale;
                agree += bestHost == bestDevice ? 1 : 0;
            }
        } finally {
            plan.freeTornadoExecutionPlan();
        }
        System.out.println(
                "[glm5next] "
                        + modelFile
                        + ": "
                        + java.util.Arrays.toString(errors)
                        + ", greedy agreement "
                        + agree
                        + "/"
                        + tokens.length);
        return new Result(errors, agree);
    }

    // @formatter:off
    /**
     * Wraps every host projection whose device kernel quantizes its input — all but {@code
     * attn_k_b} and {@code attn_v_b}, which read the query and the latent in FP32 — so the host
     * rounds the activation to int8 per 32-block exactly as the device does. The two paths then
     * make the same discrete choices (routed experts, indexer pools) and differ by summation order
     * only.
     */
    // @formatter:on
    private static void emulateInt8Activations(Glm5NextStandardWeights weights)
            throws ReflectiveOperationException {
        // The logits kernel quantizes the final hidden state too.
        var output = Glm5NextStandardWeights.class.getDeclaredField("output");
        output.setAccessible(true);
        output.set(weights, new Int8Activations(weights.output));
        var w = weights.layers;
        var k = w.kda();
        var s = w.sparse();
        var f = w.ffn();
        for (FloatTensor[] slots :
                List.of(
                        k.q(),
                        k.k(),
                        k.v(),
                        k.decayA(),
                        k.decayB(),
                        k.beta(),
                        k.gateA(),
                        k.gateB(),
                        k.output(),
                        s.qA(),
                        s.qB(),
                        s.kvA(),
                        s.output(),
                        s.indexQ(),
                        s.indexK(),
                        s.indexWeights(),
                        s.poolGate(),
                        f.gate(),
                        f.up(),
                        f.down(),
                        f.sharedGate(),
                        f.sharedUp(),
                        f.sharedDown())) {
            for (int l = 0; l < slots.length; l++) {
                if (slots[l] != null) {
                    slots[l] = new Int8Activations(slots[l]);
                }
            }
        }
        for (List<List<FloatTensor>> stacks :
                List.of(f.gateExperts(), f.upExperts(), f.downExperts())) {
            for (List<FloatTensor> layer : stacks) {
                layer.replaceAll(Int8Activations::new);
            }
        }
    }

    /** A weight whose dot products first round the activation to int8 per 32-block. */
    private static final class Int8Activations extends FloatTensor {
        private final FloatTensor weight;

        Int8Activations(FloatTensor weight) {
            this.weight = weight;
        }

        @Override
        public float dot(int thisOffset, FloatTensor that, int thatOffset, int size) {
            float result = 0f;
            for (int b = 0; b < size; b += 32) {
                float max = 0f;
                for (int j = 0; j < 32; j++) {
                    max = Math.max(max, Math.abs(that.getFloat(thatOffset + b + j)));
                }
                float inverse = max > 0f ? 127f / max : 0f;
                float scale = max / 127f;
                float block = 0f;
                for (int j = 0; j < 32; j++) {
                    float scaled = that.getFloat(thatOffset + b + j) * inverse;
                    int q = (int) (scaled + (scaled >= 0f ? 0.5f : -0.5f));
                    q = Math.min(127, Math.max(-127, q));
                    block += weight.getFloat(thisOffset + b + j) * q;
                }
                result += block * scale;
            }
            return result;
        }

        @Override
        public int size() {
            return weight.size();
        }

        @Override
        public float getFloat(int index) {
            return weight.getFloat(index);
        }

        @Override
        public void setFloat(int index, float value) {
            throw new UnsupportedOperationException("a weight");
        }

        @Override
        protected FloatVector getFloatVector(VectorSpecies<Float> species, int offset) {
            throw new UnsupportedOperationException("read through dot");
        }

        @Override
        protected GGMLType type() {
            return GGMLType.Q8_0;
        }

        @Override
        public MemorySegment asMemorySegment() {
            return weight.asMemorySegment();
        }
    }

    private static Path resource(String file) throws URISyntaxException {
        return Path.of(
                Glm5NextDecodeParityAccelTest.class
                        .getResource("/goldens/glm5next-tiny/" + file)
                        .toURI());
    }
}

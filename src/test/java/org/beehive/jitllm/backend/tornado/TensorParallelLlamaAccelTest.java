package org.beehive.jitllm.backend.tornado;

import static org.junit.Assert.assertTrue;
import static org.junit.Assume.assumeTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import org.beehive.jitllm.backend.tornado.layers.PackedActivationTasks;
import org.beehive.jitllm.inference.Logits;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.model.loader.ModelLoader;
import org.beehive.jitllm.runtime.backend.DeviceSplit;
import org.junit.BeforeClass;
import org.junit.Test;

// @formatter:off
/**
 * A Llama model split by tensor ({@code --split-mode tensor}) decodes like the same model on one
 * device, token by token.
 *
 * <p>With the activations in FP32 the two agree to the rounding a different order of summation
 * gives. With the activations quantized to eight bits (the default on CUDA) that rounding is enough
 * to flip the odd activation from one int8 value to the next, and the flips compound over the
 * layers: one device and the split then differ by as much as either differs from FP32, so the split
 * is held to being as close to the FP32 single-device logits as the single device itself is.
 *
 * <p>The model is {@code -Djitllm.test.tp.model} (default {@code
 * $JITLLM_TEST_MODELS/Llama-3.2-1B-Instruct-Q8_0.gguf}), the devices {@code
 * -Djitllm.test.tp.devices} (default {@code 0:0}, one device, which needs no NCCL). Skipped when
 * the model is not there.
 */
// @formatter:on
public class TensorParallelLlamaAccelTest {

    private static final int CONTEXT = 128;

    /** Llama 3 token ids: a begin-of-text and an ordinary sentence. */
    private static final int[] TOKENS = {
        128000, 791, 6864, 315, 9822, 374, 12366, 13, 578, 3363, 315, 279, 12366, 374, 279, 1888,
        315, 1202, 11, 323, 433, 374, 3967, 369, 1202, 7677, 13, 1102, 706, 1690, 18999, 323
    };

    private static Model model;
    private static String devices;

    @BeforeClass
    public static void load() throws Exception {
        Path file = modelFile();
        assumeTrue("no model at " + file, Files.isRegularFile(file));
        devices = System.getProperty("jitllm.test.tp.devices", "0:0");
        System.setProperty("use.tornadovm", "true");
        model = ModelLoader.loadModel(file, CONTEXT, true, true);
    }

    @Test
    public void withFp32ActivationsTheSplitAgreesToRounding() {
        Comparison c = compare(decode(null, false), decode(devices, false));
        report("FP32 activations, split against one device", c);
        assertTrue("worst relative logit difference " + c.worst, c.worst < 1e-3f);
        assertTrue("greedy agreement " + c.agree, c.agree >= TOKENS.length - 1);
    }

    @Test
    public void withInt8ActivationsTheSplitIsAsCloseToFp32AsOneDevice() {
        if (!PackedActivationTasks.supported()) {
            return;
        }
        float[][] reference = decode(null, false);
        Comparison one = compare(reference, decode(null, true));
        Comparison split = compare(reference, decode(devices, true));
        report("int8 activations, one device against FP32", one);
        report("int8 activations, split against FP32", split);
        assertTrue(
                "split " + split.worst + " against one device " + one.worst,
                split.worst <= 2 * one.worst + 1e-3f);
        assertTrue(
                "greedy agreement " + split.agree + " against one device " + one.agree,
                split.agree >= one.agree - 2);
    }

    private record Comparison(float worst, int agree, float[] errors) {}

    private static Comparison compare(float[][] expected, float[][] actual) {
        float worst = 0f;
        int agree = 0;
        float[] errors = new float[TOKENS.length];
        for (int t = 0; t < TOKENS.length; t++) {
            float scale = 0f;
            float diff = 0f;
            int bestExpected = 0;
            int bestActual = 0;
            for (int i = 0; i < expected[t].length; i++) {
                scale = Math.max(scale, Math.abs(expected[t][i]));
                diff = Math.max(diff, Math.abs(expected[t][i] - actual[t][i]));
                bestExpected = expected[t][i] > expected[t][bestExpected] ? i : bestExpected;
                bestActual = actual[t][i] > actual[t][bestActual] ? i : bestActual;
            }
            errors[t] = diff / scale;
            worst = Math.max(worst, errors[t]);
            agree += bestExpected == bestActual ? 1 : 0;
        }
        return new Comparison(worst, agree, errors);
    }

    private static void report(String what, Comparison c) {
        System.out.println(
                "[tensor split "
                        + devices
                        + "] "
                        + what
                        + ": worst relative logit difference "
                        + c.worst
                        + ", greedy agreement "
                        + c.agree
                        + "/"
                        + TOKENS.length
                        + ", by position "
                        + java.util.Arrays.toString(c.errors));
    }

    /**
     * Every position's logits, on one device ({@code split} null) or split by tensor across {@code
     * split}, with the activations quantized to eight bits or not.
     */
    private static float[][] decode(String split, boolean int8Activations) {
        String previous = System.getProperty(PackedActivationTasks.DISABLE_PROPERTY);
        System.setProperty(
                PackedActivationTasks.DISABLE_PROPERTY, Boolean.toString(int8Activations));
        if (split != null) {
            System.setProperty(DeviceSplit.DEVICES_PROPERTY, split);
            System.setProperty(DeviceSplit.MODE_PROPERTY, "tensor");
            System.setProperty(DeviceSplit.TRANSPORT_PROPERTY, "nccl");
        }
        State state = model.createNewState();
        TornadoVMMasterPlan plan;
        try {
            plan = TornadoVMMasterPlan.initializeTornadoVMPlan(state, model);
        } finally {
            System.clearProperty(DeviceSplit.DEVICES_PROPERTY);
            System.clearProperty(DeviceSplit.MODE_PROPERTY);
            System.clearProperty(DeviceSplit.TRANSPORT_PROPERTY);
            if (previous == null) {
                System.clearProperty(PackedActivationTasks.DISABLE_PROPERTY);
            } else {
                System.setProperty(PackedActivationTasks.DISABLE_PROPERTY, previous);
            }
        }
        float[][] logits = new float[TOKENS.length][];
        try {
            for (int t = 0; t < TOKENS.length; t++) {
                Logits l = TornadoForwardPass.forward(model, state, TOKENS[t], t, plan);
                logits[t] = new float[l.size()];
                for (int i = 0; i < l.size(); i++) {
                    logits[t][i] = l.get(i);
                }
            }
        } finally {
            plan.freeTornadoExecutionPlan();
        }
        return logits;
    }

    private static Path modelFile() {
        String explicit = System.getProperty("jitllm.test.tp.model");
        if (explicit != null) {
            return Path.of(explicit);
        }
        String dir = System.getenv("JITLLM_TEST_MODELS");
        return Path.of(
                dir != null ? dir : System.getProperty("user.home") + "/.jitllm/test-models",
                "Llama-3.2-1B-Instruct-Q8_0.gguf");
    }
}

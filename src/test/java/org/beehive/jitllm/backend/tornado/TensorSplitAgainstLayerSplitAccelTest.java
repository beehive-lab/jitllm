package org.beehive.jitllm.backend.tornado;

import static org.junit.Assert.assertTrue;
import static org.junit.Assume.assumeTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import org.beehive.jitllm.inference.Logits;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.model.loader.ModelLoader;
import org.beehive.jitllm.runtime.backend.DeviceSplit;
import org.beehive.jitllm.runtime.policy.StorageOptions;
import org.junit.Test;

// @formatter:off
/**
 * A model split by tensor against the same model split by layer, logit by logit, on the same
 * tokens: a prompt and the layer split's own greedy continuation of it, fed to both (teacher
 * forcing), so that a choice one split makes differently does not carry into the positions after
 * it.
 *
 * <p>For a model too large for one device, the layer split is the reference: it computes what one
 * device would. A measurement as much as a test: it prints, at every position, the largest logit
 * difference relative to the largest logit, whether the two splits' top token agrees and how many
 * of their top five they share; it fails only on a disagreement no rounding explains.
 *
 * <p>Runs when {@code -Djitllm.test.split.model} names a model; {@code -Djitllm.test.split.devices}
 * (default {@code 0:0,0:1,0:2,0:3}) are the devices, {@code -Djitllm.test.split.positions} (default
 * 64) the positions compared.
 */
// @formatter:on
public class TensorSplitAgainstLayerSplitAccelTest {

    private static final String PROMPT =
            "The history of the city begins with a small settlement on the river, where traders"
                    + " from the coast met farmers from the hills. Over the following centuries";

    @Test
    public void theTensorSplitComputesTheLayerSplitsLogits() throws Exception {
        String file = System.getProperty("jitllm.test.split.model");
        assumeTrue(
                "no -Djitllm.test.split.model", file != null && Files.isRegularFile(Path.of(file)));
        String devices = System.getProperty("jitllm.test.split.devices", "0:0,0:1,0:2,0:3");
        int positions = Integer.getInteger("jitllm.test.split.positions", 64);
        System.setProperty("use.tornadovm", "true");
        Model model = ModelLoader.loadModel(Path.of(file), positions + 8, true, true);

        List<Integer> prompt = model.tokenizer().encodeAsList(PROMPT);
        int[] tokens = new int[positions];
        float[][] layer = decode(model, devices, "layer", prompt, tokens, true);
        float[][] tensor = decode(model, devices, "tensor", prompt, tokens, false);

        int agree = 0;
        float worst = 0f;
        float[] errors = new float[positions];
        int[] shared = new int[positions];
        for (int t = 0; t < positions; t++) {
            float scale = 0f;
            float diff = 0f;
            for (int i = 0; i < layer[t].length; i++) {
                scale = Math.max(scale, Math.abs(layer[t][i]));
                diff = Math.max(diff, Math.abs(layer[t][i] - tensor[t][i]));
            }
            errors[t] = diff / scale;
            worst = Math.max(worst, errors[t]);
            int[] a = top(layer[t], 5);
            int[] b = top(tensor[t], 5);
            agree += a[0] == b[0] ? 1 : 0;
            for (int x : a) {
                for (int y : b) {
                    shared[t] += x == y ? 1 : 0;
                }
            }
        }
        System.out.println(
                "[split "
                        + devices
                        + "] tensor against layer: worst relative logit difference "
                        + worst
                        + ", top-1 agreement "
                        + agree
                        + "/"
                        + positions
                        + "\n  by position "
                        + Arrays.toString(errors)
                        + "\n  top-5 shared "
                        + Arrays.toString(shared));
        assertTrue("top-1 agreement " + agree + "/" + positions, agree >= positions * 3 / 4);
    }

    // @formatter:off
    /**
     * Every position's logits with the model split across {@code devices} in {@code mode}. The
     * prompt first, then, when {@code choose}, each position's greedy token into {@code tokens};
     * otherwise {@code tokens} as they are.
     */
    // @formatter:on
    private static float[][] decode(
            Model model,
            String devices,
            String mode,
            List<Integer> prompt,
            int[] tokens,
            boolean choose) {
        State state = State.withStorageOptions(StorageOptions.fp32(), model::createNewState);
        System.setProperty(DeviceSplit.DEVICES_PROPERTY, devices);
        System.setProperty(DeviceSplit.MODE_PROPERTY, mode);
        System.setProperty(DeviceSplit.TRANSPORT_PROPERTY, "nccl");
        TornadoVMMasterPlan plan;
        try {
            plan = TornadoVMMasterPlan.initializeTornadoVMPlan(state, model);
        } finally {
            System.clearProperty(DeviceSplit.DEVICES_PROPERTY);
            System.clearProperty(DeviceSplit.MODE_PROPERTY);
            System.clearProperty(DeviceSplit.TRANSPORT_PROPERTY);
        }
        float[][] logits = new float[tokens.length][];
        try {
            for (int t = 0; t < tokens.length; t++) {
                if (choose) {
                    tokens[t] = t < prompt.size() ? prompt.get(t) : top(logits[t - 1], 1)[0];
                }
                Logits l = TornadoForwardPass.forward(model, state, tokens[t], t, plan);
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

    /** The indices of the {@code k} largest values, largest first. */
    private static int[] top(float[] values, int k) {
        int[] best = new int[k];
        Arrays.fill(best, -1);
        for (int i = 0; i < values.length; i++) {
            for (int j = 0; j < k; j++) {
                if (best[j] < 0 || values[i] > values[best[j]]) {
                    System.arraycopy(best, j, best, j + 1, k - j - 1);
                    best[j] = i;
                    break;
                }
            }
        }
        return best;
    }
}

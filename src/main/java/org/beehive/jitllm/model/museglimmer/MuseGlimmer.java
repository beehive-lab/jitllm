package org.beehive.jitllm.model.museglimmer;

import java.util.List;
import java.util.Set;
import java.util.function.IntConsumer;
import org.beehive.jitllm.backend.tornado.TornadoVMMasterPlan;
import org.beehive.jitllm.inference.TokenGenerationLoop;
import org.beehive.jitllm.inference.sampler.Sampler;
import org.beehive.jitllm.inference.state.MuseGlimmerState;
import org.beehive.jitllm.inference.state.State;
import org.beehive.jitllm.inference.weights.Weights;
import org.beehive.jitllm.model.AbstractModel;
import org.beehive.jitllm.model.ModelType;
import org.beehive.jitllm.model.format.ChatFormat;
import org.beehive.jitllm.runtime.model.ArchitectureId;
import org.beehive.jitllm.runtime.policy.ExecutionPolicy.PhaseStrategy;
import org.beehive.jitllm.tokenizer.Tokenizer;

/**
 * Meta's Muse Glimmer (30B), text only: a dense decoder with grouped-query attention, three
 * sliding-window layers to every global one, a sigmoid gate on the attention output, and norms on
 * both sides of each block.
 */
public final class MuseGlimmer extends AbstractModel {

    private static final ArchitectureId ARCHITECTURE = ArchitectureId.of("muse-glimmer");

    private final MuseGlimmerConfiguration configuration;

    public MuseGlimmer(
            MuseGlimmerConfiguration configuration,
            Tokenizer tokenizer,
            Weights weights,
            ChatFormat chatFormat) {
        super(tokenizer, weights, chatFormat);
        this.configuration = configuration;
    }

    @Override
    public MuseGlimmerConfiguration configuration() {
        return configuration;
    }

    @Override
    public Tokenizer tokenizer() {
        return tokenizer;
    }

    @Override
    public ModelType getModelType() {
        return ModelType.MUSE_GLIMMER;
    }

    @Override
    public ArchitectureId architectureId() {
        return ARCHITECTURE;
    }

    /** The key/value width: heads times the stated head size, not a fraction of {@code dim}. */
    @Override
    public int kvCacheDim() {
        return configuration.kvDim();
    }

    @Override
    public State createNewState() {
        return seeded(new MuseGlimmerState(configuration, -1));
    }

    @Override
    public State createNewState(int batchsize) {
        return seeded(new MuseGlimmerState(configuration, batchsize));
    }

    @Override
    public State createNewState(org.beehive.jitllm.runtime.kv.KvLease lease) {
        if (lease == null || lease.storage() == null) {
            return createNewState();
        }
        return seeded(new MuseGlimmerState(configuration, -1, lease));
    }

    /** Seeded with the beginning-of-text token, which every prompt starts with. */
    private State seeded(State state) {
        state.latestToken = chatFormat.getBeginOfText();
        return state;
    }

    @Override
    public boolean shouldAddBeginOfText() {
        return true;
    }

    @Override
    public boolean shouldAddSystemPrompt() {
        return true;
    }

    /** No {@code <think>} prefix: the model addresses its reasoning to itself. */
    @Override
    public boolean shouldIncludeReasoning() {
        return false;
    }

    @Override
    public List<Integer> generateTokens(
            State state,
            int startPosition,
            List<Integer> promptTokens,
            Set<Integer> stopTokens,
            int maxTokens,
            Sampler sampler,
            boolean echo,
            IntConsumer onTokenGenerated) {
        return TokenGenerationLoop.generateTokensQwen3(
                this,
                state,
                startPosition,
                promptTokens,
                stopTokens,
                maxTokens,
                sampler,
                echo,
                onTokenGenerated);
    }

    @Override
    public List<Integer> generateTokensGPU(
            State state,
            int startPosition,
            List<Integer> promptTokens,
            Set<Integer> stopTokens,
            int maxTokens,
            Sampler sampler,
            boolean echo,
            IntConsumer onTokenGenerated,
            TornadoVMMasterPlan tornadoVMPlan) {
        if (state.executionPolicy().phaseStrategy() == PhaseStrategy.PREFILL_DECODE
                && state.executionPolicy().prefillBatchSize() > 1) {
            return TokenGenerationLoop.generateTokensGPUPrefillDecode(
                    this,
                    state,
                    startPosition,
                    promptTokens,
                    stopTokens,
                    maxTokens,
                    sampler,
                    echo,
                    onTokenGenerated,
                    tornadoVMPlan);
        }
        if (state.executionPolicy().phaseStrategy() == PhaseStrategy.PREFILL_DECODE) {
            throw new UnsupportedOperationException(
                    "muse-glimmer has no sequential prefill/decode plan; use batched prefill or the"
                            + " standard path");
        }
        return TokenGenerationLoop.generateTokensGPUQwen3(
                this,
                state,
                startPosition,
                promptTokens,
                stopTokens,
                maxTokens,
                sampler,
                echo,
                onTokenGenerated,
                tornadoVMPlan);
    }

    /**
     * Its own loops feed the prompt from the start position; only the shared prefill loop feeds a
     * seed.
     */
    @Override
    public boolean continuationFeedsSeed(
            boolean gpu, org.beehive.jitllm.runtime.policy.ExecutionPolicy policy) {
        return TokenGenerationLoop.qwen3StyleLoopFeedsSeed(this, gpu, policy);
    }

    /** The device prefill loop is the shared one that charges the whole prompt. */
    @Override
    public boolean prefillChargesWholePrompt() {
        return true;
    }
}

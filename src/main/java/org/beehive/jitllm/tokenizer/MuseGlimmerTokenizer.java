package org.beehive.jitllm.tokenizer;

import java.util.Map;

/**
 * Muse Glimmer's tokenizer, declared by {@code tokenizer.ggml.pre = "inkling2"}.
 *
 * <p>The split is the one {@link GptOssTokenizer} documents. A chunk that is itself a vocabulary
 * entry is emitted whole, without running the merges. Every token from {@code <|begin_of_text|>} on
 * is special.
 */
public class MuseGlimmerTokenizer extends Qwen3Tokenizer {

    public MuseGlimmerTokenizer(Map<String, Object> metadata, Vocabulary vocabulary) {
        super(metadata, vocabulary, "<|begin_of_text|>", GptOssTokenizer.GPT4O_PATTERN);
    }

    @Override
    protected boolean ignoreMerges() {
        return true;
    }

    /** The id of a special token by its text, such as {@code <|start|>}. */
    public int special(String token) {
        Integer id = getSpecialTokens().get(token);
        if (id == null) {
            throw new IllegalStateException("Muse Glimmer vocabulary has no " + token);
        }
        return id;
    }
}

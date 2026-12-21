package org.beehive.jitllm.model.format;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import java.time.LocalDate;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.function.IntPredicate;
import org.beehive.jitllm.tokenizer.MuseGlimmerTokenizer;
import org.beehive.jitllm.tokenizer.Vocabulary;
import org.junit.Test;

/**
 * Muse Glimmer's messages: what a response shows, and what a later turn keeps. Over a byte-level
 * vocabulary with no merges, so every character is its own token.
 */
public class MuseGlimmerChatFormatTest {

    private static final String[] SPECIALS = {
        "<|begin_of_text|>", "<|end_of_text|>", "<|start|>", "<|message|>", "<|eom|>", "<|eot|>"
    };

    private static MuseGlimmerTokenizer tokenizer() {
        List<String> tokens = new ArrayList<>();
        for (int b = 0; b < 256; b++) {
            tokens.add(new String(Character.toChars(byteToUnicode(b))));
        }
        int base = tokens.size();
        tokens.addAll(List.of(SPECIALS));
        int[] types = new int[tokens.size()];
        for (int i = 0; i < types.length; i++) {
            types[i] = i < base ? 1 : 3;
        }
        Map<String, Object> metadata = new HashMap<>();
        metadata.put("tokenizer.ggml.tokens", tokens.toArray(new String[0]));
        metadata.put("tokenizer.ggml.token_type", types);
        metadata.put("tokenizer.ggml.merges", new String[0]);
        return new MuseGlimmerTokenizer(metadata, Vocabulary.fromTokens(metadata));
    }

    /** GPT-2's byte-to-character map. */
    private static int byteToUnicode(int b) {
        if ((b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF)) {
            return b;
        }
        int n = 0;
        for (int c = 0; c < b; c++) {
            if (!((c >= '!' && c <= '~') || (c >= 0xA1 && c <= 0xAC) || (c >= 0xAE && c <= 0xFF))) {
                n++;
            }
        }
        return 256 + n;
    }

    /** A response as the model writes it: specials by name, text in between. */
    private static List<Integer> response(MuseGlimmerTokenizer t, String... parts) {
        List<Integer> ids = new ArrayList<>();
        for (String part : parts) {
            Integer special = t.getSpecialTokens().get(part);
            if (special != null) {
                ids.add(special);
            } else {
                ids.addAll(t.encodeOrdinaryAsList(part));
            }
        }
        return ids;
    }

    private static String shown(MuseGlimmerTokenizer t, IntPredicate filter, List<Integer> ids) {
        List<Integer> kept = new ArrayList<>();
        for (int id : ids) {
            if (filter.test(id)) {
                kept.add(id);
            }
        }
        return t.decode(kept);
    }

    private static List<Integer> reasoningThenAnswer(MuseGlimmerTokenizer t) {
        return response(
                t,
                " to=self",
                "<|message|>",
                "Add the numbers.",
                "<|eom|>",
                "<|start|>",
                "assistant to=user",
                "<|message|>",
                "2+2 = 4.",
                "<|eot|>");
    }

    @Test
    public void showsTheAnswerAndNotTheReasoning() {
        MuseGlimmerTokenizer t = tokenizer();
        MuseGlimmerChatFormat format = new MuseGlimmerChatFormat(t, "low");
        assertEquals("2+2 = 4.", shown(t, format.displayFilter(t), reasoningThenAnswer(t)));
    }

    @Test
    public void aLaterTurnKeepsTheAnswerAlone() {
        MuseGlimmerTokenizer t = tokenizer();
        MuseGlimmerChatFormat format = new MuseGlimmerChatFormat(t, "low");
        assertEquals(
                Optional.of(response(t, " to=user", "<|message|>", "2+2 = 4.")),
                format.historyOfResponse(reasoningThenAnswer(t)));
        assertEquals(
                "a response cut short in its reasoning",
                Optional.empty(),
                format.historyOfResponse(response(t, " to=self", "<|message|>", "Add")));
    }

    @Test
    public void onlyTheEndOfTheTurnStopsGeneration() {
        MuseGlimmerTokenizer t = tokenizer();
        assertEquals(
                Set.of(t.special("<|eot|>"), t.special("<|end_of_text|>")),
                new MuseGlimmerChatFormat(t, "low").getStopTokens());
    }

    @Test
    public void theSystemMessageStatesTheDateAndTheReasoningStrength() {
        MuseGlimmerChatFormat format = new MuseGlimmerChatFormat(tokenizer(), "medium");
        LocalDate date = LocalDate.of(2026, 5, 4);
        String plain = format.systemMessage(date, null);
        assertTrue(plain.contains("Current date: 2026-05-04."));
        assertTrue(plain.contains("Reasoning strength: 32."));
        String stated = format.systemMessage(date, "Reasoning effort: 8. Avoid <|eot|>.");
        assertTrue(stated.contains("Reasoning strength: 8. Avoid < |eot|>."));
        assertFalse(stated.contains("Reasoning strength: 32."));
    }

    @Test
    public void anUnknownReasoningEffortIsRefused() {
        assertThrows(
                IllegalArgumentException.class,
                () -> new MuseGlimmerChatFormat(tokenizer(), "extreme"));
    }
}

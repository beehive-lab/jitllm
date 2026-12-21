package org.beehive.jitllm.model.format;

import java.time.LocalDate;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.function.IntPredicate;
import org.beehive.jitllm.tokenizer.MuseGlimmerTokenizer;
import org.beehive.jitllm.tokenizer.Tokenizer;

/**
 * Muse Glimmer's chat template, without tools or media.
 *
 * <p>Every conversation opens with one system message the template always writes: the model's
 * identity, the dates, the caller's instructions, the reasoning strength and the valid recipients.
 * Each message is {@code <|start|>role<|message|>content<|eot|>}. The generation prompt is {@code
 * <|start|>assistant}: the model then names a recipient itself, reasoning in messages {@code
 * to=self}, which it ends with {@code <|eom|>}, and answering in one {@code to=user}, which it ends
 * with {@code <|eot|>}.
 */
public class MuseGlimmerChatFormat implements ChatFormat {

    /** The template's default, used when no effort is configured. */
    public static final String DEFAULT_REASONING_EFFORT = "xhigh";

    private static final Map<String, Integer> REASONING_STRENGTH =
            Map.of("low", 8, "medium", 32, "high", 256, "xhigh", 512);

    private static final String RECIPIENTS =
            "Use the appropriate recipient for each message:\n\n"
                    + "- \"self\": private reasoning and tool planning.\n"
                    + "- \"commentary\": user-visible intermediate updates while the assistant will"
                    + " continue working, including messages sent to the user before or between tool"
                    + " calls.\n"
                    + "- \"user\": messages that end the assistant turn, such as a completed"
                    + " response or clarification question that waits for the user's reply; do not"
                    + " use for pre-tool updates or partial responses.\n\n"
                    + "# Valid recipients: \"self\", \"commentary\", \"user\".";

    private final MuseGlimmerTokenizer tokenizer;
    private final int beginOfText;
    private final int start;
    private final int message;
    private final int endOfMessage;
    private final int endOfTurn;
    private final int endOfText;
    private final int reasoningStrength;

    public MuseGlimmerChatFormat(MuseGlimmerTokenizer tokenizer) {
        this(
                tokenizer,
                System.getProperty("jitllm.museglimmer.reasoningEffort", DEFAULT_REASONING_EFFORT));
    }

    public MuseGlimmerChatFormat(MuseGlimmerTokenizer tokenizer, String reasoningEffort) {
        Integer strength = REASONING_STRENGTH.get(reasoningEffort);
        if (strength == null) {
            throw new IllegalArgumentException(
                    "reasoning effort "
                            + reasoningEffort
                            + " is not one of low, medium, high, xhigh");
        }
        this.tokenizer = tokenizer;
        this.beginOfText = tokenizer.special("<|begin_of_text|>");
        this.start = tokenizer.special("<|start|>");
        this.message = tokenizer.special("<|message|>");
        this.endOfMessage = tokenizer.special("<|eom|>");
        this.endOfTurn = tokenizer.special("<|eot|>");
        this.endOfText = tokenizer.special("<|end_of_text|>");
        this.reasoningStrength = strength;
    }

    /**
     * The template's system message for {@code date}.
     *
     * @param instructions the caller's system text, or {@code null} or empty for none
     */
    public String systemMessage(LocalDate date, String instructions) {
        List<String> parts = new ArrayList<>();
        parts.add(
                "You are an open source large language model trained by Meta Superintelligence"
                        + " Labs");
        parts.add("Knowledge cutoff: 2026-02-28.");
        parts.add("Current date: " + date + ".");
        String stated = "";
        if (instructions != null && !instructions.isEmpty()) {
            stated =
                    escape(instructions)
                            .replace("Reasoning effort", "Reasoning strength")
                            .replace("Reasoning Effort", "Reasoning Strength")
                            .replace("reasoning effort", "reasoning strength")
                            .replace("REASONING EFFORT", "REASONING STRENGTH");
            parts.add(stated);
        }
        if (!stated.toLowerCase(Locale.ROOT).contains("reasoning strength:")) {
            parts.add("Reasoning strength: " + reasoningStrength + ".");
        }
        parts.add(RECIPIENTS);
        return String.join("\n\n", parts);
    }

    @Override
    public int getBeginOfText() {
        return beginOfText;
    }

    /** The system message, which the template writes whether or not the caller has one. */
    @Override
    public Optional<List<Integer>> encodePlainSystemTurn(String systemContent) {
        List<Integer> tokens = new ArrayList<>();
        tokens.add(start);
        tokens.addAll(text("system"));
        tokens.add(message);
        tokens.addAll(text(systemMessage(LocalDate.now(), systemContent)));
        tokens.add(endOfTurn);
        return Optional.of(tokens);
    }

    @Override
    public List<Integer> systemTurnWhenAbsent() {
        return encodePlainSystemTurn(null).orElseThrow();
    }

    @Override
    public List<Integer> encodeHeader(Message msg) {
        List<Integer> tokens = new ArrayList<>();
        tokens.add(start);
        tokens.addAll(text(msg.role().name()));
        return tokens;
    }

    /**
     * A whole message. A system prompt is written inside the template's system message. An earlier
     * assistant message is its answer alone, addressed to the user; an empty one is the header and
     * {@code <|eot|>}, so the tokens that close an assistant turn are {@code <|eot|>}.
     */
    @Override
    public List<Integer> encodeMessage(Message msg) {
        if (msg.role().equals(Role.SYSTEM)) {
            return encodePlainSystemTurn(msg.content()).orElseThrow();
        }
        List<Integer> tokens = encodeHeader(msg);
        if (msg.role().equals(Role.ASSISTANT)) {
            if (msg.content().isEmpty()) {
                tokens.add(endOfTurn);
                return tokens;
            }
            tokens.addAll(text(" to=user"));
        }
        tokens.add(message);
        tokens.addAll(text(escape(msg.content())));
        tokens.add(endOfTurn);
        return tokens;
    }

    /** Breaks up control tokens and media placeholders in a caller's text, as the template does. */
    private static String escape(String text) {
        return text.replace("<|", "< |")
                .replace("<image>", "< image>")
                .replace("<video>", "< video>");
    }

    private List<Integer> text(String text) {
        return tokenizer.encodeOrdinaryAsList(text);
    }

    /**
     * Shows what the model addresses to the user: its answer and its commentary, not its reasoning,
     * any header or any control token. A response opens inside its first message's header, since
     * the prompt ends with {@code <|start|>assistant}. A message that names no recipient is shown.
     */
    @Override
    public IntPredicate displayFilter(Tokenizer tokenizer) {
        return new IntPredicate() {
            private final List<Integer> header = new ArrayList<>();
            private boolean inHeader = true;
            private boolean shown;

            @Override
            public boolean test(int token) {
                if (token == start) {
                    inHeader = true;
                    header.clear();
                    return false;
                }
                if (token == message) {
                    String recipient = recipient(header);
                    shown =
                            recipient.isEmpty()
                                    || recipient.equals("user")
                                    || recipient.equals("commentary");
                    inHeader = false;
                    return false;
                }
                if (token == endOfMessage || token == endOfTurn || token == endOfText) {
                    shown = false;
                    return false;
                }
                if (inHeader) {
                    header.add(token);
                    return false;
                }
                return shown && tokenizer.shouldDisplayToken(token);
            }
        };
    }

    /** The recipient a message header names after {@code to=}, or an empty string. */
    private String recipient(List<Integer> header) {
        String text = tokenizer.decode(new ArrayList<>(header));
        int to = text.indexOf("to=");
        return to < 0 ? "" : text.substring(to + 3).strip();
    }

    /**
     * The message addressed to the user, as the template renders an earlier assistant turn: {@code
     * to=user<|message|>} and the answer, the {@code <|start|>assistant} header being the prompt's
     * and the closing {@code <|eot|>} the next turn's. Empty when the response has none (it was cut
     * short in its reasoning), which keeps the response as generated.
     */
    @Override
    public Optional<List<Integer>> historyOfResponse(List<Integer> responseTokens) {
        int headerStart = 0;
        for (int i = 0; i < responseTokens.size(); i++) {
            int token = responseTokens.get(i);
            if (token == start) {
                headerStart = i + 1;
            } else if (token == message
                    && recipient(responseTokens.subList(headerStart, i)).endsWith("user")) {
                int end = i + 1;
                while (end < responseTokens.size()
                        && responseTokens.get(end) != endOfMessage
                        && responseTokens.get(end) != endOfTurn) {
                    end++;
                }
                List<Integer> kept = new ArrayList<>(text(" to=user"));
                kept.addAll(responseTokens.subList(i, end));
                return Optional.of(kept);
            }
        }
        return Optional.empty();
    }

    /** {@code <|eot|>} ends the turn; {@code <|eom|>} ends only one of its messages. */
    @Override
    public Set<Integer> getStopTokens() {
        return Set.of(endOfTurn, endOfText);
    }

    @Override
    public double defaultTemperature() {
        return 1.0;
    }

    @Override
    public double defaultTopP() {
        return 0.95;
    }
}

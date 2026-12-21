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
package org.beehive.jitllm.model.format;

import java.util.ArrayList;
import java.util.List;
import java.util.Optional;
import java.util.Set;
import java.util.function.IntPredicate;
import org.beehive.jitllm.tokenizer.Tokenizer;

/**
 * How a family turns messages into tokens.
 *
 * <p>Constructed by each family's loader, which already knows which format it needs. There is
 * deliberately no central factory: a switch over tokenizer types here would mean adding a family
 * edits this file, which is what Rule 15 exists to prevent.
 */
public interface ChatFormat {

    default ChatTokens chatTokens() {
        throw new UnsupportedOperationException(
                "ChatFormat for Llama and Mistral does not support chatTokens");
    }

    List<Integer> encodeHeader(Message message);

    List<Integer> encodeMessage(Message message);

    int getBeginOfText();

    /**
     * The tokens a prompt opens with: {@link #getBeginOfText()} alone, unless the family's template
     * opens with more than one (GLM writes {@code [gMASK]<sop>}).
     */
    default List<Integer> beginOfTextTokens() {
        return List.of(getBeginOfText());
    }

    Set<Integer> getStopTokens();

    /**
     * Returns {@code true} when this chat format supports tool calling. Formats that implement
     * tool-calling methods must override this to return {@code true}. Callers should check this
     * before passing tool specifications to avoid hitting the default {@link
     * UnsupportedOperationException} deep inside a format method.
     */
    /**
     * The system turn a conversation without tools opens with, when the template writes one that is
     * more than the caller's system text: {@code systemContent} is the conversation's system
     * message, or {@code null} when it has none (the template then still writes the turn). Empty
     * for a format whose system turn is just the message, which is most of them.
     */
    default java.util.Optional<List<Integer>> encodePlainSystemTurn(String systemContent) {
        return java.util.Optional.empty();
    }

    /**
     * The system turn a single prompt opens with when the caller gave no system message, or
     * nothing: for a format whose template writes one regardless.
     */
    default List<Integer> systemTurnWhenAbsent() {
        return List.of();
    }

    default boolean supportsToolCalling() {
        return false;
    }

    /**
     * Returns plain text to append to the system message content when tools are available. Used by
     * formats that inject tool definitions into the <em>system</em> message.
     *
     * <p>Formats that inject tools into the <em>user</em> message instead should override {@link
     * #injectsToolsInUserMessage()}, {@link #toolSystemMessagePrefix()}, and {@link
     * #toolFirstUserMessagePrefix(String)} rather than this method.
     *
     * @param toolsJson JSON array of tool definitions
     */
    default String toolSystemPromptSuffix(String toolsJson) {
        throw new UnsupportedOperationException(
                "Tool calling not supported for: " + getClass().getSimpleName());
    }

    /**
     * Encodes the system message of a request that carries tools.
     *
     * <p>For a format that puts the definitions in the system message, the default appends {@link
     * #toolSystemPromptSuffix(String)} to the caller's system text as plain text; with no system
     * message the suffix stands alone, leading whitespace stripped. For a format that puts them in
     * the first user message ({@link #injectsToolsInUserMessage()}), the system message carries
     * only {@link #toolSystemMessagePrefix()} ahead of the caller's text, and the encoder asks for
     * it without a caller's system message only when that prefix is not empty.
     *
     * <p>Formats override this when their template's text differs from what the default builds —
     * including when it contains control tokens, which must be encoded as tokens rather than as
     * their spelling.
     *
     * @param systemContent the caller's system message text, or {@code null} when the conversation
     *     has none and this message exists only for the tools
     * @param toolsJson the tool definitions (see {@link #toolSystemPromptSuffix(String)})
     */
    default List<Integer> encodeToolSystemMessage(String systemContent, String toolsJson) {
        String content;
        if (injectsToolsInUserMessage()) {
            content = toolSystemMessagePrefix() + (systemContent == null ? "" : systemContent);
        } else {
            content =
                    systemContent == null
                            ? toolSystemPromptSuffix(toolsJson).stripLeading()
                            : systemContent + toolSystemPromptSuffix(toolsJson);
        }
        return encodeMessage(new Message(Role.SYSTEM, content));
    }

    /**
     * The tool system message with the family's reasoning-effort instructions ({@link
     * #reasoningEffortInstructions(String)}) at its front, where a template with that control
     * writes them.
     *
     * <p>A format without the control is never given instructions; it gets the two-argument form.
     *
     * @param reasoningInstructions the instructions, or empty for none
     */
    default List<Integer> encodeToolSystemMessage(
            String systemContent, String toolsJson, String reasoningInstructions) {
        if (!reasoningInstructions.isEmpty()) {
            throw new UnsupportedOperationException(
                    getClass().getSimpleName() + " has no reasoning-effort control");
        }
        return encodeToolSystemMessage(systemContent, toolsJson);
    }

    /**
     * Whether this family's template takes a reasoning effort — Qwen3.8's {@code reasoning_effort},
     * which writes an instruction at the top of the system turn while thinking is on. {@code false}
     * for every other family.
     */
    default boolean supportsReasoningEffort() {
        return false;
    }

    /**
     * The effort the template applies when it is not told one, in its own spelling ({@code
     * "xhigh"}), or {@code null} for a format without the control.
     */
    default String defaultReasoningEffort() {
        return null;
    }

    /**
     * The instructions the template writes at the top of the system turn for an effort ({@code
     * "xhigh"}, {@code "medium"} or {@code "low"}), or an empty string when it writes none.
     */
    default String reasoningEffortInstructions(String effort) {
        return "";
    }

    /**
     * Returns {@code true} when tool results are rendered <em>inside</em> the assistant turn that
     * made the calls, which then stays open (Gemma 4). The conversation encoder then continues that
     * turn with {@link #encodeToolCallContinuation(List)} or {@link
     * #encodeAssistantContinuation(String)} instead of opening a new one, closes it with {@link
     * #encodeOpenAssistantTurnEnd()} before any other role, and adds no assistant header when the
     * conversation ends inside it — the model's answer continues the same turn.
     *
     * <p>{@code false} (the default) keeps every turn self-contained, as ChatML-style formats do.
     */
    default boolean toolResultsStayInAssistantTurn() {
        return false;
    }

    /**
     * Further tool calls inside an assistant turn that is already open. Only called when {@link
     * #toolResultsStayInAssistantTurn()} is {@code true}.
     */
    default List<Integer> encodeToolCallContinuation(List<ToolCallExtract> toolCalls) {
        throw new UnsupportedOperationException(
                "Open assistant turns not supported for: " + getClass().getSimpleName());
    }

    /**
     * Assistant text that continues, and closes, an assistant turn left open by tool results. Only
     * called when {@link #toolResultsStayInAssistantTurn()} is {@code true}.
     */
    default List<Integer> encodeAssistantContinuation(String content) {
        throw new UnsupportedOperationException(
                "Open assistant turns not supported for: " + getClass().getSimpleName());
    }

    /**
     * Closes an assistant turn left open by tool results, before a message of another role. Only
     * called when {@link #toolResultsStayInAssistantTurn()} is {@code true}.
     */
    default List<Integer> encodeOpenAssistantTurnEnd() {
        throw new UnsupportedOperationException(
                "Open assistant turns not supported for: " + getClass().getSimpleName());
    }

    /**
     * Returns {@code true} when this format injects tool definitions into the <em>first user
     * message</em> instead of the system message.
     *
     * <p>When this returns {@code true}, callers should:
     *
     * <ol>
     *   <li>Prepend {@link #toolSystemMessagePrefix()} to the system message content.
     *   <li>Prepend {@link #toolFirstUserMessagePrefix(String)} to the first user message.
     * </ol>
     *
     * When {@code false} (default), callers should append {@link #toolSystemPromptSuffix} to the
     * system message as before.
     */
    default boolean injectsToolsInUserMessage() {
        return false;
    }

    /**
     * Returns text to <em>prepend</em> to the system message content when tools are active and
     * {@link #injectsToolsInUserMessage()} is {@code true}. Default: empty string (no prefix).
     */
    default String toolSystemMessagePrefix() {
        return "";
    }

    /**
     * Returns the preamble to <em>prepend</em> to the first user message when {@link
     * #injectsToolsInUserMessage()} is {@code true}. The preamble should include the tool
     * definitions and usage instructions.
     *
     * @param toolsJson JSON array of tool definitions
     */
    default String toolFirstUserMessagePrefix(String toolsJson) {
        return "";
    }

    /**
     * Re-encodes a prior assistant tool-call turn into the conversation token stream. Used when
     * replaying multi-turn history that contains a previous tool call.
     *
     * @param toolCall the tool call to encode (name + raw arguments JSON)
     */
    default List<Integer> encodeToolCallAssistantTurn(ToolCallExtract toolCall) {
        throw new UnsupportedOperationException(
                "Tool calling not supported for: " + getClass().getSimpleName());
    }

    /**
     * Re-encodes a prior assistant turn that contained one or more tool calls as a <em>single</em>
     * assistant message. Implementations must emit all calls inside one header/footer pair so the
     * model does not see spurious assistant turn boundaries.
     *
     * <p>The default delegates to {@link #encodeToolCallAssistantTurn(ToolCallExtract)} for
     * single-element lists and naively concatenates individual encodings for larger lists — formats
     * that support batch tool calls should override this method.
     *
     * @param toolCalls the ordered list of tool calls from a single assistant turn
     */
    default List<Integer> encodeToolCallAssistantTurn(List<ToolCallExtract> toolCalls) {
        if (toolCalls.isEmpty()) return List.of();
        if (toolCalls.size() == 1) return encodeToolCallAssistantTurn(toolCalls.get(0));
        List<Integer> tokens = new ArrayList<>();
        for (ToolCallExtract tc : toolCalls) {
            tokens.addAll(encodeToolCallAssistantTurn(tc));
        }
        return tokens;
    }

    /**
     * Encodes a tool execution result message in the model-native format.
     *
     * @param toolCallId the ID of the originating tool call (may be ignored by some formats)
     * @param toolName the name of the tool that was called
     * @param result the result content string
     */
    default List<Integer> encodeToolResultTurn(String toolCallId, String toolName, String result) {
        throw new UnsupportedOperationException(
                "Tool calling not supported for: " + getClass().getSimpleName());
    }

    /**
     * One tool result, as {@link #encodeToolResults(List)} receives it.
     *
     * @param toolCallId the id of the call it answers
     * @param toolName the tool that ran
     * @param content the result text
     */
    record ToolResult(String toolCallId, String toolName, String content) {}

    /**
     * Encodes a run of consecutive tool results — every result between one assistant turn and the
     * next non-tool message. Templates that wrap such a run in a single turn (Granite 4 puts them
     * in one {@code user} turn) override this; the default encodes each with {@link
     * #encodeToolResultTurn(String, String, String)}.
     */
    default List<Integer> encodeToolResults(List<ToolResult> results) {
        List<Integer> tokens = new ArrayList<>();
        for (ToolResult result : results) {
            tokens.addAll(
                    encodeToolResultTurn(result.toolCallId(), result.toolName(), result.content()));
        }
        return tokens;
    }

    /**
     * Detects and extracts a tool call from fully decoded model response text. Returns {@link
     * Optional#empty()} when the response is a plain text answer.
     *
     * @param responseText the fully decoded response from the model
     */
    default Optional<ToolCallExtract> extractToolCall(String responseText) {
        return Optional.empty();
    }

    /**
     * Extracts ALL tool calls from a response. Models may emit multiple {@code <tool_call>} blocks
     * in a single turn (batch tool calls). The default delegates to {@link #extractToolCall} for
     * formats that do not support batch calls.
     *
     * @param responseText the fully decoded response from the model
     */
    default List<ToolCallExtract> extractAllToolCalls(String responseText) {
        return extractToolCall(responseText).map(List::of).orElse(List.of());
    }

    /**
     * Returns the recommended default temperature for this chat format. Used when the caller has
     * not explicitly configured a temperature.
     */
    default double defaultTemperature() {
        return 0.7;
    }

    /**
     * Returns the recommended default top-p for this chat format. Used when the caller has not
     * explicitly configured a top-p value.
     */
    default double defaultTopP() {
        return 0.9;
    }

    /**
     * Stop tokens to use when tool calling is enabled. Some models (LLaMA 3.1+) use a different
     * end-of-turn token ({@code <|eom_id|>}) when emitting a tool call instead of a regular
     * response.
     */
    default Set<Integer> getToolAwareStopTokens() {
        return getStopTokens();
    }

    /**
     * Returns {@code true} when this chat format has a controllable thinking/reasoning mode that
     * {@link #encodeThinkingControl(boolean)} can toggle (e.g. Qwen3). Formats that return {@code
     * false} (the default) have no reasoning phase to switch on or off, so the {@code
     * enableThinking} flag is inert for them. Pure reasoning models that always think and offer no
     * off-switch (e.g. DeepSeek-R1) also return {@code false}.
     */
    default boolean supportsThinking() {
        return false;
    }

    /**
     * A fresh filter of which generated tokens a response shows, for one response at a time.
     *
     * <p>Most formats decide token by token, as the tokenizer does. A format whose response carries
     * structure in its tokens (Harmony's channels) keeps state across the response, which is why
     * each response gets its own filter.
     */
    default IntPredicate displayFilter(Tokenizer tokenizer) {
        return tokenizer::shouldDisplayToken;
    }

    /**
     * What a later turn's history keeps of a finished response (its terminal stop token removed),
     * or empty to keep the response as generated. A format whose template renders earlier assistant
     * turns as their answer alone (Harmony keeps only the final channel) answers with those tokens.
     */
    default Optional<List<Integer>> historyOfResponse(List<Integer> responseTokens) {
        return Optional.empty();
    }

    /**
     * The token that closes a reasoning block in a response, or {@code -1} if this format has none.
     *
     * <p>A reasoning format's template drops earlier turns' reasoning from the history it renders;
     * a session that carries history in its cache uses this to do the same.
     */
    default int reasoningEndToken() {
        return -1;
    }

    /**
     * Returns the tokens to append immediately after the assistant header in order to control the
     * model's thinking/reasoning phase. Models that do not {@link #supportsThinking()} return an
     * empty list (the default), so callers can invoke this unconditionally.
     *
     * @param enableThinking when {@code false}, returns the model-native primer that suppresses
     *     reasoning (e.g. Qwen3's pre-closed {@code <think></think>} block); when {@code true},
     *     returns an empty list so the model decides for itself.
     */
    default List<Integer> encodeThinkingControl(boolean enableThinking) {
        return List.of();
    }

    /**
     * What the file's own template writes after the assistant header when no reasoning mode is
     * asked for, or nothing. Example: LFM2.5-24B-A2B's template opens every reply with {@code
     * <think>}, so the default turn does too.
     */
    default List<Integer> defaultGenerationPrimer() {
        return List.of();
    }

    record ChatTokens(
            String tStartHeader,
            String tEndHeader,
            String tEndOfTurn,
            String tEndOfText,
            String tEndOfTextFim) {}

    /**
     * Represents a single message in a LLM chat session.
     *
     * <p>Each message is associated with a specific role (system, user, or assistant) and contains
     * the textual content of that message.
     *
     * @param role the participant who issued the message (SYSTEM, USER, or ASSISTANT).
     * @param content the textual content of the message
     */
    record Message(Role role, String content) {}

    /**
     * Represents the role of a participant in a LLM chat conversation
     *
     * <p>There are three standard roles:
     *
     * <ul>
     *   <li><strong>SYSTEM</strong> - sets the behavior and context of the assistant at the start
     *       of the conversation.
     *   <li><strong>USER</strong> - represents input from the human user.
     *   <li><strong>ASSISTANT</strong> - represents output from the AI assistant.
     * </ul>
     *
     * @param name the string representation of the role
     */
    record Role(String name) {
        public static Role SYSTEM = new Role("system");
        public static Role USER = new Role("user");
        public static Role ASSISTANT = new Role("assistant");
        public static Role FIM_PREFIX = new ChatFormat.Role("fim_prefix");
        public static Role FIM_SUFFIX = new ChatFormat.Role("fim_suffix");
        public static Role FIM_MIDDLE = new ChatFormat.Role("fim_middle");

        @Override
        public String toString() {
            return name;
        }
    }
}

/*
 * Copyright (c) 2024-2026, APT Group, Department of Computer Science,
 * The University of Manchester.
 *
 * Portions of this file are derived from Llama3.java
 * (https://github.com/mukel/llama3.java),
 * Copyright (c) 2024 Alfonso² Peterssen and Copyright (c) 2024 Andrej Karpathy.
 * Used under the MIT License; see the LICENSE file.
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
package org.beehive.jitllm.tokenizer;

import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.OptionalInt;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Collectors;
import java.util.stream.IntStream;
import org.beehive.jitllm.auxiliary.Pair;
import org.beehive.jitllm.auxiliary.Utf8Mask;

public class Qwen3Tokenizer implements Tokenizer {
    static final Map<Integer, Integer> BYTE_ENCODER = bytesToUnicode();
    static final Map<Integer, Integer> BYTE_DECODER =
            BYTE_ENCODER.entrySet().stream()
                    .collect(Collectors.toMap(Map.Entry::getValue, Map.Entry::getKey));
    private static final String QWEN3_PATTERN =
            "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
    private final Pattern compiledPattern;
    private final Vocabulary vocabulary;
    private final Map<Pair<Integer, Integer>, Integer> merges;
    private final Map<String, Integer> specialTokens;
    private final int[] tokenTypes;

    /**
     * Canonical {@code <think>}/{@code </think>} token ids (or -1), captured before they are
     * removed from {@link #specialTokens} so reasoning renders as text. Used to prime the
     * thinking-disabled control block with the tokens the model was actually trained on.
     */
    private final int thinkStartToken;

    private final int thinkEndToken;

    /** buffer to store incomplete UTF-8 sequence */
    private final byte[] bufUtf8 = new byte[4];

    /** index in UTF-8 buffer */
    private int currUtf8Index = 0;

    /** current UTF-8 mask */
    private Utf8Mask currUtf8Mask;

    // @formatter:off
    public Qwen3Tokenizer(
            Map<String, Object> metadata, Vocabulary vocabulary, boolean isDeepSeekR1DistillQwen) {
        this(metadata, vocabulary, isDeepSeekR1DistillQwen, QWEN3_PATTERN);
    }

    /**
     * The same tokenizer under a different pre-tokenizer split.
     *
     * <p>The BPE merges, the byte encoder, the special-token block and the {@code <think>} handling
     * are shared across the Qwen 3 line; only the regex that carves text into chunks before merging
     * differs between generations. {@code qwen35} widens letter runs to take combining marks. That
     * is a parameter, not a second tokenizer, so it is passed in rather than branched on.
     *
     * @param splitPattern the pre-tokenizer regex this model was trained with
     */
    protected Qwen3Tokenizer(
            Map<String, Object> metadata,
            Vocabulary vocabulary,
            boolean isDeepSeekR1DistillQwen,
            String splitPattern) {
        this(
                metadata,
                vocabulary,
                isDeepSeekR1DistillQwen ? "<｜end▁of▁sentence｜>" : "<|endoftext|>",
                splitPattern);
    }

    /**
     * The same tokenizer with a different first special token.
     *
     * <p>Everything from {@code firstSpecialToken} to the end of the vocabulary is treated as
     * special. Qwen's block starts at {@code <|endoftext|>}; a vocabulary whose block starts
     * earlier — LFM2's opens with {@code <|pad|>} and {@code <|startoftext|>} — names its own first
     * token rather than leaving those two to be encoded as text.
     *
     * @param firstSpecialToken the spelling of the lowest-numbered special token
     * @param splitPattern the pre-tokenizer regex this model was trained with
     */
    protected Qwen3Tokenizer(
            Map<String, Object> metadata,
            Vocabulary vocabulary,
            String firstSpecialToken,
            String splitPattern) {
        int[] tokenTypes = (int[]) metadata.get("tokenizer.ggml.token_type");
        String[] mergeLines = (String[]) metadata.get("tokenizer.ggml.merges");

        int allTokens = vocabulary.size();
        int baseTokens =
                vocabulary
                        .getIndex(firstSpecialToken)
                        .orElseThrow(); // assume all tokens after the base ones are special.
        // int reservedSpecialTokens = allTokens - baseTokens;
        List<String> specialTokensList =
                Arrays.stream(vocabulary.tokens(), baseTokens, allTokens).toList();

        assert specialTokensList.stream().allMatch(token -> vocabulary.getIndex(token).isPresent());

        Map<String, Integer> specialTokens =
                IntStream.range(0, specialTokensList.size())
                        .boxed()
                        .collect(
                                Collectors.toMap(
                                        i -> specialTokensList.get(i), i -> baseTokens + i));
        // Capture the canonical think-control token ids BEFORE removing them from the special
        // map (they are removed so reasoning text renders verbatim during decode).
        this.thinkStartToken = specialTokens.getOrDefault("<think>", -1);
        this.thinkEndToken = specialTokens.getOrDefault("</think>", -1);
        specialTokens.remove("<think>");
        specialTokens.remove("</think>");

        this.vocabulary = vocabulary;
        this.compiledPattern = Pattern.compile(splitPattern);
        this.specialTokens = new HashMap<>(specialTokens);
        this.tokenTypes = tokenTypes;
        // A merge line is "first second", and the merged token is the two halves joined. A
        // vocabulary has ~150k of them, so this runs as one plain loop at start-up.
        this.merges = HashMap.newHashMap(mergeLines.length);
        for (String line : mergeLines) {
            int space = line.indexOf(' ');
            String first = line.substring(0, space);
            String second = line.substring(space + 1);
            Pair<Integer, Integer> pair =
                    new Pair<>(
                            vocabulary.getIndex(first).orElseThrow(),
                            vocabulary.getIndex(second).orElseThrow());
            this.merges.put(pair, vocabulary.getIndex(first + second).orElseThrow());
        }
    }

    static List<String> findAll(Pattern pattern, String text) {
        List<String> allMatches = new ArrayList<>();
        Matcher matcher = pattern.matcher(text);
        while (matcher.find()) {
            allMatches.add(matcher.group());
        }
        return allMatches;
    }

    static List<Integer> merge(List<Integer> ids, Pair<Integer, Integer> pair, int idx) {
        List<Integer> newids = new ArrayList<>();
        int i = 0;
        while (i < ids.size()) {
            // if not at the very last position AND the pair matches, replace it
            if (ids.get(i).equals(pair.first())
                    && i < ids.size() - 1
                    && ids.get(i + 1).equals(pair.second())) {
                newids.add(idx);
                i += 2;
            } else {
                newids.add(ids.get(i));
                i += 1;
            }
        }
        return newids;
    }

    /**
     * Returns list of utf-8 byte and a corresponding list of unicode strings. The reversible bpe
     * codes work on unicode strings. This means you need a large # of unicode characters in your
     * vocab if you want to avoid UNKs. When you're at something like a 10B token dataset you end up
     * needing around 5K for decent coverage. This is a significant percentage of your normal, say,
     * 32K bpe vocab. To avoid that, we want lookup tables between utf-8 bytes and unicode strings.
     * And avoids mapping to whitespace/control characters the bpe code barfs on.
     */
    static Map<Integer, Integer> bytesToUnicode() {
        List<Integer> bs = new ArrayList<>();
        IntStream.rangeClosed('!', '~').forEach(bs::add);
        IntStream.rangeClosed('¡', '¬').forEach(bs::add);
        IntStream.rangeClosed('®', 'ÿ').forEach(bs::add);

        List<Integer> cs = new ArrayList<>(bs);
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            if (!bs.contains(b)) {
                bs.add(b);
                cs.add(256 + n);
                n += 1;
            }
        }

        // return dict(zip(bs, cs))
        return IntStream.range(0, bs.size()).boxed().collect(Collectors.toMap(bs::get, cs::get));
    }

    // @formatter:on

    @Override
    public String regexPattern() {
        if (compiledPattern == null) {
            return null;
        }
        return compiledPattern.pattern();
    }

    @Override
    public Map<String, Integer> getSpecialTokens() {
        return specialTokens;
    }

    /** Canonical {@code <think>} token id, or {@code -1} if this GGUF has no think tokens. */
    public int getThinkStartToken() {
        return thinkStartToken;
    }

    /** Canonical {@code </think>} token id, or {@code -1} if this GGUF has no think tokens. */
    public int getThinkEndToken() {
        return thinkEndToken;
    }

    @Override
    public boolean isSpecialToken(int tokenIndex) {
        return specialTokens.containsValue(tokenIndex);
    }

    @Override
    public boolean shouldDisplayToken(int token) {
        int tokenType = getTokenType(token);
        // tokenType 4 allows the display of reasoning (<think>. <\think>)
        return tokenType == 1 || tokenType == 4 || tokenType == 6;
    }

    public int getTokenType(int tokenIndex) {
        if (tokenTypes == null) {
            throw new IllegalStateException(
                    "Qwen3Tokenizer hasn't been constructed using tokenTypes");
        }
        return tokenTypes[tokenIndex];
    }

    private int[] encodeImpl(String text) {
        return encode(text, Set.of()).stream().mapToInt(i -> i).toArray();
    }

    // @formatter:off

    /**
     * Encoding that ignores any special tokens.
     *
     * @param text raw text, not its byte-level form: the pre-tokenizer splits the raw text, and
     *     each chunk is converted to the byte-level alphabet only then, as the reference tokenizers
     *     (Hugging Face, llama.cpp) do
     */
    public List<Integer> encodeOrdinary(String text) {
        // split text into chunks of text by categories defined in regex pattern
        List<String> textChunks = findAll(compiledPattern, text);
        // all chunks of text are encoded separately, then results are joined
        List<Integer> ids = new ArrayList<>();
        for (String chunk : textChunks) {
            String bytes = byteLevel(chunk);
            if (ignoreMerges()) {
                OptionalInt whole = vocabulary.getIndex(bytes);
                if (whole.isPresent()) {
                    ids.add(whole.getAsInt());
                    continue;
                }
            }
            ids.addAll(encodeChunk(bytes));
        }
        return ids;
    }

    /**
     * Whether a pre-tokenizer chunk that is itself a vocabulary entry is emitted as that entry
     * without running the merges, as llama.cpp does for the vocabularies that declare it (GLM-4).
     */
    protected boolean ignoreMerges() {
        return false;
    }

    /**
     * The byte-level alphabet form of raw text: each UTF-8 byte as the code point {@link
     * #BYTE_ENCODER} maps it to, so a space becomes {@code Ġ} and a newline {@code Ċ}. BPE merges
     * operate on this form. It is applied per pre-tokenizer chunk, after the split, never before
     * it: the split regex is written for the raw text, and in the byte-level form a space is a
     * letter ({@code Ġ} is {@code \p{L}}), so none of its whitespace rules would fire.
     */
    static String byteLevel(String raw) {
        StringBuilder sb = new StringBuilder();
        for (byte b : raw.getBytes(StandardCharsets.UTF_8)) {
            sb.appendCodePoint(BYTE_ENCODER.get(Byte.toUnsignedInt(b)));
        }
        return sb.toString();
    }

    // @formatter:on

    private Map<Pair<Integer, Integer>, Integer> getStats(List<Integer> ids) {
        Map<Pair<Integer, Integer>, Integer> map = new HashMap<>();
        for (int i = 0; i + 1 < ids.size(); i++) {
            Pair<Integer, Integer> key = new Pair<>(ids.get(i), ids.get(i + 1));
            map.put(key, map.getOrDefault(key, 0) + 1);
        }
        return map;
    }

    private List<Integer> encodeChunk(String chunk) {
        // return the token ids
        // let's begin. first, convert all bytes to integers in range 0.255
        List<Integer> ids = new ArrayList<>();
        for (int b : chunk.toCharArray()) {
            int tokenIndex = this.vocabulary.getIndex(String.valueOf((char) b)).orElseThrow();
            ids.add(tokenIndex);
        }

        while (ids.size() >= 2) {
            // find the pair with the lowest merge index
            Map<Pair<Integer, Integer>, Integer> stats = getStats(ids);
            Pair<Integer, Integer> pair =
                    stats.keySet().stream()
                            .min(
                                    Comparator.comparingInt(
                                            key ->
                                                    this.merges.getOrDefault(
                                                            key, Integer.MAX_VALUE)))
                            .orElseThrow();
            // subtle: if there are no more merges available, the key will
            // result in an inf for every single pair, and the min will be
            // just the first pair in the list, arbitrarily
            // we can detect this terminating case by a membership check
            if (!this.merges.containsKey(pair)) {
                break; // nothing else can be merged anymore
            }
            // otherwise let's merge the best pair (lowest merge index)
            int idx = this.merges.get(pair);
            ids = merge(ids, pair, idx);
        }
        return ids;
    }

    public int[] encode(String text) {
        return encodeImpl(text);
    }

    // @formatter:off
    @Override
    public List<Integer> encode(String text, Set<String> allowedSpecial) {
        // decode the user desire w.r.t. handling of special tokens
        Set<String> special = allowedSpecial;
        assert getSpecialTokens().keySet().containsAll(special);
        if (special.isEmpty()) {
            // shortcut: if no special tokens, just use the ordinary encoding
            return encodeOrdinaryAsList(text);
        }

        // otherwise, we have to be careful with potential special tokens in text
        // we handle special tokens by splitting the text
        // based on the occurrence of any exact match with any of the special tokens
        // we can use re.split for this. note that surrounding the pattern with ()
        // makes it into a capturing group, so the special tokens will be included
        String specialPattern =
                special.stream().map(Pattern::quote).collect(Collectors.joining("|", "(", ")"));

        String[] specialChunks = text.split(specialPattern);
        // now all the special characters are separated from the rest of the text
        // all chunks of text are encoded separately, then results are joined
        List<Integer> ids = new ArrayList<>();
        for (String part : specialChunks) {
            if (special.contains(part)) {
                // this is a special token, encode it separately as a special case
                ids.add(getSpecialTokens().get(part));
            } else {
                // this is an ordinary sequence, encode it normally
                ids.addAll(encodeOrdinaryAsList(part));
            }
        }
        return ids;
    }

    // @formatter:on

    /** Encode text as ordinary tokens (no special token handling) */
    public List<Integer> encodeOrdinaryAsList(String text) {
        return encodeOrdinary(text);
    }

    @Override
    public List<Integer> encodeAsList(String text) {
        return Arrays.stream(encode(text)).boxed().toList();
    }

    public String decodeImpl(List<Integer> tokens) {
        StringBuilder sb = new StringBuilder();
        for (int token : tokens) {
            String tokenString = vocabulary.get(token);
            sb.append(tokenString);
        }
        return sb.toString();
    }

    @Override
    public String decode(List<Integer> tokens) {
        String decoded = decodeImpl(tokens);
        // The '｜' in '<｜end▁of▁sentence｜>' of DeepSeek-R1 has code-point 65372.
        int[] decodedBytesAsInts =
                decoded.codePoints().map(cp -> cp <= 512 ? BYTE_DECODER.get(cp) : cp).toArray();
        byte[] rawBytes = new byte[decodedBytesAsInts.length + 3];
        int indexRawByte = 0;
        loopDecoded:
        for (int i = 0; i < decoded.length(); i++) {
            byte b = (byte) decodedBytesAsInts[i];
            if (currUtf8Index == 0) {
                for (Utf8Mask utf8Mask : Utf8Mask.MASKS) {
                    if ((b & utf8Mask.mask()) == utf8Mask.pattern()) {
                        currUtf8Mask = utf8Mask;
                        bufUtf8[currUtf8Index++] = b;
                        continue loopDecoded;
                    }
                }
            }
            if (currUtf8Index > 0 && currUtf8Mask != null) {
                bufUtf8[currUtf8Index++] = b;
                if (currUtf8Index == currUtf8Mask.len()) {
                    System.arraycopy(bufUtf8, 0, rawBytes, indexRawByte, currUtf8Mask.len());
                    indexRawByte += currUtf8Mask.len();
                    currUtf8Index = 0;
                    currUtf8Mask = null;
                }
                continue;
            }
            rawBytes[indexRawByte++] = b;
        }
        return new String(rawBytes, 0, indexRawByte, StandardCharsets.UTF_8);
    }

    @Override
    public byte[] tokenBytes(int token) {
        if (token < 0 || token >= vocabulary.size() || isSpecialToken(token)) {
            return null;
        }
        return Tokenizer.byteLevelBytes(vocabulary.get(token), BYTE_DECODER);
    }
}

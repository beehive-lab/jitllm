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
package org.beehive.jitllm.runtime.kv;

import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;

/**
 * The identity of one full KV block in the automatic prefix cache: a link in a hash chain.
 *
 * <p>{@code hash(block i) = SHA-256(hash(block i-1), tokens of block i)}, truncated to 128 bits,
 * with a fixed root for block 0 — vLLM v1's {@code hash_block_tokens}. Because the parent's hash is
 * an input, a block's hash names <b>the whole token prefix up to and including it</b>, not just its
 * own tokens: two blocks holding the same tokens after different openings hash differently, which
 * is what makes their KV interchangeable exactly when their hashes are equal. KV is a function of
 * every earlier position, so nothing weaker would be sound.
 *
 * <p><b>Collisions.</b> A cache hit additionally compares the block's own tokens with the tokens
 * stored when it was cached, so a false hit needs two different <i>parent</i> prefixes to collide
 * in 128 bits of SHA-256. By the birthday bound that has probability about {@code n² / 2^129} for
 * {@code n} cached chains — below 10^-20 for a billion — so the parent is not re-verified. The fast
 * non-cryptographic alternative was rejected: a 64-bit polynomial hash is easy to collide on
 * purpose, and a prefix cache serving untrusted prompts is exactly where that would matter.
 *
 * @param high the first 64 bits of the digest
 * @param low the next 64 bits
 */
public record BlockHash(long high, long low) {

    /** The parent of a sequence's first block. Any fixed value works; it only has to be shared. */
    public static final BlockHash ROOT = new BlockHash(0x6a69746c6c6d4b56L, 0x50726566697843L);

    /**
     * Chains one full block onto its parent.
     *
     * @param parent the previous block's hash, or {@link #ROOT} for block 0
     * @param tokens the sequence's tokens
     * @param from the block's first position in {@code tokens}
     * @param to one past its last position
     */
    public static BlockHash chain(BlockHash parent, int[] tokens, int from, int to) {
        MessageDigest digest = sha256();
        byte[] buffer = new byte[16 + 4 * (to - from)];
        putLong(buffer, 0, parent.high);
        putLong(buffer, 8, parent.low);
        for (int i = from; i < to; i++) {
            int offset = 16 + 4 * (i - from);
            int token = tokens[i];
            buffer[offset] = (byte) (token >>> 24);
            buffer[offset + 1] = (byte) (token >>> 16);
            buffer[offset + 2] = (byte) (token >>> 8);
            buffer[offset + 3] = (byte) token;
        }
        byte[] out = digest.digest(buffer);
        return new BlockHash(getLong(out, 0), getLong(out, 8));
    }

    private static MessageDigest sha256() {
        try {
            return MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException e) {
            // Every Java platform is required to provide SHA-256.
            throw new IllegalStateException("SHA-256 is unavailable on this JVM", e);
        }
    }

    private static void putLong(byte[] buffer, int offset, long value) {
        for (int i = 0; i < 8; i++) {
            buffer[offset + i] = (byte) (value >>> (56 - 8 * i));
        }
    }

    private static long getLong(byte[] buffer, int offset) {
        long value = 0;
        for (int i = 0; i < 8; i++) {
            value = (value << 8) | (buffer[offset + i] & 0xff);
        }
        return value;
    }

    @Override
    public String toString() {
        return String.format("%016x%016x", high, low);
    }
}

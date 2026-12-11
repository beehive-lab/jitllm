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
package org.beehive.jitllm.engine;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import java.util.ArrayList;
import java.util.List;
import org.beehive.jitllm.runtime.batch.BatchSlots;
import org.beehive.jitllm.runtime.kv.BlockPool;
import org.beehive.jitllm.runtime.kv.KvCacheManager;
import org.junit.Test;

/**
 * The claim a prefix cache makes is that the device never runs the positions a previous sequence
 * already ran. That is countable: a recording executor sees every position it was asked to decode,
 * so a second request sharing a prefix should simply not ask for the covered ones.
 */
public class PrefixReuseTest {

    private static final int BLOCK_TOKENS = 4;

    /** Records the positions it was asked to decode, per slot. */
    private static final class RecordingExecutor
            implements org.beehive.jitllm.runtime.batch.BatchExecutor {

        final List<Integer> decodedPositions = new ArrayList<>();
        private final int batchSize;

        RecordingExecutor(int batchSize) {
            this.batchSize = batchSize;
        }

        @Override
        public int maxBatchSize() {
            return batchSize;
        }

        @Override
        public int[] decodeStep(BatchSlots batch) {
            int[] tokens = new int[batch.width()];
            for (int i = 0; i < batch.width(); i++) {
                if (batch.active()[i]) {
                    decodedPositions.add(batch.positions()[i]);
                    tokens[i] = 500 + batch.positions()[i];
                }
            }
            return tokens;
        }

        @Override
        public boolean isStopToken(int token) {
            return false;
        }
    }

    /** Runs one request to completion and answers the positions it decoded. */
    private static List<Integer> runOne(
            LLMEngine engine, RecordingExecutor executor, int[] prompt, int maxNew) {
        executor.decodedPositions.clear();
        RequestHandle handle = engine.addRequest(prompt, maxNew, null);
        while (!handle.isTerminal()) {
            engine.step();
        }
        assertEquals(maxNew, handle.tokenCount());
        return new ArrayList<>(executor.decodedPositions);
    }

    /**
     * A second request with the same nine-token prompt skips both of its full blocks: eight
     * positions are never fed again, and only the last prompt token and the decode are.
     */
    @Test
    public void aSharedPrefixIsNeverDecodedTwice() {
        BlockPool pool = new BlockPool(4 * 4, 4, 4, BLOCK_TOKENS, 1024);
        try (KvCacheManager manager = new KvCacheManager(pool)) {
            manager.enablePrefixCaching();
            RecordingExecutor executor = new RecordingExecutor(1);
            int[] prompt = {11, 12, 13, 14, 15, 16, 17, 18, 19};

            try (LLMEngine engine =
                    new LLMEngine(TestModels.sharedKvCapable(), manager, executor, 1, 8)) {
                List<Integer> first = runOne(engine, executor, prompt, 2);
                List<Integer> second = runOne(engine, executor, prompt, 2);

                assertEquals("the first fed every position", 0, (int) first.get(0));
                assertEquals(
                        "the second skipped exactly the two cached blocks",
                        first.size() - 2 * BLOCK_TOKENS,
                        second.size());
                assertEquals(
                        "and started at the first uncached position",
                        2 * BLOCK_TOKENS,
                        (int) second.get(0));
                assertEquals(1, manager.prefixCache().hits());
                assertEquals(2, manager.prefixCache().blocksReused());
            }
        }
    }

    /**
     * A prompt that is exactly two blocks reuses only the first: its last token is always fed again
     * — the cache holds its KV, not the logits the first generated token comes from — and feeding
     * it must not write into a shared block, so the block holding it is recomputed.
     */
    @Test
    public void theBlockHoldingTheLastPromptTokenIsRecomputed() {
        BlockPool pool = new BlockPool(4 * 4, 4, 4, BLOCK_TOKENS, 1024);
        try (KvCacheManager manager = new KvCacheManager(pool)) {
            manager.enablePrefixCaching();
            RecordingExecutor executor = new RecordingExecutor(1);
            int[] prompt = {11, 12, 13, 14, 15, 16, 17, 18};

            try (LLMEngine engine =
                    new LLMEngine(TestModels.sharedKvCapable(), manager, executor, 1, 8)) {
                List<Integer> first = runOne(engine, executor, prompt, 2);
                List<Integer> second = runOne(engine, executor, prompt, 2);

                assertTrue("the second request ran fewer steps", second.size() < first.size());
                assertEquals(first.size() - BLOCK_TOKENS, second.size());
                assertEquals(BLOCK_TOKENS, (int) second.get(0));
                assertEquals(1, manager.prefixCache().blocksReused());
            }
        }
    }

    /**
     * Generated tokens fill blocks too, and those are cached: a follow-up whose prompt is the first
     * request's prompt plus its answer — the next turn of a chat — reuses blocks the decode wrote.
     */
    @Test
    public void blocksFilledByDecodeAreReusedByTheNextTurn() {
        BlockPool pool = new BlockPool(4 * 4, 4, 4, BLOCK_TOKENS, 1024);
        try (KvCacheManager manager = new KvCacheManager(pool)) {
            manager.enablePrefixCaching();
            RecordingExecutor executor = new RecordingExecutor(1);
            int[] prompt = {11, 12, 13, 14, 15, 16};

            try (LLMEngine engine =
                    new LLMEngine(TestModels.sharedKvCapable(), manager, executor, 1, 8)) {
                executor.decodedPositions.clear();
                RequestHandle first = engine.addRequest(prompt, 6, null);
                while (!first.isTerminal()) {
                    engine.step();
                }
                // Prompt (6) + answer (6) = 12 tokens; positions 0..10 were fed, so blocks 0 and 1
                // are full — block 1 holds two prompt and two generated tokens.
                int[] nextTurn = new int[prompt.length + first.tokenCount() + 1];
                System.arraycopy(prompt, 0, nextTurn, 0, prompt.length);
                for (int i = 0; i < first.tokenCount(); i++) {
                    nextTurn[prompt.length + i] = first.tokens().get(i);
                }
                nextTurn[nextTurn.length - 1] = 99;

                List<Integer> second = runOne(engine, executor, nextTurn, 1);
                assertEquals("it started past both blocks", 2 * BLOCK_TOKENS, (int) second.get(0));
            }
        }
    }

    /** With no prefix cache the engine behaves exactly as before — nothing is skipped. */
    @Test
    public void withoutAPrefixCacheNothingIsSkipped() {
        BlockPool pool = new BlockPool(4 * 4, 4, 4, BLOCK_TOKENS, 1024);
        try (KvCacheManager manager = new KvCacheManager(pool)) {
            RecordingExecutor executor = new RecordingExecutor(1);
            int[] prompt = {11, 12, 13, 14, 15, 16, 17, 18};

            try (LLMEngine engine =
                    new LLMEngine(TestModels.sharedKvCapable(), manager, executor, 1, 8)) {
                RequestHandle first = engine.addRequest(prompt, 2, null);
                while (!first.isTerminal()) {
                    engine.step();
                }
                int decodedByFirst = executor.decodedPositions.size();
                executor.decodedPositions.clear();

                RequestHandle second = engine.addRequest(prompt, 2, null);
                while (!second.isTerminal()) {
                    engine.step();
                }

                assertEquals(
                        "the same work, twice", decodedByFirst, executor.decodedPositions.size());
                assertEquals(
                        "starting from the beginning", 0, (int) executor.decodedPositions.get(0));
            }
        }
    }
}

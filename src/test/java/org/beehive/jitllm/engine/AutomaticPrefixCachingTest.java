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
import org.beehive.jitllm.auxiliary.metrics.InMemoryMetricsSink;
import org.beehive.jitllm.runtime.batch.BatchExecutor;
import org.beehive.jitllm.runtime.batch.BatchSlots;
import org.beehive.jitllm.runtime.kv.BlockPool;
import org.beehive.jitllm.runtime.kv.KvCacheManager;
import org.beehive.jitllm.runtime.metrics.MetricKey;
import org.junit.Test;

/**
 * Automatic prefix caching through the engine, end to end.
 *
 * <p>The claims: caching changes how much is computed and never what comes out; the positions it
 * skips are exactly those in reused full blocks; and the hit and query counts reach the metrics.
 * {@link BlockTableExecutor} makes the first claim testable — its output is a function of the whole
 * KV read through the block table, so a reused block holding the wrong KV would change the tokens.
 */
public class AutomaticPrefixCachingTest {

    private static final int BLOCK_TOKENS = 4;
    private static final int BATCH = 4;
    private static final int BLOCKS_PER_SLOT = 16;

    /** A shared opening of two whole blocks, then six different questions. */
    private static final int[] SYSTEM = {91, 92, 93, 94, 95, 96, 97, 98};

    private static final int[][] QUESTIONS = {
        {11, 12, 13, 14, 15},
        {21, 22, 23, 24, 25, 26, 27, 28, 29},
        {31, 32, 33},
        {41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53},
        {61, 62, 63, 64, 65, 66, 67},
        {71, 72}
    };

    private static final int[] MAX_NEW = {30, 24, 40, 20, 33, 27};

    /** Counts the positions fed — the work prefix caching is supposed to remove. */
    private static final class CountingExecutor implements BatchExecutor {
        private final BlockTableExecutor delegate;
        long fed;

        CountingExecutor(BlockPool pool) {
            this.delegate = new BlockTableExecutor(pool, BATCH);
        }

        @Override
        public int maxBatchSize() {
            return BATCH;
        }

        @Override
        public int[] decodeStep(BatchSlots batch) {
            for (boolean active : batch.active()) {
                fed += active ? 1 : 0;
            }
            return delegate.decodeStep(batch);
        }

        @Override
        public boolean isStopToken(int token) {
            return false;
        }
    }

    private record Wave(List<List<Integer>> tokens, long fed, long queried, long hits) {}

    private static int[][] prompts() {
        int[][] prompts = new int[QUESTIONS.length][];
        for (int i = 0; i < QUESTIONS.length; i++) {
            prompts[i] = new int[SYSTEM.length + QUESTIONS[i].length];
            System.arraycopy(SYSTEM, 0, prompts[i], 0, SYSTEM.length);
            System.arraycopy(QUESTIONS[i], 0, prompts[i], SYSTEM.length, QUESTIONS[i].length);
        }
        return prompts;
    }

    /**
     * Two identical waves of requests through one engine; the second can hit the first's blocks.
     */
    private static List<Wave> twoWaves(boolean caching) {
        // Large enough that nothing is evicted, so the expected hits are exact.
        KvCacheManager manager =
                new KvCacheManager(new BlockPool(256, BLOCKS_PER_SLOT, BATCH, BLOCK_TOKENS, 1024));
        if (caching) {
            manager.enablePrefixCaching();
        }
        CountingExecutor executor = new CountingExecutor(manager.pool());
        InMemoryMetricsSink sink = new InMemoryMetricsSink();
        List<Wave> waves = new ArrayList<>();
        try (LLMEngine engine =
                new LLMEngine(TestModels.sharedKvCapable(), manager, executor, BATCH, 16, sink)) {
            for (int wave = 0; wave < 2; wave++) {
                long fedBefore = executor.fed;
                long queriedBefore = sink.report().valueOr(MetricKey.PREFIX_CACHE_QUERIES, 0);
                long hitsBefore = sink.report().valueOr(MetricKey.PREFIX_CACHE_HITS, 0);
                List<RequestHandle> handles = new ArrayList<>();
                int[][] prompts = prompts();
                for (int i = 0; i < prompts.length; i++) {
                    handles.add(engine.addRequest(prompts[i], MAX_NEW[i], null));
                }
                int guard = 0;
                while (handles.stream().anyMatch(h -> !h.isTerminal())) {
                    engine.step();
                    assertTrue(++guard < 10_000);
                }
                List<List<Integer>> tokens = new ArrayList<>();
                for (RequestHandle handle : handles) {
                    assertEquals(
                            String.valueOf(handle.failure()),
                            RequestState.COMPLETED,
                            handle.state());
                    tokens.add(handle.tokens());
                }
                waves.add(
                        new Wave(
                                tokens,
                                executor.fed - fedBefore,
                                sink.report().valueOr(MetricKey.PREFIX_CACHE_QUERIES, 0)
                                        - queriedBefore,
                                sink.report().valueOr(MetricKey.PREFIX_CACHE_HITS, 0)
                                        - hitsBefore));
            }
        }
        assertEquals(0, manager.liveLeases());
        assertEquals(manager.capacity().totalBlocks(), manager.capacity().freeBlocks());
        manager.close();
        return waves;
    }

    /** Caching on or off, every request's tokens are bit-identical, in both waves. */
    @Test
    public void outputsAreBitExactWithCachingOnAndOff() {
        List<Wave> off = twoWaves(false);
        List<Wave> on = twoWaves(true);
        assertEquals("the first wave", off.get(0).tokens(), on.get(0).tokens());
        assertEquals("the second wave, mostly from cache", off.get(1).tokens(), on.get(1).tokens());
        assertEquals(
                "and the waves agree with each other", off.get(0).tokens(), off.get(1).tokens());
    }

    /**
     * A repeat of a prompt skips every full block of it but the one holding its last token: {@code
     * floor((length - 1) / blockSize)} blocks. Without caching nothing is skipped, and the
     * difference in positions fed is exactly the tokens the metrics report as hits.
     */
    @Test
    public void skippedPositionsAreExactlyTheCachedBlocks() {
        List<Wave> off = twoWaves(false);
        List<Wave> on = twoWaves(true);

        long expected = 0;
        long known = 0;
        for (int[] prompt : prompts()) {
            expected += (long) (prompt.length - 1) / BLOCK_TOKENS * BLOCK_TOKENS;
            known += prompt.length;
        }
        assertEquals("the second wave hit every reusable block", expected, on.get(1).hits());
        assertEquals("and skipped exactly that", off.get(1).fed() - expected, on.get(1).fed());
        assertEquals("queries are the known tokens of each admission", known, on.get(1).queried());
        assertTrue(
                "in the first wave only the opening is shared, and only by later admissions",
                on.get(0).hits() > 0 && on.get(0).hits() % (SYSTEM.length) == 0);
        assertEquals(off.get(0).fed() - on.get(0).hits(), on.get(0).fed());
        assertEquals(
                "without caching nothing is reported", 0, off.get(1).hits() + off.get(1).queried());
    }
}

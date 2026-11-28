package org.beehive.jitllm.runtime.backend;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import org.junit.Test;

public class TensorShardTest {

    @Test
    public void eachDeviceTakesAnEqualRunInOrder() {
        int end = 0;
        for (int rank = 0; rank < 4; rank++) {
            TensorShard.Range r = new TensorShard(rank, 4).heads("attention heads", 64);
            assertEquals(end, r.start());
            assertEquals(16, r.count());
            end = r.end();
        }
        assertEquals(64, end);
        assertEquals(new TensorShard.Range(144, 216), new TensorShard(2, 4).experts(288));
    }

    @Test
    public void aCutAcrossARowFallsOnWholeBlocks() {
        assertEquals(
                new TensorShard.Range(1024, 2048), new TensorShard(1, 4).of("columns", 4096, 32));
        // 4 x 32 does not divide 4160 / 4 = 1040 columns into whole blocks.
        assertThrows(
                IllegalArgumentException.class,
                () -> new TensorShard(0, 4).of("columns", 4160, 32));
    }

    @Test
    public void unevenSplitsAreRefused() {
        IllegalArgumentException e =
                assertThrows(
                        IllegalArgumentException.class,
                        () -> new TensorShard(0, 3).heads("attention heads", 64));
        assertTrue(e.getMessage(), e.getMessage().contains("64 attention heads"));
        assertThrows(IllegalArgumentException.class, () -> new TensorShard(4, 4));
        assertThrows(IllegalArgumentException.class, () -> new TensorShard(0, 0));
    }

    @Test
    public void theFirstDeviceLeads() {
        assertTrue(new TensorShard(0, 2).leads());
        assertFalse(new TensorShard(1, 2).leads());
    }
}

package org.beehive.jitllm.model.museglimmer;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import org.junit.Test;

/** Which layers slide and rotate, and the widths that do not follow from the model width. */
public class MuseGlimmerConfigurationTest {

    private static MuseGlimmerConfiguration config() {
        return new MuseGlimmerConfiguration(
                "Q4_K",
                6656,
                19968,
                52,
                32,
                2,
                128,
                202048,
                1048576,
                4096,
                1e-5f,
                500000f,
                2048,
                4,
                0.19611613f,
                20f);
    }

    @Test
    public void everyFourthLayerSeesTheWholeContext() {
        MuseGlimmerConfiguration c = config();
        for (int layer = 0; layer < 52; layer++) {
            boolean global = layer % 4 == 3;
            assertEquals("layer " + layer, !global, c.isSlidingWindowLayer(layer));
            assertEquals("layer " + layer, global ? 0 : 2048, c.window(layer));
        }
        assertFalse(c.isSlidingWindowLayer(51));
        assertTrue(c.isSlidingWindowLayer(0));
    }

    @Test
    public void theHeadsAreNarrowerThanTheModel() {
        MuseGlimmerConfiguration c = config();
        assertEquals(4096, c.queryDim());
        assertEquals(256, c.kvDim());
        assertEquals(16, c.kvMul());
    }
}

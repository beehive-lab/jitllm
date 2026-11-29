package org.beehive.jitllm.runtime.tensor;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.channels.FileChannel;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

// @formatter:off
/**
 * Where in the model file the values of a memory-mapped tensor lie, so that a run of them can be
 * mapped again on its own instead of copied.
 *
 * <p>A loader that maps a tensor's values from the file records them here; a backend that needs a
 * contiguous part of such a tensor (a run of a projection's rows, or of an expert stack's experts,
 * for one device of a tensor split) maps just that part, with room for its native array header in
 * front, and the bytes stay in the page cache instead of a second copy in memory. A tensor that was
 * not recorded, or whose file has since been closed, is not found, and the caller copies.
 *
 * <p>A mapping's address keeps its file offset's place in the page, and the header in front of the
 * values is written as 8-byte words: only a run that starts at a multiple of {@value #ALIGNMENT}
 * bytes of the file can be mapped ({@link #mappable}); the caller copies any other.
 */
// @formatter:on
public final class MappedFileRegions {

    /** {@code bytes} of values at {@code offset} in {@code channel}'s file. */
    public record Region(FileChannel channel, long offset, long bytes) {}

    /** The file offset alignment a run must have to be mapped. */
    public static final int ALIGNMENT = 8;

    private static final Map<Long, Region> REGIONS = new ConcurrentHashMap<>();

    private MappedFileRegions() {}

    /** Records that {@code values}, a mapping of the file, hold its bytes from {@code offset}. */
    public static void record(MemorySegment values, FileChannel channel, long offset) {
        REGIONS.put(values.address(), new Region(channel, offset, values.byteSize()));
    }

    /** The file region {@code values} map, or null when they are not a recorded mapping. */
    public static Region of(MemorySegment values) {
        Region region = REGIONS.get(values.address());
        if (region == null || region.bytes() != values.byteSize() || !region.channel().isOpen()) {
            return null;
        }
        return region;
    }

    /**
     * Whether the run of {@code region} from {@code from}, with {@code header} in front, can be
     * mapped.
     */
    public static boolean mappable(Region region, long from, long header) {
        return (region.offset() + from - header) % ALIGNMENT == 0;
    }

    // @formatter:off
    /**
     * Maps {@code bytes} of {@code region} from {@code from} on its own, preceded by {@code header}
     * zeroed bytes: privately, so the header is written to the mapping and never to the file.
     */
    // @formatter:on
    public static MemorySegment map(Region region, long from, long bytes, long header) {
        if (from < 0 || from + bytes > region.bytes() || region.offset() + from < header) {
            throw new IllegalArgumentException(
                    "bytes " + from + ".." + (from + bytes) + " of a region of " + region.bytes());
        }
        MemorySegment segment;
        try {
            segment =
                    region.channel()
                            .map(
                                    FileChannel.MapMode.PRIVATE,
                                    region.offset() + from - header,
                                    bytes + header,
                                    Arena.ofAuto());
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        for (long i = 0; i < header; i++) {
            segment.set(ValueLayout.JAVA_BYTE, i, (byte) 0);
        }
        return segment;
    }
}

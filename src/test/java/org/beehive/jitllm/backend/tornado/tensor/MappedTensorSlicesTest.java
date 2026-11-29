package org.beehive.jitllm.backend.tornado.tensor;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Random;
import org.beehive.jitllm.runtime.backend.TensorShard;
import org.beehive.jitllm.runtime.tensor.MappedFileRegions;
import org.beehive.jitllm.runtime.tensor.Shape;
import org.junit.Test;
import uk.ac.manchester.tornado.api.types.arrays.TornadoNativeArray;

/**
 * A run of rows or of experts of a tensor mapped from its file is that run mapped again on its own:
 * the same bytes as the file holds, in a mapping, not a copy.
 */
public class MappedTensorSlicesTest {

    private static final int HEADER = (int) TornadoNativeArray.ARRAY_HEADER;

    /** Q8_0 bytes of a row of 64 values: two blocks of a scale and 32 quants. */
    private static final int ROW = 2 * 34;

    @Test
    public void aRunOfRowsIsMappedFromTheFile() throws Exception {
        int rows = 6;
        try (Mapped m = Mapped.of(rows * ROW)) {
            TornadoTensor t = m.q8(Shape.of(64, rows));
            TornadoTensor part = TensorSlices.rows(t, new TensorShard.Range(2, 5));
            assertEquals(Shape.of(64, 3), part.shape());
            assertArrayEquals(m.fileBytes(2 * ROW, 3 * ROW), bytes(part));
            assertTrue("a mapping, not a copy", values(part).isMapped());
        }
    }

    @Test
    public void aRunOfExpertsIsMappedFromTheFile() throws Exception {
        int rowsPerExpert = 2;
        int experts = 4;
        int expert = rowsPerExpert * ROW;
        try (Mapped m = Mapped.of(experts * expert)) {
            TornadoTensor t = m.q8(Shape.of(64, rowsPerExpert, experts));
            TornadoTensor part = TensorSlices.experts(t, new TensorShard.Range(1, 3));
            assertEquals(Shape.of(64, rowsPerExpert, 2), part.shape());
            assertArrayEquals(m.fileBytes(expert, 2 * expert), bytes(part));
            assertTrue("a mapping, not a copy", values(part).isMapped());
        }
    }

    @Test
    public void aRunOfRowsOffTheAlignmentIsACopy() throws Exception {
        try (Mapped m = Mapped.of(6 * ROW)) {
            TornadoTensor t = m.q8(Shape.of(64, 6));
            // Row 1 starts 68 bytes in, not on 8.
            TornadoTensor part = TensorSlices.rows(t, new TensorShard.Range(1, 3));
            assertArrayEquals(m.fileBytes(ROW, 2 * ROW), bytes(part));
            assertTrue("a copy", !values(part).isMapped());
        }
    }

    @Test
    public void aRunOfColumnsIsACopy() throws Exception {
        try (Mapped m = Mapped.of(4 * ROW)) {
            TornadoTensor t = m.q8(Shape.of(64, 4));
            TornadoTensor part = TensorSlices.columns(t, new TensorShard.Range(32, 64));
            assertTrue("a copy", !values(part).isMapped());
        }
    }

    private static MemorySegment values(TornadoTensor t) {
        return ((TornadoNativeArray) t.deviceArray()).getSegment();
    }

    private static byte[] bytes(TornadoTensor t) {
        return values(t).toArray(ValueLayout.JAVA_BYTE);
    }

    /** A temporary file of a header's gap and random values, mapped as the loader maps a tensor. */
    private record Mapped(Path file, FileChannel channel, MemorySegment segment)
            implements AutoCloseable {

        static Mapped of(int valueBytes) throws Exception {
            byte[] content = new byte[HEADER + valueBytes];
            new Random(7).nextBytes(content);
            Path file = Files.createTempFile("mapped-slices", ".bin");
            Files.write(file, content);
            // A private mapping needs a channel open for writing, as the loader's is.
            FileChannel channel =
                    FileChannel.open(file, StandardOpenOption.READ, StandardOpenOption.WRITE);
            MemorySegment segment =
                    channel.map(FileChannel.MapMode.PRIVATE, 0, content.length, Arena.ofAuto());
            for (int i = 0; i < HEADER; i++) {
                segment.set(ValueLayout.JAVA_BYTE, i, (byte) 0);
            }
            MappedFileRegions.record(segment.asSlice(HEADER), channel, HEADER);
            return new Mapped(file, channel, segment);
        }

        TornadoTensor q8(Shape shape) {
            return Q8_0TornadoTensor.fromTornadoMemorySegment(segment, shape);
        }

        byte[] fileBytes(int from, int count) throws Exception {
            byte[] all = Files.readAllBytes(file);
            byte[] out = new byte[count];
            System.arraycopy(all, HEADER + from, out, 0, count);
            return out;
        }

        @Override
        public void close() throws Exception {
            channel.close();
            Files.deleteIfExists(file);
        }
    }
}

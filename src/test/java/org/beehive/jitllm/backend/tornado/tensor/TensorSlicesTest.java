package org.beehive.jitllm.backend.tornado.tensor;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertThrows;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Random;
import org.beehive.jitllm.runtime.backend.TensorShard;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.beehive.jitllm.runtime.tensor.Shape;
import org.junit.Test;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.arrays.TornadoNativeArray;

/**
 * A projection cut into shards computes what the whole one does: cut by its outputs, the shards'
 * outputs side by side are the whole output, bit for bit; cut by its input, their partial outputs
 * add up to it.
 */
public class TensorSlicesTest {

    private static final int COLUMNS = 256;
    private static final int ROWS = 16;
    private static final int RANKS = 4;
    private static final DataType[] TYPES = {
        DataType.F32, DataType.F16, DataType.Q8_0, DataType.Q4_0
    };

    @Test
    public void shardsByOutputSideBySideAreTheWholeOutput() {
        for (DataType type : TYPES) {
            TornadoTensor w = random(type, COLUMNS, ROWS, 1, 7);
            float[] x = vector(COLUMNS, 11);
            float[] whole = multiply(w, x);
            float[] joined = new float[ROWS];
            for (int rank = 0; rank < RANKS; rank++) {
                TensorShard.Range range = new TensorShard(rank, RANKS).of("rows", ROWS, 1);
                TornadoTensor shard = TensorSlices.rows(w, range);
                assertEquals(type, shard.dataType());
                assertArrayEquals(new long[] {COLUMNS, ROWS / RANKS}, shard.shape().dimensions());
                System.arraycopy(multiply(shard, x), 0, joined, range.start(), range.count());
            }
            assertArrayEquals(type.toString(), whole, joined, 0f);
        }
    }

    @Test
    public void shardsByInputAddUpToTheWholeOutput() {
        for (DataType type : TYPES) {
            TornadoTensor w = random(type, COLUMNS, ROWS, 1, 13);
            float[] x = vector(COLUMNS, 17);
            float[] whole = multiply(w, x);
            float[] sum = new float[ROWS];
            for (int rank = 0; rank < RANKS; rank++) {
                TensorShard.Range range =
                        new TensorShard(rank, RANKS).of("columns", COLUMNS, TensorSlices.BLOCK);
                TornadoTensor shard = TensorSlices.columns(w, range);
                float[] part = new float[range.count()];
                System.arraycopy(x, range.start(), part, 0, range.count());
                float[] y = multiply(shard, part);
                for (int r = 0; r < ROWS; r++) {
                    sum[r] += y[r];
                }
            }
            assertArrayEquals(type.toString(), whole, sum, 1e-4f);
        }
    }

    @Test
    public void expertShardsAreTheirExperts() {
        int experts = 8;
        for (DataType type : TYPES) {
            TornadoTensor w = random(type, COLUMNS, ROWS, experts, 19);
            TensorShard.Range range = new TensorShard(2, RANKS).experts(experts);
            TornadoTensor shard = TensorSlices.experts(w, range);
            long expertBytes = TensorSlices.rowBytes(type, COLUMNS) * ROWS;
            assertEquals(
                    -1L,
                    data(w).asSlice(range.start() * expertBytes, range.count() * expertBytes)
                            .mismatch(data(shard)));
            // Rows of every expert at once.
            TornadoTensor rows = TensorSlices.rows(w, new TensorShard.Range(4, 8));
            for (int e = 0; e < experts; e++) {
                long rowBytes = TensorSlices.rowBytes(type, COLUMNS);
                assertEquals(
                        -1L,
                        data(w).asSlice(e * expertBytes + 4 * rowBytes, 4 * rowBytes)
                                .mismatch(data(rows).asSlice(e * 4 * rowBytes, 4 * rowBytes)));
            }
        }
    }

    @Test
    public void aQuantizedRowIsCutOnlyOnBlocks() {
        TornadoTensor w = random(DataType.Q8_0, COLUMNS, ROWS, 1, 23);
        assertThrows(
                IllegalArgumentException.class,
                () -> TensorSlices.columns(w, new TensorShard.Range(16, 80)));
        TornadoTensor f = random(DataType.F32, COLUMNS, ROWS, 1, 23);
        assertEquals(
                64, TensorSlices.columns(f, new TensorShard.Range(16, 80)).shape().dimension(0));
    }

    // ── helpers: tensors of random values and a reference product ───────────────────────────

    private static float[] vector(int n, long seed) {
        Random random = new Random(seed);
        float[] v = new float[n];
        for (int i = 0; i < n; i++) {
            v[i] = random.nextFloat() * 2 - 1;
        }
        return v;
    }

    private static TornadoTensor random(
            DataType type, int columns, int rows, int matrices, long seed) {
        Random random = new Random(seed);
        Shape shape = matrices == 1 ? Shape.of(columns, rows) : Shape.of(columns, rows, matrices);
        int values = columns * rows * matrices;
        switch (type) {
            case F32 -> {
                FloatArray a = new FloatArray(values);
                for (int i = 0; i < values; i++) {
                    a.set(i, random.nextFloat() * 2 - 1);
                }
                return new FP32TornadoTensor(a, shape);
            }
            case F16 -> {
                HalfFloatArray a = new HalfFloatArray(values);
                MemorySegment s = a.getSegment();
                for (int i = 0; i < values; i++) {
                    s.setAtIndex(
                            ValueLayout.JAVA_SHORT_UNALIGNED,
                            i,
                            Float.floatToFloat16(random.nextFloat() * 2 - 1));
                }
                return new FP16TornadoTensor(a, shape);
            }
            default -> {
                int blockBytes = type == DataType.Q8_0 ? 34 : 18;
                ByteArray a = new ByteArray(values / 32 * blockBytes);
                MemorySegment s = a.getSegment();
                for (long b = 0; b < values / 32; b++) {
                    s.set(
                            ValueLayout.JAVA_SHORT_UNALIGNED,
                            b * blockBytes,
                            Float.floatToFloat16(0.01f + random.nextFloat() * 0.05f));
                    for (int j = 2; j < blockBytes; j++) {
                        s.set(ValueLayout.JAVA_BYTE, b * blockBytes + j, (byte) random.nextInt());
                    }
                }
                return type == DataType.Q8_0
                        ? new Q8_0TornadoTensor(a, shape)
                        : new Q4_0TornadoTensor(a, shape);
            }
        }
    }

    private static MemorySegment data(TornadoTensor t) {
        return ((TornadoNativeArray) t.deviceArray()).getSegment();
    }

    /** {@code w x} for a two-dimensional {@code w}, each row summed in order. */
    private static float[] multiply(TornadoTensor w, float[] x) {
        int columns = (int) w.shape().dimension(0);
        int rows = (int) w.shape().dimension(1);
        MemorySegment s = data(w);
        float[] y = new float[rows];
        for (int r = 0; r < rows; r++) {
            float sum = 0;
            for (int c = 0; c < columns; c++) {
                sum += value(w.dataType(), s, (long) r * columns + c) * x[c];
            }
            y[r] = sum;
        }
        return y;
    }

    private static float value(DataType type, MemorySegment s, long i) {
        return switch (type) {
            case F32 -> s.getAtIndex(ValueLayout.JAVA_FLOAT_UNALIGNED, i);
            case F16 -> Float.float16ToFloat(s.getAtIndex(ValueLayout.JAVA_SHORT_UNALIGNED, i));
            case Q8_0 -> {
                long block = i / 32 * 34;
                float scale = Float.float16ToFloat(s.get(ValueLayout.JAVA_SHORT_UNALIGNED, block));
                yield scale * s.get(ValueLayout.JAVA_BYTE, block + 2 + i % 32);
            }
            case Q4_0 -> {
                long block = i / 32 * 18;
                float scale = Float.float16ToFloat(s.get(ValueLayout.JAVA_SHORT_UNALIGNED, block));
                int j = (int) (i % 32);
                int packed = s.get(ValueLayout.JAVA_BYTE, block + 2 + j % 16) & 0xFF;
                int q = j < 16 ? packed & 0x0F : packed >>> 4;
                yield scale * (q - 8);
            }
            default -> throw new IllegalArgumentException(type.toString());
        };
    }
}

package org.beehive.jitllm.backend.tornado.tensor;

import java.lang.foreign.MemorySegment;
import org.beehive.jitllm.runtime.backend.TensorShard;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.beehive.jitllm.runtime.tensor.MappedFileRegions;
import org.beehive.jitllm.runtime.tensor.Shape;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.arrays.TornadoNativeArray;

// @formatter:off
/**
 * One device's shard of a device tensor, for a tensor split: a run of its rows, a run of the
 * columns of every row, or a run of its experts.
 *
 * <p>Shapes are in GGUF {@code ne} order: dimension 0 is the length of a row, the input of a
 * projection; dimension 1 counts the rows, its outputs; dimension 2, where there is one, the
 * experts. A projection split by its outputs ({@link #rows}) gives each device a part of the output
 * vector; one split by its input ({@link #columns}) gives each device a partial sum of the whole
 * output, which the devices then add together.
 *
 * <p>A quantized row is cut on whole blocks of {@value #BLOCK} values, each with its own scale, so
 * a cut across a row must fall on a block boundary.
 *
 * <p>A run of a matrix's rows, or of a stack's experts, is contiguous: when the tensor was mapped
 * from the model file ({@link MappedFileRegions}), the shard is that run mapped again on its own,
 * the native array header TornadoVM needs in a private page in front of it, and nothing is copied.
 * Every other shard, and every shard of a tensor not mapped from the file, is a copy in its own
 * array.
 */
// @formatter:on
public final class TensorSlices {

    /** Values per block of a Q8_0 or Q4_0 row. */
    public static final int BLOCK = 32;

    private TensorSlices() {}

    /** Rows {@code range} of a two- or three-dimensional tensor (every expert's, for three). */
    public static TornadoTensor rows(TornadoTensor tensor, TensorShard.Range range) {
        Shape shape = tensor.shape();
        int rows = dimension(shape, 1, "rows");
        check(range, rows, "rows");
        long rowBytes = rowBytes(tensor.dataType(), dimension(shape, 0, "columns"));
        long matrices = shape.rank() > 2 ? shape.dimension(2) : 1;
        if (matrices == 1) {
            TornadoTensor mapped =
                    mapped(
                            tensor,
                            range.start() * rowBytes,
                            range.count() * rowBytes,
                            withDimension(shape, 1, range.count()));
            if (mapped != null) {
                return mapped;
            }
        }
        TornadoTensor out = allocate(tensor.dataType(), withDimension(shape, 1, range.count()));
        MemorySegment from = data(tensor);
        MemorySegment to = data(out);
        long chunk = rowBytes * range.count();
        for (long m = 0; m < matrices; m++) {
            MemorySegment.copy(from, (m * rows + range.start()) * rowBytes, to, m * chunk, chunk);
        }
        return out;
    }

    /** Columns {@code range} of every row: the part of the input this device multiplies. */
    public static TornadoTensor columns(TornadoTensor tensor, TensorShard.Range range) {
        Shape shape = tensor.shape();
        int columns = dimension(shape, 0, "columns");
        check(range, columns, "columns");
        DataType type = tensor.dataType();
        if (type.isQuantized() && (range.start() % BLOCK != 0 || range.count() % BLOCK != 0)) {
            throw new IllegalArgumentException(
                    "a "
                            + type
                            + " row is cut on blocks of "
                            + BLOCK
                            + ", not at columns "
                            + range.start()
                            + ".."
                            + range.end());
        }
        long rows = shape.elementCount() / columns;
        long rowBytes = rowBytes(type, columns);
        long offset = rowBytes(type, range.start());
        long keep = rowBytes(type, range.count());
        TornadoTensor out = allocate(type, withDimension(shape, 0, range.count()));
        MemorySegment from = data(tensor);
        MemorySegment to = data(out);
        for (long r = 0; r < rows; r++) {
            MemorySegment.copy(from, r * rowBytes + offset, to, r * keep, keep);
        }
        return out;
    }

    /** Experts {@code range} of a three-dimensional expert tensor. */
    public static TornadoTensor experts(TornadoTensor tensor, TensorShard.Range range) {
        Shape shape = tensor.shape();
        if (shape.rank() != 3) {
            throw new IllegalArgumentException("not an expert tensor: " + shape);
        }
        int experts = dimension(shape, 2, "experts");
        check(range, experts, "experts");
        long expertBytes =
                rowBytes(tensor.dataType(), dimension(shape, 0, "columns")) * shape.dimension(1);
        TornadoTensor mapped =
                mapped(
                        tensor,
                        range.start() * expertBytes,
                        range.count() * expertBytes,
                        withDimension(shape, 2, range.count()));
        if (mapped != null) {
            return mapped;
        }
        TornadoTensor out = allocate(tensor.dataType(), withDimension(shape, 2, range.count()));
        MemorySegment.copy(
                data(tensor),
                range.start() * expertBytes,
                data(out),
                0,
                range.count() * expertBytes);
        return out;
    }

    /** Bytes of {@code values} consecutive values of a row of {@code type}. */
    static long rowBytes(DataType type, long values) {
        return switch (type) {
            case F32 -> values * Float.BYTES;
            case F16 -> values * Short.BYTES;
            case Q8_0 -> values / BLOCK * (2 + BLOCK);
            case Q4_0 -> values / BLOCK * (2 + BLOCK / 2);
            default ->
                    throw new IllegalArgumentException(
                            "a tensor split cannot cut " + type + " weights");
        };
    }

    /**
     * The values {@code range} of an unquantized tensor taken as one flat run, whatever its shape:
     * for weights a kernel indexes flat, such as convolution taps, {@code [channel][tap]}.
     */
    public static TornadoTensor elements(TornadoTensor tensor, TensorShard.Range range) {
        DataType type = tensor.dataType();
        if (type.isQuantized()) {
            throw new IllegalArgumentException("not a flat run of values: " + type);
        }
        check(range, Math.toIntExact(tensor.shape().elementCount()), "values");
        TornadoTensor out = allocate(type, Shape.of(range.count()));
        long bytes = rowBytes(type, 1);
        MemorySegment.copy(
                data(tensor), range.start() * bytes, data(out), 0, range.count() * bytes);
        return out;
    }

    /**
     * Bytes {@code [from, from + bytes)} of {@code tensor}'s values mapped from the model file on
     * their own, as a tensor of {@code shape}; null when the tensor was not mapped from the file or
     * the run does not start on {@link MappedFileRegions#ALIGNMENT}.
     */
    private static TornadoTensor mapped(TornadoTensor tensor, long from, long bytes, Shape shape) {
        MappedFileRegions.Region region = MappedFileRegions.of(data(tensor));
        if (region == null
                || !MappedFileRegions.mappable(region, from, TornadoNativeArray.ARRAY_HEADER)) {
            return null;
        }
        MemorySegment segment =
                MappedFileRegions.map(region, from, bytes, TornadoNativeArray.ARRAY_HEADER);
        return switch (tensor.dataType()) {
            case F32 -> new FP32TornadoTensor(FloatArray.fromSegmentShallow(segment), shape);
            case F16 -> new FP16TornadoTensor(HalfFloatArray.fromSegmentShallow(segment), shape);
            case Q8_0 -> new Q8_0TornadoTensor(ByteArray.fromSegmentShallow(segment), shape);
            case Q4_0 -> new Q4_0TornadoTensor(ByteArray.fromSegmentShallow(segment), shape);
            default -> null;
        };
    }

    private static TornadoTensor allocate(DataType type, Shape shape) {
        long values = shape.elementCount();
        return switch (type) {
            case F32 -> new FP32TornadoTensor(new FloatArray(Math.toIntExact(values)), shape);
            case F16 -> new FP16TornadoTensor(new HalfFloatArray(Math.toIntExact(values)), shape);
            case Q8_0 ->
                    new Q8_0TornadoTensor(
                            new ByteArray(Math.toIntExact(rowBytes(type, values))), shape);
            case Q4_0 ->
                    new Q4_0TornadoTensor(
                            new ByteArray(Math.toIntExact(rowBytes(type, values))), shape);
            default ->
                    throw new IllegalArgumentException(
                            "a tensor split cannot cut " + type + " weights");
        };
    }

    /** The tensor's values, without the native array header. */
    private static MemorySegment data(TornadoTensor tensor) {
        return ((TornadoNativeArray) tensor.deviceArray()).getSegment();
    }

    private static int dimension(Shape shape, int index, String what) {
        if (shape.rank() <= index) {
            throw new IllegalArgumentException("a tensor of shape " + shape + " has no " + what);
        }
        return Math.toIntExact(shape.dimension(index));
    }

    private static void check(TensorShard.Range range, int total, String what) {
        if (range.start() < 0 || range.end() > total || range.count() <= 0) {
            throw new IllegalArgumentException(
                    what + " " + range.start() + ".." + range.end() + " of " + total);
        }
    }

    private static Shape withDimension(Shape shape, int index, long value) {
        long[] dimensions = shape.dimensions();
        dimensions[index] = value;
        return Shape.of(dimensions);
    }
}

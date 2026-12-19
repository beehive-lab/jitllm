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
package org.beehive.jitllm.backend.tornado.tensor;

import java.lang.foreign.MemorySegment;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.MethodType;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;
import uk.ac.manchester.tornado.api.types.arrays.TornadoNativeArray;

/**
 * Wraps memory segments as TornadoVM native arrays without copying, on every supported TornadoVM.
 *
 * <p>Up to 8.3.0 a native array starts with a header of {@code TornadoNativeArray.ARRAY_HEADER}
 * bytes and is wrapped by {@code fromSegmentShallow}. Later versions have neither: element 0 is
 * byte 0 and the method is {@code wrap}. No version has both, so they are looked up by name. Once
 * 8.3.0 is no longer supported, callers can use {@code wrap} and {@link #HEADER_BYTES} is 0.
 */
public final class NativeArrays {

    /** Bytes in front of a native array's first element; 0 where TornadoVM has no header. */
    public static final long HEADER_BYTES = headerBytes();

    private static final MethodHandle BYTES = wrapper(ByteArray.class);
    private static final MethodHandle INTS = wrapper(IntArray.class);
    private static final MethodHandle FLOATS = wrapper(FloatArray.class);
    private static final MethodHandle HALF_FLOATS = wrapper(HalfFloatArray.class);

    private NativeArrays() {}

    /** A byte array over {@code segment}, which holds {@link #HEADER_BYTES} and then the values. */
    public static ByteArray bytes(MemorySegment segment) {
        return (ByteArray) wrap(BYTES, segment);
    }

    /** An int array over {@code segment}, which holds {@link #HEADER_BYTES} and then the values. */
    public static IntArray ints(MemorySegment segment) {
        return (IntArray) wrap(INTS, segment);
    }

    /**
     * A float array over {@code segment}, which holds {@link #HEADER_BYTES} and then the values.
     */
    public static FloatArray floats(MemorySegment segment) {
        return (FloatArray) wrap(FLOATS, segment);
    }

    /**
     * An FP16 array over {@code segment}, which holds {@link #HEADER_BYTES} and then the values.
     */
    public static HalfFloatArray halfFloats(MemorySegment segment) {
        return (HalfFloatArray) wrap(HALF_FLOATS, segment);
    }

    private static TornadoNativeArray wrap(MethodHandle wrapper, MemorySegment segment) {
        try {
            return (TornadoNativeArray) wrapper.invokeExact(segment);
        } catch (RuntimeException | Error e) {
            throw e;
        } catch (Throwable e) {
            throw new IllegalStateException(e);
        }
    }

    private static long headerBytes() {
        try {
            return TornadoNativeArray.class.getField("ARRAY_HEADER").getLong(null);
        } catch (NoSuchFieldException e) {
            return 0L;
        } catch (IllegalAccessException e) {
            throw new ExceptionInInitializerError(e);
        }
    }

    private static MethodHandle wrapper(Class<? extends TornadoNativeArray> type) {
        MethodType signature = MethodType.methodType(type, MemorySegment.class);
        MethodHandle wrapper;
        try {
            wrapper = MethodHandles.publicLookup().findStatic(type, "wrap", signature);
        } catch (NoSuchMethodException withHeader) {
            try {
                wrapper =
                        MethodHandles.publicLookup()
                                .findStatic(type, "fromSegmentShallow", signature);
            } catch (ReflectiveOperationException e) {
                throw new ExceptionInInitializerError(e);
            }
        } catch (IllegalAccessException e) {
            throw new ExceptionInInitializerError(e);
        }
        return wrapper.asType(MethodType.methodType(TornadoNativeArray.class, MemorySegment.class));
    }
}

/*
 * Copyright (c) 2024-2026, APT Group, Department of Computer Science,
 * The University of Manchester.
 *
 * Portions of this file are derived from Llama3.java
 * (https://github.com/mukel/llama3.java),
 * Copyright (c) 2024 Alfonso² Peterssen and Copyright (c) 2024 Andrej Karpathy.
 * Used under the MIT License; see the LICENSE file.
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
package org.beehive.jitllm.format;

import static java.nio.file.StandardOpenOption.READ;
import static java.nio.file.StandardOpenOption.WRITE;

import java.io.EOFException;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.attribute.BasicFileAttributes;
import java.nio.file.attribute.FileTime;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.beehive.jitllm.auxiliary.Pair;
import org.beehive.jitllm.runtime.backend.Device;
import org.beehive.jitllm.runtime.memory.MappedWeightFiles;
import org.beehive.jitllm.runtime.tensor.MappedFileRegions;

public final class GGUF {
    private static FileChannel fileChannel;
    private static final int GGUF_MAGIC = 0x46554747;
    private static final int DEFAULT_ALIGNMENT = 32; // must be a power of 2
    private static final List<Integer> SUPPORTED_GGUF_VERSIONS = List.of(2, 3);
    private int magic;
    private int version;
    private int tensorCount; // uint64_t
    private int alignment;
    private int metadata_kv_count; // uint64_t
    private Map<String, Object> metadata;
    private Map<String, GGUFTensorInfo> tensorInfos;
    private long tensorDataOffset;

    public static GGUF loadGGUFMetadata(Path modelPath) throws IOException {

        // file existence check
        if (!Files.exists(modelPath)) {
            throw new FileNotFoundException("Model file not found: " + modelPath);
        }

        // Open file
        try {
            fileChannel = FileChannel.open(modelPath, READ, WRITE);
            CHANNEL_PATHS.put(fileChannel, modelPath);
            // Ensure we start reading from the beginning of the file
            fileChannel.position(0);
        } catch (Exception e) {
            throw new RuntimeException("Failed to open file channel for " + modelPath, e);
        }

        // One load parses the same file several times (the memory preflight, the model facts,
        // the loader); the result is the same as long as the file is.
        FileIdentity identity = FileIdentity.of(modelPath);
        Parsed last = lastParsed;
        if (last != null && last.identity().equals(identity)) {
            return last.gguf();
        }

        // Read and store the gguf metadata
        try {
            GGUF gguf = parse(fileChannel);
            gguf.mergeSplitParts(modelPath);
            lastParsed = new Parsed(identity, gguf);
            return gguf;
        } catch (Exception e) {
            // A file that was refused leaves no channel open behind it.
            try {
                fileChannel.close();
            } catch (IOException closing) {
                e.addSuppressed(closing);
            }
            throw new RuntimeException(
                    "Unexpected error while loading GGUF model from " + modelPath, e);
        }
    }

    /** Parses one file's header, metadata and tensor table from the start of {@code channel}. */
    private static GGUF parse(FileChannel channel) throws IOException {
        channel.position(0);
        GGUF gguf = new GGUF();
        // A tokenizer's metadata alone is ~150k strings plus their scores and types: read it
        // through a buffer, not one read(2) per field.
        gguf.reader = new MetadataReader(channel);
        // The header of the file.
        gguf.readHeader(channel); // gguf_header_t header;
        // Tensor infos, which can be used to locate the tensor data.
        // gguf_tensor_info_t tensor_infos[header.tensor_count];
        gguf.tensorInfos = HashMap.newHashMap(gguf.tensorCount);
        for (int i = 0; i < gguf.tensorCount; ++i) {
            GGUF.GGUFTensorInfo ti = gguf.readTensorInfo(channel);
            assert !gguf.tensorInfos.containsKey(ti.name);
            gguf.tensorInfos.put(ti.name, ti);
        }
        // Padding to the nearest multiple of `ALIGNMENT`.
        // uint8_t _padding[ALIGNMENT - (sizeof(header + tensor_infos) % ALIGNMENT)];
        long _padding =
                (gguf.getAlignment() - (gguf.reader.position() % gguf.getAlignment()))
                        % gguf.getAlignment();
        channel.position(gguf.reader.position() + _padding);
        // Tensor data follows, each tensor located through its `tensor_infos` entry at a multiple
        // of `ALIGNMENT` from here.
        gguf.tensorDataOffset = channel.position();
        gguf.reader = null; // the buffer is only needed while parsing
        return gguf;
    }

    /** {@code <prefix>-00001-of-00003.gguf}: the name llama.cpp's {@code gguf-split} writes. */
    private static final Pattern SPLIT_NAME = Pattern.compile("^(.*)-(\\d{5})-of-(\\d{5})\\.gguf$");

    // @formatter:off
    /**
     * Folds the other parts of a split model into this file's tensor table.
     *
     * <p>Large models are published split into several GGUF files ({@code gguf-split}; Hugging Face
     * caps a file's size). The first part carries all the metadata and some of the tensors; every
     * other part carries only {@code split.*} keys and its own tensors. A split model is loaded by
     * naming its first part, as llama.cpp does: the others are found by the naming convention
     * {@code <prefix>-%05d-of-%05d.gguf}, in the same directory.
     *
     * <p>Each tensor read from another part records that part as its {@link Shard}, and the tensor
     * loaders map it from there. The tensor table seen by every caller is the whole model's, so
     * nothing downstream knows the model was split.
     */
    // @formatter:on
    private void mergeSplitParts(Path firstPart) throws IOException {
        int count = intKey("split.count", 1);
        if (count <= 1) {
            return;
        }
        int number = intKey("split.no", 0);
        String fileName = firstPart.getFileName().toString();
        Matcher name = SPLIT_NAME.matcher(fileName);
        if (number != 0) {
            throw new IllegalArgumentException(
                    fileName
                            + " is part "
                            + (number + 1)
                            + " of a "
                            + count
                            + "-part model; load the first part"
                            + (name.matches()
                                    ? ", " + splitPartName(name.group(1), 0, count)
                                    : ""));
        }
        if (!name.matches()) {
            throw new IllegalArgumentException(
                    fileName
                            + " is the first of "
                            + count
                            + " parts, but its name does not follow <prefix>-00001-of-"
                            + String.format("%05d", count)
                            + ".gguf, so the other parts cannot be found");
        }
        String prefix = name.group(1);
        Path directory = firstPart.toAbsolutePath().getParent();

        Map<String, GGUFTensorInfo> merged = new HashMap<>(tensorInfos);
        List<FileChannel> opened = new ArrayList<>();
        try {
            for (int part = 1; part < count; part++) {
                Path path = directory.resolve(splitPartName(prefix, part, count));
                if (!Files.exists(path)) {
                    throw new FileNotFoundException(
                            "Part " + (part + 1) + " of " + count + " not found: " + path);
                }
                // Opened as the first part is, read and write: a device load maps its tensors
                // MapMode.PRIVATE, which Java allows only on such a channel. Nothing is ever
                // written: a host load maps READ_ONLY, and a PRIVATE mapping is copy-on-write.
                FileChannel channel = FileChannel.open(path, READ, WRITE);
                CHANNEL_PATHS.put(channel, path);
                opened.add(channel);
                GGUF other = parse(channel);
                if (other.intKey("split.no", -1) != part
                        || other.intKey("split.count", -1) != count) {
                    throw new IllegalArgumentException(
                            path
                                    + " does not declare itself part "
                                    + (part + 1)
                                    + " of "
                                    + count
                                    + " (split.no="
                                    + other.metadata.get("split.no")
                                    + ", split.count="
                                    + other.metadata.get("split.count")
                                    + ")");
                }
                Shard shard = new Shard(path, channel, other.tensorDataOffset);
                for (GGUFTensorInfo ti : other.tensorInfos.values()) {
                    if (merged.containsKey(ti.name())) {
                        throw new IllegalArgumentException(
                                "tensor "
                                        + ti.name()
                                        + " appears in more than one part of "
                                        + prefix);
                    }
                    merged.put(
                            ti.name(),
                            new GGUFTensorInfo(
                                    ti.name(),
                                    ti.dimensions(),
                                    GGMLRepack.loadedType(ti.fileType(), architecture()),
                                    ti.offset(),
                                    shard,
                                    ti.fileType()));
                }
            }
            int expected = intKey("split.tensors.count", merged.size());
            if (expected != merged.size()) {
                throw new IllegalArgumentException(
                        prefix
                                + " declares "
                                + expected
                                + " tensors across its parts, but they hold "
                                + merged.size());
            }
        } catch (IOException | RuntimeException failure) {
            // A part that was refused leaves no channel open behind it.
            for (FileChannel channel : opened) {
                try {
                    channel.close();
                } catch (IOException closing) {
                    failure.addSuppressed(closing);
                }
            }
            throw failure;
        }
        this.tensorInfos = merged;
        this.tensorCount = merged.size();
    }

    private static String splitPartName(String prefix, int part, int count) {
        return String.format("%s-%05d-of-%05d.gguf", prefix, part + 1, count);
    }

    private int intKey(String key, int absent) {
        Object value = metadata.get(key);
        return value instanceof Number number ? number.intValue() : absent;
    }

    /**
     * Loads tensor data from a given file channel based on the tensor metadata information. The
     * mapping is read-only and creates standard memory segments for each tensor.
     *
     * @param fileChannel the channel from which tensor storage is read
     * @param tensorDataOffset the absolute byte offset of the GGUF tensor-data section
     * @param tensorInfos metadata describing all GGUF tensors
     * @return a map from tensor name to {@link GGMLTensorEntry} containing standard memory segments
     *     for each tensor
     * @throws IOException if memory mapping fails or the channel cannot be read
     */
    public static Map<String, GGMLTensorEntry> loadTensorsStandard(
            FileChannel fileChannel, long tensorDataOffset, Map<String, GGUFTensorInfo> tensorInfos)
            throws IOException {
        Arena arena = Arena.ofAuto();

        // absolute file offset where the tensor-data section begins
        long mappingOffset = tensorDataOffset;
        // size of the entire tensor-data section
        long mappingSize = fileChannel.size() - tensorDataOffset;

        MemorySegment tensorData =
                fileChannel.map(FileChannel.MapMode.READ_ONLY, mappingOffset, mappingSize, arena);

        Map<String, GGMLTensorEntry> tensorEntries = HashMap.newHashMap(tensorInfos.size());
        Map<Shard, MemorySegment> shardData = new HashMap<>();

        for (Map.Entry<String, GGUFTensorInfo> entry : tensorInfos.entrySet()) {
            GGUFTensorInfo ti = entry.getValue();

            // rope_freqs.weight is not a weight the layers read: the loaders that need it (Llama
            // 3.1/3.2 long-context scaling, Gemma4 partial RoPE) fold it into the RoPE table
            // through AbstractModelLoader.ropeFrequencyFactors
            if (ti.name().equals("rope_freqs.weight")) {
                continue;
            }

            // Long arithmetic: some tensors (e.g. Gemma4's per-layer token embedding table) exceed
            // Integer.MAX_VALUE elements/bytes, which would overflow the int-based
            // FloatTensor.numberOfElements/GGMLType.byteSizeFor. Such tensors are read directly via
            // long-offset MemorySegment access rather than wrapped in a FloatTensor, so only the
            // slice size (which MemorySegment#asSlice accepts as a long) matters here.
            long sizeInBytes = tensorByteSize(ti);

            // per-tensor slice offset; ti.offset() is relative to its file's tensor-data start
            long offset = ti.offset();

            // a tensor of another part of a split model is sliced out of that part's mapping
            MemorySegment data = tensorData;
            if (ti.shard() != null) {
                data = shardData.get(ti.shard());
                if (data == null) {
                    Shard shard = ti.shard();
                    data =
                            shard.channel()
                                    .map(
                                            FileChannel.MapMode.READ_ONLY,
                                            shard.tensorDataOffset(),
                                            shard.channel().size() - shard.tensorDataOffset(),
                                            arena);
                    shardData.put(shard, data);
                }
            }
            if (offset + sizeInBytes > data.byteSize()) {
                throw new IOException(
                        "tensor "
                                + ti.name()
                                + " ("
                                + ti.ggmlType()
                                + ", "
                                + sizeInBytes
                                + " bytes) runs past the end of its file");
            }

            // per-tensor slice segment
            MemorySegment memorySegment = data.asSlice(offset, sizeInBytes);
            MemorySegment mapped = data;
            if (ti.fileType() != ti.ggmlType()) {
                MemorySegment loaded =
                        arena.allocate(GGMLRepack.byteSize(ti.ggmlType(), ti.elements()), 16);
                GGMLRepack.repack(ti.fileType(), memorySegment, loaded, ti.elements());
                memorySegment = loaded;
                mapped = loaded;
            }

            tensorEntries.put(
                    ti.name(),
                    new GGMLTensorEntry(
                            mapped, ti.name(), ti.ggmlType(), ti.dimensions(), memorySegment));
        }
        return tensorEntries;
    }

    /**
     * Loads GGUF tensor data in a layout a device backend's native arrays can be built over.
     *
     * <p>This method parses the GGUF tensor list and memory-maps each tensor directly from the
     * underlying {@link FileChannel}. A backend's native array carries a header in front of its
     * elements, so each tensor is mapped using {@link FileChannel.MapMode#PRIVATE} starting {@code
     * device.nativeArrayHeaderBytes()} before the actual tensor position, providing a writable
     * header region without modifying the underlying GGUF file.
     *
     * <p><b>How big that header is is not GGUF's fact</b>. This method used to read {@code
     * TornadoNativeArray.ARRAY_HEADER}, which is how a file-format parser came to name a backend
     * runtime type — the last entry on Rule 1's allowlist. It now asks the resolved {@link Device},
     * the same way every other backend fact is obtained, and parsing itself is unchanged: the
     * header is zeroed exactly as before and the mapped bytes are the same bytes.
     *
     * @param fileChannel the channel from which tensor storage is read
     * @param tensorDataOffset the absolute byte offset of the GGUF tensor-data section
     * @param tensorInfos metadata describing all GGUF tensors
     * @param device the resolved device whose native-array layout the mapping must suit
     * @return a map from tensor name to {@link GGMLTensorEntry} containing memory segments laid out
     *     for that device's native arrays
     * @throws IOException if memory mapping fails or the channel cannot be read
     */
    public static Map<String, GGMLTensorEntry> loadTensorsTornado(
            FileChannel fileChannel,
            long tensorDataOffset,
            Map<String, GGUFTensorInfo> tensorInfos,
            Device device)
            throws IOException {
        return loadTensorsTornado(fileChannel, tensorDataOffset, tensorInfos, device, false);
    }

    /**
     * {@link #loadTensorsTornado(FileChannel, long, Map, Device)}, each tensor mapped {@link
     * FileChannel.MapMode#READ_ONLY} when {@code readOnly}: shared with the file and never written,
     * so the 16 bytes in front of it, the array header, keep the file's bytes. For a device that
     * reads the mapping in place ({@link Device#readsReadOnlyMappings}) and kernels that never ask
     * a weight its length.
     */
    public static Map<String, GGMLTensorEntry> loadTensorsTornado(
            FileChannel fileChannel,
            long tensorDataOffset,
            Map<String, GGUFTensorInfo> tensorInfos,
            Device device,
            boolean readOnly)
            throws IOException {

        Arena arena = Arena.ofAuto();
        Map<String, GGMLTensorEntry> tensorEntries = HashMap.newHashMap(tensorInfos.size());

        for (Map.Entry<String, GGUFTensorInfo> entry : tensorInfos.entrySet()) {
            GGUFTensorInfo ti = entry.getValue();

            // rope_freqs.weight: folded into the RoPE table, see loadTensorsStandard
            if (ti.name().equals("rope_freqs.weight")) {
                continue;
            }

            // see loadTensorsStandard for why this uses long arithmetic instead of
            // FloatTensor.numberOfElements/GGMLType.byteSizeFor
            long sizeInBytes = tensorByteSize(ti);

            // absolute tensor offset - relative to start of the file that holds it
            FileChannel channel = ti.shard() == null ? fileChannel : ti.shard().channel();
            long dataStart = ti.shard() == null ? tensorDataOffset : ti.shard().tensorDataOffset();
            long mappingOffset = dataStart + ti.offset();

            // create memory segment in the backend's native-array layout:
            // header (16 bytes on TornadoVM) + tensor data
            long headerBytes = device.nativeArrayHeaderBytes();

            // start the header's width before the tensor position to include header space
            long offset = mappingOffset - headerBytes;
            long size = sizeInBytes + headerBytes;
            // FileChannel.map grows the file to cover a region past its end, so a size that does
            // not fit is refused here and the model file is never written.
            if (mappingOffset + sizeInBytes > channel.size()) {
                throw new IOException(
                        "tensor "
                                + ti.name()
                                + " ("
                                + ti.ggmlType()
                                + ", "
                                + sizeInBytes
                                + " bytes) runs past the end of the file");
            }
            MemorySegment memorySegment =
                    channel.map(
                            readOnly ? FileChannel.MapMode.READ_ONLY : FileChannel.MapMode.PRIVATE,
                            offset,
                            size,
                            arena);

            Path path = CHANNEL_PATHS.get(channel);
            if (path != null) {
                MappedWeightFiles.record(
                        memorySegment.address() + headerBytes, path, mappingOffset);
            }

            // zero out the 16-byte header
            for (int i = 0; i < headerBytes && !readOnly; i++) {
                memorySegment.set(ValueLayout.JAVA_BYTE, i, (byte) 0);
            }
            // a part of the values can be mapped again on its own (a tensor split's shards)
            MappedFileRegions.record(
                    memorySegment.asSlice(headerBytes), fileChannel, mappingOffset);

            if (ti.fileType() != ti.ggmlType()) {
                // The device array is built over header + data: the rewritten copy keeps that
                // layout, its header zeroed by the allocation.
                long loadedBytes = GGMLRepack.byteSize(ti.ggmlType(), ti.elements());
                MemorySegment loaded = arena.allocate(loadedBytes + headerBytes, 16);
                GGMLRepack.repack(
                        ti.fileType(),
                        memorySegment.asSlice(headerBytes, sizeInBytes),
                        loaded.asSlice(headerBytes, loadedBytes),
                        ti.elements());
                memorySegment = loaded;
            }

            // store the device-compatible segment
            tensorEntries.put(
                    ti.name(),
                    new GGMLTensorEntry(
                            memorySegment,
                            ti.name(),
                            ti.ggmlType(),
                            ti.dimensions(),
                            memorySegment));
        }
        return tensorEntries;
    }

    /**
     * Computes a tensor's byte size with {@code long} arithmetic, avoiding int-overflow for very
     * large tensors.
     */
    private static long tensorByteSize(GGUFTensorInfo ti) {
        if (ti.fileType().getTypeSize() == Integer.MAX_VALUE) {
            // A type with no block layout here: its size would be nonsense, and mapping it would
            // run past the end of the file.
            throw new UnsupportedOperationException(
                    "tensor " + ti.name() + " is " + ti.fileType() + ", which jitllm cannot read");
        }
        long numberOfElements = 1L;
        for (int dimension : ti.dimensions()) {
            numberOfElements *= dimension;
        }
        long typeSize = ti.fileType().getTypeSize();
        long blockSize = ti.fileType().getBlockSize();
        assert (numberOfElements * typeSize) % blockSize == 0;
        return numberOfElements * typeSize / blockSize;
    }

    public Map<String, GGUFTensorInfo> getTensorInfos() {
        return tensorInfos;
    }

    public long getTensorDataOffset() {
        return tensorDataOffset;
    }

    public Map<String, Object> getMetadata() {
        return metadata;
    }

    public FileChannel getFileChannel() {
        return fileChannel;
    }

    private GGMLType readGGMLType(FileChannel fileChannel) throws IOException {
        int ggmlTypeId = readInt(fileChannel); // ggml_type type;
        return GGMLType.fromId(ggmlTypeId);
    }

    /** The architecture this file declares; the later parts of a split model may not carry it. */
    private String architecture() {
        return metadata.get("general.architecture") instanceof String a ? a : null;
    }

    private GGUF.GGUFTensorInfo readTensorInfo(FileChannel fileChannel) throws IOException {
        // The name of the tensor. It is a standard GGUF string, with the caveat that
        // it must be at most 64 bytes long.
        String name = readString(fileChannel); // gguf_string_t name;
        assert name.length() <= 64;
        // The number of dimensions in the tensor.
        // Currently at most 4, but this may change in the future.
        int n_dimensions = readInt(fileChannel); // uint32_t n_dimensions;
        assert n_dimensions <= 4;
        // The dimensions of the tensor.
        int[] dimensions = new int[n_dimensions]; // uint64_t dimensions[n_dimensions];
        for (int i = 0; i < n_dimensions; ++i) {
            dimensions[i] = Math.toIntExact(readLong(fileChannel));
        }
        // The type of the tensor.
        GGMLType ggmlType = readGGMLType(fileChannel); // ggml_type type;
        // The offset of the tensor's data in this file in bytes.
        // This offset is relative to `tensor_data`, not to the start
        // of the file, to make it easier for writers to write the file.
        // Readers should consider exposing this offset relative to the
        // file to make it easier to read the data.
        // Must be a multiple of `ALIGNMENT`.
        long offset = readLong(fileChannel); // uint64_t offset;
        assert offset % getAlignment() == 0;
        return new GGUF.GGUFTensorInfo(
                name,
                dimensions,
                GGMLRepack.loadedType(ggmlType, architecture()),
                offset,
                null,
                ggmlType);
    }

    private String readString(FileChannel fileChannel) throws IOException {
        // A string in GGUF.
        // The length of the string, in bytes.
        int len = Math.toIntExact(readLong(fileChannel)); // uint64_t len;
        // The string as a UTF-8 non-null-terminated string.
        byte[] bytes = reader.bytes(len); // char string[len];
        return new String(bytes, StandardCharsets.UTF_8);
    }

    private Pair<String, Object> readKeyValuePair(FileChannel fileChannel) throws IOException {
        // The key of the metadata. It is a standard GGUF string, with the following caveats:
        // - It must be a valid ASCII string.
        // - It must be a hierarchical key, where each segment is `lower_snake_case` and separated
        // by a `.`; llama.cpp's architecture prefixes may also hold a `-` (glm5-next, gpt-oss).
        // - It must be at most 2^16-1/65535 bytes long.
        // Any keys that do not follow these rules are invalid.
        String key = readString(fileChannel); // gguf_string_t key;
        assert key.length() < (1 << 16);
        assert key.codePoints()
                .allMatch(
                        cp ->
                                ('a' <= cp && cp <= 'z')
                                        || ('0' <= cp && cp <= '9')
                                        || cp == '_'
                                        || cp == '-'
                                        || cp == '.');
        Object value = readMetadataValue(fileChannel);
        return new Pair<>(key, value);
    }

    private Object readMetadataValue(FileChannel fileChannel) throws IOException {
        // The type of the value.
        // Must be one of the `gguf_metadata_value_type` values.
        MetadataValueType value_type =
                readMetadataValueType(fileChannel); // gguf_metadata_value_type value_type;
        // The value.
        return readMetadataValueOfType(value_type, fileChannel); // gguf_metadata_value_t value;
    }

    void readHeader(FileChannel fileChannel) throws IOException {
        // Magic number to announce that this is a GGUF file.
        // Must be `GGUF` at the byte level: `0x47` `0x47` `0x55` `0x46`.
        // Your executor might do little-endian byte order, so it might be
        // check for 0x46554747 and letting the endianness cancel out.
        // Consider being *very* explicit about the byte order here.
        this.magic = readInt(fileChannel); //    uint32_t magic;
        if (magic != GGUF_MAGIC) {
            throw new IllegalArgumentException("unsupported header.magic " + magic);
        }
        // The version of the format implemented.
        // Must be `3` for version described in this spec.
        //
        // This version should only be increased for structural changes to the format.
        // Changes that do not affect the structure of the file should instead update the metadata
        // to signify the change.
        this.version = readInt(fileChannel); // uint32_t version;
        if (!SUPPORTED_GGUF_VERSIONS.contains(version)) {
            throw new IllegalArgumentException("unsupported header.version " + version);
        }
        // The number of tensors in the file. This is explicit, instead of being included in the
        // metadata, to ensure it is always present for loading the tensors.
        this.tensorCount = Math.toIntExact(readLong(fileChannel)); // uint64_t tensor_count;
        // The number of metadata key-value pairs.
        this.metadata_kv_count =
                Math.toIntExact(readLong(fileChannel)); // uint64_t metadata_kv_count;
        // The metadata key-value pairs.
        // gguf_metadata_kv_t metadata_kv[metadata_kv_count];

        this.metadata = HashMap.newHashMap(metadata_kv_count);
        for (int i = 0; i < metadata_kv_count; ++i) {
            Pair<String, Object> keyValue = readKeyValuePair(fileChannel);
            assert !metadata.containsKey(keyValue.first());
            metadata.put(keyValue.first(), keyValue.second());
        }
    }

    private Object readArray(FileChannel fileChannel) throws IOException {
        // Any value type is valid, including arrays.
        MetadataValueType value_type =
                readMetadataValueType(fileChannel); // gguf_metadata_value_type type;
        // Number of elements, not bytes
        int len = Math.toIntExact(readLong(fileChannel)); // uint64_t len;
        // The array of values.
        // gguf_metadata_value_t array[len];
        switch (value_type) {
            case UINT8, INT8 -> {
                byte[] bytes = new byte[len];
                for (int i = 0; i < len; ++i) {
                    bytes[i] = readByte(fileChannel);
                }
                return bytes;
            }
            case UINT16, INT16 -> {
                short[] shorts = new short[len];
                for (int i = 0; i < len; ++i) {
                    shorts[i] = readShort(fileChannel);
                }
                return shorts;
            }
            case UINT32, INT32 -> {
                int[] ints = new int[len];
                for (int i = 0; i < len; ++i) {
                    ints[i] = readInt(fileChannel);
                }
                return ints;
            }
            case FLOAT32 -> {
                float[] floats = new float[len];
                for (int i = 0; i < len; ++i) {
                    floats[i] = readFloat(fileChannel);
                }
                return floats;
            }
            case UINT64, INT64 -> {
                // qwen4exp stores its PLE hash multipliers and head ranges at this width.
                long[] longs = new long[len];
                for (int i = 0; i < len; ++i) {
                    longs[i] = readLong(fileChannel);
                }
                return longs;
            }
            case FLOAT64 -> {
                double[] doubles = new double[len];
                for (int i = 0; i < len; ++i) {
                    doubles[i] = readDouble(fileChannel);
                }
                return doubles;
            }
            case BOOL -> {
                boolean[] booleans = new boolean[len];
                for (int i = 0; i < len; ++i) {
                    booleans[i] = readBoolean(fileChannel);
                }
                return booleans;
            }
            case STRING -> {
                String[] strings = new String[len];
                for (int i = 0; i < len; ++i) {
                    strings[i] = readString(fileChannel);
                }
                return strings;
            }
            case ARRAY -> {
                Object[] arrays = new Object[len];
                for (int i = 0; i < len; ++i) {
                    arrays[i] = readArray(fileChannel);
                }
                return arrays;
            }
            default -> throw new UnsupportedOperationException("read array of " + value_type);
        }
    }

    private Object readMetadataValueOfType(MetadataValueType valueType, FileChannel fileChannel)
            throws IOException {
        return switch (valueType) {
            case UINT8, INT8 -> readByte(fileChannel);
            case UINT16, INT16 -> readShort(fileChannel);
            case UINT32, INT32 -> readInt(fileChannel);
            case FLOAT32 -> readFloat(fileChannel);
            case UINT64, INT64 -> readLong(fileChannel);
            case FLOAT64 -> readDouble(fileChannel);
            case BOOL -> readBoolean(fileChannel);
            case STRING -> readString(fileChannel);
            case ARRAY -> readArray(fileChannel);
        };
    }

    private byte readByte(FileChannel fileChannel) throws IOException {
        return reader.ensure(Byte.BYTES).get();
    }

    private boolean readBoolean(FileChannel fileChannel) throws IOException {
        return readByte(fileChannel) != 0;
    }

    private short readShort(FileChannel fileChannel) throws IOException {
        return reader.ensure(Short.BYTES).getShort();
    }

    private int readInt(FileChannel fileChannel) throws IOException {
        return reader.ensure(Integer.BYTES).getInt();
    }

    private long readLong(FileChannel fileChannel) throws IOException {
        return reader.ensure(Long.BYTES).getLong();
    }

    private float readFloat(FileChannel fileChannel) throws IOException {
        return Float.intBitsToFloat(readInt(fileChannel));
    }

    private double readDouble(FileChannel fileChannel) throws IOException {
        return Double.longBitsToDouble(readLong(fileChannel));
    }

    private MetadataValueType readMetadataValueType(FileChannel fileChannel) throws IOException {
        int index = readInt(fileChannel);
        return MetadataValueType.fromIndex(index);
    }

    public int getAlignment() {
        if (alignment != 0) {
            return alignment;
        }
        alignment = (int) metadata.getOrDefault("general.alignment", DEFAULT_ALIGNMENT);
        assert Integer.bitCount(alignment) == 1 : "alignment must be a power of two";
        return alignment;
    }

    /**
     * One tensor's table entry. {@code offset} is relative to the tensor data of the file that
     * holds it: this file when {@code shard} is null, otherwise that other part of a split model.
     * {@code ggmlType} is the type it is loaded as, {@code fileType} the type the file stores; they
     * differ only for the types {@link GGMLRepack} rewrites.
     */
    public record GGUFTensorInfo(
            String name,
            int[] dimensions,
            GGMLType ggmlType,
            long offset,
            Shard shard,
            GGMLType fileType) {

        public GGUFTensorInfo(String name, int[] dimensions, GGMLType ggmlType, long offset) {
            this(name, dimensions, ggmlType, offset, null, ggmlType);
        }

        long elements() {
            long n = 1L;
            for (int d : dimensions) {
                n *= d;
            }
            return n;
        }
    }

    /** Another part of a split model: its file and where its tensor data starts. */
    public record Shard(Path path, FileChannel channel, long tensorDataOffset) {}

    /** The file each opened model channel reads, for the weights' file ranges. */
    private static final Map<FileChannel, Path> CHANNEL_PATHS = new ConcurrentHashMap<>();

    /** The metadata reader of the file being loaded. */
    private MetadataReader reader;

    /**
     * Reads the metadata section through a 1 MiB little-endian buffer. Fills it with large reads,
     * looping until a value is complete (a single {@code read} may return fewer bytes than asked),
     * and tracks the logical position, which the tensor-data offset is computed from.
     */
    static final class MetadataReader {
        private static final int CAPACITY = 1 << 20;

        private final FileChannel channel;
        private final ByteBuffer buffer =
                ByteBuffer.allocate(CAPACITY).order(ByteOrder.LITTLE_ENDIAN);

        /** File position of the byte after the buffer's contents. */
        private long end;

        MetadataReader(FileChannel channel) throws IOException {
            this.channel = channel;
            this.end = channel.position();
            buffer.limit(0);
        }

        /** The file position of the next byte to be read. */
        long position() {
            return end - buffer.remaining();
        }

        /** The buffer, holding at least {@code n} unread bytes ({@code n} at most the capacity). */
        ByteBuffer ensure(int n) throws IOException {
            if (buffer.remaining() < n) {
                buffer.compact();
                while (buffer.position() < n) {
                    int read = channel.read(buffer, end);
                    if (read < 0) {
                        throw new EOFException("GGUF metadata ends early at byte " + end);
                    }
                    end += read;
                }
                buffer.flip();
            }
            return buffer;
        }

        /** The next {@code n} bytes; strings longer than the buffer are read in pieces. */
        byte[] bytes(int n) throws IOException {
            byte[] bytes = new byte[n];
            int done = 0;
            while (done < n) {
                int chunk = Math.min(n - done, CAPACITY);
                ensure(chunk).get(bytes, done, chunk);
                done += chunk;
            }
            return bytes;
        }
    }

    /** The last file parsed: one entry, enough for the repeated parses of a single load. */
    private static volatile Parsed lastParsed;

    private record Parsed(FileIdentity identity, GGUF gguf) {}

    /** A file as it is now: rewriting or replacing it changes the size, time or file key. */
    private record FileIdentity(Path path, Object fileKey, long size, FileTime lastModified) {
        static FileIdentity of(Path path) throws IOException {
            BasicFileAttributes attributes = Files.readAttributes(path, BasicFileAttributes.class);
            return new FileIdentity(
                    path.toRealPath(),
                    attributes.fileKey(),
                    attributes.size(),
                    attributes.lastModifiedTime());
        }
    }
}

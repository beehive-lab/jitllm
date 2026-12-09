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
package org.beehive.jitllm.model.loader;

import java.io.EOFException;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.util.HashMap;
import java.util.Map;
import org.beehive.jitllm.auxiliary.Pair;
import org.beehive.jitllm.backend.tornado.TornadoVMMasterPlan;
import org.beehive.jitllm.backend.tornado.device.TornadoDevices;
import org.beehive.jitllm.format.DataTypeMapping;
import org.beehive.jitllm.format.GGMLTensorEntry;
import org.beehive.jitllm.format.GGMLType;
import org.beehive.jitllm.format.GGUF;
import org.beehive.jitllm.inference.weights.Weights;
import org.beehive.jitllm.model.Configuration;
import org.beehive.jitllm.model.Model;
import org.beehive.jitllm.runtime.diagnostics.DiagnosticCode;
import org.beehive.jitllm.runtime.tensor.DataType;
import org.beehive.jitllm.tokenizer.Tokenizer;
import org.beehive.jitllm.tokenizer.Vocabulary;

/**
 * Abstract base class for model loaders using Template Method pattern. Provides common loading flow
 * with extension points for model-specific logic.
 *
 * @param <M> The specific Model type to load
 * @param <C> The specific Configuration type for the model
 */
public abstract class AbstractModelLoader<M extends Model, C extends Configuration> {

    /**
     * Rule 16: loading is library code, so its progress goes through the platform logger and an
     * embedder can silence or route it. Reached only under {@code
     * jitllm.EnableTimingForTornadoVMInit}.
     */
    private static final System.Logger LOGGER =
            System.getLogger(AbstractModelLoader.class.getName());

    protected final FileChannel fileChannel;
    protected final GGUF gguf;
    protected final int contextLength;
    protected final boolean useTornadovm;

    protected Vocabulary vocabulary;

    protected AbstractModelLoader(
            FileChannel fileChannel, GGUF gguf, int contextLength, boolean useTornadovm) {
        this.fileChannel = fileChannel;
        this.gguf = gguf;
        this.contextLength = contextLength;
        this.useTornadovm = useTornadovm;
    }

    /** Each tensor's representation in the file, by name: what the retention rule reads. */
    protected static Map<String, DataType> sourceTypes(Map<String, GGMLTensorEntry> tensorEntries) {
        Map<String, DataType> types = new HashMap<>();
        tensorEntries.forEach(
                (name, entry) -> types.put(name, DataTypeMapping.sourceType(entry.ggmlType())));
        return types;
    }

    /**
     * The activation representation this model runs with, from GGUF's {@code general.file_type}.
     *
     * <p>Not the same question as the weights' type: every quantized file quantizes its activations
     * to Q8_0 blocks, so they all report Q8_0 activations. Static because it reads only its
     * argument — which also makes it testable without standing up a loader.
     */
    protected static String getModelQuantization(Map<String, Object> metadata) {
        int modelQuantizationAsInt = (int) metadata.get("general.file_type");
        return switch (modelQuantizationAsInt) {
            case 1 -> "FP16";
            case 2 -> "Q8_0"; // Q4_0 — its activations are quantized to Q8_0 blocks
            case 32 -> "FP16"; // MOSTLY_BF16 — BF16 weights use FP16 activation buffers
            case 3 -> "Q8_0"; // Q4_1
            case 8 -> "Q8_0"; // Q5_0
            case 7 -> "Q8_0";
            case 14, 15 -> "Q8_0"; // Q4_K_S, Q4_K_M (K-quants use Q8_0 activations)
            case 16, 17 -> "Q8_0"; // Q5_K_S, Q5_K_M
            case 18 -> "Q8_0"; // Q6_K
            case 30 -> "Q8_0"; // IQ4_XS
            case 38 -> "Q8_0"; // MXFP4_MOE: MXFP4 experts, Q8_0 elsewhere
            default ->
                    throw new UnsupportedOperationException(
                            "Unsupported quantization format: "
                                    + modelQuantizationAsInt
                                    + " (as int).");
        };
    }

    private static String fileTypeName(int fileType) {
        return switch (fileType) {
            case 0 -> "F32";
            case 1 -> "F16";
            case 2 -> "Q4_0";
            case 3 -> "Q4_1";
            case 8 -> "Q5_0";
            case 32 -> "BF16";
            case 7 -> "Q8_0";
            case 14 -> "Q4_K_S";
            case 15 -> "Q4_K_M";
            case 16 -> "Q5_K_S";
            case 17 -> "Q5_K_M";
            case 18 -> "Q6_K";
            case 30 -> "IQ4_XS";
            case 38 -> "MXFP4_MOE";
            default -> "type_" + fileType;
        };
    }

    /**
     * Whether this family's weights may be mapped read-only where the device reads them in place
     * ({@code GGUF.loadTensorsTornado}): none of its kernels asks a weight its length, which a
     * read-only mapping leaves as the file's bytes.
     */
    protected boolean mapsWeightsReadOnly() {
        return false;
    }

    /**
     * Template method that defines the model loading workflow. Subclasses should not override this
     * method.
     *
     * @return The loaded model instance
     */
    public final M loadModel() {
        try {
            Map<String, Object> metadata = gguf.getMetadata();

            // Step 1: Load vocabulary
            this.vocabulary = loadVocabulary(metadata);

            // Step 2: Create tokenizer
            Tokenizer tokenizer = createTokenizer(metadata, vocabulary);

            // Step 3: Create configuration
            C config = createConfiguration(metadata);

            // Step 4: Load tensor entries
            Map<String, GGMLTensorEntry> tensorEntries;
            if (useTornadovm) {
                tensorEntries =
                        GGUF.loadTensorsTornado(
                                fileChannel,
                                gguf.getTensorDataOffset(),
                                gguf.getTensorInfos(),
                                TornadoDevices.current(),
                                mapsWeightsReadOnly()
                                        && TornadoDevices.current().readsReadOnlyMappings());
            } else {
                tensorEntries =
                        GGUF.loadTensorsStandard(
                                fileChannel, gguf.getTensorDataOffset(), gguf.getTensorInfos());
            }

            // Step 4: Load weights
            Weights weights = loadWeights(tensorEntries, config);

            // Step 5: Create and return model instance
            return createModel(config, tokenizer, weights);

        } catch (IOException e) {
            throw new ModelLoadException(
                    DiagnosticCode.MODEL_MALFORMED.prefix() + "Failed to load model", e);
        }
    }

    /**
     * The configuration alone, from the metadata: the vocabulary it is sized by is read, and no
     * tokenizer, tensor or weight is built. What the memory preflight needs from a file it has not
     * loaded yet.
     */
    public final C loadConfiguration() {
        Map<String, Object> metadata = gguf.getMetadata();
        this.vocabulary = loadVocabulary(metadata);
        return createConfiguration(metadata);
    }

    /**
     * Load the vocabulary from GGUF metadata. Model-specific implementations should override this
     * method.
     *
     * @param metadata The GGUF metadata map
     * @return The loaded Vocabulary
     */
    protected abstract Vocabulary loadVocabulary(Map<String, Object> metadata);

    /**
     * Create a tokenizer instance for this model.
     *
     * @param metadata The GGUF metadata map
     * @param vocabulary The loaded vocabulary
     * @return The tokenizer instance
     */
    protected abstract Tokenizer createTokenizer(
            Map<String, Object> metadata, Vocabulary vocabulary);

    /**
     * Create a configuration instance from GGUF metadata.
     *
     * @param metadata The GGUF metadata map
     * @return The configuration instance
     */
    protected abstract C createConfiguration(Map<String, Object> metadata);

    /**
     * Load model weights from tensor entries. Default implementation handles common weight loading
     * logic.
     *
     * @param tensorEntries Map of tensor names to tensor entries
     * @param config The model configuration
     * @return The loaded weights
     */
    public Weights loadWeights(Map<String, GGMLTensorEntry> tensorEntries, C config) {
        // Precompute RoPE frequencies
        Pair<float[], float[]> ropeFreqs = precomputeRopeFrequencies(config);

        // Get token embeddings and output weights
        GGMLTensorEntry tokenEmbeddings = getTokenEmbeddings(tensorEntries);
        GGMLTensorEntry outputWeight = getOutputWeight(tensorEntries, tokenEmbeddings);

        // Delegate to specific implementation
        if (useTornadovm) {
            Weights weights =
                    createTornadoVMWeights(
                            tensorEntries, config, ropeFreqs, tokenEmbeddings, outputWeight);
            // Reported after loading, from the weights themselves. It used to be a prediction made
            // before them, from the output tensor's type — which said "Q4_0 -> Q8_0" for a family
            // that materializes nothing, and would have to guess again for every tensor of a mixed
            // model. The representation named here is the model's own; tensors whose role differs
            // keep theirs, and the memory plan reports those per tensor.
            if (TornadoVMMasterPlan.ENABLE_TORNADOVM_INIT_TIME) {
                int fileType = (int) gguf.getMetadata().get("general.file_type");
                LOGGER.log(
                        System.Logger.Level.INFO,
                        "Loaded model weights in TornadoVM format ("
                                + fileTypeName(fileType)
                                + " -> "
                                + weights.dataType()
                                + ")");
            }
            return weights;
        } else {
            return createStandardWeights(
                    tensorEntries, config, ropeFreqs, tokenEmbeddings, outputWeight);
        }
    }

    /**
     * Create the final model instance.
     *
     * @param config The model configuration
     * @param tokenizer The tokenizer
     * @param weights The loaded weights
     * @return The model instance
     */
    protected abstract M createModel(C config, Tokenizer tokenizer, Weights weights);

    /**
     * Precompute RoPE frequencies for this model. Default implementation can be overridden for
     * custom RoPE configurations.
     */
    protected abstract Pair<float[], float[]> precomputeRopeFrequencies(C config);

    /**
     * The file's per-pair RoPE frequency divisors ({@code rope_freqs.weight}), or {@code null} when
     * it has none. llama.cpp's converter writes this tensor for Llama 3.1/3.2 checkpoints, whose
     * "llama3" long-context scaling it encodes; without it the low-frequency pairs rotate as at
     * pre-training (8192 positions) and attention past that length degenerates. The tensor loaders
     * leave it out of the tensor map, so it is read here, once, to build the table.
     */
    protected float[] ropeFrequencyFactors() {
        return readFloat32TensorDirect("rope_freqs.weight");
    }

    /**
     * Reads a small F32 tensor's raw data directly from the GGUF file, bypassing the {@code
     * tensorEntries} map. {@code null} when the file has no such tensor.
     */
    protected float[] readFloat32TensorDirect(String tensorName) {
        GGUF.GGUFTensorInfo info = gguf.getTensorInfos().get(tensorName);
        if (info == null) {
            return null;
        }
        if (info.ggmlType() != GGMLType.F32) {
            throw new UnsupportedOperationException(
                    "Expected F32 tensor for " + tensorName + ", got " + info.ggmlType());
        }

        int numberOfElements = 1;
        for (int dimension : info.dimensions()) {
            numberOfElements *= dimension;
        }

        // the part of a split model that holds it, or this file
        FileChannel channel = info.shard() == null ? gguf.getFileChannel() : info.shard().channel();
        long byteOffset =
                (info.shard() == null
                                ? gguf.getTensorDataOffset()
                                : info.shard().tensorDataOffset())
                        + info.offset();
        ByteBuffer buffer =
                ByteBuffer.allocate(numberOfElements * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        try {
            while (buffer.hasRemaining()) {
                if (channel.read(buffer, byteOffset + buffer.position()) < 0) {
                    throw new EOFException("Unexpected end of file while reading " + tensorName);
                }
            }
        } catch (IOException e) {
            throw new ModelLoadException(
                    DiagnosticCode.MODEL_MALFORMED.prefix()
                            + "Failed to read "
                            + tensorName
                            + " from GGUF file",
                    e);
        }
        buffer.flip();

        float[] result = new float[numberOfElements];
        buffer.asFloatBuffer().get(result);
        return result;
    }

    /**
     * Get token embeddings tensor entry. Default implementation can be overridden for different
     * tensor naming.
     */
    protected GGMLTensorEntry getTokenEmbeddings(Map<String, GGMLTensorEntry> tensorEntries) {
        return tensorEntries.get("token_embd.weight");
    }

    /**
     * Get output weight tensor entry. Default implementation falls back to token embeddings if
     * output.weight not found.
     */
    protected GGMLTensorEntry getOutputWeight(
            Map<String, GGMLTensorEntry> tensorEntries, GGMLTensorEntry tokenEmbeddings) {
        return tensorEntries.getOrDefault("output.weight", tokenEmbeddings);
    }

    /** Create standard (CPU) weights. */
    protected abstract Weights createStandardWeights(
            Map<String, GGMLTensorEntry> tensorEntries,
            C config,
            Pair<float[], float[]> ropeFreqs,
            GGMLTensorEntry tokenEmbeddings,
            GGMLTensorEntry outputWeight);

    /** Create TornadoVM (GPU) weights. */
    protected abstract Weights createTornadoVMWeights(
            Map<String, GGMLTensorEntry> tensorEntries,
            C config,
            Pair<float[], float[]> ropeFreqs,
            GGMLTensorEntry tokenEmbeddings,
            GGMLTensorEntry outputWeight);
}

package org.beehive.jitllm.model.provider;

import org.beehive.jitllm.format.ModelSource;
import org.beehive.jitllm.model.loader.MuseGlimmerModelLoader;

/** The {@code muse-glimmer} architecture: the text model of Meta's Muse Glimmer 30B files. */
public final class MuseGlimmerProvider extends FamilyProvider {

    public MuseGlimmerProvider() {
        super("muse-glimmer");
    }

    @Override
    protected MuseGlimmerModelLoader loader(
            ModelSource source, int contextLength, boolean useTornadovm) {
        return new MuseGlimmerModelLoader(
                source.gguf().getFileChannel(), source.gguf(), contextLength, useTornadovm);
    }
}

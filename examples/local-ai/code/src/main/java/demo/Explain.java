// SPDX-License-Identifier: Apache-2.0
package demo;

import java.nio.file.Files;
import java.nio.file.Path;
import org.beehive.jitllm.api.GenerationRequest;
import org.beehive.jitllm.api.LocalModels;
import org.beehive.jitllm.api.ModelOptions;
import org.beehive.jitllm.api.TextGenerationModel;
import org.beehive.jitllm.api.ThinkingMode;

public class Explain {
    public static void main(String[] args) throws Exception {
        Path source = Path.of(args[1]);
        if (Files.size(source) > 1500) {
            throw new IllegalArgumentException("Choose a small file up to 1,500 bytes.");
        }
        var options = ModelOptions.builder().contextLength(2048).thinkingMode(ThinkingMode.DISABLED).build();
        var request = GenerationRequest.builder()
                .prompt("Explain what this Java method computes in one sentence.\n" + Files.readString(source))
                .temperature(0f).maxNewTokens(128).build();
        try (var model = LocalModels.load(Path.of(args[0]), options);
                var session = ((TextGenerationModel) model).newSession()) {
            System.out.println(session.generate(request).text());
        }
    }
}

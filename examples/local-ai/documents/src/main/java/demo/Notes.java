// SPDX-License-Identifier: Apache-2.0
package demo;

import dev.langchain4j.model.jitllm.JitLLMChatModel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

public class Notes {
    public static void main(String[] args) throws Exception {
        Path notes = Path.of(args[1]);
        if (Files.size(notes) > 1200) {
            throw new IllegalArgumentException("Choose a UTF-8 excerpt up to 1,200 bytes.");
        }
        String text = Files.readString(notes);
        if (text.isBlank() || args[2].isBlank() || args[2].getBytes(StandardCharsets.UTF_8).length > 300) {
            throw new IllegalArgumentException("Supply non-empty notes and a question up to 300 bytes.");
        }
        try (var model = JitLLMChatModel.builder().modelPath(Path.of(args[0]))
                .onGPU(true).contextLength(2048).maxTokens(96).temperature(0.0).think(false).build()) {
            String reply = model.chat("Answer the question with an exact short quote from these notes. "
                    + "Return only the quote or UNKNOWN if absent.\nNotes:\n" + text + "\nQuestion: " + args[2]);
            String quote = reply.strip().replaceAll("^[\"“]|[\"”]$", "");
            if (!quote.isBlank() && !quote.equals("UNKNOWN") && text.contains(quote)) {
                System.out.println("Quoted from " + notes.getFileName() + " > " + quote);
            } else {
                System.out.println("No matching quote. Check the original notes.");
            }
        }
    }
}

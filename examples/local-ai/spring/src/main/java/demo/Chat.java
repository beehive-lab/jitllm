// SPDX-License-Identifier: Apache-2.0
package demo;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.util.Map;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;

@SpringBootApplication
public class Chat {
    public static void main(String[] args) throws Exception {
        var app = new SpringApplication(Chat.class);
        app.setDefaultProperties(Map.of(
                "spring.ai.jitllm.chat.model-path", args[0],
                "spring.ai.jitllm.chat.on-gpu", "true",
                "spring.ai.jitllm.chat.thinking", "disabled",
                "spring.ai.jitllm.chat.temperature", "0",
                "spring.ai.jitllm.chat.context-length", "2048",
                "spring.ai.jitllm.chat.max-tokens", "128",
                "spring.main.banner-mode", "off",
                "logging.level.root", "WARN"));
        try (var context = app.run()) {
            var chat = context.getBean(ChatClient.Builder.class).build();
            var reader = new BufferedReader(new InputStreamReader(System.in));
            while (true) {
                System.out.print("You > ");
                String line = args.length > 1 ? args[1] : reader.readLine();
                if (line == null || line.equals("/quit")) {
                    break;
                }
                if (args.length > 1) {
                    System.out.println(line);
                }
                if (!line.isBlank()) {
                    System.out.println("Qwen > " + chat.prompt().user(line).call().content());
                }
                if (args.length > 1) {
                    break;
                }
            }
        }
    }
}

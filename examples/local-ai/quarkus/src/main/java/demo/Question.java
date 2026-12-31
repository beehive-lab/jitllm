// SPDX-License-Identifier: Apache-2.0
package demo;

import dev.langchain4j.model.chat.ChatModel;
import jakarta.enterprise.context.ApplicationScoped;
import jakarta.inject.Inject;
import jakarta.ws.rs.BadRequestException;
import jakarta.ws.rs.Consumes;
import jakarta.ws.rs.POST;
import jakarta.ws.rs.Path;
import jakarta.ws.rs.Produces;
import jakarta.ws.rs.core.MediaType;

@Path("/ask")
@ApplicationScoped
public class Question {
    @Inject ChatModel model;

    @POST
    @Consumes(MediaType.TEXT_PLAIN)
    @Produces(MediaType.TEXT_PLAIN)
    public synchronized String ask(String question) {
        if (question == null || question.isBlank() || question.length() > 400) {
            throw new BadRequestException("Send 1 to 400 characters of text.");
        }
        return model.chat(question);
    }
}

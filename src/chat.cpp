#include "kestrel/chat.hpp"

#include <stdexcept>

#include "kestrel/gguf.hpp"
#include "kestrel/tokenizer.hpp"

namespace kestrel {

namespace {

bool contains(std::string_view text, std::string_view part) {
    return text.find(part) != std::string_view::npos;
}

void append(std::vector<int>& out, const std::vector<int>& more) {
    out.insert(out.end(), more.begin(), more.end());
}

}  // namespace

ChatTemplate::ChatTemplate(std::string_view jinja) {
    // TinyLlama's template: one '<|role|>\n' + content + eos_token per message,
    // then '<|assistant|>' as the generation prompt, each output followed by
    // the newline after its {{ }} (trim_blocks removes only those after {% %}).
    if (contains(jinja, "<|user|>") && contains(jinja, "<|system|>") &&
        contains(jinja, "<|assistant|>") && contains(jinja, "eos_token") &&
        contains(jinja, "message['content']")) {
        kind_ = Kind::Zephyr;
        return;
    }
    throw std::runtime_error(
        "unsupported chat template (kestrel supports TinyLlama's Zephyr-style "
        "<|system|>/<|user|>/<|assistant|> template)");
}

ChatTemplate ChatTemplate::from_gguf(const GgufFile& file) {
    if (!file.has("tokenizer.chat_template")) {
        throw std::runtime_error("model has no chat template (tokenizer.chat_template)");
    }
    return ChatTemplate(file.get("tokenizer.chat_template").as_string());
}

std::vector<int> ChatTemplate::encode(const Tokenizer& tokenizer,
                                      const std::vector<ChatMessage>& messages,
                                      bool add_generation_prompt, bool continuation) const {
    std::vector<int> tokens;
    if (!continuation) {
        tokens.push_back(tokenizer.bos_id());
    }
    // Text since the last EOS: each message's text ends at its EOS, and the
    // newline after it starts the next piece.
    std::string text = continuation ? "\n" : "";
    for (const ChatMessage& message : messages) {
        if (message.role != "system" && message.role != "user" && message.role != "assistant") {
            throw std::invalid_argument("chat message has unknown role '" + message.role + "'");
        }
        text += "<|" + message.role + "|>\n" + message.content;
        append(tokens, tokenizer.encode(text, false, false));
        tokens.push_back(tokenizer.eos_id());
        text = "\n";
    }
    if (add_generation_prompt) {
        text += "<|assistant|>\n";
        append(tokens, tokenizer.encode(text, false, false));
    }
    return tokens;
}

}  // namespace kestrel

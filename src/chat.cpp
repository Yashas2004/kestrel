#include "kestrel/chat.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "kestrel/gguf.hpp"
#include "kestrel/sampler.hpp"
#include "kestrel/tokenizer.hpp"
#include "kestrel/transformer.hpp"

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

ChatSession::ChatSession(Transformer& transformer, const Tokenizer& tokenizer,
                         ChatTemplate chat_template, Sampler& sampler, std::string system_prompt)
    : transformer_(transformer),
      tokenizer_(tokenizer),
      template_(chat_template),
      sampler_(sampler),
      system_prompt_(std::move(system_prompt)) {
    if (sampler.vocab_size() != transformer.config().vocab_size) {
        throw std::invalid_argument("ChatSession: sampler and model vocab sizes differ");
    }
}

std::size_t ChatSession::context_size() const { return transformer_.config().seq_len; }

ChatSession::Reply ChatSession::send(const std::string& message, std::size_t max_tokens,
                                     const std::function<void(std::string_view text)>& on_text) {
    std::vector<int> input = pending_;
    if (started_) {
        append(input, template_.encode(tokenizer_, {{"user", message}}, true, true));
    } else {
        std::vector<ChatMessage> messages;
        if (!system_prompt_.empty()) {
            messages.push_back({"system", system_prompt_});
        }
        messages.push_back({"user", message});
        append(input, template_.encode(tokenizer_, messages, true, false));
    }

    // Forwarding the input fills positions position_ .. position_ + size - 1;
    // the first reply token then needs one more.
    const std::size_t ctx = context_size();
    if (position_ + input.size() >= ctx) {
        throw ContextFullError("context full: the message needs " +
                               std::to_string(input.size() + 1) + " positions and " +
                               std::to_string(ctx - position_) + " of " + std::to_string(ctx) +
                               " are left; /reset starts a new conversation");
    }

    const float* logits = nullptr;
    for (const int token : input) {
        logits = transformer_.forward(token, position_);
        ++position_;
    }
    started_ = true;
    pending_.clear();

    const std::vector<int>& stop = tokenizer_.stop_ids();
    Reply reply;
    int prev = input.back();
    for (;;) {
        const int next = sampler_.sample(logits);
        if (std::find(stop.begin(), stop.end(), next) != stop.end()) {
            pending_ = {tokenizer_.eos_id()};
            reply.end = Reply::End::Stop;
            break;
        }
        reply.tokens.push_back(next);
        if (on_text) {
            const std::string_view piece = tokenizer_.decode(prev, next);
            if (Tokenizer::is_printable(piece)) {
                on_text(piece);
            }
        }
        if (max_tokens != 0 && reply.tokens.size() >= max_tokens) {
            pending_ = {next, tokenizer_.eos_id()};
            reply.end = Reply::End::MaxTokens;
            break;
        }
        if (position_ >= ctx) {
            pending_ = {next, tokenizer_.eos_id()};
            reply.end = Reply::End::ContextFull;
            break;
        }
        logits = transformer_.forward(next, position_);
        ++position_;
        prev = next;
    }
    return reply;
}

void ChatSession::reset() {
    position_ = 0;
    started_ = false;
    pending_.clear();
}

}  // namespace kestrel

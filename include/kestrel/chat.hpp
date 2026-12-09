#pragma once

#include <cstddef>
#include <functional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace kestrel {

class GgufFile;
class Sampler;
class Tokenizer;
class Transformer;

struct ChatMessage {
    std::string role;  // "system", "user" or "assistant"
    std::string content;
};

// A model's chat template, turning a conversation into prompt tokens.
//
// kestrel does not run Jinja. It recognizes the template text from the GGUF
// metadata key tokenizer.chat_template and implements that one format in
// C++. Supported: the Zephyr-style template of TinyLlama 1.1B Chat, which
// Hugging Face (trim_blocks) and llama.cpp's Jinja engine render as
//
//   <|system|>\n{system}</s>\n<|user|>\n{user}</s>\n<|assistant|>\n
//
// where </s> is the template's eos_token. Its token is inserted by id, never
// parsed from text, so a message that contains the characters "</s>" stays
// plain text. The text between EOS tokens is encoded as llama.cpp's
// tokenizer does with special tokens: each piece gets the SentencePiece
// dummy-prefix space, the one after an EOS included.
class ChatTemplate {
   public:
    enum class Kind { Zephyr };

    // Recognizes `jinja` (the template source). Throws std::runtime_error if
    // it is not a supported template.
    explicit ChatTemplate(std::string_view jinja);

    // Reads tokenizer.chat_template. Throws std::runtime_error if the key is
    // missing or the template is not supported.
    static ChatTemplate from_gguf(const GgufFile& file);

    Kind kind() const { return kind_; }

    // Tokens for `messages` in order, then the assistant header if
    // `add_generation_prompt`. A conversation starts with BOS; with
    // `continuation` the messages instead follow an earlier part of the same
    // conversation that ended with an EOS, so they start with the separator
    // that follows it ("\n") and no BOS. Encoding a conversation in parts
    // (each later part a continuation) gives the same tokens as encoding it
    // at once, except where an assistant message's text would tokenize
    // differently from the tokens the model generated. (The newline the
    // template prints after the last EOS is left for the next part.)
    //
    // Throws std::invalid_argument for an unknown role.
    std::vector<int> encode(const Tokenizer& tokenizer, const std::vector<ChatMessage>& messages,
                            bool add_generation_prompt, bool continuation = false) const;

   private:
    Kind kind_ = Kind::Zephyr;
};

// Thrown by ChatSession::send() when a message does not fit in the context
// that is left. The session is unchanged; reset() starts over.
class ContextFullError : public std::runtime_error {
   public:
    using std::runtime_error::runtime_error;
};

// A multi-turn conversation that keeps the KV cache between turns: each
// send() forwards only the tokens that are new since the last one (the end
// of the previous reply, the new user message and the assistant header),
// then generates the reply.
//
// The Transformer, Tokenizer and Sampler must outlive the session, and the
// Transformer must not be used for anything else while it is in use.
class ChatSession {
   public:
    ChatSession(Transformer& transformer, const Tokenizer& tokenizer, ChatTemplate chat_template,
                Sampler& sampler, std::string system_prompt = {});

    struct Reply {
        enum class End {
            Stop,         // the model generated a stop token (EOS)
            MaxTokens,    // max_tokens reached
            ContextFull,  // no position left for the next token
        };
        std::vector<int> tokens;  // the reply, without the stop token
        End end = End::Stop;
    };

    // Sends the user's message (on the first turn after the system prompt,
    // if any) and generates the reply, at most `max_tokens` tokens (0: no
    // limit but the context). on_text receives the reply's text as it is
    // generated, piece by piece (pieces that run.c would not print, such as
    // lone bytes, are skipped).
    //
    // Throws ContextFullError, before anything is forwarded, if the new
    // tokens leave no position for a reply.
    Reply send(const std::string& message, std::size_t max_tokens = 0,
               const std::function<void(std::string_view text)>& on_text = {});

    // Forgets the conversation (the system prompt stays). The next send()
    // starts again at position 0.
    void reset();

    // Positions of the KV cache in use, and in all.
    std::size_t position() const { return position_; }
    std::size_t context_size() const;

   private:
    Transformer& transformer_;
    const Tokenizer& tokenizer_;
    ChatTemplate template_;
    Sampler& sampler_;
    std::string system_prompt_;
    std::size_t position_ = 0;
    bool started_ = false;
    // Tokens of the conversation not yet forwarded: the previous reply's
    // last token (if it did not stop on EOS) and the EOS that closes it.
    std::vector<int> pending_;
};

}  // namespace kestrel

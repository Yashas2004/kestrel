#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace kestrel {

class GgufFile;
class Tokenizer;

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

}  // namespace kestrel

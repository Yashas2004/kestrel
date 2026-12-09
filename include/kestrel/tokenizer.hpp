#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace kestrel {

// The SentencePiece-style BPE tokenizer from Karpathy's llama2.c, loading its
// tokenizer.bin and reproducing run.c's encode() and decode() exactly.
class Tokenizer {
   public:
    static constexpr int kBos = 1;  // beginning of sequence
    static constexpr int kEos = 2;  // end of sequence

    // Loads a llama2.c tokenizer.bin holding `vocab_size` entries (the file
    // does not store the count; it comes from the model). Throws
    // std::runtime_error if the file cannot be read or is malformed.
    Tokenizer(const std::string& path, std::size_t vocab_size);

    std::size_t vocab_size() const { return pieces_.size(); }
    const std::string& piece(int id) const;

    // Encodes text like run.c: optional BOS, the dummy-prefix " " token (for
    // non-empty text), one token per UTF-8 code point (or one per byte, as
    // <0xXX> tokens, when the code point is not in the vocabulary), then
    // repeatedly merges the adjacent pair whose merged piece has the highest
    // score (first such pair on ties), and an optional EOS.
    std::vector<int> encode(std::string_view text, bool bos, bool eos) const;

    // Text for `token` when it follows `prev_token`, like run.c's decode():
    // drops the piece's leading space right after BOS, and turns byte tokens
    // such as <0x0A> into the raw byte. The view stays valid as long as the
    // Tokenizer does.
    std::string_view decode(int prev_token, int token) const;

    // run.c's safe_printf filter: false for an empty piece or a single byte
    // that is neither printable nor whitespace (control codes, and lone
    // bytes of multi-byte UTF-8 characters).
    static bool is_printable(std::string_view piece);

   private:
    int lookup(const std::string& text) const;  // id, or -1 if not in vocab

    std::vector<std::string> pieces_;
    std::vector<float> scores_;
    std::unordered_map<std::string, int> ids_;
    std::size_t max_token_length_ = 0;
    std::array<char, 256> byte_values_{};  // byte_values_[b] == b, for decode views
};

}  // namespace kestrel

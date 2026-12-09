#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace kestrel {

class GgufFile;

// The SentencePiece-style BPE tokenizer from Karpathy's llama2.c, loading its
// tokenizer.bin and reproducing run.c's encode() and decode() exactly. It can
// also load the same kind of vocabulary from GGUF metadata (llama.cpp's "llama"
// / SPM tokenizer), where it gives the same ids as llama.cpp for text whose
// characters are all in the vocabulary.
class Tokenizer {
   public:
    static constexpr int kBos = 1;  // llama2.c's beginning of sequence
    static constexpr int kEos = 2;  // llama2.c's end of sequence

    // Loads a llama2.c tokenizer.bin holding `vocab_size` entries (the file
    // does not store the count; it comes from the model). Throws
    // std::runtime_error if the file cannot be read or is malformed.
    Tokenizer(const std::string& path, std::size_t vocab_size);

    // Loads tokenizer.ggml.tokens / scores from a GGUF file whose
    // tokenizer.ggml.model is "llama", with "\u2581" (SentencePiece's visible
    // space) turned back into " ". BOS/EOS ids come from
    // tokenizer.ggml.bos_token_id / eos_token_id (default 1 / 2), and the
    // dummy prefix follows tokenizer.ggml.add_space_prefix (default true).
    // Byte fallback uses the <0xXX> pieces, wherever they are. Throws
    // std::runtime_error if any of this is missing or inconsistent.
    explicit Tokenizer(const GgufFile& file);

    int bos_id() const { return bos_id_; }
    int eos_id() const { return eos_id_; }

    // Tokens that end generation: EOS, and for a llama2.c tokenizer.bin also
    // BOS, where run.c stops (BOS separates the stories its models were
    // trained on).
    const std::vector<int>& stop_ids() const { return stop_ids_; }

    std::size_t vocab_size() const { return pieces_.size(); }
    const std::string& piece(int id) const;

    // Encodes text like run.c: optional BOS, the dummy-prefix " " token (for
    // non-empty text), one token per UTF-8 code point (or one per byte, as
    // <0xXX> tokens, when the code point is not in the vocabulary), then
    // repeatedly merges the adjacent pair whose merged piece has the highest
    // score (first such pair on ties), and an optional EOS.
    //
    // llama.cpp's SPM tokenizer picks merges by the same rule (highest score,
    // then lowest position). It differs only for a code point that is not in
    // the vocabulary: llama.cpp keeps it as one symbol that may still merge
    // with a neighbour and falls back to bytes only at the end.
    std::vector<int> encode(std::string_view text, bool bos, bool eos) const;

    // Text for `token` when it follows `prev_token`, like run.c's decode():
    // drops the piece's leading space right after BOS (bos_id()), and turns byte tokens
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
    std::array<int, 256> byte_ids_{};      // token for raw byte b (byte fallback)
    int bos_id_ = kBos;
    int eos_id_ = kEos;
    std::vector<int> stop_ids_;
    bool add_space_prefix_ = true;
};

}  // namespace kestrel

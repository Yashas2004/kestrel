#include "kestrel/tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>

#include "kestrel/gguf.hpp"

namespace kestrel {

namespace {

template <typename T>
T read_value(std::ifstream& in, const std::string& path) {
    T value{};
    if (!in.read(reinterpret_cast<char*>(&value), sizeof(value))) {
        throw std::runtime_error("tokenizer '" + path + "' ended early");
    }
    return value;
}

// Value of an ASCII hex digit, or -1.
int hex_value(char c) {
    if (c >= '0' && c <= '9') {
        return c - '0';
    }
    if (c >= 'A' && c <= 'F') {
        return c - 'A' + 10;
    }
    if (c >= 'a' && c <= 'f') {
        return c - 'a' + 10;
    }
    return -1;
}

bool is_continuation_byte(unsigned char c) { return (c & 0xC0) == 0x80; }

}  // namespace

Tokenizer::Tokenizer(const std::string& path, std::size_t vocab_size) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot open tokenizer '" + path + "'");
    }
    const auto max_length = read_value<std::int32_t>(in, path);
    if (max_length <= 0) {
        throw std::runtime_error("tokenizer '" + path + "': bad max_token_length");
    }
    max_token_length_ = static_cast<std::size_t>(max_length);

    pieces_.reserve(vocab_size);
    scores_.reserve(vocab_size);
    ids_.reserve(vocab_size);
    for (std::size_t id = 0; id < vocab_size; ++id) {
        const auto score = read_value<float>(in, path);
        const auto length = read_value<std::int32_t>(in, path);
        if (length < 0) {
            throw std::runtime_error("tokenizer '" + path + "': negative piece length");
        }
        std::string text(static_cast<std::size_t>(length), '\0');
        if (!in.read(text.data(), length)) {
            throw std::runtime_error("tokenizer '" + path + "' ended early");
        }
        // run.c finds pieces by binary search over the sorted strings; with
        // no duplicate pieces (true for llama2.c's tokenizer.bin) a hash map
        // gives the same answers. Keep the first id if there ever were one.
        ids_.emplace(text, static_cast<int>(id));
        pieces_.push_back(std::move(text));
        scores_.push_back(score);
    }

    for (std::size_t b = 0; b < 256; ++b) {
        byte_values_[b] = static_cast<char>(b);
        // run.c: byte b is token b + 3 (ids 0-2 are <unk>, <s>, </s>).
        byte_ids_[b] = static_cast<int>(b) + 3;
    }
    stop_ids_ = {kBos, kEos};
}

Tokenizer::Tokenizer(const GgufFile& file) {
    const std::string model = file.get("tokenizer.ggml.model").as_string();
    if (model != "llama") {
        throw std::runtime_error("GGUF tokenizer: model is '" + model +
                                 "', only 'llama' (SentencePiece BPE) is supported");
    }
    const std::vector<GgufValue>& tokens = file.get("tokenizer.ggml.tokens").as_array();
    const std::vector<GgufValue>* scores = nullptr;
    if (file.has("tokenizer.ggml.scores")) {
        scores = &file.get("tokenizer.ggml.scores").as_array();
        if (scores->size() != tokens.size()) {
            throw std::runtime_error("GGUF tokenizer: " + std::to_string(scores->size()) +
                                     " scores for " + std::to_string(tokens.size()) + " tokens");
        }
    }

    pieces_.reserve(tokens.size());
    scores_.reserve(tokens.size());
    ids_.reserve(tokens.size());
    const std::string visible_space = "\xE2\x96\x81";  // U+2581 in UTF-8
    for (std::size_t id = 0; id < tokens.size(); ++id) {
        const std::string& stored = tokens[id].as_string();
        std::string text;
        std::size_t start = 0;
        while (true) {
            const std::size_t found = stored.find(visible_space, start);
            if (found == std::string::npos) {
                text.append(stored, start, std::string::npos);
                break;
            }
            text.append(stored, start, found - start);
            text.push_back(' ');
            start = found + visible_space.size();
        }
        // A piece with a real space would collide with the converted ones.
        if (stored.find(' ') != std::string::npos) {
            throw std::runtime_error("GGUF tokenizer: token " + std::to_string(id) +
                                     " contains a raw space");
        }
        max_token_length_ = std::max(max_token_length_, text.size());
        ids_.emplace(text, static_cast<int>(id));
        pieces_.push_back(std::move(text));
        scores_.push_back(scores == nullptr ? 0.0f : static_cast<float>((*scores)[id].as_float()));
    }

    const auto token_id = [&](const char* key, int fallback) {
        if (!file.has(key)) {
            return fallback;
        }
        const std::uint64_t id = file.get(key).as_uint();
        if (id >= pieces_.size()) {
            throw std::runtime_error(std::string("GGUF tokenizer: ") + key + " " +
                                     std::to_string(id) + " out of range");
        }
        return static_cast<int>(id);
    };
    bos_id_ = token_id("tokenizer.ggml.bos_token_id", kBos);
    eos_id_ = token_id("tokenizer.ggml.eos_token_id", kEos);
    if (file.has("tokenizer.ggml.add_space_prefix")) {
        add_space_prefix_ = file.get("tokenizer.ggml.add_space_prefix").as_bool();
    }

    for (std::size_t b = 0; b < 256; ++b) {
        byte_values_[b] = static_cast<char>(b);
        const char hex[] = "0123456789ABCDEF";
        const std::string name = std::string("<0x") + hex[b / 16] + hex[b % 16] + ">";
        const int id = lookup(name);
        if (id == -1) {
            throw std::runtime_error("GGUF tokenizer: no byte token " + name);
        }
        byte_ids_[b] = id;
    }
    stop_ids_ = {eos_id_};
}

const std::string& Tokenizer::piece(int id) const {
    if (id < 0 || static_cast<std::size_t>(id) >= pieces_.size()) {
        throw std::out_of_range("Tokenizer: token id " + std::to_string(id) + " out of range");
    }
    return pieces_[static_cast<std::size_t>(id)];
}

int Tokenizer::lookup(const std::string& text) const {
    const auto it = ids_.find(text);
    return it == ids_.end() ? -1 : it->second;
}

std::vector<int> Tokenizer::encode(std::string_view text, bool bos, bool eos) const {
    // run.c treats the text as a C string, so it ends at the first NUL byte.
    const std::size_t nul = text.find('\0');
    if (nul != std::string_view::npos) {
        text = text.substr(0, nul);
    }

    std::vector<int> tokens;
    if (bos) {
        tokens.push_back(bos_id_);
    }

    // SentencePiece's add_dummy_prefix: a leading " " token for non-empty text.
    if (!text.empty() && add_space_prefix_) {
        const int space = lookup(" ");
        if (space == -1) {
            throw std::runtime_error("Tokenizer::encode: vocabulary has no \" \" piece");
        }
        tokens.push_back(space);
    }

    // One token per UTF-8 code point: collect a leading byte and up to three
    // continuation bytes (4 bytes at most, as in run.c), then look the whole
    // code point up. If it is not in the vocabulary, fall back to one token
    // per byte (byte_ids_).
    std::string code_point;
    for (std::size_t i = 0; i < text.size(); ++i) {
        const auto c = static_cast<unsigned char>(text[i]);
        if (!is_continuation_byte(c)) {
            code_point.clear();
        }
        code_point.push_back(static_cast<char>(c));

        const bool next_continues =
            i + 1 < text.size() && is_continuation_byte(static_cast<unsigned char>(text[i + 1]));
        if (next_continues && code_point.size() < 4) {
            continue;
        }

        const int id = lookup(code_point);
        if (id != -1) {
            tokens.push_back(id);
        } else {
            for (char byte : code_point) {
                tokens.push_back(byte_ids_[static_cast<unsigned char>(byte)]);
            }
        }
        code_point.clear();
    }

    // Merge pass: each round merges the adjacent pair whose concatenation is
    // in the vocabulary with the highest score. Strictly greater, so on a tie
    // the leftmost pair wins, like run.c.
    while (true) {
        float best_score = -1e10f;
        int best_id = -1;
        std::size_t best_index = 0;
        for (std::size_t i = 0; i + 1 < tokens.size(); ++i) {
            const std::string merged = pieces_[static_cast<std::size_t>(tokens[i])] +
                                       pieces_[static_cast<std::size_t>(tokens[i + 1])];
            const int id = lookup(merged);
            if (id != -1 && scores_[static_cast<std::size_t>(id)] > best_score) {
                best_score = scores_[static_cast<std::size_t>(id)];
                best_id = id;
                best_index = i;
            }
        }
        if (best_id == -1) {
            break;
        }
        tokens[best_index] = best_id;
        tokens.erase(tokens.begin() + static_cast<std::ptrdiff_t>(best_index) + 1);
    }

    if (eos) {
        tokens.push_back(eos_id_);
    }
    return tokens;
}

std::string_view Tokenizer::decode(int prev_token, int token) const {
    std::string_view text = piece(token);
    // After BOS, SentencePiece drops the leading space of the first piece.
    if (prev_token == bos_id_ && !text.empty() && text[0] == ' ') {
        text.remove_prefix(1);
    }
    // Byte tokens look like "<0x0A>": return the raw byte instead.
    if (text.size() == 6 && text.substr(0, 3) == "<0x" && text[5] == '>') {
        const int high = hex_value(text[3]);
        const int low = hex_value(text[4]);
        if (high >= 0 && low >= 0) {
            return std::string_view(&byte_values_[static_cast<std::size_t>(high * 16 + low)], 1);
        }
    }
    return text;
}

bool Tokenizer::is_printable(std::string_view piece) {
    if (piece.empty()) {
        return false;
    }
    if (piece.size() == 1) {
        const auto byte = static_cast<unsigned char>(piece[0]);
        return std::isprint(byte) != 0 || std::isspace(byte) != 0;
    }
    return true;
}

}  // namespace kestrel

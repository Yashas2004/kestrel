#pragma once

// Reads the golden files in tests/data/ (formats described in their headers).

#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace kestrel::test {

inline std::string source_path(const std::string& relative) {
    return std::string(KESTREL_SOURCE_DIR) + "/" + relative;
}

inline const std::string kModelPath = source_path("models/stories15M.bin");
inline const std::string kTokenizerPath = source_path("models/tokenizer.bin");

inline bool model_files_present() {
    return std::filesystem::exists(kModelPath) && std::filesystem::exists(kTokenizerPath);
}

inline const std::string kTinyLlamaPath = source_path("models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf");
inline const std::string kTinyLlamaQ4_0Path =
    source_path("models/tinyllama-1.1b-chat-v1.0.Q4_0.gguf");

struct GoldenCase {
    std::string prompt;
    std::vector<int> prompt_tokens;
    std::vector<int> tokens;  // token at each position, starting with BOS
    // Generated tokens expected to match; all of them when the file has no
    // match_steps line.
    std::size_t match_steps = 0;
};

inline std::vector<int> parse_ids(const std::string& text) {
    std::istringstream in(text);
    std::vector<int> ids;
    int id = 0;
    while (in >> id) {
        ids.push_back(id);
    }
    return ids;
}

inline std::vector<GoldenCase> load_golden(
    const std::string& relative_path = "tests/data/stories15M_golden.txt") {
    const std::string path = source_path(relative_path);
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("cannot open " + path);
    }
    std::vector<GoldenCase> cases;
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("prompt ", 0) == 0) {
            cases.push_back(GoldenCase{line.substr(7), {}, {}});
        } else if (line.rfind("prompt_tokens ", 0) == 0) {
            cases.back().prompt_tokens = parse_ids(line.substr(14));
        } else if (line.rfind("tokens ", 0) == 0) {
            cases.back().tokens = parse_ids(line.substr(7));
        } else if (line.rfind("match_steps ", 0) == 0) {
            cases.back().match_steps = std::stoul(line.substr(12));
        }
    }
    return cases;
}

// A sampled-generation case (tests/data/stories15M_sampled_golden.txt).
struct SampledCase {
    std::string prompt;
    float temperature = 0.0f;
    float top_p = 0.0f;
    unsigned long long seed = 0;
    std::size_t steps = 0;
    std::vector<int> prompt_tokens;
    std::vector<int> tokens;  // token at each position, starting with BOS
};

inline std::vector<SampledCase> load_sampled_golden(const std::string& relative_path) {
    const std::string path = source_path(relative_path);
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("cannot open " + path);
    }
    std::vector<SampledCase> cases;
    std::string line;
    while (std::getline(in, line)) {
        if (line == "prompt" || line.rfind("prompt ", 0) == 0) {
            cases.push_back(SampledCase{});
            cases.back().prompt = line.size() > 7 ? line.substr(7) : "";
        } else if (line.rfind("settings ", 0) == 0) {
            std::istringstream fields(line.substr(9));
            SampledCase& c = cases.back();
            fields >> c.temperature >> c.top_p >> c.seed >> c.steps;
        } else if (line.rfind("prompt_tokens ", 0) == 0) {
            cases.back().prompt_tokens = parse_ids(line.substr(14));
        } else if (line.rfind("tokens ", 0) == 0) {
            cases.back().tokens = parse_ids(line.substr(7));
        }
    }
    return cases;
}

struct TokenizationCase {
    std::string text;
    std::vector<int> ids;
};

// Backslash escapes: \n is a newline, \\ is a backslash.
inline std::string unescape(const std::string& text) {
    std::string out;
    for (std::size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '\\' && i + 1 < text.size()) {
            ++i;
            out.push_back(text[i] == 'n' ? '\n' : text[i]);
        } else {
            out.push_back(text[i]);
        }
    }
    return out;
}

inline std::vector<TokenizationCase> load_tokenizations(const std::string& relative_path) {
    const std::string path = source_path(relative_path);
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("cannot open " + path);
    }
    std::vector<TokenizationCase> cases;
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("text ", 0) == 0) {
            cases.push_back(TokenizationCase{unescape(line.substr(5)), {}});
        } else if (line.rfind("ids ", 0) == 0) {
            cases.back().ids = parse_ids(line.substr(4));
        }
    }
    return cases;
}

}  // namespace kestrel::test

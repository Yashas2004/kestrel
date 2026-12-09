#pragma once

// Reads tests/data/stories15M_golden.txt (format described in its header).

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

struct GoldenCase {
    std::string prompt;
    std::vector<int> prompt_tokens;
    std::vector<int> tokens;  // token at each position, starting with BOS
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

inline std::vector<GoldenCase> load_golden() {
    const std::string path = source_path("tests/data/stories15M_golden.txt");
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
        }
    }
    return cases;
}

}  // namespace kestrel::test

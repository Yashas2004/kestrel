// Prints a GGUF file's header, metadata and tensor table.
//
//   gguf_dump FILE.gguf [--all]
//
// Arrays are summarized (type, length, first few elements) unless --all.
#include <algorithm>
#include <cstdio>
#include <exception>
#include <string>
#include <string_view>

#include "kestrel/gguf.hpp"

namespace {

std::string value_to_string(const kestrel::GgufValue& v, bool all);

std::string scalar_to_string(const kestrel::GgufValue& v) {
    using kestrel::GgufType;
    switch (v.type) {
        case GgufType::String: {
            std::string text = "\"";
            for (char c : v.as_string()) {
                if (c == '\n') {
                    text += "\\n";
                } else if (c == '"') {
                    text += "\\\"";
                } else {
                    text += c;
                }
            }
            return text + "\"";
        }
        case GgufType::Bool:
            return v.as_bool() ? "true" : "false";
        case GgufType::Float32:
        case GgufType::Float64: {
            char buffer[64];
            std::snprintf(buffer, sizeof(buffer), "%g", v.as_float());
            return buffer;
        }
        case GgufType::Int8:
        case GgufType::Int16:
        case GgufType::Int32:
        case GgufType::Int64:
            return std::to_string(v.as_int());
        default:
            return std::to_string(v.as_uint());
    }
}

std::string value_to_string(const kestrel::GgufValue& v, bool all) {
    if (v.type != kestrel::GgufType::Array) {
        return scalar_to_string(v);
    }
    const auto& elements = v.as_array();
    const std::size_t shown = all ? elements.size() : std::min<std::size_t>(elements.size(), 5);
    std::string text = std::string("[") + kestrel::gguf_type_name(v.element_type) + " x " +
                       std::to_string(elements.size()) + "] ";
    for (std::size_t i = 0; i < shown; ++i) {
        text += (i > 0 ? ", " : "") + value_to_string(elements[i], all);
    }
    if (shown < elements.size()) {
        text += ", ...";
    }
    return text;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: gguf_dump FILE.gguf [--all]\n");
        return 2;
    }
    const bool all = argc > 2 && std::string_view(argv[2]) == "--all";
    try {
        const kestrel::GgufFile file(argv[1]);
        std::printf("GGUF v%u, %zu bytes, alignment %zu, data at offset %zu\n", file.version(),
                    file.file_size(), file.alignment(), file.data_offset());

        std::printf("\n%zu metadata entries:\n", file.metadata().size());
        for (const auto& [key, value] : file.metadata()) {
            std::printf("  %-45s %-4s %s\n", key.c_str(), kestrel::gguf_type_name(value.type),
                        value_to_string(value, all).c_str());
        }

        std::printf("\n%zu tensors:\n", file.tensors().size());
        std::printf("  %-32s %-6s %-24s %14s %14s\n", "name", "type", "dims (ggml order)", "offset",
                    "bytes");
        std::size_t total = 0;
        for (const auto& t : file.tensors()) {
            std::string dims;
            for (std::size_t i = 0; i < t.dims.size(); ++i) {
                dims += (i > 0 ? " x " : "") + std::to_string(t.dims[i]);
            }
            std::printf("  %-32s %-6s %-24s %14llu %14zu\n", t.name.c_str(),
                        kestrel::ggml_type_name(t.type), dims.c_str(),
                        static_cast<unsigned long long>(t.offset), t.bytes);
            total += t.bytes;
        }
        std::printf("  total tensor bytes: %zu\n", total);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}

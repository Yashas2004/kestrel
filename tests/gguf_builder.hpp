#pragma once

// Writes GGUF files byte by byte, so tests control every field.

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "kestrel/gguf.hpp"

namespace kestrel::test {

// Builds GGUF files byte by byte, so tests control every field.
class GgufBuilder {
   public:
    // --- raw little-endian writers (into the metadata/tensor-info area) ---
    template <typename T>
    static void put(std::string& out, T value) {
        char bytes[sizeof(T)];
        std::memcpy(bytes, &value, sizeof(T));
        out.append(bytes, sizeof(T));
    }
    static void put_string(std::string& out, const std::string& s) {
        put<std::uint64_t>(out, s.size());
        out += s;
    }

    // --- metadata ---
    // `payload` is the already-encoded value (without the type tag).
    GgufBuilder& kv(const std::string& key, GgufType type, const std::string& payload) {
        put_string(kvs_, key);
        put<std::uint32_t>(kvs_, static_cast<std::uint32_t>(type));
        kvs_ += payload;
        ++kv_count_;
        return *this;
    }
    template <typename T>
    GgufBuilder& scalar(const std::string& key, GgufType type, T value) {
        std::string payload;
        put<T>(payload, value);
        return kv(key, type, payload);
    }
    GgufBuilder& str(const std::string& key, const std::string& value) {
        std::string payload;
        put_string(payload, value);
        return kv(key, GgufType::String, payload);
    }

    // --- tensors ---
    // Adds a tensor whose data is `data` (already in the on-disk encoding).
    // Its offset is the next multiple of `alignment` in the data section,
    // unless `offset_override` is set.
    GgufBuilder& tensor(const std::string& name, GgmlType type, std::vector<std::uint64_t> dims,
                        const std::string& data, std::int64_t offset_override = -1) {
        const std::uint64_t offset =
            offset_override >= 0 ? static_cast<std::uint64_t>(offset_override)
                                 : (data_.size() + alignment_ - 1) / alignment_ * alignment_;
        put_string(infos_, name);
        put<std::uint32_t>(infos_, static_cast<std::uint32_t>(dims.size()));
        for (std::uint64_t d : dims) {
            put<std::uint64_t>(infos_, d);
        }
        put<std::uint32_t>(infos_, static_cast<std::uint32_t>(type));
        put<std::uint64_t>(infos_, offset);
        if (offset_override < 0) {
            data_.resize(offset, '\0');
            data_ += data;
        }
        ++tensor_count_;
        return *this;
    }

    // Alignment used to place tensor data and the data section. Setting it
    // does not write general.alignment; add that key separately.
    GgufBuilder& alignment(std::size_t a) {
        alignment_ = a;
        return *this;
    }
    GgufBuilder& version(std::uint32_t v) {
        version_ = v;
        return *this;
    }

    std::string bytes() const {
        std::string out = "GGUF";
        put<std::uint32_t>(out, version_);
        put<std::uint64_t>(out, tensor_count_);
        put<std::uint64_t>(out, kv_count_);
        out += kvs_;
        out += infos_;
        if (!data_.empty() || tensor_count_ > 0) {
            out.resize((out.size() + alignment_ - 1) / alignment_ * alignment_, '\0');
            out += data_;
        }
        return out;
    }

    // Byte length of everything before the data section (header end).
    std::size_t header_size() const { return 4 + 4 + 8 + 8 + kvs_.size() + infos_.size(); }

   private:
    std::uint32_t version_ = 3;
    std::uint64_t kv_count_ = 0;
    std::uint64_t tensor_count_ = 0;
    std::size_t alignment_ = 32;
    std::string kvs_;
    std::string infos_;
    std::string data_;
};

inline std::string write_file(const std::string& name, const std::string& bytes) {
    const std::string path = testing::TempDir() + name;
    std::ofstream out(path, std::ios::binary);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    return path;
}

}  // namespace kestrel::test

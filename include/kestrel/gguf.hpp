#pragma once

// Reader for GGUF v3 files (the llama.cpp / ggml model format).
//
// The file is memory-mapped. Metadata is parsed into GgufValue objects;
// tensor data is not copied: each tensor points into the mapping.
//
// Layout (all little-endian):
//   magic "GGUF", uint32 version (3), uint64 tensor_count, uint64 kv_count,
//   kv_count x { string key, uint32 value_type, value },
//   tensor_count x { string name, uint32 n_dims, uint64 dims[n_dims],
//                    uint32 ggml_type, uint64 offset },
//   padding to `general.alignment` (default 32), then the tensor data.
// A string is a uint64 byte length followed by the bytes (no terminator).
// Tensor offsets are relative to the start of the data section.

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "kestrel/model.hpp"  // MappedFile

namespace kestrel {

// GGUF metadata value types (gguf_type in llama.cpp).
enum class GgufType : std::uint32_t {
    UInt8 = 0,
    Int8 = 1,
    UInt16 = 2,
    Int16 = 3,
    UInt32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    UInt64 = 10,
    Int64 = 11,
    Float64 = 12,
};

const char* gguf_type_name(GgufType type);

// One metadata value. Arrays hold their elements as GgufValues of
// `element_type` (arrays may nest).
struct GgufValue {
    GgufType type = GgufType::UInt8;
    GgufType element_type = GgufType::UInt8;  // for arrays only
    std::variant<std::uint64_t, std::int64_t, double, bool, std::string, std::vector<GgufValue>>
        value;

    // Any integer type, converted. Throws std::runtime_error if this value is
    // not an integer or does not fit.
    std::uint64_t as_uint() const;
    std::int64_t as_int() const;
    // Float32/Float64 (or an integer), as double.
    double as_float() const;
    bool as_bool() const;
    const std::string& as_string() const;
    const std::vector<GgufValue>& as_array() const;
};

// ggml tensor element types. Only F32, F16, Q8_0, Q4_0 and Q6_K can be read through
// GgufTensor; the others are known so files containing them can still be
// listed and bounds-checked.
enum class GgmlType : std::uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1_M = 29,
    BF16 = 30,
    TQ1_0 = 34,
    TQ2_0 = 35,
    MXFP4 = 39,
    NVFP4 = 40,
    Q1_0 = 41,
    Q2_0 = 42,
    F8_E4M3 = 43,
};

const char* ggml_type_name(GgmlType type);

struct GgufTensor {
    std::string name;
    GgmlType type = GgmlType::F32;
    // ggml order: dims[0] is the innermost (contiguous) dimension. A weight
    // matrix with `rows` rows of `cols` values has dims {cols, rows}.
    std::vector<std::uint64_t> dims;
    std::uint64_t offset = 0;    // from the start of the data section
    std::size_t bytes = 0;       // size of the data
    const void* data = nullptr;  // into the mapping
    std::uint64_t elements() const;
};

class GgufFile {
   public:
    // Maps and parses `path`. Throws std::runtime_error for anything
    // malformed: wrong magic or version, truncated data, offsets or sizes
    // outside the file, unknown types, misaligned tensors.
    explicit GgufFile(const std::string& path);

    std::uint32_t version() const { return version_; }
    std::size_t alignment() const { return alignment_; }
    std::size_t data_offset() const { return data_offset_; }  // file offset of the data section
    std::size_t file_size() const { return file_.size(); }

    // Metadata, keyed by name (sorted).
    const std::map<std::string, GgufValue>& metadata() const { return metadata_; }
    bool has(const std::string& key) const { return metadata_.count(key) != 0; }
    // Throws std::runtime_error naming the key if it is missing.
    const GgufValue& get(const std::string& key) const;

    // Tensors in file order.
    const std::vector<GgufTensor>& tensors() const { return tensors_; }
    bool has_tensor(const std::string& name) const;
    // Throws std::runtime_error if missing, or if its type is not one kestrel
    // can compute with (F32, F16, Q8_0, Q4_0, Q6_K).
    const GgufTensor& tensor(const std::string& name) const;

   private:
    MappedFile file_;
    std::uint32_t version_ = 0;
    std::size_t alignment_ = 32;
    std::size_t data_offset_ = 0;
    std::map<std::string, GgufValue> metadata_;
    std::vector<GgufTensor> tensors_;
    std::map<std::string, std::size_t> tensor_index_;
};

}  // namespace kestrel

#include "kestrel/gguf.hpp"

#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace kestrel {

namespace {

constexpr std::uint32_t kMagic = 0x46554747;  // "GGUF" read as a little-endian uint32
constexpr std::uint32_t kSupportedVersion = 3;
constexpr std::size_t kDefaultAlignment = 32;
constexpr int kMaxArrayDepth = 8;
constexpr std::uint32_t kMaxDims = 4;  // GGML_MAX_DIMS

std::runtime_error format_error(const std::string& what) {
    return std::runtime_error("GGUF: " + what);
}

// Reads little-endian values from the mapped file, checking every read
// against the end of the file.
class Reader {
   public:
    Reader(const unsigned char* data, std::size_t size) : data_(data), size_(size) {}

    std::size_t position() const { return pos_; }
    std::size_t remaining() const { return size_ - pos_; }

    template <typename T>
    T read(const char* what) {
        require(sizeof(T), what);
        T value;
        std::memcpy(&value, data_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return value;
    }

    std::string read_string(const char* what) {
        const auto length = read<std::uint64_t>(what);
        require(length, what);
        std::string text(reinterpret_cast<const char*>(data_ + pos_),
                         static_cast<std::size_t>(length));
        pos_ += static_cast<std::size_t>(length);
        return text;
    }

   private:
    void require(std::uint64_t bytes, const char* what) const {
        if (bytes > remaining()) {
            throw format_error(std::string("file truncated while reading ") + what + " at byte " +
                               std::to_string(pos_));
        }
    }

    const unsigned char* data_;
    std::size_t size_;
    std::size_t pos_ = 0;
};

GgufType checked_gguf_type(std::uint32_t raw) {
    if (raw > static_cast<std::uint32_t>(GgufType::Float64)) {
        throw format_error("unknown metadata value type " + std::to_string(raw));
    }
    return static_cast<GgufType>(raw);
}

GgufValue read_value(Reader& in, GgufType type, int depth);

GgufValue read_array(Reader& in, int depth) {
    if (depth >= kMaxArrayDepth) {
        throw format_error("arrays nested more than " + std::to_string(kMaxArrayDepth) + " deep");
    }
    GgufValue result;
    result.type = GgufType::Array;
    result.element_type = checked_gguf_type(in.read<std::uint32_t>("array element type"));
    const auto count = in.read<std::uint64_t>("array length");
    // Every element takes at least one byte, so a count larger than the rest
    // of the file is corrupt; checking first avoids a huge allocation.
    if (count > in.remaining()) {
        throw format_error("array length " + std::to_string(count) +
                           " is larger than the rest of the file");
    }
    std::vector<GgufValue> elements;
    elements.reserve(static_cast<std::size_t>(count));
    for (std::uint64_t i = 0; i < count; ++i) {
        elements.push_back(read_value(in, result.element_type, depth + 1));
    }
    result.value = std::move(elements);
    return result;
}

GgufValue read_value(Reader& in, GgufType type, int depth) {
    GgufValue v;
    v.type = type;
    switch (type) {
        case GgufType::UInt8:
            v.value = std::uint64_t{in.read<std::uint8_t>("uint8")};
            break;
        case GgufType::Int8:
            v.value = std::int64_t{in.read<std::int8_t>("int8")};
            break;
        case GgufType::UInt16:
            v.value = std::uint64_t{in.read<std::uint16_t>("uint16")};
            break;
        case GgufType::Int16:
            v.value = std::int64_t{in.read<std::int16_t>("int16")};
            break;
        case GgufType::UInt32:
            v.value = std::uint64_t{in.read<std::uint32_t>("uint32")};
            break;
        case GgufType::Int32:
            v.value = std::int64_t{in.read<std::int32_t>("int32")};
            break;
        case GgufType::UInt64:
            v.value = in.read<std::uint64_t>("uint64");
            break;
        case GgufType::Int64:
            v.value = in.read<std::int64_t>("int64");
            break;
        case GgufType::Float32:
            v.value = double{in.read<float>("float32")};
            break;
        case GgufType::Float64:
            v.value = in.read<double>("float64");
            break;
        case GgufType::Bool: {
            const auto byte = in.read<std::uint8_t>("bool");
            if (byte > 1) {
                throw format_error("bool value " + std::to_string(byte) + " is not 0 or 1");
            }
            v.value = byte == 1;
            break;
        }
        case GgufType::String:
            v.value = in.read_string("string");
            break;
        case GgufType::Array:
            return read_array(in, depth);
    }
    return v;
}

struct TypeTraits {
    const char* name;
    std::size_t block_size;  // elements per block
    std::size_t type_size;   // bytes per block
};

// Sizes as in ggml's type_traits table (ggml/src/ggml.c); checked against
// sizeof(block_*) from ggml-common.h at llama.cpp commit 279ba5e.
const TypeTraits* ggml_traits(GgmlType type) {
    switch (type) {
        case GgmlType::F32: {
            static const TypeTraits t{"F32", 1, 4};
            return &t;
        }
        case GgmlType::F16: {
            static const TypeTraits t{"F16", 1, 2};
            return &t;
        }
        case GgmlType::Q4_0: {
            static const TypeTraits t{"Q4_0", 32, 18};
            return &t;
        }
        case GgmlType::Q4_1: {
            static const TypeTraits t{"Q4_1", 32, 20};
            return &t;
        }
        case GgmlType::Q5_0: {
            static const TypeTraits t{"Q5_0", 32, 22};
            return &t;
        }
        case GgmlType::Q5_1: {
            static const TypeTraits t{"Q5_1", 32, 24};
            return &t;
        }
        case GgmlType::Q8_0: {
            static const TypeTraits t{"Q8_0", 32, 34};
            return &t;
        }
        case GgmlType::Q8_1: {
            static const TypeTraits t{"Q8_1", 32, 36};
            return &t;
        }
        case GgmlType::Q2_K: {
            static const TypeTraits t{"Q2_K", 256, 84};
            return &t;
        }
        case GgmlType::Q3_K: {
            static const TypeTraits t{"Q3_K", 256, 110};
            return &t;
        }
        case GgmlType::Q4_K: {
            static const TypeTraits t{"Q4_K", 256, 144};
            return &t;
        }
        case GgmlType::Q5_K: {
            static const TypeTraits t{"Q5_K", 256, 176};
            return &t;
        }
        case GgmlType::Q6_K: {
            static const TypeTraits t{"Q6_K", 256, 210};
            return &t;
        }
        case GgmlType::Q8_K: {
            static const TypeTraits t{"Q8_K", 256, 292};
            return &t;
        }
        case GgmlType::IQ2_XXS: {
            static const TypeTraits t{"IQ2_XXS", 256, 66};
            return &t;
        }
        case GgmlType::IQ2_XS: {
            static const TypeTraits t{"IQ2_XS", 256, 74};
            return &t;
        }
        case GgmlType::IQ3_XXS: {
            static const TypeTraits t{"IQ3_XXS", 256, 98};
            return &t;
        }
        case GgmlType::IQ1_S: {
            static const TypeTraits t{"IQ1_S", 256, 50};
            return &t;
        }
        case GgmlType::IQ4_NL: {
            static const TypeTraits t{"IQ4_NL", 32, 18};
            return &t;
        }
        case GgmlType::IQ3_S: {
            static const TypeTraits t{"IQ3_S", 256, 110};
            return &t;
        }
        case GgmlType::IQ2_S: {
            static const TypeTraits t{"IQ2_S", 256, 82};
            return &t;
        }
        case GgmlType::IQ4_XS: {
            static const TypeTraits t{"IQ4_XS", 256, 136};
            return &t;
        }
        case GgmlType::I8: {
            static const TypeTraits t{"I8", 1, 1};
            return &t;
        }
        case GgmlType::I16: {
            static const TypeTraits t{"I16", 1, 2};
            return &t;
        }
        case GgmlType::I32: {
            static const TypeTraits t{"I32", 1, 4};
            return &t;
        }
        case GgmlType::I64: {
            static const TypeTraits t{"I64", 1, 8};
            return &t;
        }
        case GgmlType::F64: {
            static const TypeTraits t{"F64", 1, 8};
            return &t;
        }
        case GgmlType::IQ1_M: {
            static const TypeTraits t{"IQ1_M", 256, 56};
            return &t;
        }
        case GgmlType::BF16: {
            static const TypeTraits t{"BF16", 1, 2};
            return &t;
        }
        case GgmlType::TQ1_0: {
            static const TypeTraits t{"TQ1_0", 256, 54};
            return &t;
        }
        case GgmlType::TQ2_0: {
            static const TypeTraits t{"TQ2_0", 256, 66};
            return &t;
        }
        case GgmlType::MXFP4: {
            static const TypeTraits t{"MXFP4", 32, 17};
            return &t;
        }
        case GgmlType::NVFP4: {
            static const TypeTraits t{"NVFP4", 64, 36};
            return &t;
        }
        case GgmlType::Q1_0: {
            static const TypeTraits t{"Q1_0", 128, 18};
            return &t;
        }
        case GgmlType::Q2_0: {
            static const TypeTraits t{"Q2_0", 64, 18};
            return &t;
        }
        case GgmlType::F8_E4M3: {
            static const TypeTraits t{"F8_E4M3", 1, 1};
            return &t;
        }
    }
    return nullptr;
}

bool is_supported(GgmlType type) {
    return type == GgmlType::F32 || type == GgmlType::F16 || type == GgmlType::Q8_0 ||
           type == GgmlType::Q4_0 || type == GgmlType::Q6_K;
}

std::uint64_t checked_mul(std::uint64_t a, std::uint64_t b, const std::string& what) {
    std::uint64_t result = 0;
    if (__builtin_mul_overflow(a, b, &result)) {
        throw format_error(what + ": size overflows");
    }
    return result;
}

std::uint64_t checked_add(std::uint64_t a, std::uint64_t b, const std::string& what) {
    std::uint64_t result = 0;
    if (__builtin_add_overflow(a, b, &result)) {
        throw format_error(what + ": size overflows");
    }
    return result;
}

std::string dims_to_string(const std::vector<std::uint64_t>& dims) {
    std::string text = "[";
    for (std::size_t i = 0; i < dims.size(); ++i) {
        if (i > 0) {
            text += ", ";
        }
        text += std::to_string(dims[i]);
    }
    return text + "]";
}

}  // namespace

const char* gguf_type_name(GgufType type) {
    switch (type) {
        case GgufType::UInt8:
            return "u8";
        case GgufType::Int8:
            return "i8";
        case GgufType::UInt16:
            return "u16";
        case GgufType::Int16:
            return "i16";
        case GgufType::UInt32:
            return "u32";
        case GgufType::Int32:
            return "i32";
        case GgufType::Float32:
            return "f32";
        case GgufType::Bool:
            return "bool";
        case GgufType::String:
            return "str";
        case GgufType::Array:
            return "arr";
        case GgufType::UInt64:
            return "u64";
        case GgufType::Int64:
            return "i64";
        case GgufType::Float64:
            return "f64";
    }
    return "?";
}

const char* ggml_type_name(GgmlType type) {
    const TypeTraits* traits = ggml_traits(type);
    return traits != nullptr ? traits->name : "unknown";
}

// --- GgufValue accessors -------------------------------------------------------

std::uint64_t GgufValue::as_uint() const {
    if (const auto* u = std::get_if<std::uint64_t>(&value)) {
        return *u;
    }
    if (const auto* i = std::get_if<std::int64_t>(&value)) {
        if (*i < 0) {
            throw format_error("expected a non-negative integer, got " + std::to_string(*i));
        }
        return static_cast<std::uint64_t>(*i);
    }
    throw format_error(std::string("expected an integer, got ") + gguf_type_name(type));
}

std::int64_t GgufValue::as_int() const {
    if (const auto* i = std::get_if<std::int64_t>(&value)) {
        return *i;
    }
    if (const auto* u = std::get_if<std::uint64_t>(&value)) {
        if (*u > static_cast<std::uint64_t>(INT64_MAX)) {
            throw format_error("integer " + std::to_string(*u) + " does not fit in int64");
        }
        return static_cast<std::int64_t>(*u);
    }
    throw format_error(std::string("expected an integer, got ") + gguf_type_name(type));
}

double GgufValue::as_float() const {
    if (const auto* d = std::get_if<double>(&value)) {
        return *d;
    }
    if (const auto* u = std::get_if<std::uint64_t>(&value)) {
        return static_cast<double>(*u);
    }
    if (const auto* i = std::get_if<std::int64_t>(&value)) {
        return static_cast<double>(*i);
    }
    throw format_error(std::string("expected a number, got ") + gguf_type_name(type));
}

bool GgufValue::as_bool() const {
    if (const auto* b = std::get_if<bool>(&value)) {
        return *b;
    }
    throw format_error(std::string("expected a bool, got ") + gguf_type_name(type));
}

const std::string& GgufValue::as_string() const {
    if (const auto* s = std::get_if<std::string>(&value)) {
        return *s;
    }
    throw format_error(std::string("expected a string, got ") + gguf_type_name(type));
}

const std::vector<GgufValue>& GgufValue::as_array() const {
    if (const auto* a = std::get_if<std::vector<GgufValue>>(&value)) {
        return *a;
    }
    throw format_error(std::string("expected an array, got ") + gguf_type_name(type));
}

std::uint64_t GgufTensor::elements() const {
    std::uint64_t n = 1;
    for (std::uint64_t d : dims) {
        n *= d;
    }
    return n;
}

// --- GgufFile ------------------------------------------------------------------

GgufFile::GgufFile(const std::string& path) : file_(path) {
    Reader in(file_.data(), file_.size());

    if (in.read<std::uint32_t>("magic") != kMagic) {
        throw format_error("'" + path + "' is not a GGUF file (bad magic)");
    }
    version_ = in.read<std::uint32_t>("version");
    if (version_ != kSupportedVersion) {
        throw format_error("'" + path + "' is GGUF version " + std::to_string(version_) +
                           "; only version 3 is supported");
    }
    const auto tensor_count = in.read<std::uint64_t>("tensor count");
    const auto kv_count = in.read<std::uint64_t>("metadata count");

    for (std::uint64_t i = 0; i < kv_count; ++i) {
        std::string key = in.read_string("metadata key");
        const GgufType type = checked_gguf_type(in.read<std::uint32_t>("metadata type"));
        GgufValue value = read_value(in, type, 0);
        if (!metadata_.emplace(key, std::move(value)).second) {
            throw format_error("duplicate metadata key '" + key + "'");
        }
    }

    if (const auto it = metadata_.find("general.alignment"); it != metadata_.end()) {
        if (it->second.type != GgufType::UInt32) {
            throw format_error("general.alignment must be a u32");
        }
        const std::uint64_t a = it->second.as_uint();
        if (a == 0 || (a & (a - 1)) != 0) {
            throw format_error("general.alignment " + std::to_string(a) + " is not a power of two");
        }
        alignment_ = static_cast<std::size_t>(a);
    } else {
        alignment_ = kDefaultAlignment;
    }

    // Every tensor info is at least 8 + 4 + 4 + 8 bytes.
    if (tensor_count > in.remaining() / 24) {
        throw format_error("tensor count " + std::to_string(tensor_count) +
                           " does not fit in the file");
    }
    tensors_.reserve(static_cast<std::size_t>(tensor_count));
    for (std::uint64_t i = 0; i < tensor_count; ++i) {
        GgufTensor t;
        t.name = in.read_string("tensor name");
        const auto n_dims = in.read<std::uint32_t>("tensor n_dims");
        if (n_dims == 0 || n_dims > kMaxDims) {
            throw format_error("tensor '" + t.name + "' has " + std::to_string(n_dims) +
                               " dimensions (1 to 4 allowed)");
        }
        for (std::uint32_t d = 0; d < n_dims; ++d) {
            t.dims.push_back(in.read<std::uint64_t>("tensor dims"));
        }
        const auto raw_type = in.read<std::uint32_t>("tensor type");
        t.type = static_cast<GgmlType>(raw_type);
        const TypeTraits* traits = ggml_traits(t.type);
        if (traits == nullptr) {
            throw format_error("tensor '" + t.name + "' has unknown ggml type " +
                               std::to_string(raw_type));
        }
        t.offset = in.read<std::uint64_t>("tensor offset");

        // Size: rows of dims[0] elements, each row a whole number of blocks.
        if (t.dims[0] % traits->block_size != 0) {
            throw format_error("tensor '" + t.name + "' " + dims_to_string(t.dims) +
                               ": first dimension is not a multiple of the " + traits->name +
                               " block size " + std::to_string(traits->block_size));
        }
        std::uint64_t elements = 1;
        for (std::uint64_t d : t.dims) {
            elements = checked_mul(elements, d, "tensor '" + t.name + "'");
        }
        const std::uint64_t bytes = checked_mul(elements / traits->block_size, traits->type_size,
                                                "tensor '" + t.name + "'");
        t.bytes = static_cast<std::size_t>(bytes);

        if (t.offset % alignment_ != 0) {
            throw format_error("tensor '" + t.name + "' offset " + std::to_string(t.offset) +
                               " is not a multiple of the alignment " + std::to_string(alignment_));
        }
        if (!tensor_index_.emplace(t.name, tensors_.size()).second) {
            throw format_error("duplicate tensor '" + t.name + "'");
        }
        tensors_.push_back(std::move(t));
    }

    // The data section starts at the next multiple of the alignment.
    const std::size_t header_end = in.position();
    // A file without tensor data may end before this padding (llama.cpp
    // accepts that too), so only the tensors themselves are checked below.
    data_offset_ = (header_end + alignment_ - 1) / alignment_ * alignment_;

    for (GgufTensor& t : tensors_) {
        const std::uint64_t start = checked_add(data_offset_, t.offset, "tensor '" + t.name + "'");
        const std::uint64_t end = checked_add(start, t.bytes, "tensor '" + t.name + "'");
        if (end > file_.size()) {
            throw format_error("tensor '" + t.name + "' (" + std::to_string(t.bytes) +
                               " bytes at data offset " + std::to_string(t.offset) +
                               ") runs past the end of the file");
        }
        // A zero-size tensor gets no pointer: its start may be the end of the file.
        t.data = t.bytes > 0 ? file_.data() + start : nullptr;
    }
}

const GgufValue& GgufFile::get(const std::string& key) const {
    const auto it = metadata_.find(key);
    if (it == metadata_.end()) {
        throw format_error("missing metadata key '" + key + "'");
    }
    return it->second;
}

bool GgufFile::has_tensor(const std::string& name) const { return tensor_index_.count(name) != 0; }

const GgufTensor& GgufFile::tensor(const std::string& name) const {
    const auto it = tensor_index_.find(name);
    if (it == tensor_index_.end()) {
        throw format_error("missing tensor '" + name + "'");
    }
    const GgufTensor& t = tensors_[it->second];
    if (!is_supported(t.type)) {
        throw format_error("tensor '" + name + "' has type " + ggml_type_name(t.type) +
                           "; kestrel supports only F32, F16, Q8_0, Q4_0 and Q6_K");
    }
    return t;
}

}  // namespace kestrel

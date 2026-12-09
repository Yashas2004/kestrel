#include "kestrel/gguf.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using kestrel::GgmlType;
using kestrel::GgufFile;
using kestrel::GgufType;

namespace {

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

std::string write_file(const std::string& name, const std::string& bytes) {
    const std::string path = testing::TempDir() + name;
    std::ofstream out(path, std::ios::binary);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    return path;
}

std::string floats(const std::vector<float>& values) {
    std::string out;
    for (float v : values) {
        GgufBuilder::put<float>(out, v);
    }
    return out;
}

// One Q8_0 block: fp16 scale (raw bits) + 32 int8 values.
std::string q8_0_block(std::uint16_t scale_bits, std::int8_t first) {
    std::string out;
    GgufBuilder::put<std::uint16_t>(out, scale_bits);
    for (int i = 0; i < 32; ++i) {
        out.push_back(static_cast<char>(static_cast<std::int8_t>(first + i)));
    }
    return out;
}

}  // namespace

TEST(Gguf, ReadsEveryMetadataType) {
    std::string u32_array;
    GgufBuilder::put<std::uint32_t>(u32_array, static_cast<std::uint32_t>(GgufType::UInt32));
    GgufBuilder::put<std::uint64_t>(u32_array, 3);
    for (std::uint32_t v : {7u, 8u, 9u}) {
        GgufBuilder::put<std::uint32_t>(u32_array, v);
    }
    std::string str_array;
    GgufBuilder::put<std::uint32_t>(str_array, static_cast<std::uint32_t>(GgufType::String));
    GgufBuilder::put<std::uint64_t>(str_array, 2);
    GgufBuilder::put_string(str_array, "▁hello");
    GgufBuilder::put_string(str_array, "");
    // [[1, 2], []] as an array of arrays of int8.
    std::string nested;
    GgufBuilder::put<std::uint32_t>(nested, static_cast<std::uint32_t>(GgufType::Array));
    GgufBuilder::put<std::uint64_t>(nested, 2);
    GgufBuilder::put<std::uint32_t>(nested, static_cast<std::uint32_t>(GgufType::Int8));
    GgufBuilder::put<std::uint64_t>(nested, 2);
    GgufBuilder::put<std::int8_t>(nested, 1);
    GgufBuilder::put<std::int8_t>(nested, 2);
    GgufBuilder::put<std::uint32_t>(nested, static_cast<std::uint32_t>(GgufType::Int8));
    GgufBuilder::put<std::uint64_t>(nested, 0);

    GgufBuilder b;
    b.scalar<std::uint8_t>("u8", GgufType::UInt8, 255)
        .scalar<std::int8_t>("i8", GgufType::Int8, -128)
        .scalar<std::uint16_t>("u16", GgufType::UInt16, 65535)
        .scalar<std::int16_t>("i16", GgufType::Int16, -32768)
        .scalar<std::uint32_t>("u32", GgufType::UInt32, 4000000000u)
        .scalar<std::int32_t>("i32", GgufType::Int32, -2000000000)
        .scalar<std::uint64_t>("u64", GgufType::UInt64, std::numeric_limits<std::uint64_t>::max())
        .scalar<std::int64_t>("i64", GgufType::Int64, std::numeric_limits<std::int64_t>::min())
        .scalar<float>("f32", GgufType::Float32, 1e-5f)
        .scalar<double>("f64", GgufType::Float64, -2.5)
        .scalar<std::uint8_t>("yes", GgufType::Bool, 1)
        .scalar<std::uint8_t>("no", GgufType::Bool, 0)
        .str("text", "Once upon a time ✨")
        .str("empty", "")
        .kv("u32_array", GgufType::Array, u32_array)
        .kv("str_array", GgufType::Array, str_array)
        .kv("nested", GgufType::Array, nested);
    const GgufFile f(write_file("all_types.gguf", b.bytes()));

    EXPECT_EQ(f.version(), 3u);
    EXPECT_EQ(f.metadata().size(), 17u);
    EXPECT_EQ(f.get("u8").as_uint(), 255u);
    EXPECT_EQ(f.get("i8").as_int(), -128);
    EXPECT_EQ(f.get("u16").as_uint(), 65535u);
    EXPECT_EQ(f.get("i16").as_int(), -32768);
    EXPECT_EQ(f.get("u32").as_uint(), 4000000000u);
    EXPECT_EQ(f.get("i32").as_int(), -2000000000);
    EXPECT_EQ(f.get("u64").as_uint(), std::numeric_limits<std::uint64_t>::max());
    EXPECT_EQ(f.get("i64").as_int(), std::numeric_limits<std::int64_t>::min());
    EXPECT_EQ(f.get("f32").as_float(), static_cast<double>(1e-5f));
    EXPECT_EQ(f.get("f64").as_float(), -2.5);
    EXPECT_TRUE(f.get("yes").as_bool());
    EXPECT_FALSE(f.get("no").as_bool());
    EXPECT_EQ(f.get("text").as_string(), "Once upon a time ✨");
    EXPECT_EQ(f.get("empty").as_string(), "");
    EXPECT_EQ(f.get("u32").type, GgufType::UInt32);

    const auto& arr = f.get("u32_array");
    EXPECT_EQ(arr.element_type, GgufType::UInt32);
    ASSERT_EQ(arr.as_array().size(), 3u);
    EXPECT_EQ(arr.as_array()[2].as_uint(), 9u);
    ASSERT_EQ(f.get("str_array").as_array().size(), 2u);
    EXPECT_EQ(f.get("str_array").as_array()[0].as_string(), "▁hello");
    const auto& outer = f.get("nested").as_array();
    ASSERT_EQ(outer.size(), 2u);
    EXPECT_EQ(outer[0].as_array()[1].as_int(), 2);
    EXPECT_TRUE(outer[1].as_array().empty());

    // Conversions that cannot work throw instead of guessing.
    EXPECT_THROW(f.get("i8").as_uint(), std::runtime_error);    // negative
    EXPECT_THROW(f.get("u64").as_int(), std::runtime_error);    // too large
    EXPECT_THROW(f.get("text").as_uint(), std::runtime_error);  // not a number
    EXPECT_THROW(f.get("u8").as_string(), std::runtime_error);
    EXPECT_THROW(f.get("u8").as_array(), std::runtime_error);
    EXPECT_THROW(f.get("missing.key"), std::runtime_error);
}

TEST(Gguf, ReadsTensorsOfEachSupportedType) {
    std::string f16;  // 1.0, -2.0 as fp16 bits
    GgufBuilder::put<std::uint16_t>(f16, 0x3C00);
    GgufBuilder::put<std::uint16_t>(f16, 0xC000);
    GgufBuilder b;
    b.str("general.architecture", "test")
        .tensor("a.f32", GgmlType::F32, {3, 2}, floats({1, 2, 3, 4, 5, 6}))
        .tensor("b.f16", GgmlType::F16, {2}, f16)
        .tensor("c.q8_0", GgmlType::Q8_0, {64, 1}, q8_0_block(0x3C00, -10) + q8_0_block(0x3800, 5));
    const GgufFile f(write_file("tensors.gguf", b.bytes()));

    EXPECT_EQ(f.alignment(), 32u);
    EXPECT_EQ(f.data_offset() % 32, 0u);
    ASSERT_EQ(f.tensors().size(), 3u);

    const auto& a = f.tensor("a.f32");
    EXPECT_EQ(a.type, GgmlType::F32);
    EXPECT_EQ(a.dims, (std::vector<std::uint64_t>{3, 2}));  // 2 rows of 3 floats
    EXPECT_EQ(a.elements(), 6u);
    EXPECT_EQ(a.bytes, 24u);
    EXPECT_EQ(static_cast<const float*>(a.data)[5], 6.0f);

    const auto& h = f.tensor("b.f16");
    EXPECT_EQ(h.bytes, 4u);
    EXPECT_EQ(h.offset % 32, 0u);
    std::uint16_t bits = 0;
    std::memcpy(&bits, static_cast<const unsigned char*>(h.data) + 2, 2);
    EXPECT_EQ(bits, 0xC000);

    const auto& q = f.tensor("c.q8_0");
    EXPECT_EQ(q.bytes, 2u * 34u);
    const auto* q_bytes = static_cast<const unsigned char*>(q.data);
    EXPECT_EQ(static_cast<std::int8_t>(q_bytes[2]), -10);       // block 0, value 0
    EXPECT_EQ(static_cast<std::int8_t>(q_bytes[34 + 2]), 5);    // block 1, value 0
    EXPECT_EQ(static_cast<std::int8_t>(q_bytes[34 + 33]), 36);  // block 1, value 31
}

TEST(Gguf, DataSectionAlignsForEveryHeaderLength) {
    // Pad the header with a string of every length 0..63, so the header ends
    // at every possible offset relative to the alignment, including exactly
    // on a boundary (no padding needed).
    for (std::size_t alignment : {32u, 64u}) {
        for (std::size_t filler = 0; filler < 64; ++filler) {
            SCOPED_TRACE("alignment " + std::to_string(alignment) + ", filler " +
                         std::to_string(filler));
            GgufBuilder b;
            b.alignment(alignment);
            if (alignment != 32) {
                b.scalar<std::uint32_t>("general.alignment", GgufType::UInt32,
                                        static_cast<std::uint32_t>(alignment));
            }
            b.str("filler", std::string(filler, 'x'))
                .tensor("first", GgmlType::F32, {3}, floats({1, 2, 3}))
                .tensor("second", GgmlType::F32, {2}, floats({4, 5}));
            const std::size_t header = b.header_size();
            const GgufFile f(write_file("align.gguf", b.bytes()));

            EXPECT_EQ(f.alignment(), alignment);
            EXPECT_EQ(f.data_offset(), (header + alignment - 1) / alignment * alignment);
            EXPECT_EQ(f.tensor("second").offset, alignment);  // 12 bytes, padded to one unit
            EXPECT_EQ(static_cast<const float*>(f.tensor("first").data)[2], 3.0f);
            EXPECT_EQ(static_cast<const float*>(f.tensor("second").data)[1], 5.0f);
        }
    }
}

TEST(Gguf, EveryTruncationThrows) {
    // A valid file cut short at any byte must throw, never read past the end
    // (run under ASan, an out-of-bounds read would also fail the test).
    GgufBuilder b;
    b.scalar<std::uint32_t>("n", GgufType::UInt32, 7)
        .str("s", "hello")
        .tensor("t", GgmlType::F32, {4}, floats({1, 2, 3, 4}));
    const std::string full = b.bytes();
    ASSERT_NO_THROW(GgufFile(write_file("full.gguf", full)));
    for (std::size_t length = 1; length < full.size(); ++length) {
        SCOPED_TRACE("length " + std::to_string(length));
        EXPECT_THROW(GgufFile(write_file("cut.gguf", full.substr(0, length))), std::runtime_error);
    }
}

TEST(Gguf, RejectsMalformedFiles) {
    const auto rejects = [](const std::string& name, const std::string& bytes) {
        SCOPED_TRACE(name);
        EXPECT_THROW(GgufFile(write_file(name + ".gguf", bytes)), std::runtime_error);
    };
    {
        std::string bytes = GgufBuilder().bytes();
        bytes[0] = 'X';
        rejects("bad_magic", bytes);
    }
    rejects("version2", GgufBuilder().version(2).bytes());
    rejects("unknown_kv_type", GgufBuilder().kv("k", static_cast<GgufType>(13), "").bytes());
    rejects("bool_2", GgufBuilder().scalar<std::uint8_t>("b", GgufType::Bool, 2).bytes());
    rejects("duplicate_key", GgufBuilder().str("k", "a").str("k", "b").bytes());
    rejects("alignment_not_pow2",
            GgufBuilder().scalar<std::uint32_t>("general.alignment", GgufType::UInt32, 48).bytes());
    rejects("alignment_wrong_type",
            GgufBuilder().scalar<std::uint64_t>("general.alignment", GgufType::UInt64, 32).bytes());
    {
        std::string huge;  // claims 2^40 elements
        GgufBuilder::put<std::uint32_t>(huge, static_cast<std::uint32_t>(GgufType::UInt8));
        GgufBuilder::put<std::uint64_t>(huge, std::uint64_t{1} << 40);
        rejects("huge_array", GgufBuilder().kv("a", GgufType::Array, huge).bytes());
    }
    {
        std::string huge_string;  // claims a 2^60-byte string
        GgufBuilder::put<std::uint64_t>(huge_string, std::uint64_t{1} << 60);
        rejects("huge_string", GgufBuilder().kv("s", GgufType::String, huge_string).bytes());
    }
    rejects("zero_dims", GgufBuilder().tensor("t", GgmlType::F32, {}, "").bytes());
    rejects("five_dims",
            GgufBuilder().tensor("t", GgmlType::F32, {1, 1, 1, 1, 1}, floats({1})).bytes());
    rejects(
        "unknown_tensor_type",
        GgufBuilder().tensor("t", static_cast<GgmlType>(99), {4}, floats({1, 2, 3, 4})).bytes());
    rejects("q8_0_partial_block",
            GgufBuilder().tensor("t", GgmlType::Q8_0, {31}, q8_0_block(0, 0)).bytes());
    rejects("misaligned_offset", GgufBuilder().tensor("t", GgmlType::F32, {1}, "", 4).bytes());
    rejects("past_end", GgufBuilder().tensor("t", GgmlType::F32, {1}, "", 64).bytes());
    rejects("duplicate_tensor", GgufBuilder()
                                    .tensor("t", GgmlType::F32, {1}, floats({1}))
                                    .tensor("t", GgmlType::F32, {1}, floats({2}))
                                    .bytes());
    {
        // dims whose product overflows 64 bits
        GgufBuilder b;
        b.tensor("t", GgmlType::F32, {std::uint64_t{1} << 40, std::uint64_t{1} << 40}, "", 0);
        rejects("dims_overflow", b.bytes());
    }
}

TEST(Gguf, ListsButRefusesUnsupportedTensorTypes) {
    GgufBuilder b;
    b.tensor("q4", GgmlType::Q4_0, {32}, std::string(18, '\0'))
        .tensor("ok", GgmlType::F32, {1}, floats({1}));
    const GgufFile f(write_file("unsupported.gguf", b.bytes()));
    ASSERT_EQ(f.tensors().size(), 2u);
    EXPECT_EQ(f.tensors()[0].type, GgmlType::Q4_0);
    EXPECT_EQ(f.tensors()[0].bytes, 18u);
    EXPECT_TRUE(f.has_tensor("q4"));
    EXPECT_THROW(f.tensor("q4"), std::runtime_error);
    EXPECT_THROW(f.tensor("missing"), std::runtime_error);
    EXPECT_NO_THROW(f.tensor("ok"));
    EXPECT_STREQ(kestrel::ggml_type_name(GgmlType::Q6_K), "Q6_K");
}

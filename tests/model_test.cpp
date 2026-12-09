#include "kestrel/model.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using kestrel::Model;

namespace {

struct Header {
    std::int32_t dim;
    std::int32_t hidden_dim;
    std::int32_t n_layers;
    std::int32_t n_heads;
    std::int32_t n_kv_heads;
    std::int32_t vocab_size;  // negative: unshared classifier
    std::int32_t seq_len;
};

// Number of floats a checkpoint with this header holds after the header.
std::size_t float_count(const Header& h) {
    const std::size_t dim = h.dim;
    const std::size_t hidden = h.hidden_dim;
    const std::size_t layers = h.n_layers;
    const std::size_t head_dim = dim / h.n_heads;
    const std::size_t kv_dim = head_dim * h.n_kv_heads;
    const std::size_t vocab = h.vocab_size > 0 ? h.vocab_size : -h.vocab_size;
    std::size_t n = vocab * dim;                          // embedding
    n += layers * dim;                                    // rms_att
    n += layers * dim * dim + 2 * layers * dim * kv_dim;  // wq, wk, wv
    n += layers * dim * dim;                              // wo
    n += layers * dim;                                    // rms_ffn
    n += 3 * layers * dim * hidden;                       // w1, w2, w3
    n += dim;                                             // rms_final
    n += 2 * (h.seq_len * head_dim / 2);                  // legacy RoPE tables
    if (h.vocab_size < 0) {
        n += vocab * dim;  // classifier
    }
    return n;
}

// Writes a checkpoint whose float number i has the value i, so a weight
// pointer's first value tells exactly which offset it points at.
std::string write_checkpoint(const std::string& name, const Header& h, long extra_floats = 0) {
    const std::string path = testing::TempDir() + name;
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&h), sizeof(h));
    const auto n = static_cast<long>(float_count(h)) + extra_floats;
    for (long i = 0; i < n; ++i) {
        const float value = static_cast<float>(i);
        out.write(reinterpret_cast<const char*>(&value), sizeof(value));
    }
    return path;
}

// dim 4, hidden 6, 2 layers, 2 heads, 1 kv head (head_dim 2, kv_dim 2),
// vocab 5, seq_len 3.
constexpr Header kSmall{4, 6, 2, 2, 1, 5, 3};

}  // namespace

TEST(Model, ParsesHeader) {
    const Model model(write_checkpoint("header.bin", kSmall));
    const auto& c = model.config();
    EXPECT_EQ(c.dim, 4u);
    EXPECT_EQ(c.hidden_dim, 6u);
    EXPECT_EQ(c.n_layers, 2u);
    EXPECT_EQ(c.n_heads, 2u);
    EXPECT_EQ(c.n_kv_heads, 1u);
    EXPECT_EQ(c.vocab_size, 5u);
    EXPECT_EQ(c.seq_len, 3u);
    EXPECT_TRUE(c.shared_classifier);
    EXPECT_EQ(c.head_dim(), 2u);
    EXPECT_EQ(c.kv_dim(), 2u);
}

TEST(Model, WeightPointersFollowRunCOrder) {
    const Model model(write_checkpoint("order.bin", kSmall));
    // Offsets in floats, in file order (L = 2 layers):
    //   embedding 5*4=20 @0, rms_att 2*4=8 @20, wq 2*4*4=32 @28,
    //   wk 2*4*2=16 @60, wv 16 @76, wo 32 @92, rms_ffn 8 @124,
    //   w1 2*4*6=48 @132, w2 48 @180, w3 48 @228, rms_final 4 @276,
    //   RoPE tables 2 * (3*2/2) = 6 @280 (skipped). Total 286.
    EXPECT_EQ(model.token_embedding()[0], 0.0f);
    EXPECT_EQ(model.rms_final()[0], 276.0f);
    EXPECT_EQ(model.classifier(), model.token_embedding());  // shared

    const kestrel::LayerWeights l0 = model.layer(0);
    EXPECT_EQ(l0.rms_att[0], 20.0f);
    EXPECT_EQ(l0.wq[0], 28.0f);
    EXPECT_EQ(l0.wk[0], 60.0f);
    EXPECT_EQ(l0.wv[0], 76.0f);
    EXPECT_EQ(l0.wo[0], 92.0f);
    EXPECT_EQ(l0.rms_ffn[0], 124.0f);
    EXPECT_EQ(l0.w1[0], 132.0f);
    EXPECT_EQ(l0.w2[0], 180.0f);
    EXPECT_EQ(l0.w3[0], 228.0f);

    // Layer 1 starts one layer's worth further into each array.
    const kestrel::LayerWeights l1 = model.layer(1);
    EXPECT_EQ(l1.rms_att[0], 24.0f);
    EXPECT_EQ(l1.wq[0], 28.0f + 16.0f);
    EXPECT_EQ(l1.wk[0], 60.0f + 8.0f);
    EXPECT_EQ(l1.wv[0], 76.0f + 8.0f);
    EXPECT_EQ(l1.wo[0], 92.0f + 16.0f);
    EXPECT_EQ(l1.rms_ffn[0], 128.0f);
    EXPECT_EQ(l1.w1[0], 132.0f + 24.0f);
    EXPECT_EQ(l1.w2[0], 180.0f + 24.0f);
    EXPECT_EQ(l1.w3[0], 228.0f + 24.0f);

    EXPECT_THROW(model.layer(2), std::out_of_range);
}

TEST(Model, UnsharedClassifierFollowsRopeTables) {
    Header h = kSmall;
    h.vocab_size = -5;
    const Model model(write_checkpoint("unshared.bin", h));
    EXPECT_FALSE(model.config().shared_classifier);
    EXPECT_EQ(model.config().vocab_size, 5u);
    EXPECT_EQ(model.classifier()[0], 286.0f);  // right after the skipped RoPE tables
}

TEST(Model, RejectsFileSizeMismatch) {
    EXPECT_THROW(Model(write_checkpoint("short.bin", kSmall, -1)), std::runtime_error);
    EXPECT_THROW(Model(write_checkpoint("long.bin", kSmall, 1)), std::runtime_error);
}

TEST(Model, RejectsBadHeaders) {
    Header zero_dim = kSmall;
    zero_dim.dim = 0;
    EXPECT_THROW(Model(write_checkpoint("zero.bin", zero_dim)), std::runtime_error);

    Header uneven_heads = kSmall;
    uneven_heads.n_heads = 3;  // 4 is not a multiple of 3
    EXPECT_THROW(Model(write_checkpoint("heads.bin", uneven_heads)), std::runtime_error);

    Header uneven_kv = kSmall;
    uneven_kv.n_kv_heads = 3;  // 2 heads not a multiple of 3 kv heads
    EXPECT_THROW(Model(write_checkpoint("kv.bin", uneven_kv)), std::runtime_error);

    Header huge = kSmall;
    huge.dim = 2000000000;
    huge.hidden_dim = 2000000000;
    huge.n_layers = 2000000000;
    huge.n_heads = 1;
    huge.n_kv_heads = 1;
    // The size check must fail cleanly (overflow or mismatch), not crash.
    const std::string path = testing::TempDir() + "huge.bin";
    {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&huge), sizeof(huge));
    }
    EXPECT_THROW(Model{path}, std::runtime_error);
}

TEST(Model, RejectsMissingAndTinyFiles) {
    EXPECT_THROW(Model("/nonexistent/kestrel/model.bin"), std::runtime_error);
    const std::string path = testing::TempDir() + "tiny.bin";
    {
        std::ofstream out(path, std::ios::binary);
        out << "abc";
    }
    EXPECT_THROW(Model{path}, std::runtime_error);
}

TEST(Model, LoadsStories15M) {
    const std::string path = std::string(KESTREL_SOURCE_DIR) + "/models/stories15M.bin";
    if (!std::filesystem::exists(path)) {
        GTEST_SKIP() << "missing " << path << " (run tools/download_models.sh)";
    }
    const Model model(path);
    const auto& c = model.config();
    EXPECT_EQ(c.dim, 288u);
    EXPECT_EQ(c.hidden_dim, 768u);
    EXPECT_EQ(c.n_layers, 6u);
    EXPECT_EQ(c.n_heads, 6u);
    EXPECT_EQ(c.n_kv_heads, 6u);
    EXPECT_EQ(c.vocab_size, 32000u);
    EXPECT_EQ(c.seq_len, 256u);
    EXPECT_TRUE(c.shared_classifier);
}

#include "kestrel/gguf_model.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "gguf_builder.hpp"
#include "golden.hpp"
#include "kestrel/chat.hpp"
#include "kestrel/quant.hpp"
#include "kestrel/threading.hpp"
#include "kestrel/tokenizer.hpp"
#include "kestrel/transformer.hpp"
#include "prefill_check.hpp"

namespace {

namespace kt = kestrel::test;
using kestrel::BlockQ8_0;
using kestrel::GgmlType;
using kestrel::GgufModel;
using kestrel::GgufType;
using kestrel::kQ8_0BlockValues;
using kestrel::Transformer;
using kestrel::WeightType;
using kt::GgufBuilder;

// A small Llama in GGUF form. Matrices hold random values, stored as F32,
// as Q8_0, or as F32 copies of what the Q8_0 version dequantizes to.
enum class Storage { F32, Q8_0, DequantizedF32, Q4_0 };

struct TinyLlama {
    std::size_t dim = 64;
    std::size_t hidden = 96;
    std::size_t layers = 2;
    std::size_t heads = 4;
    std::size_t kv_heads = 2;
    std::size_t vocab = 10;
    std::size_t context = 16;
    Storage storage = Storage::Q8_0;
    bool with_output = true;
    std::string architecture = "llama";
    std::string skip_tensor;  // leave this tensor out
    std::string f16_tensor;   // store this tensor as F16
    std::string wrong_shape;  // give this tensor one extra row
    bool with_eps = true;
    std::uint32_t rope_dims = 0;  // 0: head size

    std::string build() const {
        GgufBuilder b;
        b.str("general.architecture", architecture);
        b.scalar<std::uint32_t>("llama.embedding_length", GgufType::UInt32,
                                static_cast<std::uint32_t>(dim));
        b.scalar<std::uint32_t>("llama.feed_forward_length", GgufType::UInt32,
                                static_cast<std::uint32_t>(hidden));
        b.scalar<std::uint32_t>("llama.block_count", GgufType::UInt32,
                                static_cast<std::uint32_t>(layers));
        b.scalar<std::uint32_t>("llama.attention.head_count", GgufType::UInt32,
                                static_cast<std::uint32_t>(heads));
        b.scalar<std::uint32_t>("llama.attention.head_count_kv", GgufType::UInt32,
                                static_cast<std::uint32_t>(kv_heads));
        b.scalar<std::uint32_t>("llama.context_length", GgufType::UInt32,
                                static_cast<std::uint32_t>(context));
        b.scalar<float>("llama.rope.freq_base", GgufType::Float32, 500000.0f);
        b.scalar<std::uint32_t>(
            "llama.rope.dimension_count", GgufType::UInt32,
            rope_dims != 0 ? rope_dims : static_cast<std::uint32_t>(dim / heads));
        if (with_eps) {
            b.scalar<float>("llama.attention.layer_norm_rms_epsilon", GgufType::Float32, 1e-6f);
        }

        std::mt19937 rng(42);
        const std::size_t kv_dim = kv_heads * (dim / heads);
        add_matrix(b, rng, "token_embd.weight", vocab, dim);
        for (std::size_t l = 0; l < layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            add_norm(b, rng, p + "attn_norm.weight");
            add_matrix(b, rng, p + "attn_q.weight", dim, dim);
            add_matrix(b, rng, p + "attn_k.weight", kv_dim, dim);
            add_matrix(b, rng, p + "attn_v.weight", kv_dim, dim);
            add_matrix(b, rng, p + "attn_output.weight", dim, dim);
            add_norm(b, rng, p + "ffn_norm.weight");
            add_matrix(b, rng, p + "ffn_gate.weight", hidden, dim);
            add_matrix(b, rng, p + "ffn_up.weight", hidden, dim);
            add_matrix(b, rng, p + "ffn_down.weight", dim, hidden);
        }
        add_norm(b, rng, "output_norm.weight");
        if (with_output) {
            add_matrix(b, rng, "output.weight", vocab, dim);
        }
        return b.bytes();
    }

   private:
    void add_matrix(GgufBuilder& b, std::mt19937& rng, const std::string& name, std::size_t rows,
                    std::size_t cols) const {
        if (name == skip_tensor) {
            return;
        }
        if (name == wrong_shape) {
            ++rows;
        }
        // Random values are drawn the same way for every Storage, so the
        // three versions of a model hold the same weights.
        std::normal_distribution<float> dist(0.0f, 0.1f);
        std::vector<float> values(rows * cols);
        for (float& v : values) {
            v = dist(rng);
        }
        if (name == f16_tensor) {
            std::string data;
            for (float v : values) {
                GgufBuilder::put<std::uint16_t>(data, kestrel::fp32_to_fp16(v));
            }
            b.tensor(name, GgmlType::F16, {cols, rows}, data);
            return;
        }
        if (storage == Storage::F32) {
            b.tensor(name, GgmlType::F32, {cols, rows}, floats(values));
            return;
        }
        if (storage == Storage::Q4_0) {
            b.tensor(name, GgmlType::Q4_0, {cols, rows}, q4_0_bytes(values));
            return;
        }
        std::vector<BlockQ8_0> blocks(values.size() / kQ8_0BlockValues);
        kestrel::ops::quantize_row_q8_0(values.data(), blocks.data(), values.size());
        if (storage == Storage::DequantizedF32) {
            kestrel::ops::dequantize_row_q8_0(blocks.data(), values.data(), values.size());
            b.tensor(name, GgmlType::F32, {cols, rows}, floats(values));
            return;
        }
        std::string data(blocks.size() * sizeof(BlockQ8_0), '\0');
        std::memcpy(data.data(), blocks.data(), data.size());
        b.tensor(name, GgmlType::Q8_0, {cols, rows}, data);
    }

    void add_norm(GgufBuilder& b, std::mt19937& rng, const std::string& name) const {
        if (name == skip_tensor) {
            return;
        }
        std::uniform_real_distribution<float> dist(0.5f, 1.5f);
        std::vector<float> values(dim);
        for (float& v : values) {
            v = dist(rng);
        }
        if (name == f16_tensor) {
            std::string data;
            for (float v : values) {
                GgufBuilder::put<std::uint16_t>(data, kestrel::fp32_to_fp16(v));
            }
            b.tensor(name, GgmlType::F16, {dim}, data);
            return;
        }
        b.tensor(name, GgmlType::F32, {dim}, floats(values));
    }

    // Q4_0 blocks for test data: d = amax / 7, q = round(v / d) + 8 clamped
    // to [0, 15] (any valid blocks do; this is not ggml's quantizer).
    static std::string q4_0_bytes(const std::vector<float>& values) {
        std::string out;
        for (std::size_t start = 0; start < values.size(); start += 32) {
            float amax = 0.0f;
            for (std::size_t i = 0; i < 32; ++i) {
                amax = std::max(amax, std::fabs(values[start + i]));
            }
            const float d = amax / 7.0f;
            kestrel::BlockQ4_0 block{};
            block.d = kestrel::fp32_to_fp16(d);
            for (std::size_t j = 0; j < 16; ++j) {
                const auto quant = [&](float v) {
                    const int q = d == 0.0f ? 8 : static_cast<int>(std::lround(v / d)) + 8;
                    return static_cast<std::uint8_t>(std::clamp(q, 0, 15));
                };
                block.qs[j] = static_cast<std::uint8_t>(quant(values[start + j]) |
                                                        (quant(values[start + j + 16]) << 4));
            }
            out.append(reinterpret_cast<const char*>(&block), sizeof(block));
        }
        return out;
    }

    static std::string floats(const std::vector<float>& values) {
        std::string out;
        for (float v : values) {
            GgufBuilder::put<float>(out, v);
        }
        return out;
    }
};

std::string write_model(const std::string& name, const TinyLlama& spec) {
    return kt::write_file(name, spec.build());
}

TEST(GgufModel, ReadsHyperparametersFromMetadata) {
    const GgufModel model(write_model("hyper.gguf", TinyLlama{}));
    const kestrel::ModelConfig& c = model.config();
    EXPECT_EQ(c.dim, 64u);
    EXPECT_EQ(c.hidden_dim, 96u);
    EXPECT_EQ(c.n_layers, 2u);
    EXPECT_EQ(c.n_heads, 4u);
    EXPECT_EQ(c.n_kv_heads, 2u);
    EXPECT_EQ(c.vocab_size, 10u);  // from token_embd.weight's rows
    EXPECT_EQ(c.seq_len, 16u);
    EXPECT_FLOAT_EQ(c.rope_theta, 500000.0f);
    EXPECT_FLOAT_EQ(c.norm_eps, 1e-6f);
    EXPECT_FALSE(c.shared_classifier);

    const kestrel::LlamaWeights& w = model.weights();
    ASSERT_EQ(w.layers.size(), 2u);
    EXPECT_EQ(w.layers[1].wk.type, WeightType::Q8_0);
    EXPECT_EQ(w.layers[1].wk.rows, 32u);  // kv_dim
    EXPECT_EQ(w.layers[1].wk.cols, 64u);
    EXPECT_EQ(w.layers[0].w_down.rows, 64u);
    EXPECT_EQ(w.layers[0].w_down.cols, 96u);
    EXPECT_EQ(w.output.data, model.file().tensor("output.weight").data);
}

TEST(GgufModel, SharesEmbeddingAsOutputWithoutOutputWeight) {
    TinyLlama spec;
    spec.with_output = false;
    const GgufModel model(write_model("tied.gguf", spec));
    EXPECT_TRUE(model.config().shared_classifier);
    EXPECT_EQ(model.weights().output.data, model.weights().token_embedding.data);
}

TEST(GgufModel, RejectsUnsupportedOrInconsistentFiles) {
    const auto expect_error = [](const TinyLlama& spec, const std::string& fragment) {
        try {
            const GgufModel model(write_model("bad.gguf", spec));
            ADD_FAILURE() << "no error; expected one mentioning '" << fragment << "'";
        } catch (const std::runtime_error& e) {
            EXPECT_NE(std::string(e.what()).find(fragment), std::string::npos) << e.what();
        }
    };
    TinyLlama arch;
    arch.architecture = "gpt2";
    expect_error(arch, "architecture");
    TinyLlama missing;
    missing.skip_tensor = "blk.1.ffn_up.weight";
    expect_error(missing, "blk.1.ffn_up.weight");
    TinyLlama shape;
    shape.wrong_shape = "blk.0.attn_k.weight";
    expect_error(shape, "blk.0.attn_k.weight");
    TinyLlama f16_matrix;
    f16_matrix.f16_tensor = "blk.0.attn_q.weight";
    expect_error(f16_matrix, "is F16; weight matrices must be");
    TinyLlama f16_norm;
    f16_norm.f16_tensor = "output_norm.weight";
    expect_error(f16_norm, "must be F32");
    TinyLlama no_eps;
    no_eps.with_eps = false;
    expect_error(no_eps, "layer_norm_rms_epsilon");
    TinyLlama partial_rope;
    partial_rope.rope_dims = 8;
    expect_error(partial_rope, "partial RoPE");
}

TEST(GgufModel, MatrixRowDequantizes) {
    const GgufModel model(write_model("rows.gguf", TinyLlama{}));
    const kestrel::Matrix& embedding = model.weights().token_embedding;
    std::vector<float> row(embedding.cols);
    embedding.row(3, row.data());
    const BlockQ8_0& first = embedding.q8_0()[3 * (embedding.cols / kQ8_0BlockValues)];
    EXPECT_EQ(row[5], kestrel::fp16_to_fp32(first.d) * static_cast<float>(first.qs[5]));
    EXPECT_THROW(embedding.row(10, row.data()), std::out_of_range);
}

// The Q8_0 model and an F32 model holding exactly its dequantized weights
// run the same code, except that Q8_0 matvecs see their input quantized to
// Q8_0. So this checks the Q8_0 dispatch (each matvec gets the blocks of its
// own input), not the wiring of the layers, which both models share; the
// TinyLlama golden test against llama.cpp checks that.
//
// Tolerance, on the RMS of the logit differences relative to the RMS of the
// logits, per position: rounding an activation to 8 bits moves it by up to
// half a step (amax / 127 over a block of 32), which for Gaussian-like blocks
// is about 0.5% RMS of the matvec output; this model quantizes 9 inputs per
// token (4 per layer plus the output), so independent errors give about
// sqrt(9) * 0.5% = 1.5%, and it grows where the logits themselves are small.
// Measured: 1.4% to 6%. Giving wo the blocks of a stale input instead (a
// dispatch bug) measured 116% to 156%. 20% sits well between the two.
TEST(GgufModel, Q8_0ForwardTracksF32OnDequantizedWeights) {
    TinyLlama q8_spec;
    TinyLlama f32_spec;
    f32_spec.storage = Storage::DequantizedF32;
    const GgufModel q8_model(write_model("q8.gguf", q8_spec));
    const GgufModel f32_model(write_model("f32.gguf", f32_spec));
    Transformer q8(q8_model.config(), q8_model.weights());
    Transformer f32(f32_model.config(), f32_model.weights());

    const int tokens[] = {1, 7, 3, 3, 9, 0};
    for (std::size_t pos = 0; pos < 6; ++pos) {
        const float* a = q8.forward(tokens[pos], pos);
        const float* b = f32.forward(tokens[pos], pos);
        double difference = 0.0;
        double magnitude = 0.0;
        for (std::size_t i = 0; i < 10; ++i) {
            difference += (a[i] - b[i]) * (a[i] - b[i]);
            magnitude += b[i] * b[i];
        }
        EXPECT_LT(std::sqrt(difference / magnitude), 0.2) << "pos " << pos;
    }
}

// prefill() against forward() on small models of every storage type the
// spec builds (F32, Q8_0, Q4_0): one batch, a batch split across two calls,
// and batches of 3 (so one prefill() call runs several batches, the last a
// single token). These run in every build, models/ or not.
TEST(GgufModel, PrefillMatchesForwardBitForBit) {
    const std::vector<int> tokens = {1, 7, 3, 3, 9, 0, 4, 4, 2, 8};
    for (Storage storage : {Storage::F32, Storage::Q8_0, Storage::Q4_0}) {
        TinyLlama spec;
        spec.storage = storage;
        const GgufModel model(write_model("prefill.gguf", spec));
        for (std::size_t max_batch : {Transformer::kDefaultMaxBatch, std::size_t{3}}) {
            for (std::size_t split : {std::size_t{0}, std::size_t{4}}) {
                SCOPED_TRACE("storage " + std::to_string(static_cast<int>(storage)));
                Transformer reference(model.config(), model.weights());
                Transformer batched(model.config(), model.weights());
                batched.set_max_batch(max_batch);
                kt::expect_prefill_matches_forward(reference, batched, tokens, split, 4);
            }
        }
    }
}

TEST(GgufModel, PrefillRejectsBadInputBeforeAnyWork) {
    const GgufModel model(write_model("prefill_bad.gguf", TinyLlama{}));
    Transformer transformer(model.config(), model.weights(), 8);
    const std::vector<int> bad_token = {1, 2, 10};  // vocab is 10
    EXPECT_THROW(transformer.prefill(bad_token.data(), bad_token.size(), 0), std::out_of_range);
    const std::vector<int> tokens = {1, 2, 3};
    EXPECT_THROW(transformer.prefill(tokens.data(), 3, 6), std::out_of_range);  // 6..8 of 8
    EXPECT_THROW(transformer.prefill(tokens.data(), 0, 0), std::invalid_argument);
    EXPECT_NO_THROW(transformer.prefill(tokens.data(), 3, 5));  // positions 5..7
}

TEST(GgufModel, ContextSizeLimitsPositions) {
    const GgufModel model(write_model("ctx.gguf", TinyLlama{}));
    Transformer transformer(model.config(), model.weights(), 4);
    EXPECT_EQ(transformer.config().seq_len, 4u);
    for (std::size_t pos = 0; pos < 4; ++pos) {
        transformer.forward(1, pos);
    }
    EXPECT_THROW(transformer.forward(1, 4), std::out_of_range);
}

class TinyLlamaTest : public ::testing::Test {
   protected:
    void SetUp() override {
        if (!std::filesystem::exists(kt::kTinyLlamaPath)) {
            GTEST_SKIP() << "missing " << kt::kTinyLlamaPath << " (run tools/download_models.sh)";
        }
    }
};

TEST_F(TinyLlamaTest, HyperparametersFromMetadata) {
    const GgufModel model(kt::kTinyLlamaPath);
    const kestrel::ModelConfig& c = model.config();
    EXPECT_EQ(c.dim, 2048u);
    EXPECT_EQ(c.hidden_dim, 5632u);
    EXPECT_EQ(c.n_layers, 22u);
    EXPECT_EQ(c.n_heads, 32u);
    EXPECT_EQ(c.n_kv_heads, 4u);
    EXPECT_EQ(c.vocab_size, 32000u);
    EXPECT_EQ(c.seq_len, 2048u);
    EXPECT_FLOAT_EQ(c.rope_theta, 10000.0f);
    EXPECT_FLOAT_EQ(c.norm_eps, 1e-5f);
    EXPECT_FALSE(c.shared_classifier);
    EXPECT_EQ(model.weights().output.type, WeightType::Q8_0);
}

TEST_F(TinyLlamaTest, TokenizerMatchesLlamaCpp) {
    const GgufModel model(kt::kTinyLlamaPath);
    const kestrel::Tokenizer tokenizer(model.file());
    EXPECT_EQ(tokenizer.bos_id(), 1);
    EXPECT_EQ(tokenizer.eos_id(), 2);
    EXPECT_EQ(tokenizer.stop_ids(), (std::vector<int>{2}));  // EOS only, as llama.cpp
    const auto cases = kt::load_tokenizations("tests/data/tinyllama_tokenizer_golden.txt");
    ASSERT_GE(cases.size(), 10u);
    for (const auto& c : cases) {
        EXPECT_EQ(tokenizer.encode(c.text, true, false), c.ids) << c.text;
    }
}

// The golden tokens are llama.cpp's with an F32 KV cache (see the file's
// header); kestrel's logits are not bit-identical to llama.cpp's, so this
// holds because no step of this prompt is close enough to a tie to flip.
TEST_F(TinyLlamaTest, GreedyGenerationMatchesLlamaCpp) {
    if (!kestrel::ops::q8_0_uses_avx2()) {
        // Without AVX2 (a plain Debug build) Q8_0 runs the scalar fallback,
        // about 9 s per forward() unoptimized; the AVX2 kernels are the ones
        // that matter. The tokenizer and metadata tests above still run.
        GTEST_SKIP() << "generation check needs an AVX2 build (e.g. -DKESTREL_NATIVE=ON)";
    }
    const GgufModel model(kt::kTinyLlamaPath);
    const kestrel::Tokenizer tokenizer(model.file());
    const auto cases = kt::load_golden("tests/data/tinyllama_q8_0_golden.txt");
    ASSERT_EQ(cases.size(), 1u);
    const kt::GoldenCase& c = cases[0];
    const std::vector<int> prompt_tokens = tokenizer.encode(c.prompt, true, false);
    ASSERT_EQ(prompt_tokens, c.prompt_tokens);

    const std::vector<int>& expected = c.tokens;
    const std::size_t steps = expected.size() - 1;
    Transformer transformer(model.config(), model.weights(), 128);
    const int saved_threads = kestrel::get_num_threads();
    for (int threads : {1, saved_threads}) {
        SCOPED_TRACE("threads " + std::to_string(threads));
        kestrel::set_num_threads(threads);
        const std::vector<int> tokens =
            kestrel::generate_greedy(transformer, prompt_tokens, steps, {}, {tokenizer.eos_id()});
        EXPECT_EQ(tokens, expected);
    }
    kestrel::set_num_threads(saved_threads);
}

// A chat model ends its reply with EOS; generation must stop there rather
// than run on to the step limit.
TEST_F(TinyLlamaTest, GenerationStopsAtEos) {
    if (!kestrel::ops::q8_0_uses_avx2()) {
        GTEST_SKIP() << "generation check needs an AVX2 build (e.g. -DKESTREL_NATIVE=ON)";
    }
    const GgufModel model(kt::kTinyLlamaPath);
    const kestrel::Tokenizer tokenizer(model.file());
    const kestrel::ChatTemplate chat = kestrel::ChatTemplate::from_gguf(model.file());
    const std::vector<int> prompt =
        chat.encode(tokenizer, {{"user", "What is the capital of France?"}}, true);
    const std::size_t steps = 256;
    Transformer transformer(model.config(), model.weights(), steps);
    std::vector<int> streamed;
    const std::vector<int> tokens = kestrel::generate_greedy(
        transformer, prompt, steps, [&](int, int next) { streamed.push_back(next); },
        tokenizer.stop_ids());
    ASSERT_LT(tokens.size(), steps + 1) << "ran to the step limit without EOS";
    EXPECT_EQ(tokens.back(), tokenizer.eos_id());
    // The prompt's own EOS tokens did not stop it: a non-empty reply came
    // first, with no EOS in it.
    ASSERT_GT(tokens.size(), prompt.size() + 1);
    EXPECT_EQ(std::count(tokens.begin() + static_cast<std::ptrdiff_t>(prompt.size()),
                         tokens.end() - 1, tokenizer.eos_id()),
              0);
    // Every token but the stop token was reported to the callback.
    EXPECT_EQ(streamed, std::vector<int>(tokens.begin() + 1, tokens.end() - 1));
}

class TinyLlamaQ4_0Test : public ::testing::Test {
   protected:
    void SetUp() override {
        if (!std::filesystem::exists(kt::kTinyLlamaQ4_0Path)) {
            GTEST_SKIP() << "missing " << kt::kTinyLlamaQ4_0Path
                         << " (run tools/download_models.sh)";
        }
    }
};

TEST_F(TinyLlamaQ4_0Test, WeightTypesPerTensor) {
    const GgufModel model(kt::kTinyLlamaQ4_0Path);
    const kestrel::LlamaWeights& w = model.weights();
    EXPECT_EQ(w.token_embedding.type, WeightType::Q4_0);
    EXPECT_EQ(w.output.type, WeightType::Q6_K);
    for (const kestrel::LayerMatrices& l : w.layers) {
        for (const kestrel::Matrix* m :
             {&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_down, &l.w_up}) {
            EXPECT_EQ(m->type, WeightType::Q4_0);
        }
    }
    // Every byte of every matrix: the file's tensor sizes.
    EXPECT_EQ(kestrel::matrix_bytes(w.token_embedding),
              model.file().tensor("token_embd.weight").bytes);
    EXPECT_EQ(kestrel::matrix_bytes(w.output), model.file().tensor("output.weight").bytes);
    EXPECT_EQ(kestrel::matrix_bytes(w.layers[0].w_down),
              model.file().tensor("blk.0.ffn_down.weight").bytes);
}

// llama.cpp's tokens, up to the near-tie described in the golden file's
// header; see GreedyGenerationMatchesLlamaCpp above.
TEST_F(TinyLlamaQ4_0Test, GreedyGenerationMatchesLlamaCpp) {
    if (!kestrel::ops::q8_0_uses_avx2()) {
        GTEST_SKIP() << "generation check needs an AVX2 build (e.g. -DKESTREL_NATIVE=ON)";
    }
    const GgufModel model(kt::kTinyLlamaQ4_0Path);
    const kestrel::Tokenizer tokenizer(model.file());
    const auto cases = kt::load_golden("tests/data/tinyllama_q4_0_golden.txt");
    ASSERT_EQ(cases.size(), 1u);
    const kt::GoldenCase& c = cases[0];
    const std::vector<int> prompt_tokens = tokenizer.encode(c.prompt, true, false);
    ASSERT_EQ(prompt_tokens, c.prompt_tokens);
    ASSERT_GT(c.match_steps, 0u);

    // Positions run: the prompt's, then one per generated token to match.
    const std::size_t steps = prompt_tokens.size() + c.match_steps - 1;
    const std::vector<int> expected(c.tokens.begin(), c.tokens.begin() + steps + 1);
    Transformer transformer(model.config(), model.weights(), 128);
    const int saved_threads = kestrel::get_num_threads();
    for (int threads : {1, saved_threads}) {
        SCOPED_TRACE("threads " + std::to_string(threads));
        kestrel::set_num_threads(threads);
        const std::vector<int> tokens =
            kestrel::generate_greedy(transformer, prompt_tokens, steps, {}, {tokenizer.eos_id()});
        EXPECT_EQ(tokens, expected);
    }
    kestrel::set_num_threads(saved_threads);
}

// Bit-identical prefill on the real models: an 87-token prompt as one batch
// and in batches of 32, then 4 decode steps.
void expect_real_model_prefill_matches(const std::string& path) {
    if (!kestrel::ops::q8_0_uses_avx2()) {
        GTEST_SKIP() << "needs an AVX2 build (100 unoptimized scalar forward() calls otherwise)";
    }
    const GgufModel model(path);
    const kestrel::Tokenizer tokenizer(model.file());
    const std::vector<int> tokens = tokenizer.encode(
        "The history of the city begins in the twelfth century, when a small settlement grew up "
        "around a river crossing. Merchants arrived from the coast, and within a hundred years the "
        "town had a market, two churches, a stone bridge and a charter from the king. Its walls "
        "were built in the fourteenth century and still stand on the north side, where the old "
        "road leaves for the hills.",
        true, false);
    ASSERT_GE(tokens.size(), 80u);
    for (std::size_t max_batch : {Transformer::kDefaultMaxBatch, std::size_t{32}}) {
        Transformer reference(model.config(), model.weights(), 256);
        Transformer batched(model.config(), model.weights(), 256);
        batched.set_max_batch(max_batch);
        kt::expect_prefill_matches_forward(reference, batched, tokens, 0, 4);
    }
}

TEST_F(TinyLlamaTest, PrefillMatchesForwardBitForBit) {
    expect_real_model_prefill_matches(kt::kTinyLlamaPath);
}

TEST_F(TinyLlamaQ4_0Test, PrefillMatchesForwardBitForBit) {
    expect_real_model_prefill_matches(kt::kTinyLlamaQ4_0Path);
}

}  // namespace

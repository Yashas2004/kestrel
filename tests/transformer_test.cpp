#include "kestrel/transformer.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "golden.hpp"
#include "kestrel/model.hpp"
#include "kestrel/threading.hpp"
#include "kestrel/tokenizer.hpp"
#include "prefill_check.hpp"

using kestrel::Model;
using kestrel::Tokenizer;
using kestrel::Transformer;
namespace kt = kestrel::test;

namespace {

class ThreadCountGuard {
   public:
    ThreadCountGuard() : saved_(kestrel::get_num_threads()) {}
    ~ThreadCountGuard() { kestrel::set_num_threads(saved_); }
    ThreadCountGuard(const ThreadCountGuard&) = delete;
    ThreadCountGuard& operator=(const ThreadCountGuard&) = delete;

   private:
    int saved_;
};

class Stories15MTest : public ::testing::Test {
   protected:
    void SetUp() override {
        if (!kt::model_files_present()) {
            GTEST_SKIP() << "missing models/ files (run tools/download_models.sh)";
        }
    }
};

}  // namespace

TEST(Argmax, ReturnsFirstMaximum) {
    const float logits[] = {0.5f, 2.0f, -1.0f, 2.0f};
    EXPECT_EQ(kestrel::argmax(logits, 4), 1);
    const float single[] = {-3.0f};
    EXPECT_EQ(kestrel::argmax(single, 1), 0);
}

// The end-to-end check: for every golden prompt, greedy generation for 64
// steps must produce exactly the token IDs llama2.c's run.c produced, with
// one thread and with all threads.
//
// Our arithmetic is not bit-identical to run.c (matvec uses FMA and four
// partial sums, rmsnorm/softmax sum in double, RoPE angles in double), so
// this passes because those last-bit differences never change which token
// has the largest logit for these prompts, not because the logits match.
TEST_F(Stories15MTest, GreedyGenerationMatchesLlama2c) {
    ThreadCountGuard guard;
    const Model model(kt::kModelPath);
    const Tokenizer tokenizer(kt::kTokenizerPath, model.config().vocab_size);
    Transformer transformer(model);

    auto cases = kt::load_golden();
    ASSERT_FALSE(cases.empty());
#ifndef NDEBUG
    // Unoptimized + ASan, each case takes seconds: check one prompt in Debug.
    cases.resize(1);
#endif
    const int thread_counts[] = {1, kestrel::get_num_threads()};

    for (const auto& c : cases) {
        const std::vector<int> prompt_tokens = tokenizer.encode(c.prompt, true, false);
        ASSERT_EQ(prompt_tokens, c.prompt_tokens) << c.prompt;
        for (int threads : thread_counts) {
            SCOPED_TRACE(c.prompt + " with " + std::to_string(threads) + " threads");
            kestrel::set_num_threads(threads);
            const std::vector<int> tokens =
                kestrel::generate_greedy(transformer, prompt_tokens, 64);
            EXPECT_EQ(tokens, c.tokens);
        }
    }
}

// The same golden tokens with an F16 KV cache. run.c keeps its cache in f32,
// so this is not a bit-level comparison: it checks that rounding keys and
// values to fp16 (relative error <= 2^-11) flips no greedy choice on these
// prompts, as the F32 cache's last-bit differences flip none.
TEST_F(Stories15MTest, F16KVCacheKeepsLlama2cGreedyTokens) {
    // One thread: attention gives the same result at any thread count
    // (tested in llama_ops_test), and 15M-parameter matvecs gain little.
    ThreadCountGuard guard;
    kestrel::set_num_threads(1);
    const Model model(kt::kModelPath);
    const Tokenizer tokenizer(kt::kTokenizerPath, model.config().vocab_size);
    Transformer transformer(model.config(), model.weights(), 0, kestrel::ops::KVType::F16);
    EXPECT_EQ(transformer.kv_type(), kestrel::ops::KVType::F16);
    const Transformer f32(model);
    EXPECT_EQ(f32.kv_type(), kestrel::ops::KVType::F32);
    EXPECT_EQ(transformer.kv_cache_bytes() * 2, f32.kv_cache_bytes());

    auto cases = kt::load_golden();
    ASSERT_FALSE(cases.empty());
#ifndef NDEBUG
    cases.resize(1);  // see GreedyGenerationMatchesLlama2c
#endif
    for (const auto& c : cases) {
        SCOPED_TRACE(c.prompt);
        const std::vector<int> prompt_tokens = tokenizer.encode(c.prompt, true, false);
        EXPECT_EQ(kestrel::generate_greedy(transformer, prompt_tokens, 64), c.tokens);
    }
}

// Sampled generation (temperature, top-p, seeded RNG) must reproduce run.c's
// tokens for the same seed: one case runs until run.c's BOS stop, two run
// the full 256 steps (one with top-p, one sampling from the whole
// distribution). Like the greedy check, this relies on kestrel's last-bit
// arithmetic differences never moving a coin across a CDF boundary; the
// golden file's header explains why whole-distribution sampling sometimes
// does.
TEST_F(Stories15MTest, SampledGenerationMatchesLlama2c) {
    const Model model(kt::kModelPath);
    const Tokenizer tokenizer(kt::kTokenizerPath, model.config().vocab_size);
    const auto cases = kt::load_sampled_golden("tests/data/stories15M_sampled_golden.txt");
    ASSERT_EQ(cases.size(), 3u);
    for (const auto& c : cases) {
        SCOPED_TRACE("prompt '" + c.prompt + "'");
        const std::vector<int> prompt_tokens = tokenizer.encode(c.prompt, true, false);
        ASSERT_EQ(prompt_tokens, c.prompt_tokens);
        Transformer transformer(model);
        kestrel::Sampler sampler(model.config().vocab_size, c.temperature, c.top_p, c.seed);
        EXPECT_EQ(kestrel::generate(transformer, prompt_tokens, c.steps, sampler), c.tokens);
    }
}

// stories15M (f32 weights, one matvec per token inside prefill): every
// golden prompt plus 64 generated-length positions, as one batch, split, and
// in batches of 5, then 8 decode steps.
TEST_F(Stories15MTest, PrefillMatchesForwardBitForBit) {
    const Model model(kt::kModelPath);
    const Tokenizer tokenizer(kt::kTokenizerPath, model.config().vocab_size);
    for (const auto& c : kt::load_golden()) {
        SCOPED_TRACE(c.prompt);
        // A long enough prompt: the golden case's full token sequence.
        const std::vector<int>& tokens = c.tokens;
        for (std::size_t max_batch : {Transformer::kDefaultMaxBatch, std::size_t{5}}) {
            for (std::size_t split : {std::size_t{0}, tokens.size() / 2}) {
                Transformer reference(model);
                Transformer batched(model);
                batched.set_max_batch(max_batch);
                kt::expect_prefill_matches_forward(reference, batched, tokens, split, 8);
            }
        }
    }
}

TEST_F(Stories15MTest, CallbackSeesEveryGeneratedToken) {
    const Model model(kt::kModelPath);
    Transformer transformer(model);
    const std::vector<int> prompt = {Tokenizer::kBos, 9038};  // "Once"
    std::vector<int> seen;
    const std::vector<int> tokens =
        kestrel::generate_greedy(transformer, prompt, 8, [&](int prev, int next) {
            EXPECT_EQ(prev, seen.empty() ? prompt[0] : seen.back());
            seen.push_back(next);
        });
    // 8 steps: the token at position 0 plus 8 next tokens, all reported.
    ASSERT_EQ(tokens.size(), 9u);
    EXPECT_EQ(std::vector<int>(tokens.begin() + 1, tokens.end()), seen);
    EXPECT_EQ(tokens[1], 9038);  // forced prompt token
}

TEST_F(Stories15MTest, SampledGenerationIsReproducibleAndKeepsThePrompt) {
    const Model model(kt::kModelPath);
    const std::vector<int> prompt = {Tokenizer::kBos, 9038, 2501};  // "Once upon"
    auto run = [&](std::uint64_t seed) {
        Transformer transformer(model);
        kestrel::Sampler sampler(model.config().vocab_size, 1.0f, 0.9f, seed);
        return kestrel::generate(transformer, prompt, 24, sampler);
    };
    const std::vector<int> a = run(42);
    ASSERT_GE(a.size(), 3u);
    EXPECT_EQ(std::vector<int>(a.begin(), a.begin() + 3), prompt);  // forced, not sampled
    EXPECT_EQ(run(42), a);
    EXPECT_NE(run(7), a);
}

TEST_F(Stories15MTest, GreedySamplerMatchesGenerateGreedy) {
    const Model model(kt::kModelPath);
    const std::vector<int> prompt = {Tokenizer::kBos, 9038};
    Transformer t1(model);
    Transformer t2(model);
    kestrel::Sampler greedy(model.config().vocab_size, 0.0f);
    EXPECT_EQ(kestrel::generate(t1, prompt, 32, greedy), kestrel::generate_greedy(t2, prompt, 32));
    kestrel::Sampler wrong_vocab(100, 0.0f);
    EXPECT_THROW(kestrel::generate(t1, prompt, 4, wrong_vocab), std::invalid_argument);
}

TEST_F(Stories15MTest, ForwardRejectsBadTokenAndPosition) {
    const Model model(kt::kModelPath);
    Transformer transformer(model);
    EXPECT_THROW(transformer.forward(-1, 0), std::out_of_range);
    EXPECT_THROW(transformer.forward(32000, 0), std::out_of_range);
    EXPECT_THROW(transformer.forward(1, 256), std::out_of_range);  // seq_len is 256
    EXPECT_THROW(kestrel::generate_greedy(transformer, {}, 4), std::invalid_argument);
}

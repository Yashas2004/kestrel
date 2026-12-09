#include "kestrel/transformer.hpp"

#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "golden.hpp"
#include "kestrel/model.hpp"
#include "kestrel/threading.hpp"
#include "kestrel/tokenizer.hpp"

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

TEST_F(Stories15MTest, ForwardRejectsBadTokenAndPosition) {
    const Model model(kt::kModelPath);
    Transformer transformer(model);
    EXPECT_THROW(transformer.forward(-1, 0), std::out_of_range);
    EXPECT_THROW(transformer.forward(32000, 0), std::out_of_range);
    EXPECT_THROW(transformer.forward(1, 256), std::out_of_range);  // seq_len is 256
    EXPECT_THROW(kestrel::generate_greedy(transformer, {}, 4), std::invalid_argument);
}

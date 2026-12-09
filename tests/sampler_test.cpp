#include "kestrel/sampler.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace {

// Expected values come from run.c's random_u32 / random_f32, compiled
// unchanged with gcc and seeded with 42 (and 1).
TEST(Rng, MatchesLlama2cRandomU32) {
    kestrel::Rng rng(42);
    EXPECT_EQ(rng.next_u32(), 1456360119u);
    EXPECT_EQ(rng.next_u32(), 3359763283u);
    EXPECT_EQ(rng.next_u32(), 3393612768u);
    EXPECT_EQ(rng.next_u32(), 4054632243u);
    EXPECT_EQ(rng.next_u32(), 3283045847u);
    EXPECT_EQ(rng.state(), 6045135835962859838ull);

    kestrel::Rng one(1);
    EXPECT_EQ(one.next_u32(), 1206177355u);
    EXPECT_EQ(one.next_u32(), 2882512552u);
    EXPECT_EQ(one.next_u32(), 3117485455u);
}

TEST(Rng, MatchesLlama2cRandomF32) {
    kestrel::Rng rng(42);
    EXPECT_EQ(rng.next_f32(), 0.339085221f);
    EXPECT_EQ(rng.next_f32(), 0.782255828f);
    EXPECT_EQ(rng.next_f32(), 0.790136993f);
    EXPECT_EQ(rng.next_f32(), 0.944042623f);
    EXPECT_EQ(rng.next_f32(), 0.764393628f);
}

TEST(Rng, F32IsInUnitInterval) {
    kestrel::Rng rng(12345);
    for (int i = 0; i < 100000; ++i) {
        const float f = rng.next_f32();
        ASSERT_GE(f, 0.0f);
        ASSERT_LT(f, 1.0f);
    }
}

// --- run.c's sampling functions -------------------------------------------

namespace ks = kestrel::sampling;

TEST(Softmax, NormalizesAndKeepsOrder) {
    std::vector<float> x = {1.0f, 2.0f, 3.0f, 3.0f};
    ks::softmax(x.data(), x.size());
    // e^-2, e^-1, 1, 1 over their sum.
    const double sum = std::exp(-2.0) + std::exp(-1.0) + 2.0;
    EXPECT_NEAR(x[0], std::exp(-2.0) / sum, 1e-7);
    EXPECT_NEAR(x[1], std::exp(-1.0) / sum, 1e-7);
    EXPECT_NEAR(x[2], 1.0 / sum, 1e-7);
    EXPECT_EQ(x[2], x[3]);
}

TEST(Softmax, LargeLogitsDoNotOverflow) {
    std::vector<float> x = {1000.0f, 999.0f};
    ks::softmax(x.data(), x.size());
    EXPECT_NEAR(x[0], 1.0 / (1.0 + std::exp(-1.0)), 1e-6);
    EXPECT_NEAR(x[0] + x[1], 1.0, 1e-6);
}

TEST(SampleMultinomial, PicksFirstIndexWhoseCdfExceedsCoin) {
    const std::vector<float> p = {0.25f, 0.25f, 0.5f};
    EXPECT_EQ(ks::sample_multinomial(p.data(), p.size(), 0.0f), 0);
    EXPECT_EQ(ks::sample_multinomial(p.data(), p.size(), 0.2499f), 0);
    EXPECT_EQ(ks::sample_multinomial(p.data(), p.size(), 0.25f), 1);  // strict <
    EXPECT_EQ(ks::sample_multinomial(p.data(), p.size(), 0.5f), 2);
    EXPECT_EQ(ks::sample_multinomial(p.data(), p.size(), 0.9999f), 2);
    // Probabilities that sum below coin: the last index, as run.c.
    const std::vector<float> low = {0.1f, 0.1f};
    EXPECT_EQ(ks::sample_multinomial(low.data(), low.size(), 0.5f), 1);
}

TEST(SampleTopP, SamplesOnlyFromTheNucleus) {
    // Sorted: 0.5 (1), 0.25 (2), 0.125 (3), 0.0625 (0), 0.0625 (4).
    // Running sum 0.5, 0.75 > 0.7: the nucleus is {1, 2}, total 0.75.
    const std::vector<float> p = {0.0625f, 0.5f, 0.25f, 0.125f, 0.0625f};
    std::vector<ks::ProbIndex> scratch(p.size());
    const float top_p = 0.7f;
    EXPECT_EQ(ks::sample_top_p(p.data(), p.size(), top_p, 0.0f, scratch.data()), 1);
    // coin scales by the nucleus sum: r = coin * 0.75, token 1 while r < 0.5.
    EXPECT_EQ(ks::sample_top_p(p.data(), p.size(), top_p, 0.66f, scratch.data()), 1);
    EXPECT_EQ(ks::sample_top_p(p.data(), p.size(), top_p, 0.67f, scratch.data()), 2);
    EXPECT_EQ(ks::sample_top_p(p.data(), p.size(), top_p, 0.9999f, scratch.data()), 2);
}

TEST(SampleTopP, EqualProbabilitiesStayInIndexOrder) {
    // run.c's qsort (glibc's merge sort) is stable; so is kestrel's sort.
    const std::vector<float> p = {0.25f, 0.25f, 0.25f, 0.25f};
    std::vector<ks::ProbIndex> scratch(p.size());
    // Running sum 0.25, 0.5, 0.75 > 0.6: nucleus {0, 1, 2}, total 0.75.
    EXPECT_EQ(ks::sample_top_p(p.data(), p.size(), 0.6f, 0.0f, scratch.data()), 0);
    EXPECT_EQ(ks::sample_top_p(p.data(), p.size(), 0.6f, 0.4f, scratch.data()), 1);
    EXPECT_EQ(ks::sample_top_p(p.data(), p.size(), 0.6f, 0.9999f, scratch.data()), 2);
}

TEST(SampleTopP, CutoffDropsTokensThatCannotBeInTheNucleus) {
    // cutoff = (1 - 0.9) / 3 = 0.0333 drops token 3 before sorting; the
    // running sum 0.5, 0.8, 0.98 > 0.9 makes the nucleus {0, 1, 2}.
    const std::vector<float> p = {0.5f, 0.3f, 0.18f, 0.02f};
    std::vector<ks::ProbIndex> scratch(p.size());
    for (float coin = 0.0f; coin < 1.0f; coin += 0.001f) {
        ASSERT_NE(ks::sample_top_p(p.data(), p.size(), 0.9f, coin, scratch.data()), 3);
    }
}

TEST(SampleTopP, NoCandidatesFallsBackToArgmax) {
    // top_p below 1/n with uniform probs: every prob is under the cutoff
    // (run.c reads out of bounds here).
    const std::vector<float> p = {0.25f, 0.25f, 0.25f, 0.25f};
    std::vector<ks::ProbIndex> scratch(p.size());
    EXPECT_EQ(ks::sample_top_p(p.data(), p.size(), 0.1f, 0.5f, scratch.data()), 0);
}

// --- Sampler ---------------------------------------------------------------

TEST(Sampler, TemperatureZeroIsArgmax) {
    const std::vector<float> logits = {0.5f, 3.0f, -1.0f, 3.0f};
    kestrel::Sampler sampler(logits.size(), 0.0f, 0.9f, 42);
    EXPECT_TRUE(sampler.greedy());
    for (int i = 0; i < 10; ++i) {
        EXPECT_EQ(sampler.sample(logits.data()), 1);  // first of the tied maxima
    }
}

TEST(Sampler, LeavesLogitsUnchanged) {
    const std::vector<float> logits = {0.5f, 3.0f, -1.0f};
    std::vector<float> copy = logits;
    kestrel::Sampler sampler(logits.size(), 0.7f, 0.9f, 42);
    sampler.sample(copy.data());
    EXPECT_EQ(copy, logits);
}

// The same composition as run.c's sample(), spelled out step by step.
TEST(Sampler, ComposesTemperatureSoftmaxCoinAndTopP) {
    const std::vector<float> logits = {1.0f, 2.5f, 0.0f, 2.0f, -3.0f};
    const float temperature = 0.8f;
    for (const float top_p : {0.0f, 0.5f, 0.9f, 1.0f}) {
        kestrel::Sampler sampler(logits.size(), temperature, top_p, 1234);
        kestrel::Rng rng(1234);
        for (int step = 0; step < 50; ++step) {
            std::vector<float> probs(logits.size());
            for (std::size_t i = 0; i < logits.size(); ++i) {
                probs[i] = logits[i] / temperature;
            }
            ks::softmax(probs.data(), probs.size());
            const float coin = rng.next_f32();
            std::vector<ks::ProbIndex> scratch(probs.size());
            const int expected =
                (top_p <= 0.0f || top_p >= 1.0f)
                    ? ks::sample_multinomial(probs.data(), probs.size(), coin)
                    : ks::sample_top_p(probs.data(), probs.size(), top_p, coin, scratch.data());
            ASSERT_EQ(sampler.sample(logits.data()), expected) << "top_p " << top_p;
        }
    }
}

TEST(Sampler, FrequenciesFollowTheDistribution) {
    // log-probabilities of 0.1, 0.2, 0.3, 0.4 at temperature 1, no top-p.
    const std::vector<float> logits = {std::log(0.1f), std::log(0.2f), std::log(0.3f),
                                       std::log(0.4f)};
    kestrel::Sampler sampler(logits.size(), 1.0f, 1.0f, 99);
    std::vector<int> counts(logits.size(), 0);
    const int n = 100000;
    for (int i = 0; i < n; ++i) {
        ++counts[static_cast<std::size_t>(sampler.sample(logits.data()))];
    }
    // Binomial standard deviation is at most sqrt(n / 4) = 158: allow 5 sigma.
    for (std::size_t i = 0; i < counts.size(); ++i) {
        EXPECT_NEAR(counts[i], n * 0.1 * static_cast<double>(i + 1), 800) << "token " << i;
    }
}

TEST(Sampler, SameSeedSameTokensDifferentSeedDifferentTokens) {
    std::vector<float> logits(100);
    for (std::size_t i = 0; i < logits.size(); ++i) {
        logits[i] = static_cast<float>(i % 7) * 0.3f;
    }
    auto run = [&](std::uint64_t seed) {
        kestrel::Sampler sampler(logits.size(), 1.0f, 0.9f, seed);
        std::vector<int> out;
        for (int i = 0; i < 64; ++i) {
            out.push_back(sampler.sample(logits.data()));
        }
        return out;
    };
    EXPECT_EQ(run(42), run(42));
    EXPECT_NE(run(42), run(43));
}

TEST(Sampler, RejectsBadSettings) {
    EXPECT_THROW(kestrel::Sampler(0, 1.0f, 0.9f, 1), std::invalid_argument);
    EXPECT_THROW(kestrel::Sampler(10, -0.1f, 0.9f, 1), std::invalid_argument);
    EXPECT_THROW(kestrel::Sampler(10, std::nanf(""), 0.9f, 1), std::invalid_argument);
    EXPECT_THROW(kestrel::Sampler(10, INFINITY, 0.9f, 1), std::invalid_argument);
    EXPECT_THROW(kestrel::Sampler(10, 1.0f, -0.1f, 1), std::invalid_argument);
    EXPECT_THROW(kestrel::Sampler(10, 1.0f, 1.1f, 1), std::invalid_argument);
    EXPECT_THROW(kestrel::Sampler(10, 1.0f, 0.9f, 0), std::invalid_argument);
    EXPECT_NO_THROW(kestrel::Sampler(10, 0.0f, 0.9f, 0));  // greedy needs no seed
}

}  // namespace

#include "kestrel/sampler.hpp"

#include <gtest/gtest.h>

#include <cstdint>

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

}  // namespace

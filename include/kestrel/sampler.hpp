#pragma once

#include <cstdint>

namespace kestrel {

// llama2.c's random number generator (run.c's random_u32 / random_f32): a
// xorshift64* generator. Reproduced bit for bit so that a seeded run of
// kestrel samples the same tokens as run.c with the same seed.
//
// The state must not be 0 (xorshift would then return 0 forever); run.c
// avoids that by replacing a seed of 0 with the current time.
class Rng {
   public:
    explicit Rng(std::uint64_t seed) : state_(seed) {}

    // run.c's random_u32().
    std::uint32_t next_u32() {
        state_ ^= state_ >> 12;
        state_ ^= state_ << 25;
        state_ ^= state_ >> 27;
        return static_cast<std::uint32_t>((state_ * 0x2545F4914F6CDD1Dull) >> 32);
    }

    // run.c's random_f32(): the top 24 bits of next_u32() as a float in
    // [0, 1), exactly representable.
    float next_f32() { return static_cast<float>(next_u32() >> 8) / 16777216.0f; }

    std::uint64_t state() const { return state_; }

   private:
    std::uint64_t state_;
};

}  // namespace kestrel

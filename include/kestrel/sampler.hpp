#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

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

// Index of the largest of n logits; the first one on ties (like run.c and
// llama.cpp's greedy sampler).
int argmax(const float* logits, std::size_t n);

// The building blocks of run.c's sample(), in its float arithmetic and
// operation order, so results are bit-identical given the same logits.
namespace sampling {

// run.c's softmax(): subtract the max, expf, a sequential float sum, divide.
void softmax(float* x, std::size_t n);

// run.c's sample_mult(): the first index whose running float sum of probs
// exceeds coin (in [0, 1)); n - 1 if rounding leaves the sum below coin.
int sample_multinomial(const float* probs, std::size_t n, float coin);

struct ProbIndex {
    float prob;
    int index;
};

// run.c's sample_topp(): nucleus sampling. Candidates below
// (1 - top_p) / (n - 1) are dropped (they cannot be in the nucleus), the
// rest sorted by descending probability, the list cut after the first
// element where the running sum exceeds top_p, and coin scaled by that sum.
// `scratch` must hold n entries.
//
// run.c sorts with qsort, which glibc implements as a stable merge sort, so
// equal probabilities stay in index order; std::stable_sort does the same.
int sample_top_p(const float* probs, std::size_t n, float top_p, float coin, ProbIndex* scratch);

}  // namespace sampling

// run.c's Sampler: chooses the next token from the logits.
//
//   temperature == 0       greedy: argmax (first index on ties). The RNG is
//                          not used.
//   temperature > 0        logits / temperature, softmax, draw one coin
//                          from the RNG, then
//     top_p <= 0 or >= 1   sample from the whole distribution;
//     otherwise            nucleus (top-p) sampling.
//
// Exactly one RNG draw per sampled token, as in run.c, so the same seed,
// settings and logits give the same tokens as run.c.
class Sampler {
   public:
    // Throws std::invalid_argument for vocab_size 0, a negative or
    // non-finite temperature, top_p outside [0, 1], or seed 0 when sampling.
    Sampler(std::size_t vocab_size, float temperature = 0.0f, float top_p = 0.9f,
            std::uint64_t seed = 1);

    // Picks the next token from vocab_size logits (left unchanged; they are
    // copied first).
    int sample(const float* logits);

    bool greedy() const { return temperature_ == 0.0f; }
    float temperature() const { return temperature_; }
    float top_p() const { return top_p_; }
    std::size_t vocab_size() const { return vocab_size_; }

   private:
    std::size_t vocab_size_;
    float temperature_;
    float top_p_;
    Rng rng_;
    std::vector<float> probs_;
    std::vector<sampling::ProbIndex> candidates_;
};

}  // namespace kestrel

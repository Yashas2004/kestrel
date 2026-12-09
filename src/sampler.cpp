#include "kestrel/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace kestrel {

int argmax(const float* logits, std::size_t n) {
    std::size_t best = 0;
    for (std::size_t i = 1; i < n; ++i) {
        if (logits[i] > logits[best]) {
            best = i;
        }
    }
    return static_cast<int>(best);
}

namespace sampling {

void softmax(float* x, std::size_t n) {
    float max_val = x[0];
    for (std::size_t i = 1; i < n; ++i) {
        if (x[i] > max_val) {
            max_val = x[i];
        }
    }
    float sum = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        x[i] = std::exp(x[i] - max_val);  // the float overload: expf, as run.c
        sum += x[i];
    }
    for (std::size_t i = 0; i < n; ++i) {
        x[i] /= sum;
    }
}

int sample_multinomial(const float* probs, std::size_t n, float coin) {
    float cdf = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        cdf += probs[i];
        if (coin < cdf) {
            return static_cast<int>(i);
        }
    }
    return static_cast<int>(n - 1);  // rounding left the sum below coin
}

int sample_top_p(const float* probs, std::size_t n, float top_p, float coin, ProbIndex* scratch) {
    // run.c computes (1.0f - topp) / (n - 1) with int n converted to float.
    const float cutoff = (1.0f - top_p) / static_cast<float>(static_cast<int>(n) - 1);
    std::size_t n0 = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (probs[i] >= cutoff) {
            scratch[n0].index = static_cast<int>(i);
            scratch[n0].prob = probs[i];
            ++n0;
        }
    }
    if (n0 == 0) {
        // Possible only when top_p <= 1/n with nearly uniform probs (or
        // n == 1); run.c then reads before its buffer. The most likely token
        // is in every nucleus, so return it.
        return argmax(probs, n);
    }
    std::stable_sort(scratch, scratch + n0,
                     [](const ProbIndex& a, const ProbIndex& b) { return a.prob > b.prob; });

    float cumulative_prob = 0.0f;
    std::size_t last = n0 - 1;  // rounding: if the sum never exceeds top_p, keep all
    for (std::size_t i = 0; i < n0; ++i) {
        cumulative_prob += scratch[i].prob;
        if (cumulative_prob > top_p) {
            last = i;
            break;
        }
    }

    const float r = coin * cumulative_prob;
    float cdf = 0.0f;
    for (std::size_t i = 0; i <= last; ++i) {
        cdf += scratch[i].prob;
        if (r < cdf) {
            return scratch[i].index;
        }
    }
    return scratch[last].index;  // rounding
}

}  // namespace sampling

Sampler::Sampler(std::size_t vocab_size, float temperature, float top_p, std::uint64_t seed)
    : vocab_size_(vocab_size), temperature_(temperature), top_p_(top_p), rng_(seed) {
    if (vocab_size == 0) {
        throw std::invalid_argument("Sampler: vocab_size must be positive");
    }
    if (!std::isfinite(temperature) || temperature < 0.0f) {
        throw std::invalid_argument("Sampler: temperature must be finite and >= 0, got " +
                                    std::to_string(temperature));
    }
    if (!(top_p >= 0.0f && top_p <= 1.0f)) {
        throw std::invalid_argument("Sampler: top_p must be in [0, 1], got " +
                                    std::to_string(top_p));
    }
    if (!greedy()) {
        if (seed == 0) {
            throw std::invalid_argument("Sampler: seed must be nonzero (xorshift state)");
        }
        probs_.resize(vocab_size);
        candidates_.resize(vocab_size);
    }
}

int Sampler::sample(const float* logits) {
    if (greedy()) {
        return argmax(logits, vocab_size_);
    }
    for (std::size_t i = 0; i < vocab_size_; ++i) {
        probs_[i] = logits[i] / temperature_;  // run.c divides, not multiplies by 1/t
    }
    sampling::softmax(probs_.data(), vocab_size_);
    const float coin = rng_.next_f32();
    if (top_p_ <= 0.0f || top_p_ >= 1.0f) {
        return sampling::sample_multinomial(probs_.data(), vocab_size_, coin);
    }
    return sampling::sample_top_p(probs_.data(), vocab_size_, top_p_, coin, candidates_.data());
}

}  // namespace kestrel

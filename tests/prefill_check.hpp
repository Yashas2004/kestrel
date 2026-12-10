#pragma once

// Checks that Transformer::prefill() gives exactly the logits of feeding the
// same tokens through forward() one at a time, and leaves the KV cache in
// exactly the same state.

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "kestrel/sampler.hpp"
#include "kestrel/transformer.hpp"

namespace kestrel::test {

// Whether two logit vectors are equal bit for bit.
inline bool same_bits(const float* a, const float* b, std::size_t n) {
    return std::memcmp(a, b, n * sizeof(float)) == 0;
}

// Feeds `tokens` into `reference` with forward() and into `batched` with
// prefill(): tokens[0, split) in one call and tokens[split, end) in a second
// (split 0: one call), so a prefill that starts past position 0 is covered.
// Then both decode `extra` greedy steps with forward(), which reads every
// cache entry the prefill wrote. All logits must match bit for bit.
inline void expect_prefill_matches_forward(Transformer& reference, Transformer& batched,
                                           const std::vector<int>& tokens, std::size_t split,
                                           std::size_t extra) {
    const std::size_t vocab = reference.config().vocab_size;
    const float* expected = nullptr;
    for (std::size_t pos = 0; pos < tokens.size(); ++pos) {
        expected = reference.forward(tokens[pos], pos);
    }
    const float* actual = nullptr;
    if (split > 0) {
        batched.prefill(tokens.data(), split, 0);
    }
    actual = batched.prefill(tokens.data() + split, tokens.size() - split, split);
    ASSERT_TRUE(same_bits(actual, expected, vocab))
        << "logits after prefill of " << tokens.size() << " tokens (split " << split << ", batch "
        << batched.max_batch() << ")";

    std::size_t pos = tokens.size();
    for (std::size_t step = 0; step < extra; ++step, ++pos) {
        const int next = argmax(expected, vocab);
        expected = reference.forward(next, pos);
        actual = batched.forward(next, pos);
        ASSERT_TRUE(same_bits(actual, expected, vocab))
            << "decode step " << step << " after prefill (split " << split << ", batch "
            << batched.max_batch() << ")";
    }
}

}  // namespace kestrel::test

#include "kestrel/llama_ops.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "kestrel/ops.hpp"
#include "kestrel/quant.hpp"
#include "kestrel/tensor.hpp"
#include "kestrel/threading.hpp"

using kestrel::Tensor;
using kestrel::ops::KVCache;
using Shape = Tensor::Shape;
namespace ops = kestrel::ops;

namespace {

constexpr float kTol = 1e-5f;

Tensor random_tensor(const Shape& shape, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    Tensor t(shape);
    for (std::size_t i = 0; i < t.numel(); ++i) {
        t.data()[i] = dist(rng);
    }
    return t;
}

void expect_all_near(const Tensor& actual, const std::vector<float>& expected, float tol = kTol) {
    ASSERT_EQ(actual.numel(), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(actual.data()[i], expected[i], tol) << "element " << i;
    }
}

// Restores the thread count when a test ends.
class ThreadCountGuard {
   public:
    ThreadCountGuard() : saved_(kestrel::get_num_threads()) {}
    ~ThreadCountGuard() { kestrel::set_num_threads(saved_); }
    ThreadCountGuard(const ThreadCountGuard&) = delete;
    ThreadCountGuard& operator=(const ThreadCountGuard&) = delete;

   private:
    int saved_;
};

// --- Naive references (tests only) -------------------------------------------------

// RoPE written a different way: treat each pair as a complex number
// x0 + i*x1 and multiply by e^(i * angle), all in double.
Tensor rope_naive(const Tensor& x, std::size_t pos, float theta) {
    const std::size_t n_heads = x.shape()[0];
    const std::size_t head_dim = x.shape()[1];
    Tensor out(x.shape());
    for (std::size_t h = 0; h < n_heads; ++h) {
        for (std::size_t pair = 0; pair < head_dim / 2; ++pair) {
            const double freq =
                std::pow(static_cast<double>(theta),
                         -2.0 * static_cast<double>(pair) / static_cast<double>(head_dim));
            const std::complex<double> rotation = std::polar(1.0, static_cast<double>(pos) * freq);
            const std::complex<double> value(x.at({h, 2 * pair}), x.at({h, 2 * pair + 1}));
            const std::complex<double> rotated = value * rotation;
            out.at({h, 2 * pair}) = static_cast<float>(rotated.real());
            out.at({h, 2 * pair + 1}) = static_cast<float>(rotated.imag());
        }
    }
    return out;
}

// Attention from the general ops: for each head, gather K and V for its kv
// head, then scores = q_h * K^T / sqrt(d) with matmul_naive, softmax, and
// out_h = probs * V with matmul_naive.
Tensor attention_naive(const Tensor& q, const KVCache& cache, std::size_t layer, std::size_t pos) {
    const std::size_t n_heads = q.shape()[0];
    const std::size_t head_dim = q.shape()[1];
    const std::size_t n_kv_heads = cache.n_kv_heads();
    const std::size_t group = n_heads / n_kv_heads;
    const std::size_t seq_len = pos + 1;
    const Tensor keys = cache.read_keys(layer, pos);      // [seq, kv_heads, d]
    const Tensor values = cache.read_values(layer, pos);  // [seq, kv_heads, d]
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    Tensor out(Shape{n_heads, head_dim});
    for (std::size_t h = 0; h < n_heads; ++h) {
        const std::size_t g = h / group;

        Tensor q_h(Shape{1, head_dim});
        for (std::size_t d = 0; d < head_dim; ++d) {
            q_h.at({0, d}) = q.at({h, d});
        }
        Tensor k_transposed(Shape{head_dim, seq_len});
        Tensor v(Shape{seq_len, head_dim});
        for (std::size_t t = 0; t < seq_len; ++t) {
            for (std::size_t d = 0; d < head_dim; ++d) {
                k_transposed.at({d, t}) = keys.at({t, g, d});
                v.at({t, d}) = values.at({t, g, d});
            }
        }

        Tensor scores = ops::matmul_naive(q_h, k_transposed);  // [1, seq]
        for (std::size_t t = 0; t < seq_len; ++t) {
            scores.data()[t] *= scale;
        }
        const Tensor probs = ops::softmax(scores);
        const Tensor out_h = ops::matmul_naive(probs, v);  // [1, d]
        for (std::size_t d = 0; d < head_dim; ++d) {
            out.at({h, d}) = out_h.at({0, d});
        }
    }
    return out;
}

// Fills positions 0..pos of `layer` with random keys and values.
void fill_cache(KVCache& cache, std::size_t layer, std::size_t pos, unsigned seed) {
    const Shape kv_shape{cache.n_kv_heads(), cache.head_dim()};
    for (std::size_t t = 0; t <= pos; ++t) {
        cache.write(layer, t, random_tensor(kv_shape, seed + 2 * t),
                    random_tensor(kv_shape, seed + 2 * t + 1));
    }
}

}  // namespace

// --- RoPE ------------------------------------------------------------------------

TEST(Rope, PositionZeroIsIdentity) {
    Tensor x(Shape{2, 4}, {1, 2, 3, 4, -5, 6, -7, 8});
    ops::rope(x, 0, 4);
    expect_all_near(x, {1, 2, 3, 4, -5, 6, -7, 8});
}

TEST(Rope, PositionOneMatchesHandComputedValues) {
    // head_dim = 4 gives two pairs per head:
    //   pair 0: freq = 1 / 10000^(0/4) = 1     -> angle 1 rad
    //           cos 1 = 0.5403023, sin 1 = 0.8414710
    //   pair 1: freq = 1 / 10000^(2/4) = 0.01  -> angle 0.01 rad
    //           cos 0.01 = 0.9999500, sin 0.01 = 0.0099998
    // Rotation: (x0, x1) -> (x0 cos - x1 sin, x0 sin + x1 cos)
    //   (1, 2) -> (0.5403023 - 1.6829420, 0.8414710 + 1.0806046)
    //          =  (-1.1426397, 1.9220756)
    //   (3, 4) -> (2.9998500 - 0.0399993, 0.0299995 + 3.9998000)
    //          =  (2.9598507, 4.0297995)
    Tensor x(Shape{1, 4}, {1, 2, 3, 4});
    ops::rope(x, 1, 4);
    expect_all_near(x, {-1.1426397f, 1.9220756f, 2.9598507f, 4.0297995f});
}

TEST(Rope, PreservesEachPairNorm) {
    // A rotation never changes length, so |(x0, x1)| must be the same before
    // and after, for every pair of every head.
    const Tensor before = random_tensor({4, 64}, 1);
    Tensor after = before;
    ops::rope(after, 123, 64);
    for (std::size_t h = 0; h < 4; ++h) {
        for (std::size_t i = 0; i < 64; i += 2) {
            const float norm_before = std::hypot(before.at({h, i}), before.at({h, i + 1}));
            const float norm_after = std::hypot(after.at({h, i}), after.at({h, i + 1}));
            EXPECT_NEAR(norm_after, norm_before, kTol) << "head " << h << " pair " << i / 2;
        }
    }
}

TEST(Rope, MatchesComplexReference) {
    for (std::size_t pos : {1u, 7u, 100u, 4095u}) {
        SCOPED_TRACE("pos " + std::to_string(pos));
        const Tensor x = random_tensor({8, 128}, 2);
        Tensor actual = x;
        ops::rope(actual, pos, 128);
        const Tensor expected = rope_naive(x, pos, 10000.0f);
        for (std::size_t i = 0; i < x.numel(); ++i) {
            ASSERT_NEAR(actual.data()[i], expected.data()[i], kTol) << "element " << i;
        }
    }
}

TEST(Rope, RejectsBadShapes) {
    Tensor x(Shape{2, 4});
    EXPECT_THROW(ops::rope(x, 0, 8), std::invalid_argument);  // head_dim mismatch
    Tensor odd(Shape{2, 3});
    EXPECT_THROW(ops::rope(odd, 0, 3), std::invalid_argument);  // odd head_dim
    Tensor flat(Shape{8});
    EXPECT_THROW(ops::rope(flat, 0, 8), std::invalid_argument);  // not 2D
}

// --- KV cache ----------------------------------------------------------------------

TEST(KVCache, WriteThenReadRoundTrips) {
    KVCache cache(3, 5, 2, 4);  // 3 layers, 5 positions, 2 kv heads, head_dim 4
    const Tensor k = random_tensor({2, 4}, 10);
    const Tensor v = random_tensor({2, 4}, 11);
    cache.write(1, 3, k, v);

    const float* k_read = cache.key_at(1, 3);
    const float* v_read = cache.value_at(1, 3);
    for (std::size_t i = 0; i < 8; ++i) {
        EXPECT_EQ(k_read[i], k.data()[i]);
        EXPECT_EQ(v_read[i], v.data()[i]);
    }

    // read_keys returns positions 0..3; only position 3 was written.
    const Tensor keys = cache.read_keys(1, 3);
    EXPECT_EQ(keys.shape(), (Shape{4, 2, 4}));
    for (std::size_t g = 0; g < 2; ++g) {
        for (std::size_t d = 0; d < 4; ++d) {
            EXPECT_EQ(keys.at({3, g, d}), k.at({g, d}));
            EXPECT_EQ(keys.at({0, g, d}), 0.0f);
        }
    }
}

TEST(KVCache, WritesDoNotLeakIntoOtherSlots) {
    KVCache cache(2, 3, 1, 2);
    cache.write(0, 1, Tensor::full({1, 2}, 5.0f), Tensor::full({1, 2}, 6.0f));
    // Neighbouring position and the same position in the other layer stay zero.
    EXPECT_EQ(cache.key_at(0, 0)[1], 0.0f);
    EXPECT_EQ(cache.key_at(0, 2)[0], 0.0f);
    EXPECT_EQ(cache.key_at(1, 1)[0], 0.0f);
    EXPECT_EQ(cache.value_at(1, 1)[1], 0.0f);
    EXPECT_EQ(cache.key_at(0, 1)[1], 5.0f);
    EXPECT_EQ(cache.value_at(0, 1)[0], 6.0f);
}

TEST(KVCache, RejectsBadIndicesAndShapes) {
    KVCache cache(2, 3, 1, 2);
    const Tensor kv(Shape{1, 2});
    EXPECT_THROW(cache.write(2, 0, kv, kv), std::out_of_range);
    EXPECT_THROW(cache.write(0, 3, kv, kv), std::out_of_range);
    EXPECT_THROW(cache.write(0, 0, Tensor(Shape{2, 2}), kv), std::invalid_argument);
    EXPECT_THROW(cache.key_at(0, 3), std::out_of_range);
    EXPECT_THROW(cache.read_values(5, 0), std::out_of_range);
}

TEST(KVCache, F16StoresHalfBitsAndHalvesMemory) {
    KVCache f32(3, 5, 2, 4);
    KVCache f16(3, 5, 2, 4, ops::KVType::F16);
    EXPECT_EQ(f32.type(), ops::KVType::F32);
    EXPECT_EQ(f16.type(), ops::KVType::F16);
    EXPECT_EQ(f32.bytes(), 2u * 3 * 5 * 2 * 4 * sizeof(float));
    EXPECT_EQ(f16.bytes(), f32.bytes() / 2);

    // Exactly representable values come back unchanged; 1 + 2^-12 is halfway
    // between two halves and rounds to even (1.0); 70000 overflows to inf.
    const Tensor k(Shape{2, 4}, {1.0f, -2.5f, 0.0f, 65504.0f, 1.0f + 0x1.0p-12f, 0.1f, 70000.0f,
                                 -0x1.0p-24f});
    const Tensor v = random_tensor({2, 4}, 12);
    f16.write(1, 3, k, v);

    const std::uint16_t* k_bits = f16.key_at_f16(1, 3);
    const std::uint16_t* v_bits = f16.value_at_f16(1, 3);
    for (std::size_t i = 0; i < 8; ++i) {
        EXPECT_EQ(k_bits[i], kestrel::fp32_to_fp16(k.data()[i])) << "key " << i;
        EXPECT_EQ(v_bits[i], kestrel::fp32_to_fp16(v.data()[i])) << "value " << i;
    }
    EXPECT_EQ(k_bits[0], 0x3C00);
    EXPECT_EQ(k_bits[3], 0x7BFF);
    EXPECT_EQ(k_bits[4], 0x3C00);
    EXPECT_EQ(k_bits[6], 0x7C00);

    // read_keys / read_values convert back to float; unwritten slots are 0.
    const Tensor keys = f16.read_keys(1, 3);
    const Tensor values = f16.read_values(1, 3);
    EXPECT_EQ(keys.shape(), (Shape{4, 2, 4}));
    for (std::size_t i = 0; i < 8; ++i) {
        EXPECT_EQ(keys.data()[3 * 8 + i], kestrel::fp16_to_fp32(k_bits[i])) << "key " << i;
        EXPECT_EQ(values.data()[3 * 8 + i], kestrel::fp16_to_fp32(v_bits[i])) << "value " << i;
        EXPECT_EQ(keys.data()[i], 0.0f);
    }
    EXPECT_EQ(keys.at({3, 0, 1}), -2.5f);
    EXPECT_TRUE(std::isinf(keys.at({3, 1, 2})));
    // Relative rounding error of a normal half is at most 2^-11.
    for (std::size_t i = 0; i < 8; ++i) {
        EXPECT_LE(std::fabs(values.data()[3 * 8 + i] - v.data()[i]),
                  std::fabs(v.data()[i]) * 0x1.0p-11f);
    }
}

TEST(KVCache, ViewsOfTheWrongTypeThrow) {
    const KVCache f32(1, 2, 1, 2);
    const KVCache f16(1, 2, 1, 2, ops::KVType::F16);
    EXPECT_THROW(f32.key_at_f16(0, 0), std::logic_error);
    EXPECT_THROW(f32.value_at_f16(0, 0), std::logic_error);
    EXPECT_THROW(f16.key_at(0, 0), std::logic_error);
    EXPECT_THROW(f16.value_at(0, 0), std::logic_error);
    EXPECT_THROW(f16.key_at_f16(0, 2), std::out_of_range);
    EXPECT_STREQ(ops::kv_type_name(ops::KVType::F16), "f16");
    EXPECT_STREQ(ops::kv_type_name(ops::KVType::F32), "f32");
}

// --- Attention ---------------------------------------------------------------------

struct AttentionCase {
    std::size_t n_heads;
    std::size_t n_kv_heads;
    std::size_t head_dim;
    std::size_t pos;
};

void check_attention(const AttentionCase& c, unsigned seed,
                     ops::KVType type = ops::KVType::F32) {
    SCOPED_TRACE("heads " + std::to_string(c.n_heads) + ", kv heads " +
                 std::to_string(c.n_kv_heads) + ", head_dim " + std::to_string(c.head_dim) +
                 ", pos " + std::to_string(c.pos) + ", " + ops::kv_type_name(type));
    ThreadCountGuard guard;
    const int max_threads = kestrel::get_num_threads();

    KVCache cache(2, c.pos + 4, c.n_kv_heads, c.head_dim, type);
    const std::size_t layer = 1;
    fill_cache(cache, layer, c.pos, seed);
    const Tensor q = random_tensor({c.n_heads, c.head_dim}, seed + 1000);
    const Tensor expected = attention_naive(q, cache, layer, c.pos);

    kestrel::set_num_threads(1);
    const Tensor single = ops::attention(q, cache, layer, c.pos, c.n_kv_heads);

    for (int threads : {1, max_threads}) {
        SCOPED_TRACE(std::to_string(threads) + " threads");
        kestrel::set_num_threads(threads);
        const Tensor actual = ops::attention(q, cache, layer, c.pos, c.n_kv_heads);
        ASSERT_EQ(actual.shape(), (Shape{c.n_heads, c.head_dim}));
        for (std::size_t i = 0; i < expected.numel(); ++i) {
            ASSERT_NEAR(actual.data()[i], expected.data()[i], kTol) << "element " << i;
            // Each head is computed by one thread, so threads change nothing.
            ASSERT_EQ(actual.data()[i], single.data()[i]) << "element " << i;
        }
    }
}

TEST(Attention, MatchesNaiveWithEqualHeads) {
    for (std::size_t pos : {0u, 1u, 7u}) {
        check_attention({4, 4, 16, pos}, 100);
    }
}

TEST(Attention, MatchesNaiveWithGroupedQueryHeads) {
    for (std::size_t pos : {0u, 1u, 7u}) {
        check_attention({8, 2, 16, pos}, 200);
    }
}

TEST(Attention, MatchesNaiveWhenThreaded) {
    // Large enough to pass the threading threshold:
    // 2 * 32 heads * 201 positions * 64 = 823,296 multiply-adds.
    check_attention({32, 8, 64, 200}, 300);
}

TEST(Attention, F16CacheMatchesNaive) {
    // The naive reference reads the cache through read_keys / read_values,
    // which convert fp16 to float, so this checks the F16 path on its own.
    for (std::size_t pos : {0u, 1u, 7u}) {
        check_attention({8, 2, 16, pos}, 500, ops::KVType::F16);
    }
    check_attention({32, 8, 64, 200}, 600, ops::KVType::F16);  // threaded
}

// Writes the same random keys and values for positions 0..pos into each cache.
void fill_caches(std::vector<KVCache*> caches, std::size_t layer, std::size_t pos,
                 unsigned seed, bool round_to_f16 = false) {
    const Shape kv_shape{caches[0]->n_kv_heads(), caches[0]->head_dim()};
    for (std::size_t t = 0; t <= pos; ++t) {
        Tensor k = random_tensor(kv_shape, seed + 2 * t);
        Tensor v = random_tensor(kv_shape, seed + 2 * t + 1);
        if (round_to_f16) {
            for (std::size_t i = 0; i < k.numel(); ++i) {
                k.data()[i] = kestrel::fp16_to_fp32(kestrel::fp32_to_fp16(k.data()[i]));
                v.data()[i] = kestrel::fp16_to_fp32(kestrel::fp32_to_fp16(v.data()[i]));
            }
        }
        for (KVCache* cache : caches) {
            cache->write(layer, t, k, v);
        }
    }
}

TEST(Attention, F16CacheEqualsF32CacheOfTheRoundedValues) {
    // Attention converts each fp16 row to f32 and then does exactly the f32
    // arithmetic, so given keys and values that are already fp16 values the
    // two cache types must agree bit for bit, at any thread count.
    ThreadCountGuard guard;
    const int max_threads = kestrel::get_num_threads();
    for (const AttentionCase& c : {AttentionCase{4, 4, 16, 0}, AttentionCase{8, 2, 16, 9},
                                   AttentionCase{32, 4, 64, 200}}) {
        SCOPED_TRACE("heads " + std::to_string(c.n_heads) + ", pos " + std::to_string(c.pos));
        KVCache f32(1, c.pos + 1, c.n_kv_heads, c.head_dim);
        KVCache f16(1, c.pos + 1, c.n_kv_heads, c.head_dim, ops::KVType::F16);
        fill_caches({&f32, &f16}, 0, c.pos, 700, true);
        const Tensor q = random_tensor({c.n_heads, c.head_dim}, 701);
        for (int threads : {1, max_threads}) {
            kestrel::set_num_threads(threads);
            const Tensor expected = ops::attention(q, f32, 0, c.pos, c.n_kv_heads);
            const Tensor actual = ops::attention(q, f16, 0, c.pos, c.n_kv_heads);
            for (std::size_t i = 0; i < expected.numel(); ++i) {
                ASSERT_EQ(actual.data()[i], expected.data()[i])
                    << "element " << i << ", " << threads << " threads";
            }
        }
    }
}

TEST(Attention, F16CacheIsWithinTheRoundingBoundOfF32Cache) {
    // With unrounded keys and values, the F16 result differs from the F32 one
    // only through fp16 rounding, which is bounded per element by
    //   |x16 - x| <= u |x| + s,  u = 2^-11 (half unit roundoff), s = 2^-25
    // (half the smallest subnormal step, covering tiny values). For head h:
    //   score error  |ds_t| <= sum_d |q_d| (u |k_td| + s) / sqrt(D) =: e_t,
    //                 E = max_t e_t;
    //   softmax: every weight changes by a factor in [e^-2E, e^2E], so
    //                 sum_t |dw_t| <= e^2E - 1;
    //   output: o16 - o = sum_t dw_t v16_t + sum_t w_t (v16_t - v_t), so
    //                 |do_d| <= (e^2E - 1) max_t |v16_td| + max_t (u |v_td| + s).
    // Both runs also make ordinary f32 rounding errors, covered by kTol as in
    // the f32-vs-naive tests. The bound is computed from the data per head.
    const AttentionCase c{32, 4, 64, 300};
    KVCache f32(1, c.pos + 1, c.n_kv_heads, c.head_dim);
    KVCache f16(1, c.pos + 1, c.n_kv_heads, c.head_dim, ops::KVType::F16);
    fill_caches({&f32, &f16}, 0, c.pos, 800);
    // Spread q's scale so some heads have sharp softmaxes and some flat ones.
    Tensor q = random_tensor({c.n_heads, c.head_dim}, 801);
    for (std::size_t h = 0; h < c.n_heads; ++h) {
        for (std::size_t d = 0; d < c.head_dim; ++d) {
            q.at({h, d}) *= 0.5f + static_cast<float>(h);
        }
    }

    const Tensor expected = ops::attention(q, f32, 0, c.pos, c.n_kv_heads);
    const Tensor actual = ops::attention(q, f16, 0, c.pos, c.n_kv_heads);
    const Tensor keys = f32.read_keys(0, c.pos);
    const Tensor values = f32.read_values(0, c.pos);
    const Tensor values16 = f16.read_values(0, c.pos);
    const double u = 0x1.0p-11;
    const double s = 0x1.0p-25;

    double max_error = 0.0;
    for (std::size_t h = 0; h < c.n_heads; ++h) {
        const std::size_t g = h / (c.n_heads / c.n_kv_heads);
        double big_e = 0.0;
        double max_v16 = 0.0;
        double max_v_err = 0.0;
        for (std::size_t t = 0; t <= c.pos; ++t) {
            double e_t = 0.0;
            for (std::size_t d = 0; d < c.head_dim; ++d) {
                e_t += std::fabs(q.at({h, d})) * (u * std::fabs(keys.at({t, g, d})) + s);
                max_v16 = std::max(max_v16, static_cast<double>(std::fabs(values16.at({t, g, d}))));
                max_v_err = std::max(max_v_err, u * std::fabs(values.at({t, g, d})) + s);
            }
            big_e = std::max(big_e, e_t / std::sqrt(static_cast<double>(c.head_dim)));
        }
        const double bound = std::expm1(2.0 * big_e) * max_v16 + max_v_err + kTol;
        for (std::size_t d = 0; d < c.head_dim; ++d) {
            const double error = std::fabs(actual.at({h, d}) - expected.at({h, d}));
            max_error = std::max(max_error, error);
            ASSERT_LE(error, bound) << "head " << h << " element " << d;
        }
    }
    // fp16 rounding really happened (the caches are not secretly equal).
    EXPECT_GT(max_error, 0.0);
}

TEST(Attention, AtPositionZeroReturnsTheOnlyValue) {
    // With one position, softmax gives it weight 1, so every query head
    // returns exactly the value vector of its kv head.
    KVCache cache(1, 4, 2, 8);
    const Tensor v = random_tensor({2, 8}, 400);
    cache.write(0, 0, random_tensor({2, 8}, 401), v);
    const Tensor out = ops::attention(random_tensor({4, 8}, 402), cache, 0, 0, 2);
    for (std::size_t h = 0; h < 4; ++h) {
        for (std::size_t d = 0; d < 8; ++d) {
            EXPECT_NEAR(out.at({h, d}), v.at({h / 2, d}), kTol) << "head " << h;
        }
    }
}

TEST(Attention, RejectsBadArguments) {
    KVCache cache(1, 4, 2, 8);
    EXPECT_THROW(ops::attention(Tensor(Shape{3, 8}), cache, 0, 0, 2),
                 std::invalid_argument);  // 3 heads, not a multiple of 2
    EXPECT_THROW(ops::attention(Tensor(Shape{4, 4}), cache, 0, 0, 2),
                 std::invalid_argument);  // wrong head_dim
    EXPECT_THROW(ops::attention(Tensor(Shape{4, 8}), cache, 0, 0, 4),
                 std::invalid_argument);  // n_kv_heads differs from cache
    EXPECT_THROW(ops::attention(Tensor(Shape{4, 8}), cache, 0, 4, 2),
                 std::out_of_range);  // pos past max_seq_len
    EXPECT_THROW(ops::attention(Tensor(Shape{4, 8}), cache, 1, 0, 2),
                 std::out_of_range);  // no layer 1
}

// --- SwiGLU ------------------------------------------------------------------------

TEST(Swiglu, MatchesHandComputedValues) {
    // silu(g) * u with silu(g) = g / (1 + e^-g):
    //   silu(0)  * 5    = 0
    //   silu(1)  * 2    = 0.7310586 * 2    =  1.4621172
    //   silu(-1) * 3    = -0.2689414 * 3   = -0.8068243
    //   silu(2)  * -0.5 = 1.7615942 * -0.5 = -0.8807971
    const Tensor gate(Shape{2, 2}, {0, 1, -1, 2});
    const Tensor up(Shape{2, 2}, {5, 2, 3, -0.5f});
    expect_all_near(ops::swiglu(gate, up), {0.0f, 1.4621172f, -0.8068243f, -0.8807971f});
}

TEST(Swiglu, MatchesSiluTimesUp) {
    const Tensor gate = random_tensor({3, 50}, 500);
    const Tensor up = random_tensor({3, 50}, 501);
    const Tensor expected = ops::mul(ops::silu(gate), up);
    const Tensor actual = ops::swiglu(gate, up);
    for (std::size_t i = 0; i < expected.numel(); ++i) {
        ASSERT_NEAR(actual.data()[i], expected.data()[i], kTol) << "element " << i;
    }
}

TEST(Swiglu, RejectsShapeMismatch) {
    EXPECT_THROW(ops::swiglu(Tensor(Shape{2, 3}), Tensor(Shape{3, 2})), std::invalid_argument);
}

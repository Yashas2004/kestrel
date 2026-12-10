#include "kestrel/quant.hpp"

#include <gtest/gtest.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

#include "kestrel/ops.hpp"
#include "kestrel/threading.hpp"

namespace {

using kestrel::BlockQ4_0;
using kestrel::BlockQ6_K;
using kestrel::BlockQ8_0;
using kestrel::BlockQ8_K;
using kestrel::kQ8_0BlockValues;
namespace ops = kestrel::ops;

std::uint32_t bits_of(float f) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    return bits;
}

float float_of(std::uint32_t bits) {
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

std::vector<float> random_floats(std::size_t n, unsigned seed, float scale = 1.0f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> values(n);
    for (float& v : values) {
        v = dist(rng);
    }
    return values;
}

// Random blocks with scales in a realistic range. Quants cover all of
// [-128, 127]: weights read from a file may contain -128 even though
// quantize_row_q8_0 never produces it.
std::vector<BlockQ8_0> random_blocks(std::size_t n_blocks, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> quant(-128, 127);
    std::uniform_real_distribution<float> scale(1e-4f, 1e-1f);
    std::vector<BlockQ8_0> blocks(n_blocks);
    for (BlockQ8_0& block : blocks) {
        block.d = kestrel::fp32_to_fp16(scale(rng));
        for (std::int8_t& q : block.qs) {
            q = static_cast<std::int8_t>(quant(rng));
        }
    }
    return blocks;
}

// The arithmetic of ggml's ggml_vec_dot_q8_0_q8_0 written out plainly: eight
// lanes, each taking the integer sum of 4 products per block, scaled and
// accumulated with fma, added at the end in hsum_float_8's order.
float reference_dot(const BlockQ8_0* x, const BlockQ8_0* y, std::size_t n_blocks) {
    float lanes[8] = {};
    for (std::size_t b = 0; b < n_blocks; ++b) {
        const float d = kestrel::fp16_to_fp32(x[b].d) * kestrel::fp16_to_fp32(y[b].d);
        for (std::size_t lane = 0; lane < 8; ++lane) {
            int sum = 0;
            for (std::size_t k = 0; k < 4; ++k) {
                sum += x[b].qs[lane * 4 + k] * y[b].qs[lane * 4 + k];
            }
            lanes[lane] = std::fma(d, static_cast<float>(sum), lanes[lane]);
        }
    }
    const float low = (lanes[0] + lanes[4]) + (lanes[2] + lanes[6]);
    const float high = (lanes[1] + lanes[5]) + (lanes[3] + lanes[7]);
    return low + high;
}

TEST(Fp16, KnownValues) {
    EXPECT_EQ(kestrel::fp32_to_fp16(1.0f), 0x3C00);
    EXPECT_EQ(kestrel::fp32_to_fp16(-2.0f), 0xC000);
    EXPECT_EQ(kestrel::fp32_to_fp16(65504.0f), 0x7BFF);    // largest finite half
    EXPECT_EQ(kestrel::fp32_to_fp16(65520.0f), 0x7C00);    // halfway to 2^16: ties to even, inf
    EXPECT_EQ(kestrel::fp32_to_fp16(0x1.0p-24f), 0x0001);  // smallest subnormal
    EXPECT_EQ(kestrel::fp32_to_fp16(0x1.0p-25f), 0x0000);  // halfway to it: ties to even, 0
    // 1 + 2^-11 is halfway between 1 and the next half: rounds to even (1).
    EXPECT_EQ(kestrel::fp32_to_fp16(1.0f + 0x1.0p-11f), 0x3C00);
    // 1 + 3 * 2^-11 is halfway between two halves with odd and even
    // mantissas: rounds up to the even one.
    EXPECT_EQ(kestrel::fp32_to_fp16(1.0f + 3 * 0x1.0p-11f), 0x3C02);
    EXPECT_EQ(kestrel::fp16_to_fp32(0x3555), 0x1.554p-2f);
}

TEST(Fp16, EveryHalfConvertsExactlyAndBack) {
    for (std::uint32_t h = 0; h <= 0xFFFF; ++h) {
        const auto half = static_cast<std::uint16_t>(h);
        const float hardware = kestrel::fp16_to_fp32(half);
        const float portable = kestrel::fp16_to_fp32_portable(half);
        ASSERT_EQ(bits_of(hardware), bits_of(portable)) << "half " << h;
        if (!std::isnan(hardware)) {
            ASSERT_EQ(kestrel::fp32_to_fp16(hardware), half) << "half " << h;
        }
    }
}

// fp32_to_fp16 and its portable version agree on every float whose low 13
// bits are among the cases that matter for rounding (exactly halfway, either
// side of halfway, zero, all ones) across all exponents and signs: this
// covers overflow, subnormal results and every rounding direction.
TEST(Fp16, PortableMatchesDefaultOnRoundingCases) {
    const std::uint32_t low_bits[] = {0x0000, 0x0001, 0x0FFF, 0x1000, 0x1001, 0x1FFF};
    for (std::uint32_t high = 0; high < (1u << 19); ++high) {
        for (std::uint32_t low : low_bits) {
            const float value = float_of((high << 13) | low);
            if (std::isnan(value)) {
                continue;  // both give a NaN, but not necessarily the same payload
            }
            ASSERT_EQ(kestrel::fp32_to_fp16(value), kestrel::fp32_to_fp16_portable(value))
                << "float bits " << bits_of(value);
        }
    }
}

// The row conversions (8 at a time with F16C, then a scalar tail) give the
// one-value results for every half, and for floats around every rounding
// boundary; the odd length exercises the tail.
TEST(Fp16, RowConversionsMatchOneValueConversions) {
    std::vector<std::uint16_t> halves(0x10000 + 3);
    for (std::size_t i = 0; i < halves.size(); ++i) {
        halves[i] = static_cast<std::uint16_t>(i);
    }
    std::vector<float> floats(halves.size());
    kestrel::fp16_to_fp32_row(halves.data(), floats.data(), halves.size());
    for (std::size_t i = 0; i < halves.size(); ++i) {
        ASSERT_EQ(bits_of(floats[i]), bits_of(kestrel::fp16_to_fp32(halves[i]))) << "half " << i;
    }

    std::vector<float> values;
    const std::uint32_t low_bits[] = {0x0000, 0x0001, 0x0FFF, 0x1000, 0x1001, 0x1FFF};
    for (std::uint32_t high = 0; high < (1u << 19); high += 7) {
        for (std::uint32_t low : low_bits) {
            const float value = float_of((high << 13) | low);
            if (!std::isnan(value)) {
                values.push_back(value);
            }
        }
    }
    values.push_back(1.5f);  // make the length not a multiple of 8
    std::vector<std::uint16_t> rounded(values.size());
    kestrel::fp32_to_fp16_row(values.data(), rounded.data(), values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        ASSERT_EQ(rounded[i], kestrel::fp32_to_fp16(values[i]))
            << "float bits " << bits_of(values[i]);
    }
}

TEST(QuantizeQ8_0, ScaleAndTiesToEven) {
    // amax = 127 gives d = 1 and a multiplier of exactly 1, so x * 127 / amax
    // is x itself and the halfway values show the rounding mode: ties go to
    // the even integer (2.5 -> 2, 3.5 -> 4), not away from zero.
    std::vector<float> x(kQ8_0BlockValues, 0.0f);
    x[0] = 127.0f;
    x[1] = 2.5f;
    x[2] = 3.5f;
    x[3] = -2.5f;
    x[4] = -0.5f;
    x[5] = 0.49f;
    x[6] = -127.0f;
    BlockQ8_0 block{};
    ops::quantize_row_q8_0(x.data(), &block, kQ8_0BlockValues);
    EXPECT_EQ(block.d, kestrel::fp32_to_fp16(1.0f));
    EXPECT_EQ(block.qs[0], 127);
    EXPECT_EQ(block.qs[1], 2);
    EXPECT_EQ(block.qs[2], 4);
    EXPECT_EQ(block.qs[3], -2);
    EXPECT_EQ(block.qs[4], 0);
    EXPECT_EQ(block.qs[5], 0);
    EXPECT_EQ(block.qs[6], -127);
    EXPECT_EQ(block.qs[7], 0);
}

TEST(QuantizeQ8_0, ZeroBlockHasZeroScale) {
    std::vector<float> x(2 * kQ8_0BlockValues, 0.0f);
    x[40] = -3.0f;  // only the second block is nonzero
    std::vector<BlockQ8_0> blocks(2);
    ops::quantize_row_q8_0(x.data(), blocks.data(), x.size());
    EXPECT_EQ(blocks[0].d, 0);
    for (std::int8_t q : blocks[0].qs) {
        EXPECT_EQ(q, 0);
    }
    EXPECT_EQ(blocks[1].qs[8], -127);
}

// Each value comes back within half a quantization step. The stored scale is
// amax / 127 rounded to fp16 (relative error <= 2^-11), so the step used to
// dequantize differs from the exact one by up to 2^-11 of it, times |q| <= 127.
TEST(QuantizeQ8_0, DequantizeRoundTripIsWithinHalfAStep) {
    constexpr std::size_t n = 64 * kQ8_0BlockValues;
    const std::vector<float> x = random_floats(n, 1, 3.0f);
    std::vector<BlockQ8_0> blocks(n / kQ8_0BlockValues);
    ops::quantize_row_q8_0(x.data(), blocks.data(), n);
    std::vector<float> back(n);
    ops::dequantize_row_q8_0(blocks.data(), back.data(), n);

    for (std::size_t b = 0; b < blocks.size(); ++b) {
        float amax = 0.0f;
        for (std::size_t i = 0; i < kQ8_0BlockValues; ++i) {
            amax = std::fmax(amax, std::fabs(x[b * kQ8_0BlockValues + i]));
        }
        const float step = amax / 127.0f;
        const float bound = step * (0.5f + 127.0f * 0x1.0p-11f) * (1.0f + 1e-5f);
        for (std::size_t i = 0; i < kQ8_0BlockValues; ++i) {
            const std::size_t k = b * kQ8_0BlockValues + i;
            EXPECT_LE(std::fabs(back[k] - x[k]), bound) << "index " << k;
        }
    }
}

// The SIMD kernel must reproduce the plain reference bit for bit, including
// -128 in x (the edge of _mm256_sign_epi8 and of maddubs' int16 range) and
// the largest products.
TEST(DotQ8_0, MatchesScalarReferenceExactly) {
    for (std::size_t n_blocks :
         {std::size_t{0}, std::size_t{1}, std::size_t{7}, std::size_t{64}, std::size_t{176}}) {
        std::vector<BlockQ8_0> x = random_blocks(n_blocks, 10);
        const std::vector<BlockQ8_0> y_float = random_blocks(n_blocks, 11);
        // y is an activation from quantize_row_q8_0, so it is never -128.
        std::vector<BlockQ8_0> y = y_float;
        for (BlockQ8_0& block : y) {
            for (std::int8_t& q : block.qs) {
                if (q == -128) {
                    q = -127;
                }
            }
        }
        if (n_blocks > 0) {
            for (std::size_t i = 0; i < kQ8_0BlockValues; ++i) {
                x[0].qs[i] = (i % 2 == 0) ? std::int8_t{-128} : std::int8_t{127};
                y[0].qs[i] = (i % 3 == 0) ? std::int8_t{-127} : std::int8_t{127};
            }
        }
        const float expected = reference_dot(x.data(), y.data(), n_blocks);
        const float actual = ops::dot_q8_0(x.data(), y.data(), n_blocks);
        EXPECT_EQ(bits_of(actual), bits_of(expected)) << n_blocks << " blocks";
    }
}

// Random Q4_0 blocks: every nibble value, scales in a realistic range.
std::vector<BlockQ4_0> random_q4_0_blocks(std::size_t n_blocks, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> scale(1e-4f, 1e-1f);
    std::vector<BlockQ4_0> blocks(n_blocks);
    for (BlockQ4_0& block : blocks) {
        block.d = kestrel::fp32_to_fp16(scale(rng));
        for (std::uint8_t& q : block.qs) {
            q = static_cast<std::uint8_t>(byte(rng));
        }
    }
    return blocks;
}

// Q8_0 activations as quantize_row_q8_0 makes them (never -128).
std::vector<BlockQ8_0> random_activation_blocks(std::size_t n_blocks, unsigned seed) {
    const std::vector<float> values = random_floats(n_blocks * kQ8_0BlockValues, seed, 2.0f);
    std::vector<BlockQ8_0> blocks(n_blocks);
    ops::quantize_row_q8_0(values.data(), blocks.data(), values.size());
    return blocks;
}

// ggml's AVX2 ggml_vec_dot_q4_0_q8_0 written out plainly: values q - 8 with
// element j in the low nibble of byte j and element j + 16 in its high
// nibble, then the same lane structure as reference_dot.
float reference_dot_q4_0(const BlockQ4_0* x, const BlockQ8_0* y, std::size_t n_blocks) {
    float lanes[8] = {};
    for (std::size_t b = 0; b < n_blocks; ++b) {
        int values[32];
        for (std::size_t j = 0; j < 16; ++j) {
            values[j] = (x[b].qs[j] & 0x0F) - 8;
            values[j + 16] = (x[b].qs[j] >> 4) - 8;
        }
        const float d = kestrel::fp16_to_fp32(x[b].d) * kestrel::fp16_to_fp32(y[b].d);
        for (std::size_t lane = 0; lane < 8; ++lane) {
            int sum = 0;
            for (std::size_t k = 0; k < 4; ++k) {
                sum += values[lane * 4 + k] * y[b].qs[lane * 4 + k];
            }
            lanes[lane] = std::fma(d, static_cast<float>(sum), lanes[lane]);
        }
    }
    const float low = (lanes[0] + lanes[4]) + (lanes[2] + lanes[6]);
    const float high = (lanes[1] + lanes[5]) + (lanes[3] + lanes[7]);
    return low + high;
}

TEST(Q4_0, DequantizeNibbleOrderAndOffset) {
    BlockQ4_0 block{};
    block.d = kestrel::fp32_to_fp16(0.5f);
    for (std::size_t j = 0; j < 16; ++j) {
        // element j = j (low nibble), element j + 16 = 15 - j (high nibble)
        block.qs[j] = static_cast<std::uint8_t>(j | ((15 - j) << 4));
    }
    std::vector<float> values(32);
    ops::dequantize_row_q4_0(&block, values.data(), 32);
    for (std::size_t j = 0; j < 16; ++j) {
        EXPECT_EQ(values[j], (static_cast<float>(j) - 8.0f) * 0.5f) << j;
        EXPECT_EQ(values[j + 16], (7.0f - static_cast<float>(j)) * 0.5f) << j;
    }
}

TEST(Q4_0, DotMatchesReferenceExactly) {
    for (std::size_t n_blocks :
         {std::size_t{0}, std::size_t{1}, std::size_t{7}, std::size_t{64}, std::size_t{176}}) {
        const std::vector<BlockQ4_0> x = random_q4_0_blocks(n_blocks, 40);
        const std::vector<BlockQ8_0> y = random_activation_blocks(n_blocks, 41);
        const float expected = reference_dot_q4_0(x.data(), y.data(), n_blocks);
        const float actual = ops::dot_q4_0_q8_0(x.data(), y.data(), n_blocks);
        EXPECT_EQ(bits_of(actual), bits_of(expected)) << n_blocks << " blocks";
    }
}

// Independent of the lane structure: the dot product of the dequantized
// values, summed in double. The float result differs only by rounding:
// each per-block scale product and fma rounds once (relative 2^-24), so the
// bound n * FLT_EPSILON * sum |x * y| is generous.
TEST(Q4_0, DotAgreesWithDequantizedValues) {
    constexpr std::size_t n_blocks = 64;
    constexpr std::size_t n = n_blocks * 32;
    const std::vector<BlockQ4_0> x = random_q4_0_blocks(n_blocks, 42);
    const std::vector<BlockQ8_0> y = random_activation_blocks(n_blocks, 43);
    std::vector<float> xf(n);
    std::vector<float> yf(n);
    ops::dequantize_row_q4_0(x.data(), xf.data(), n);
    ops::dequantize_row_q8_0(y.data(), yf.data(), n);
    double exact = 0.0;
    double sum_abs = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        exact += static_cast<double>(xf[i]) * yf[i];
        sum_abs += std::fabs(static_cast<double>(xf[i]) * yf[i]);
    }
    EXPECT_NEAR(ops::dot_q4_0_q8_0(x.data(), y.data(), n_blocks), exact,
                static_cast<double>(n) * FLT_EPSILON * sum_abs);
}

// In AVX2 builds this compares the SIMD kernel with the portable code;
// without AVX2 both are the portable code.
TEST(Q4_0, DotMatchesPortableExactly) {
    for (std::size_t n_blocks :
         {std::size_t{1}, std::size_t{5}, std::size_t{64}, std::size_t{176}}) {
        const std::vector<BlockQ4_0> x = random_q4_0_blocks(n_blocks, 44);
        const std::vector<BlockQ8_0> y = random_activation_blocks(n_blocks, 45);
        EXPECT_EQ(bits_of(ops::dot_q4_0_q8_0(x.data(), y.data(), n_blocks)),
                  bits_of(ops::dot_q4_0_q8_0_portable(x.data(), y.data(), n_blocks)))
            << n_blocks << " blocks";
    }
}

TEST(Q8_K, ScaleSignTiesAndSums) {
    // max is the value of largest magnitude, the first one on ties: -2 at
    // index 5 (the 2 at index 9 comes later). iscale = -127 / -2 = 63.5.
    std::vector<float> x(256, 0.0f);
    x[5] = -2.0f;
    x[9] = 2.0f;
    x[17] = 1.0f;   // 63.5: halfway, rounds to the even 64
    x[18] = -1.0f;  // -63.5 -> -64
    x[19] = 0.03f;  // 1.905 -> 2
    BlockQ8_K block{};
    ops::quantize_row_q8_K(x.data(), &block, 256);
    EXPECT_EQ(bits_of(block.d), bits_of(1.0f / (-127.0f / -2.0f)));
    EXPECT_EQ(block.qs[5], -127);
    EXPECT_EQ(block.qs[9], 127);
    EXPECT_EQ(block.qs[17], 64);
    EXPECT_EQ(block.qs[18], -64);
    EXPECT_EQ(block.qs[19], 2);
    EXPECT_EQ(block.bsums[0], 0);  // -127 + 127
    EXPECT_EQ(block.bsums[1], 2);  // 64 - 64 + 2
    for (std::size_t g = 2; g < 16; ++g) {
        EXPECT_EQ(block.bsums[g], 0);
    }
}

// iscale * x is rounded to float before the rounding add, as in ggml: here
// the exact product is -26.5000010..., which rounds to the float -26.5, a
// tie that goes to the even -26. A fused multiply-add would skip the first
// rounding and give -27 (quant.cpp is built with -ffp-contract=off for this).
TEST(Q8_K, ProductIsRoundedBeforeRounding) {
    std::vector<float> x(256, 0.0f);
    x[0] = 12.7f;
    x[1] = 2.65f;
    const float iscale = -127.0f / 12.7f;
    ASSERT_EQ(iscale * x[1], -26.5f);  // the test only means something if this holds
    ASSERT_NE(std::fma(iscale, x[1], 12582912.0f), -26.5f + 12582912.0f);
    BlockQ8_K block{};
    ops::quantize_row_q8_K(x.data(), &block, 256);
    EXPECT_EQ(block.qs[1], -26);
}

TEST(Q8_K, ZeroBlockAndRoundTrip) {
    std::vector<float> x = random_floats(512, 50, 3.0f);
    std::fill(x.begin(), x.begin() + 256, 0.0f);  // first block all zero
    std::vector<BlockQ8_K> blocks(2);
    ops::quantize_row_q8_K(x.data(), blocks.data(), 512);
    EXPECT_EQ(blocks[0].d, 0.0f);
    for (std::size_t g = 0; g < 16; ++g) {
        EXPECT_EQ(blocks[0].bsums[g], 0);
    }
    // Each value comes back within half a step |d| (plus float rounding).
    const float step = std::fabs(blocks[1].d);
    int sum = 0;
    for (std::size_t i = 0; i < 256; ++i) {
        EXPECT_LE(std::fabs(blocks[1].d * blocks[1].qs[i] - x[256 + i]), 0.5f * step * 1.001f) << i;
        sum += blocks[1].qs[i];
        if (i % 16 == 15) {
            EXPECT_EQ(blocks[1].bsums[i / 16], sum) << i;
            sum = 0;
        }
    }
}

// Random Q6_K blocks: every 6-bit value and every int8 scale, d realistic.
std::vector<BlockQ6_K> random_q6_K_blocks(std::size_t n_blocks, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> scale(1e-5f, 1e-2f);
    std::vector<BlockQ6_K> blocks(n_blocks);
    for (BlockQ6_K& block : blocks) {
        for (std::uint8_t& q : block.ql) {
            q = static_cast<std::uint8_t>(byte(rng));
        }
        for (std::uint8_t& q : block.qh) {
            q = static_cast<std::uint8_t>(byte(rng));
        }
        for (std::int8_t& sc : block.scales) {
            sc = static_cast<std::int8_t>(byte(rng) - 128);
        }
        block.d = kestrel::fp32_to_fp16(scale(rng));
    }
    return blocks;
}

std::vector<BlockQ8_K> random_q8_K_blocks(std::size_t n_blocks, unsigned seed) {
    const std::vector<float> values = random_floats(n_blocks * kestrel::kQK_K, seed, 2.0f);
    std::vector<BlockQ8_K> blocks(n_blocks);
    ops::quantize_row_q8_K(values.data(), blocks.data(), values.size());
    return blocks;
}

// ggml's AVX2 ggml_vec_dot_q6_K_q8_K written out plainly, with the bit
// layout taken from ggml's dequantize_row_q6_K: for each 128-value half and
// l in 0..31, byte ql[l] holds elements l (low nibble) and l + 64 (high),
// ql[l + 32] holds l + 32 and l + 96, and qh[l] their top 2 bits in pairs
// 0, 2, 4, 6 for l, l + 32, l + 64, l + 96. Each element's 6-bit q (without
// the -32) times y times its group's scale goes to lane l / 4; the -32 is
// applied per lane from y's group sums; then one fma per lane with d.
float reference_dot_q6_K(const BlockQ6_K* x, const BlockQ8_K* y, std::size_t n_blocks) {
    float lanes[8] = {};
    for (std::size_t b = 0; b < n_blocks; ++b) {
        int sums[8] = {};
        const std::uint8_t* ql = x[b].ql;
        const std::uint8_t* qh = x[b].qh;
        const std::int8_t* sc = x[b].scales;
        const std::int8_t* q8 = y[b].qs;
        for (std::size_t half = 0; half < 2; ++half) {
            for (std::size_t l = 0; l < 32; ++l) {
                const std::size_t is = l / 16;
                const int q1 = (ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4);
                const int q2 = (ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4);
                const int q3 = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
                const int q4 = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
                sums[l / 4] += q1 * q8[l] * sc[is] + q2 * q8[l + 32] * sc[is + 2] +
                               q3 * q8[l + 64] * sc[is + 4] + q4 * q8[l + 96] * sc[is + 6];
            }
            ql += 64;
            qh += 32;
            sc += 8;
            q8 += 128;
        }
        const float d = y[b].d * kestrel::fp16_to_fp32(x[b].d);
        for (std::size_t lane = 0; lane < 8; ++lane) {
            sums[lane] -= 32 * (y[b].bsums[2 * lane] * x[b].scales[2 * lane] +
                                y[b].bsums[2 * lane + 1] * x[b].scales[2 * lane + 1]);
            lanes[lane] = std::fma(d, static_cast<float>(sums[lane]), lanes[lane]);
        }
    }
    const float low = (lanes[0] + lanes[4]) + (lanes[2] + lanes[6]);
    const float high = (lanes[1] + lanes[5]) + (lanes[3] + lanes[7]);
    return low + high;
}

// Element e gets 6-bit q = e % 64, so q - 32 runs over [-32, 31], and group
// g gets scale g - 8 (group 8 has scale 0). Checks where each element's
// bits live and which scale it takes.
TEST(Q6_K, DequantizeLayoutScalesAndOffset) {
    BlockQ6_K block{};
    for (std::size_t half = 0; half < 2; ++half) {
        for (std::size_t l = 0; l < 32; ++l) {
            const std::size_t e = 128 * half + l;
            const int q1 = static_cast<int>(e % 64);
            const int q2 = static_cast<int>((e + 32) % 64);
            const int q3 = static_cast<int>((e + 64) % 64);
            const int q4 = static_cast<int>((e + 96) % 64);
            block.ql[64 * half + l] = static_cast<std::uint8_t>((q1 & 15) | ((q3 & 15) << 4));
            block.ql[64 * half + l + 32] = static_cast<std::uint8_t>((q2 & 15) | ((q4 & 15) << 4));
            block.qh[32 * half + l] = static_cast<std::uint8_t>(
                (q1 >> 4) | ((q2 >> 4) << 2) | ((q3 >> 4) << 4) | ((q4 >> 4) << 6));
        }
    }
    for (std::size_t g = 0; g < 16; ++g) {
        block.scales[g] = static_cast<std::int8_t>(static_cast<int>(g) - 8);
    }
    block.d = kestrel::fp32_to_fp16(0.25f);
    std::vector<float> values(256);
    ops::dequantize_row_q6_K(&block, values.data(), 256);
    for (std::size_t e = 0; e < 256; ++e) {
        const float scale = static_cast<float>(static_cast<int>(e / 16) - 8);
        const float q = static_cast<float>(static_cast<int>(e % 64) - 32);
        EXPECT_EQ(values[e], 0.25f * scale * q) << e;
    }
}

TEST(Q6_K, DotMatchesReferenceExactly) {
    for (std::size_t n_blocks :
         {std::size_t{0}, std::size_t{1}, std::size_t{3}, std::size_t{8}, std::size_t{22}}) {
        const std::vector<BlockQ6_K> x = random_q6_K_blocks(n_blocks, 60);
        const std::vector<BlockQ8_K> y = random_q8_K_blocks(n_blocks, 61);
        const float expected = reference_dot_q6_K(x.data(), y.data(), n_blocks);
        EXPECT_EQ(bits_of(ops::dot_q6_K_q8_K(x.data(), y.data(), n_blocks)), bits_of(expected))
            << n_blocks << " blocks";
        EXPECT_EQ(bits_of(ops::dot_q6_K_q8_K_portable(x.data(), y.data(), n_blocks)),
                  bits_of(expected))
            << n_blocks << " blocks";
    }
}

// The largest magnitudes everywhere (q = 63 and q = 0, scales -128 and 127,
// y = +-127): the integer sums must not overflow or saturate anywhere.
TEST(Q6_K, DotExtremesMatchReference) {
    for (int pattern = 0; pattern < 4; ++pattern) {
        BlockQ6_K x{};
        std::memset(x.ql, pattern % 2 == 0 ? 0xFF : 0x00, sizeof(x.ql));
        std::memset(x.qh, pattern % 2 == 0 ? 0xFF : 0x00, sizeof(x.qh));
        for (std::size_t g = 0; g < 16; ++g) {
            x.scales[g] = static_cast<std::int8_t>(pattern < 2 ? -128 : 127);
        }
        x.d = kestrel::fp32_to_fp16(1.0f);
        std::vector<float> values(256, pattern < 2 ? -1.0f : 1.0f);
        BlockQ8_K y{};
        ops::quantize_row_q8_K(values.data(), &y, 256);
        const float expected = reference_dot_q6_K(&x, &y, 1);
        // Each lane's integer sum is exactly 32 * (q - 32) * scale * y.qs
        // (no overflow), scaled once by the float d = y.d * x.d; the 8 equal
        // lanes then add exactly (a sum of 8 equal floats is 8 times one).
        const int q = pattern % 2 == 0 ? 31 : -32;
        const int scale = pattern < 2 ? -128 : 127;
        const float d = y.d * 1.0f;
        EXPECT_EQ(expected, 8.0f * (d * static_cast<float>(32 * q * scale * y.qs[0]))) << pattern;
        EXPECT_EQ(bits_of(ops::dot_q6_K_q8_K(&x, &y, 1)), bits_of(expected)) << pattern;
    }
}

// Independent of the lane structure, as for Q4_0.
TEST(Q6_K, DotAgreesWithDequantizedValues) {
    constexpr std::size_t n_blocks = 8;
    constexpr std::size_t n = n_blocks * kestrel::kQK_K;
    const std::vector<BlockQ6_K> x = random_q6_K_blocks(n_blocks, 62);
    const std::vector<BlockQ8_K> y = random_q8_K_blocks(n_blocks, 63);
    std::vector<float> xf(n);
    ops::dequantize_row_q6_K(x.data(), xf.data(), n);
    double exact = 0.0;
    double sum_abs = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double yv = static_cast<double>(y[i / 256].d) * y[i / 256].qs[i % 256];
        exact += xf[i] * yv;
        sum_abs += std::fabs(xf[i] * yv);
    }
    EXPECT_NEAR(ops::dot_q6_K_q8_K(x.data(), y.data(), n_blocks), exact,
                static_cast<double>(n) * FLT_EPSILON * sum_abs);
}

TEST(Q6_K, MatvecRowsMatchReferenceAtEveryThreadCount) {
    const int saved = kestrel::get_num_threads();
    for (const auto& [out, in] :
         {std::pair<std::size_t, std::size_t>{1, 256}, {3, 512}, {257, 2048}, {130, 5632}}) {
        const std::size_t blocks_per_row = in / kestrel::kQK_K;
        const std::vector<BlockQ6_K> w = random_q6_K_blocks(out * blocks_per_row, 64);
        const std::vector<BlockQ8_K> x = random_q8_K_blocks(blocks_per_row, 65);
        for (int threads : {1, 4}) {
            kestrel::set_num_threads(threads);
            std::vector<float> y(out);
            ops::matvec_q6_K(w.data(), x.data(), y.data(), out, in);
            for (std::size_t o = 0; o < out; ++o) {
                const float expected =
                    reference_dot_q6_K(w.data() + o * blocks_per_row, x.data(), blocks_per_row);
                ASSERT_EQ(bits_of(y[o]), bits_of(expected))
                    << out << "x" << in << " row " << o << ", " << threads << " threads";
            }
        }
    }
    kestrel::set_num_threads(saved);
}

struct MatvecCase {
    std::size_t out;
    std::size_t in;
};

class MatvecQ8_0Test : public ::testing::TestWithParam<MatvecCase> {};

TEST_P(MatvecQ8_0Test, MatchesF32MatvecOnDequantizedValues) {
    const auto [out, in] = GetParam();
    const std::vector<float> w_float = random_floats(out * in, 20, 0.02f);
    const std::vector<float> x = random_floats(in, 21);

    std::vector<BlockQ8_0> w(out * in / kQ8_0BlockValues);
    for (std::size_t o = 0; o < out; ++o) {
        ops::quantize_row_q8_0(w_float.data() + o * in, w.data() + o * (in / kQ8_0BlockValues), in);
    }
    std::vector<BlockQ8_0> x_q(in / kQ8_0BlockValues);
    ops::quantize_row_q8_0(x.data(), x_q.data(), in);

    std::vector<float> w_deq(out * in);
    ops::dequantize_row_q8_0(w.data(), w_deq.data(), out * in);
    std::vector<float> x_deq(in);
    ops::dequantize_row_q8_0(x_q.data(), x_deq.data(), in);

    std::vector<float> y(out);
    ops::matvec_q8_0(w.data(), x_q.data(), y.data(), out, in);
    std::vector<float> y_ref(out);
    ops::matvec(w_deq.data(), x_deq.data(), y_ref.data(), out, in);
    std::vector<float> y_unquantized_x(out);
    ops::matvec(w_deq.data(), x.data(), y_unquantized_x.data(), out, in);

    for (std::size_t o = 0; o < out; ++o) {
        double sum_abs = 0.0;
        double activation_error = 0.0;
        for (std::size_t i = 0; i < in; ++i) {
            const double wi = std::fabs(w_deq[o * in + i]);
            sum_abs += wi * std::fabs(x_deq[i]);
            activation_error += wi * std::fabs(static_cast<double>(x[i]) - x_deq[i]);
        }
        // Same inputs, so the two differ only by float rounding. The Q8_0
        // path computes each 4-product integer sum exactly, then rounds the
        // scale product, the fma and the lane adds; the f32 path rounds each
        // dequantized value, product and add. Both are standard summations
        // of `in` terms, so each is within about in * FLT_EPSILON / 2 *
        // sum|w*x| of the exact result (the classic gamma_n bound); their
        // difference is within twice that. A real bug (wrong scale, block or
        // lane) is off by about |y|, orders of magnitude more.
        const double rounding_bound = static_cast<double>(in) * FLT_EPSILON * sum_abs;
        EXPECT_NEAR(y[o], y_ref[o], rounding_bound) << "row " << o;
        // Against the original activations, add the quantization error of x:
        // |sum w*(x - x_deq)| <= sum |w| * |x - x_deq|.
        EXPECT_NEAR(y[o], y_unquantized_x[o], rounding_bound + activation_error) << "row " << o;
    }
}

// Rows are independent, so the thread count cannot change any result.
TEST_P(MatvecQ8_0Test, IdenticalAcrossThreadCounts) {
    const auto [out, in] = GetParam();
    const std::vector<BlockQ8_0> w = random_blocks(out * in / kQ8_0BlockValues, 30);
    std::vector<float> x_float = random_floats(in, 31);
    std::vector<BlockQ8_0> x(in / kQ8_0BlockValues);
    ops::quantize_row_q8_0(x_float.data(), x.data(), in);

    const int saved = kestrel::get_num_threads();
    kestrel::set_num_threads(1);
    std::vector<float> y_one(out);
    ops::matvec_q8_0(w.data(), x.data(), y_one.data(), out, in);
    kestrel::set_num_threads(4);
    std::vector<float> y_four(out);
    ops::matvec_q8_0(w.data(), x.data(), y_four.data(), out, in);
    kestrel::set_num_threads(saved);

    for (std::size_t o = 0; o < out; ++o) {
        ASSERT_EQ(bits_of(y_one[o]), bits_of(y_four[o])) << "row " << o;
    }
    for (std::size_t o = 0; o < out; ++o) {
        const float expected =
            reference_dot(w.data() + o * (in / kQ8_0BlockValues), x.data(), in / kQ8_0BlockValues);
        ASSERT_EQ(bits_of(y_one[o]), bits_of(expected)) << "row " << o;
    }
}

// Every row of matvec_q4_0 (4-row passes, row tails, any thread count)
// equals the plain reference bit for bit.
TEST_P(MatvecQ8_0Test, Q4_0RowsMatchReferenceAtEveryThreadCount) {
    const auto [out, in] = GetParam();
    const std::size_t blocks_per_row = in / 32;
    const std::vector<BlockQ4_0> w = random_q4_0_blocks(out * blocks_per_row, 46);
    const std::vector<BlockQ8_0> x = random_activation_blocks(blocks_per_row, 47);

    const int saved = kestrel::get_num_threads();
    for (int threads : {1, 4}) {
        kestrel::set_num_threads(threads);
        std::vector<float> y(out);
        ops::matvec_q4_0(w.data(), x.data(), y.data(), out, in);
        for (std::size_t o = 0; o < out; ++o) {
            const float expected =
                reference_dot_q4_0(w.data() + o * blocks_per_row, x.data(), blocks_per_row);
            ASSERT_EQ(bits_of(y[o]), bits_of(expected))
                << "row " << o << ", " << threads << " threads";
        }
    }
    kestrel::set_num_threads(saved);
}

// The batched kernels give, for every token, exactly the single-token
// matvec's bits: row tails (out % 4), token tails (odd counts), and 1 or 4
// threads.
TEST(MatmulQuantized, EveryTokenMatchesMatvecBitForBit) {
    const int saved = kestrel::get_num_threads();
    for (const auto& [out, in] : {std::pair<std::size_t, std::size_t>{1, 32},
                                  {7, 96},
                                  {64, 2048},
                                  {258, 2048},
                                  {32, 5632}}) {
        const std::size_t blocks_per_row = in / kQ8_0BlockValues;
        const std::vector<BlockQ8_0> w8 = random_blocks(out * blocks_per_row, 70);
        const std::vector<BlockQ4_0> w4 = random_q4_0_blocks(out * blocks_per_row, 71);
        for (std::size_t n_tokens : {std::size_t{1}, std::size_t{2}, std::size_t{5}}) {
            const std::vector<BlockQ8_0> x =
                random_activation_blocks(n_tokens * blocks_per_row, 72);
            for (int threads : {1, 4}) {
                kestrel::set_num_threads(threads);
                std::vector<float> y8(n_tokens * out);
                std::vector<float> y4(n_tokens * out);
                ops::matmul_q8_0(w8.data(), x.data(), y8.data(), out, in, n_tokens);
                ops::matmul_q4_0(w4.data(), x.data(), y4.data(), out, in, n_tokens);
                for (std::size_t t = 0; t < n_tokens; ++t) {
                    std::vector<float> e8(out);
                    std::vector<float> e4(out);
                    ops::matvec_q8_0(w8.data(), x.data() + t * blocks_per_row, e8.data(), out, in);
                    ops::matvec_q4_0(w4.data(), x.data() + t * blocks_per_row, e4.data(), out, in);
                    for (std::size_t o = 0; o < out; ++o) {
                        ASSERT_EQ(bits_of(y8[t * out + o]), bits_of(e8[o]))
                            << out << "x" << in << " Q8_0 token " << t << " row " << o << ", "
                            << threads << " threads";
                        ASSERT_EQ(bits_of(y4[t * out + o]), bits_of(e4[o]))
                            << out << "x" << in << " Q4_0 token " << t << " row " << o << ", "
                            << threads << " threads";
                    }
                }
            }
        }
    }
    kestrel::set_num_threads(saved);
}

INSTANTIATE_TEST_SUITE_P(Shapes, MatvecQ8_0Test,
                         ::testing::Values(MatvecCase{1, 32}, MatvecCase{3, 96},
                                           MatvecCase{257, 2048}, MatvecCase{64, 5632}));

}  // namespace

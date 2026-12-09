#include "kestrel/quant.hpp"

#include <cmath>
#include <cstring>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define KESTREL_Q8_AVX2 1
#endif
#if defined(__F16C__)
#include <immintrin.h>
#endif

namespace kestrel {

namespace {

std::uint32_t float_bits(float f) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    return bits;
}

float bits_float(std::uint32_t bits) {
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

}  // namespace

// Portable conversions: the algorithms from Maratyszcza's FP16 library, which
// ggml also uses when F16C is missing.
std::uint16_t fp32_to_fp16_portable(float value) {
    const float scale_to_inf = 0x1.0p+112f;
    const float scale_to_zero = 0x1.0p-110f;
    float base = (std::fabs(value) * scale_to_inf) * scale_to_zero;

    const std::uint32_t w = float_bits(value);
    const std::uint32_t shl1_w = w + w;
    const std::uint32_t sign = w & 0x80000000u;
    std::uint32_t bias = shl1_w & 0xFF000000u;
    if (bias < 0x71000000u) {
        bias = 0x71000000u;
    }
    base = bits_float((bias >> 1) + 0x07800000u) + base;
    const std::uint32_t bits = float_bits(base);
    const std::uint32_t exp_bits = (bits >> 13) & 0x00007C00u;
    const std::uint32_t mantissa_bits = bits & 0x00000FFFu;
    const std::uint32_t nonsign = exp_bits + mantissa_bits;
    return static_cast<std::uint16_t>((sign >> 16) | (shl1_w > 0xFF000000u ? 0x7E00u : nonsign));
}

float fp16_to_fp32_portable(std::uint16_t h) {
    const std::uint32_t w = static_cast<std::uint32_t>(h) << 16;
    const std::uint32_t sign = w & 0x80000000u;
    const std::uint32_t two_w = w + w;

    const std::uint32_t exp_offset = 0xE0u << 23;
    const float exp_scale = 0x1.0p-112f;
    const float normalized_value = bits_float((two_w >> 4) + exp_offset) * exp_scale;

    const std::uint32_t magic_mask = 126u << 23;
    const float magic_bias = 0.5f;
    const float denormalized_value = bits_float((two_w >> 17) | magic_mask) - magic_bias;

    const std::uint32_t denormalized_cutoff = 1u << 27;
    const std::uint32_t result =
        sign | (two_w < denormalized_cutoff ? float_bits(denormalized_value)
                                            : float_bits(normalized_value));
    return bits_float(result);
}

std::uint16_t fp32_to_fp16(float value) {
#if defined(__F16C__)
    return static_cast<std::uint16_t>(_cvtss_sh(value, 0));  // 0: round to nearest even
#else
    return fp32_to_fp16_portable(value);
#endif
}

float fp16_to_fp32(std::uint16_t bits) {
#if defined(__F16C__)
    return _cvtsh_ss(bits);
#else
    return fp16_to_fp32_portable(bits);
#endif
}

void fp32_to_fp16_row(const float* x, std::uint16_t* y, std::size_t n) {
    std::size_t i = 0;
#if defined(__F16C__) && defined(__AVX__)
    for (; i + 8 <= n; i += 8) {
        const __m128i h = _mm256_cvtps_ph(_mm256_loadu_ps(x + i), 0);  // 0: nearest even
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y + i), h);
    }
#endif
    for (; i < n; ++i) {
        y[i] = fp32_to_fp16(x[i]);
    }
}

void fp16_to_fp32_row(const std::uint16_t* x, float* y, std::size_t n) {
    std::size_t i = 0;
#if defined(__F16C__) && defined(__AVX__)
    for (; i + 8 <= n; i += 8) {
        const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
        _mm256_storeu_ps(y + i, _mm256_cvtph_ps(h));
    }
#endif
    for (; i < n; ++i) {
        y[i] = fp16_to_fp32(x[i]);
    }
}

namespace ops {

namespace {

// matvec_q8_0 splits rows across threads above this many weights, for the
// same reason as the f32 matvec in ops.cpp: in a decode loop the OpenMP
// workers are still spinning from the previous call.
constexpr std::size_t kQ8MatvecParallelMinWork = 32 * 1024;

// Adds the 8 lanes in ggml's hsum_float_8 order:
// ((l0+l4) + (l2+l6)) + ((l1+l5) + (l3+l7)).
float hsum_lanes(const float lanes[8]) {
    const float a0 = lanes[0] + lanes[4];
    const float a1 = lanes[1] + lanes[5];
    const float a2 = lanes[2] + lanes[6];
    const float a3 = lanes[3] + lanes[7];
    return (a0 + a2) + (a1 + a3);
}

}  // namespace

bool q8_0_uses_avx2() {
#if defined(KESTREL_Q8_AVX2)
    return true;
#else
    return false;
#endif
}

void quantize_row_q8_0(const float* x, BlockQ8_0* y, std::size_t n) {
    const std::size_t blocks = n / kQ8_0BlockValues;
    for (std::size_t b = 0; b < blocks; ++b) {
        const float* xb = x + b * kQ8_0BlockValues;
        float amax = 0.0f;
        for (std::size_t i = 0; i < kQ8_0BlockValues; ++i) {
            amax = std::fmax(amax, std::fabs(xb[i]));
        }
        // ggml (x86): d = amax / 127 is what gets stored, but values are
        // scaled by 127 / amax (not 1 / d; the two can differ in the last
        // bit), then rounded to nearest with ties to even (_mm256_round_ps
        // with _MM_ROUND_NEAREST; std::nearbyint in the default rounding mode).
        const float d = amax / 127.0f;
        const float inverse = amax != 0.0f ? 127.0f / amax : 0.0f;
        y[b].d = fp32_to_fp16(d);
        for (std::size_t i = 0; i < kQ8_0BlockValues; ++i) {
            y[b].qs[i] = static_cast<std::int8_t>(std::nearbyint(xb[i] * inverse));
        }
    }
}

void dequantize_row_q8_0(const BlockQ8_0* x, float* y, std::size_t n) {
    const std::size_t blocks = n / kQ8_0BlockValues;
    for (std::size_t b = 0; b < blocks; ++b) {
        const float d = fp16_to_fp32(x[b].d);
        for (std::size_t i = 0; i < kQ8_0BlockValues; ++i) {
            y[b * kQ8_0BlockValues + i] = d * static_cast<float>(x[b].qs[i]);
        }
    }
}

void dequantize_row_q4_0(const BlockQ4_0* x, float* y, std::size_t n) {
    const std::size_t blocks = n / kQ4_0BlockValues;
    const std::size_t half = kQ4_0BlockValues / 2;
    for (std::size_t b = 0; b < blocks; ++b) {
        const float d = fp16_to_fp32(x[b].d);
        for (std::size_t j = 0; j < half; ++j) {
            const int low = (x[b].qs[j] & 0x0F) - 8;
            const int high = (x[b].qs[j] >> 4) - 8;
            // int * float, as ggml writes it.
            y[b * kQ4_0BlockValues + j] = static_cast<float>(low) * d;
            y[b * kQ4_0BlockValues + j + half] = static_cast<float>(high) * d;
        }
    }
}

namespace {

// A Q4_0 block's 32 values q - 8, in element order.
void unpack_q4_0(const BlockQ4_0& block, std::int8_t out[kQ4_0BlockValues]) {
    const std::size_t half = kQ4_0BlockValues / 2;
    for (std::size_t j = 0; j < half; ++j) {
        out[j] = static_cast<std::int8_t>((block.qs[j] & 0x0F) - 8);
        out[j + half] = static_cast<std::int8_t>((block.qs[j] >> 4) - 8);
    }
}

}  // namespace

// The portable version, and the reference the SIMD version must match:
// lane j of each block is the integer sum of elements 4j..4j+3, scaled and
// accumulated with fma, lanes added in hsum_float_8's order (as dot_q8_0).
float dot_q4_0_q8_0(const BlockQ4_0* x, const BlockQ8_0* y, std::size_t n_blocks) {
    float lanes[8] = {};
    for (std::size_t b = 0; b < n_blocks; ++b) {
        std::int8_t qx[kQ4_0BlockValues];
        unpack_q4_0(x[b], qx);
        const float d = fp16_to_fp32(x[b].d) * fp16_to_fp32(y[b].d);
        for (std::size_t lane = 0; lane < 8; ++lane) {
            int sum = 0;
            for (std::size_t k = 0; k < 4; ++k) {
                const std::size_t i = lane * 4 + k;
                sum += static_cast<int>(qx[i]) * static_cast<int>(y[b].qs[i]);
            }
            lanes[lane] = std::fma(d, static_cast<float>(sum), lanes[lane]);
        }
    }
    return hsum_lanes(lanes);
}

// Per block: 8 integer partial sums (lane j = products of bytes 4j..4j+3),
// each converted to float and added into lane j as fma(d_x * d_y, sum, lane).
// The lanes are added once at the end. This is exactly ggml's AVX2 kernel, so
// both paths below give identical results.
float dot_q8_0(const BlockQ8_0* x, const BlockQ8_0* y, std::size_t n_blocks) {
#if defined(KESTREL_Q8_AVX2)
    // Integer products with the "sign trick", as ggml does: _mm256_maddubs_epi16
    // multiplies unsigned bytes by signed bytes, so use |x| as the unsigned
    // operand and move x's sign onto y. Each int16 result is a sum of two
    // products of magnitude <= 128 * 127, at most 32512, so it never
    // saturates; y comes from quantize_row_q8_0 and is never -128. The
    // alternative, sign-extending both to int16 and using _mm256_madd_epi16,
    // needs twice the multiply and widening instructions for the same result.
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    for (std::size_t b = 0; b < n_blocks; ++b) {
        const __m256 d = _mm256_set1_ps(fp16_to_fp32(x[b].d) * fp16_to_fp32(y[b].d));
        const __m256i qx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[b].qs));
        const __m256i qy = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[b].qs));
        const __m256i abs_x = _mm256_sign_epi8(qx, qx);
        const __m256i signed_y = _mm256_sign_epi8(qy, qx);
        const __m256i pairs16 = _mm256_maddubs_epi16(abs_x, signed_y);  // 16 x (2 products)
        const __m256i quads32 = _mm256_madd_epi16(ones, pairs16);       // 8 x (4 products)
        acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(quads32), acc);
    }
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, acc);
    return hsum_lanes(lanes);
#else
    float lanes[8] = {};
    for (std::size_t b = 0; b < n_blocks; ++b) {
        const float d = fp16_to_fp32(x[b].d) * fp16_to_fp32(y[b].d);
        for (std::size_t lane = 0; lane < 8; ++lane) {
            int sum = 0;
            for (std::size_t k = 0; k < 4; ++k) {
                const std::size_t i = lane * 4 + k;
                sum += static_cast<int>(x[b].qs[i]) * static_cast<int>(y[b].qs[i]);
            }
            lanes[lane] = std::fma(d, static_cast<float>(sum), lanes[lane]);
        }
    }
    return hsum_lanes(lanes);
#endif
}

namespace {

// Rows per pass of the multi-row kernel: each activation block is loaded
// and converted once for 4 rows. 4 beat 2 (docs/bench/10-q8_0-multirow.txt).
constexpr std::size_t kRowsPerPass = 4;

// Software prefetch distance, in blocks, along each row's weights. With 4
// row streams per thread the hardware prefetcher alone falls behind; 8
// blocks (272 bytes) ahead measured best of 4, 8 and 16.
constexpr std::size_t kPrefetchBlocks = 8;

// Rows per dynamically scheduled chunk (see matvec_q8_0).
constexpr std::size_t kRowsPerChunk = 64;

// y[r] = dot_q8_0(W + r * blocks_per_row, x, blocks_per_row) for r < R, with
// each x block loaded once for all R rows. Every row keeps its own
// accumulator and does exactly dot_q8_0's per-block arithmetic in the same
// order, so each y[r] is bit-identical to dot_q8_0 (and to ggml).
template <std::size_t R>
void dot_q8_0_rows(const BlockQ8_0* W, std::size_t blocks_per_row, const BlockQ8_0* x, float* y) {
#if defined(KESTREL_Q8_AVX2)
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc[R];
    for (std::size_t r = 0; r < R; ++r) {
        acc[r] = _mm256_setzero_ps();
    }
    for (std::size_t b = 0; b < blocks_per_row; ++b) {
        const float dx = fp16_to_fp32(x[b].d);
        const __m256i qx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[b].qs));
        for (std::size_t r = 0; r < R; ++r) {
            const BlockQ8_0& w = W[r * blocks_per_row + b];
            // The address may lie past the end of W, where a prefetch is
            // harmless (it never faults); it is computed as an integer because
            // forming such a pointer would be undefined behaviour.
            const std::uintptr_t ahead =
                reinterpret_cast<std::uintptr_t>(&w) + kPrefetchBlocks * sizeof(BlockQ8_0);
            _mm_prefetch(reinterpret_cast<const char*>(ahead), _MM_HINT_T0);
            // Same operands as dot_q8_0(w_row, x): w is its first argument,
            // so w gives the sign and its scale comes first in the product.
            const __m256 d = _mm256_set1_ps(fp16_to_fp32(w.d) * dx);
            const __m256i qw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w.qs));
            const __m256i abs_w = _mm256_sign_epi8(qw, qw);
            const __m256i signed_x = _mm256_sign_epi8(qx, qw);
            const __m256i pairs16 = _mm256_maddubs_epi16(abs_w, signed_x);
            const __m256i quads32 = _mm256_madd_epi16(ones, pairs16);
            acc[r] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(quads32), acc[r]);
        }
    }
    for (std::size_t r = 0; r < R; ++r) {
        alignas(32) float lanes[8];
        _mm256_store_ps(lanes, acc[r]);
        y[r] = hsum_lanes(lanes);
    }
#else
    for (std::size_t r = 0; r < R; ++r) {
        y[r] = dot_q8_0(W + r * blocks_per_row, x, blocks_per_row);
    }
#endif
}

}  // namespace

void matvec_q8_0(const BlockQ8_0* W, const BlockQ8_0* x, float* y, std::size_t out,
                 std::size_t in) {
    const std::size_t blocks_per_row = in / kQ8_0BlockValues;
    const std::size_t groups = out / kRowsPerPass;
    [[maybe_unused]] const bool use_threads = out * in >= kQ8MatvecParallelMinWork;
    // Groups of kRowsPerPass rows, handed out dynamically in chunks of
    // kRowsPerChunk rows. Static equal chunks were 7-10% slower at 6 threads:
    // this CPU mixes P and E cores (and WSL2 does not pin threads), so equal
    // shares finish at different times and everyone waits for the slowest.
    // 64-row chunks (~140 KB of weights for TinyLlama's 2048-wide rows) keep
    // the per-chunk atomic negligible and beat 128-row chunks. Every y[o] is
    // computed the same way whichever thread runs it, so results stay
    // identical across thread counts.
    [[maybe_unused]] constexpr std::size_t kChunkGroups = kRowsPerChunk / kRowsPerPass;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, kChunkGroups) if (use_threads)
#endif
    for (std::size_t g = 0; g < groups; ++g) {
        const std::size_t o = g * kRowsPerPass;
        dot_q8_0_rows<kRowsPerPass>(W + o * blocks_per_row, blocks_per_row, x, y + o);
    }
    // The last out % kRowsPerPass rows, one at a time.
    for (std::size_t o = groups * kRowsPerPass; o < out; ++o) {
        y[o] = dot_q8_0(W + o * blocks_per_row, x, blocks_per_row);
    }
}

}  // namespace ops
}  // namespace kestrel

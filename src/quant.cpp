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

namespace {

// ggml's nearest_int: adding 1.5 * 2^23 leaves round(value) in the low
// mantissa bits, rounded in the current mode (to nearest, ties to even).
// Valid for |value| <= 2^22.
int nearest_int(float value) {
    const float shifted = value + 12582912.0f;
    std::int32_t bits = 0;
    std::memcpy(&bits, &shifted, sizeof(bits));
    return (bits & 0x007FFFFF) - 0x00400000;
}

}  // namespace

void quantize_row_q8_K(const float* x, BlockQ8_K* y, std::size_t n) {
    const std::size_t blocks = n / kQK_K;
    for (std::size_t b = 0; b < blocks; ++b) {
        const float* xb = x + b * kQK_K;
        float max = 0.0f;
        float amax = 0.0f;
        for (std::size_t i = 0; i < kQK_K; ++i) {
            const float magnitude = std::fabs(xb[i]);
            if (magnitude > amax) {
                amax = magnitude;
                max = xb[i];
            }
        }
        if (amax == 0.0f) {
            y[b].d = 0.0f;
            std::memset(y[b].qs, 0, sizeof(y[b].qs));
            std::memset(y[b].bsums, 0, sizeof(y[b].bsums));
            continue;
        }
        // The product and the add in nearest_int are separate roundings, as
        // in ggml (built without FMA contraction for this function).
        const float iscale = -127.0f / max;
        for (std::size_t i = 0; i < kQK_K; ++i) {
            const int q = nearest_int(iscale * xb[i]);
            y[b].qs[i] = static_cast<std::int8_t>(q < 127 ? q : 127);
        }
        for (std::size_t group = 0; group < kQK_K / 16; ++group) {
            int sum = 0;
            for (std::size_t i = 0; i < 16; ++i) {
                sum += y[b].qs[group * 16 + i];
            }
            y[b].bsums[group] = static_cast<std::int16_t>(sum);
        }
        y[b].d = 1.0f / iscale;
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
float dot_q4_0_q8_0_portable(const BlockQ4_0* x, const BlockQ8_0* y, std::size_t n_blocks) {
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

namespace {

// The 6-bit value of element 128 * half + 32 * run + i of a Q6_K block
// (half in 0..1, run in 0..3, i in 0..31): its low 4 bits are a nibble of
// ql, its high 2 bits a bit pair of qh.
int q6_value(const BlockQ6_K& block, std::size_t half, std::size_t run, std::size_t i) {
    const std::uint8_t* ql = block.ql + 64 * half;
    const std::uint8_t h = block.qh[32 * half + i];
    const std::uint8_t l = ql[(run % 2) * 32 + i];
    const int low = run < 2 ? (l & 0x0F) : (l >> 4);
    const int high = (h >> (2 * run)) & 3;
    return low | (high << 4);
}

}  // namespace

void dequantize_row_q6_K(const BlockQ6_K* x, float* y, std::size_t n) {
    const std::size_t blocks = n / kQK_K;
    for (std::size_t b = 0; b < blocks; ++b) {
        const float d = fp16_to_fp32(x[b].d);
        for (std::size_t half = 0; half < 2; ++half) {
            for (std::size_t run = 0; run < 4; ++run) {
                for (std::size_t i = 0; i < 32; ++i) {
                    const int q = q6_value(x[b], half, run, i) - 32;
                    const int scale = x[b].scales[8 * half + 2 * run + i / 16];
                    // (d * scale) * q, the order ggml evaluates it in.
                    y[b * kQK_K + 128 * half + 32 * run + i] =
                        d * static_cast<float>(scale) * static_cast<float>(q);
                }
            }
        }
    }
}

// The portable version, and the reference the AVX2 version must match.
float dot_q6_K_q8_K_portable(const BlockQ6_K* x, const BlockQ8_K* y, std::size_t n_blocks) {
    float lanes[8] = {};
    for (std::size_t b = 0; b < n_blocks; ++b) {
        const float d = y[b].d * fp16_to_fp32(x[b].d);
        int sums[8] = {};
        for (std::size_t half = 0; half < 2; ++half) {
            for (std::size_t run = 0; run < 4; ++run) {
                const int scale_low = x[b].scales[8 * half + 2 * run];
                const int scale_high = x[b].scales[8 * half + 2 * run + 1];
                for (std::size_t i = 0; i < 32; ++i) {
                    const int scale = i < 16 ? scale_low : scale_high;
                    const int q = q6_value(x[b], half, run, i);
                    sums[i / 4] += q * y[b].qs[128 * half + 32 * run + i] * scale;
                }
            }
        }
        // q - 32: the -32 part, applied once per lane from the group sums
        // (groups 2L and 2L + 1 for lane L, as ggml pairs them).
        for (std::size_t lane = 0; lane < 8; ++lane) {
            const int offset = y[b].bsums[2 * lane] * x[b].scales[2 * lane] +
                               y[b].bsums[2 * lane + 1] * x[b].scales[2 * lane + 1];
            sums[lane] -= 32 * offset;
            lanes[lane] = std::fma(d, static_cast<float>(sums[lane]), lanes[lane]);
        }
    }
    return hsum_lanes(lanes);
}

float dot_q6_K_q8_K(const BlockQ6_K* x, const BlockQ8_K* y, std::size_t n_blocks) {
#if defined(KESTREL_Q8_AVX2)
    const __m256i mask2 = _mm256_set1_epi8(3);
    const __m256i mask4 = _mm256_set1_epi8(0x0F);
    __m256 acc = _mm256_setzero_ps();
    for (std::size_t b = 0; b < n_blocks; ++b) {
        const float d = y[b].d * fp16_to_fp32(x[b].d);
        __m256i sums = _mm256_setzero_si256();
        for (std::size_t half = 0; half < 2; ++half) {
            const std::uint8_t* ql = x[b].ql + 64 * half;
            const __m256i ql_first = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql));
            const __m256i ql_second = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 32));
            const __m256i qh =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[b].qh + 32 * half));
            for (std::size_t run = 0; run < 4; ++run) {
                // Low 4 bits: run 0/1 the low nibbles of ql's two halves, run
                // 2/3 the high nibbles. High 2 bits: bit pair `run` of qh.
                // (16-bit shifts are fine: the masks drop the bits that move
                // in from the neighbouring byte.)
                const __m256i l = run % 2 == 0 ? ql_first : ql_second;
                const __m256i low = run < 2 ? _mm256_and_si256(l, mask4)
                                            : _mm256_and_si256(_mm256_srli_epi16(l, 4), mask4);
                const __m256i high =
                    _mm256_and_si256(_mm256_srli_epi16(qh, static_cast<int>(2 * run)), mask2);
                const __m256i q = _mm256_or_si256(low, _mm256_slli_epi16(high, 4));
                const __m256i y8 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(y[b].qs + 128 * half + 32 * run));
                // q in [0, 63] is maddubs' unsigned operand; a pair sums to at
                // most 2 * 63 * 127, so int16 never saturates.
                const __m256i pairs16 = _mm256_maddubs_epi16(q, y8);
                const __m256i scales =
                    _mm256_set_m128i(_mm_set1_epi16(x[b].scales[8 * half + 2 * run + 1]),
                                     _mm_set1_epi16(x[b].scales[8 * half + 2 * run]));
                sums = _mm256_add_epi32(sums, _mm256_madd_epi16(pairs16, scales));
            }
        }
        const __m256i group_sums = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[b].bsums));
        const __m256i scales16 =
            _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x[b].scales)));
        const __m256i offsets = _mm256_slli_epi32(_mm256_madd_epi16(group_sums, scales16), 5);
        sums = _mm256_sub_epi32(sums, offsets);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sums), acc);
    }
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, acc);
    return hsum_lanes(lanes);
#else
    return dot_q6_K_q8_K_portable(x, y, n_blocks);
#endif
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

// One row's dot product (row tails, and the build without AVX2).
float dot_one_row(const BlockQ8_0* w, const BlockQ8_0* x, std::size_t n_blocks) {
    return dot_q8_0(w, x, n_blocks);
}
float dot_one_row(const BlockQ4_0* w, const BlockQ8_0* x, std::size_t n_blocks) {
    return dot_q4_0_q8_0(w, x, n_blocks);
}

// Rows per pass of the multi-row kernels: each activation block is loaded
// and converted once for 4 rows. 4 beat 2 (docs/bench/10-q8_0-multirow.txt).
constexpr std::size_t kRowsPerPass = 4;

// Software prefetch distance along each row's weights. With 4 row streams
// per thread the hardware prefetcher alone falls behind; for Q8_0, 8 blocks
// (272 bytes) ahead measured best of 4, 8 and 16. Q4_0 uses the same
// distance in bytes (15 of its 18-byte blocks); that was not tuned.
constexpr std::size_t kPrefetchBytes = 8 * sizeof(BlockQ8_0);

// Rows per dynamically scheduled chunk (see matvec_rows).
constexpr std::size_t kRowsPerChunk = 64;

#if defined(KESTREL_Q8_AVX2)
// Prefetches the byte kPrefetchBytes after `block`. The address may lie past
// the end of W, where a prefetch is harmless (it never faults); it is
// computed as an integer because forming such a pointer would be undefined
// behaviour.
inline void prefetch_ahead(const void* block) {
    const std::uintptr_t ahead = reinterpret_cast<std::uintptr_t>(block) + kPrefetchBytes;
    _mm_prefetch(reinterpret_cast<const char*>(ahead), _MM_HINT_T0);
}

// ggml's mul_sum_i8_pairs_float plus the fma that follows it: the 32 int8
// products w[i] * x[i] summed in 8 lanes of 4 consecutive elements, then
// acc += d * lanes. maddubs multiplies unsigned by signed bytes, so |w| is
// the unsigned operand and w's sign moves onto x (the "sign trick"); each
// int16 is a sum of two products of magnitude <= 128 * 127, so it never
// saturates as long as x is never -128 (activations from quantize_row_q8_0
// never are).
inline __m256 fma_block(__m256 d, __m256i qw, __m256i qx, __m256 acc) {
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i abs_w = _mm256_sign_epi8(qw, qw);
    const __m256i signed_x = _mm256_sign_epi8(qx, qw);
    const __m256i pairs16 = _mm256_maddubs_epi16(abs_w, signed_x);  // 16 x (2 products)
    const __m256i quads32 = _mm256_madd_epi16(ones, pairs16);       // 8 x (4 products)
    return _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(quads32), acc);
}

// A Q8_0 weight block's 32 int8 values.
inline __m256i load_values(const BlockQ8_0& w) {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w.qs));
}

// A Q4_0 weight block's 32 values q - 8 as int8, in element order: ggml's
// bytes_from_nibbles_32 (low nibbles in the low 16 bytes, high nibbles in
// the high 16), then minus 8.
inline __m256i load_values(const BlockQ4_0& w) {
    const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w.qs));
    const __m256i both = _mm256_set_m128i(_mm_srli_epi16(packed, 4), packed);
    const __m256i nibbles = _mm256_and_si256(both, _mm256_set1_epi8(0x0F));
    return _mm256_sub_epi8(nibbles, _mm256_set1_epi8(8));
}

inline void store_sums(const __m256* acc, std::size_t count, float* y) {
    for (std::size_t r = 0; r < count; ++r) {
        alignas(32) float lanes[8];
        _mm256_store_ps(lanes, acc[r]);
        y[r] = hsum_lanes(lanes);
    }
}
#endif

// y[r] = dot(W + r * blocks_per_row, x) for r < R, for Q8_0 or Q4_0 weights
// and a Q8_0 activation, with each x block loaded once for all R rows. Every
// row keeps its own accumulator and does exactly the single-row kernel's
// per-block arithmetic in the same order, so each y[r] is bit-identical to
// dot_q8_0 / dot_q4_0_q8_0 (and to ggml).
template <std::size_t R, typename WeightBlock>
void dot_rows(const WeightBlock* W, std::size_t blocks_per_row, const BlockQ8_0* x, float* y) {
#if defined(KESTREL_Q8_AVX2)
    __m256 acc[R];
    for (std::size_t r = 0; r < R; ++r) {
        acc[r] = _mm256_setzero_ps();
    }
    for (std::size_t b = 0; b < blocks_per_row; ++b) {
        const float dx = fp16_to_fp32(x[b].d);
        const __m256i qx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[b].qs));
        for (std::size_t r = 0; r < R; ++r) {
            const WeightBlock& w = W[r * blocks_per_row + b];
            prefetch_ahead(&w);
            // The weight's scale comes first in the product, as in ggml.
            const __m256 d = _mm256_set1_ps(fp16_to_fp32(w.d) * dx);
            acc[r] = fma_block(d, load_values(w), qx, acc[r]);
        }
    }
    store_sums(acc, R, y);
#else
    for (std::size_t r = 0; r < R; ++r) {
        y[r] = dot_one_row(W + r * blocks_per_row, x, blocks_per_row);
    }
#endif
}

// Tokens per tile of the batched kernel: each weight block, once loaded and
// expanded, feeds this many tokens' accumulators. Of 1-4, measured on
// TinyLlama's three matrix shapes with 128 tokens at 6 threads, 4 was best
// or tied (Q8_0 ~20 ms against ~26 for 1; Q4_0 23-27 against 36-44), though
// 4 x 4 accumulators plus operands exceed the 16 AVX2 registers.
constexpr std::size_t kTokensPerTile = 4;

// Y[t * ldy + r] = dot(W row r, X row t) for r < R, t < T: dot_rows for T
// activation rows at once. Each weight block is loaded and expanded once per
// tile and used for all T tokens. Every (r, t) accumulator sees exactly
// dot_rows' per-block arithmetic in the same order, so each result is
// bit-identical to the single-token kernel.
template <std::size_t R, std::size_t T, typename WeightBlock>
void dot_tile(const WeightBlock* W, std::size_t blocks_per_row, const BlockQ8_0* X, float* Y,
              std::size_t ldy) {
#if defined(KESTREL_Q8_AVX2)
    __m256 acc[R][T];
    for (std::size_t r = 0; r < R; ++r) {
        for (std::size_t t = 0; t < T; ++t) {
            acc[r][t] = _mm256_setzero_ps();
        }
    }
    for (std::size_t b = 0; b < blocks_per_row; ++b) {
        float dx[T];
        __m256i qx[T];
        for (std::size_t t = 0; t < T; ++t) {
            const BlockQ8_0& x = X[t * blocks_per_row + b];
            dx[t] = fp16_to_fp32(x.d);
            qx[t] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x.qs));
        }
        for (std::size_t r = 0; r < R; ++r) {
            const WeightBlock& w = W[r * blocks_per_row + b];
            prefetch_ahead(&w);
            const float dw = fp16_to_fp32(w.d);
            const __m256i qw = load_values(w);
            for (std::size_t t = 0; t < T; ++t) {
                // The weight's scale first, as in dot_rows.
                const __m256 d = _mm256_set1_ps(dw * dx[t]);
                acc[r][t] = fma_block(d, qw, qx[t], acc[r][t]);
            }
        }
    }
    for (std::size_t t = 0; t < T; ++t) {
        __m256 row_acc[R];
        for (std::size_t r = 0; r < R; ++r) {
            row_acc[r] = acc[r][t];
        }
        store_sums(row_acc, R, Y + t * ldy);
    }
#else
    for (std::size_t t = 0; t < T; ++t) {
        for (std::size_t r = 0; r < R; ++r) {
            Y[t * ldy + r] =
                dot_one_row(W + r * blocks_per_row, X + t * blocks_per_row, blocks_per_row);
        }
    }
#endif
}

// The batched matvec: for each group of kRowsPerPass weight rows (handed out
// dynamically as in matvec_rows), every token in tiles of kTokensPerTile.
// A group's weights (at most ~24 KB for TinyLlama's 5632-wide rows) stay in
// L1 while all tokens pass over them. The last out % kRowsPerPass rows go one
// row and one token at a time.
template <typename WeightBlock>
void matmul_rows(const WeightBlock* W, const BlockQ8_0* X, float* Y, std::size_t out,
                 std::size_t in, std::size_t n_tokens) {
    const std::size_t blocks_per_row = in / kQ8_0BlockValues;
    const std::size_t groups = out / kRowsPerPass;
    const std::size_t full_tiles = n_tokens / kTokensPerTile;
    [[maybe_unused]] const bool use_threads = out * in * n_tokens >= kQ8MatvecParallelMinWork;
    [[maybe_unused]] constexpr std::size_t kChunkGroups = kRowsPerChunk / kRowsPerPass;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, kChunkGroups) if (use_threads)
#endif
    for (std::size_t g = 0; g < groups; ++g) {
        const std::size_t o = g * kRowsPerPass;
        const WeightBlock* rows = W + o * blocks_per_row;
        for (std::size_t tile = 0; tile < full_tiles; ++tile) {
            const std::size_t t = tile * kTokensPerTile;
            dot_tile<kRowsPerPass, kTokensPerTile>(rows, blocks_per_row, X + t * blocks_per_row,
                                                   Y + t * out + o, out);
        }
        for (std::size_t t = full_tiles * kTokensPerTile; t < n_tokens; ++t) {
            dot_rows<kRowsPerPass>(rows, blocks_per_row, X + t * blocks_per_row, Y + t * out + o);
        }
    }
    for (std::size_t o = groups * kRowsPerPass; o < out; ++o) {
        for (std::size_t t = 0; t < n_tokens; ++t) {
            Y[t * out + o] =
                dot_one_row(W + o * blocks_per_row, X + t * blocks_per_row, blocks_per_row);
        }
    }
}

// Groups of kRowsPerPass rows, handed out dynamically in chunks of
// kRowsPerChunk rows; the last out % kRowsPerPass rows one at a time.
//
// Dynamic, not static, chunks: static equal chunks were 7-10% slower at 6
// threads, because this CPU mixes P and E cores (and WSL2 does not pin
// threads), so equal shares finish at different times and everyone waits for
// the slowest. 64-row chunks (~140 KB of Q8_0 weights for 2048-wide rows)
// keep the per-chunk atomic negligible and beat 128-row chunks. Every y[o] is
// computed the same way whichever thread runs it, so results stay identical
// across thread counts.
template <typename WeightBlock>
void matvec_rows(const WeightBlock* W, const BlockQ8_0* x, float* y, std::size_t out,
                 std::size_t in) {
    const std::size_t blocks_per_row = in / kQ8_0BlockValues;
    const std::size_t groups = out / kRowsPerPass;
    [[maybe_unused]] const bool use_threads = out * in >= kQ8MatvecParallelMinWork;
    [[maybe_unused]] constexpr std::size_t kChunkGroups = kRowsPerChunk / kRowsPerPass;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, kChunkGroups) if (use_threads)
#endif
    for (std::size_t g = 0; g < groups; ++g) {
        const std::size_t o = g * kRowsPerPass;
        dot_rows<kRowsPerPass>(W + o * blocks_per_row, blocks_per_row, x, y + o);
    }
    for (std::size_t o = groups * kRowsPerPass; o < out; ++o) {
        y[o] = dot_one_row(W + o * blocks_per_row, x, blocks_per_row);
    }
}

}  // namespace

void matvec_q8_0(const BlockQ8_0* W, const BlockQ8_0* x, float* y, std::size_t out,
                 std::size_t in) {
    matvec_rows(W, x, y, out, in);
}

void matmul_q8_0(const BlockQ8_0* W, const BlockQ8_0* X, float* Y, std::size_t out, std::size_t in,
                 std::size_t n_tokens) {
    matmul_rows(W, X, Y, out, in, n_tokens);
}

void matmul_q4_0(const BlockQ4_0* W, const BlockQ8_0* X, float* Y, std::size_t out, std::size_t in,
                 std::size_t n_tokens) {
    matmul_rows(W, X, Y, out, in, n_tokens);
}

void matvec_q6_K(const BlockQ6_K* W, const BlockQ8_K* x, float* y, std::size_t out,
                 std::size_t in) {
    const std::size_t blocks_per_row = in / kQK_K;
    [[maybe_unused]] const bool use_threads = out * in >= kQ8MatvecParallelMinWork;
    // One row at a time, dynamic chunks for the hybrid cores (see
    // matvec_rows). Only TinyLlama Q4_0's output layer is Q6_K, so the
    // multi-row and prefetch treatment was not applied here.
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, kRowsPerChunk) if (use_threads)
#endif
    for (std::size_t o = 0; o < out; ++o) {
        y[o] = dot_q6_K_q8_K(W + o * blocks_per_row, x, blocks_per_row);
    }
}

float dot_q4_0_q8_0(const BlockQ4_0* x, const BlockQ8_0* y, std::size_t n_blocks) {
#if defined(KESTREL_Q8_AVX2)
    float result = 0.0f;
    dot_rows<1>(x, n_blocks, y, &result);
    return result;
#else
    return dot_q4_0_q8_0_portable(x, y, n_blocks);
#endif
}

void matvec_q4_0(const BlockQ4_0* W, const BlockQ8_0* x, float* y, std::size_t out,
                 std::size_t in) {
    matvec_rows(W, x, y, out, in);
}

}  // namespace ops
}  // namespace kestrel

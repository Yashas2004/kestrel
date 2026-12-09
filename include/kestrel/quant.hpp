#pragma once

// ggml / GGUF quantized block formats (Q8_0, Q4_0, Q8_K) and their
// matrix-vector kernels.

#include <cstddef>
#include <cstdint>

namespace kestrel {

// IEEE half precision <-> single precision. fp32_to_fp16 rounds to nearest,
// ties to even (as the F16C instruction does); results are identical with
// and without F16C.
std::uint16_t fp32_to_fp16(float value);
float fp16_to_fp32(std::uint16_t bits);

// The software versions used when F16C is unavailable; always built so tests
// can compare them with the hardware conversion.
std::uint16_t fp32_to_fp16_portable(float value);
float fp16_to_fp32_portable(std::uint16_t bits);

// Row versions of fp32_to_fp16 / fp16_to_fp32 for n values, 8 at a time with
// F16C when available. Results are identical to the one-value functions.
void fp32_to_fp16_row(const float* x, std::uint16_t* y, std::size_t n);
void fp16_to_fp32_row(const std::uint16_t* x, float* y, std::size_t n);

// A Q8_0 block: 32 values stored as int8 q[i] with one fp16 scale d, so
// value[i] = d * q[i]. 34 bytes, the same layout as ggml's block_q8_0.
constexpr std::size_t kQ8_0BlockValues = 32;
struct BlockQ8_0 {
    std::uint16_t d;  // fp16 bits
    std::int8_t qs[kQ8_0BlockValues];
};
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must match ggml's 34-byte block_q8_0");

// A Q4_0 block: 32 values as 4-bit q in [0, 15] with one fp16 scale d, so
// value[i] = d * (q[i] - 8). Byte j holds element j in its low nibble and
// element j + 16 in its high nibble. 18 bytes, ggml's block_q4_0.
constexpr std::size_t kQ4_0BlockValues = 32;
struct BlockQ4_0 {
    std::uint16_t d;  // fp16 bits
    std::uint8_t qs[kQ4_0BlockValues / 2];
};
static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 must match ggml's 18-byte block_q4_0");

// A Q8_K block, the activation format of ggml's k-quant dot products: 256
// values as int8 q with a float scale d (value = d * q), plus the sums of q
// over each group of 16 (used to apply weight offsets). 292 bytes, ggml's
// block_q8_K.
constexpr std::size_t kQK_K = 256;
struct BlockQ8_K {
    float d;
    std::int8_t qs[kQK_K];
    std::int16_t bsums[kQK_K / 16];
};
static_assert(sizeof(BlockQ8_K) == 292, "BlockQ8_K must match ggml's 292-byte block_q8_K");

namespace ops {

// True if the library was built with the AVX2 Q8_0 kernels, false if it
// uses the (much slower) portable scalar code.
bool q8_0_uses_avx2();

// Quantizes n floats (n a multiple of 32) into n / 32 blocks, the way ggml
// quantizes activations on x86: per block, amax = max |x|, d = amax / 127
// (stored as fp16), and q = round(x * (127 / amax)) with ties to even.
void quantize_row_q8_0(const float* x, BlockQ8_0* y, std::size_t n);

// The inverse: y[i] = fp16_to_fp32(d) * q[i], for n values.
void dequantize_row_q8_0(const BlockQ8_0* x, float* y, std::size_t n);

// Dot product of two Q8_0 rows of n_blocks blocks each. Same arithmetic
// (and result, bit for bit) as ggml's AVX2 ggml_vec_dot_q8_0_q8_0.
float dot_q8_0(const BlockQ8_0* x, const BlockQ8_0* y, std::size_t n_blocks);

// y[o] = dot(W[o, :], x) for Q8_0 weights W [out, in] (in a multiple of 32)
// and an activation x already quantized with quantize_row_q8_0. Rows are
// split across threads.
void matvec_q8_0(const BlockQ8_0* W, const BlockQ8_0* x, float* y, std::size_t out, std::size_t in);

// Quantizes n floats (n a multiple of 256) into n / 256 Q8_K blocks exactly
// as ggml's quantize_row_q8_K (on x86, its reference code): max is the value
// with the largest magnitude (the first, on ties), iscale = -127 / max,
// q = min(127, round(iscale * x)) rounding half to even, d = 1 / iscale. An
// all-zero block gets d = 0 and zero quants and sums.
void quantize_row_q8_K(const float* x, BlockQ8_K* y, std::size_t n);

// Q4_0 to floats, as ggml's dequantize_row_q4_0: y = (q - 8) * d, for n
// values (n a multiple of 32).
void dequantize_row_q4_0(const BlockQ4_0* x, float* y, std::size_t n);

// Dot product of a Q4_0 row and a Q8_0 activation, n_blocks blocks each.
// Same arithmetic, bit for bit, as ggml's AVX2 ggml_vec_dot_q4_0_q8_0: the
// Q4_0 block is expanded to 32 int8 values q - 8 and then multiplied exactly
// like two Q8_0 blocks (see dot_q8_0).
float dot_q4_0_q8_0(const BlockQ4_0* x, const BlockQ8_0* y, std::size_t n_blocks);

// The portable code dot_q4_0_q8_0 uses without AVX2; always built, so tests
// can check the AVX2 kernel against it.
float dot_q4_0_q8_0_portable(const BlockQ4_0* x, const BlockQ8_0* y, std::size_t n_blocks);

// y[o] = dot(W[o, :], x) for Q4_0 weights W [out, in] (in a multiple of 32)
// and a Q8_0 activation x (from quantize_row_q8_0), like matvec_q8_0: 4 rows
// per pass, rows split across threads, bit-identical to dot_q4_0_q8_0.
void matvec_q4_0(const BlockQ4_0* W, const BlockQ8_0* x, float* y, std::size_t out, std::size_t in);

}  // namespace ops
}  // namespace kestrel

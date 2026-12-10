#pragma once

// ggml / GGUF quantized block formats (Q8_0, Q4_0, Q8_K, Q6_K) and their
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

// A Q6_K super-block: 256 values as 6-bit q in [0, 63], in 16 groups of 16
// with an int8 scale each, and one fp16 scale d: value = d * scale * (q - 32).
// The low 4 bits of q are in ql, the high 2 in qh (see dequantize_row_q6_K
// for the layout). 210 bytes, ggml's block_q6_K.
struct BlockQ6_K {
    std::uint8_t ql[kQK_K / 2];
    std::uint8_t qh[kQK_K / 4];
    std::int8_t scales[kQK_K / 16];
    std::uint16_t d;  // fp16 bits
};
static_assert(sizeof(BlockQ6_K) == 210, "BlockQ6_K must match ggml's 210-byte block_q6_K");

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

// Batched versions for prompt processing: Y[t, o] = dot(W[o, :], X[t, :]) for
// n_tokens activation rows X (each in / 32 Q8_0 blocks, row after row) and Y
// [n_tokens, out]. Each group of 4 weight rows is read once from memory and
// used for every token, so weight traffic no longer grows with n_tokens.
// Every Y[t, o] gets exactly the per-block arithmetic of the single-token
// kernel, in the same order, so it is bit-identical to matvec_q8_0 /
// matvec_q4_0 on row t of X, at any thread count.
void matmul_q8_0(const BlockQ8_0* W, const BlockQ8_0* X, float* Y, std::size_t out, std::size_t in,
                 std::size_t n_tokens);
void matmul_q4_0(const BlockQ4_0* W, const BlockQ8_0* X, float* Y, std::size_t out, std::size_t in,
                 std::size_t n_tokens);

// Q6_K to floats, as ggml's dequantize_row_q6_K: for n values (n a multiple
// of 256), y = (d * scale) * (q - 32).
void dequantize_row_q6_K(const BlockQ6_K* x, float* y, std::size_t n);

// Dot product of a Q6_K row and a Q8_K activation, n_blocks super-blocks
// each. Same arithmetic, bit for bit, as ggml's AVX2 ggml_vec_dot_q6_K_q8_K:
// per super-block, 8 integer lane sums of q * scale * y (element i of each
// 32-element run goes to lane i / 4), minus 32 * scale * (group sums of y),
// then one fma with y.d * d, lanes added in hsum_float_8's order.
float dot_q6_K_q8_K(const BlockQ6_K* x, const BlockQ8_K* y, std::size_t n_blocks);

// The portable code dot_q6_K_q8_K uses without AVX2; always built for tests.
float dot_q6_K_q8_K_portable(const BlockQ6_K* x, const BlockQ8_K* y, std::size_t n_blocks);

// y[o] = dot(W[o, :], x) for Q6_K weights W [out, in] (in a multiple of 256)
// and a Q8_K activation x (from quantize_row_q8_K). Rows are split across
// threads in dynamic chunks, one row at a time.
void matvec_q6_K(const BlockQ6_K* W, const BlockQ8_K* x, float* y, std::size_t out, std::size_t in);

}  // namespace ops
}  // namespace kestrel

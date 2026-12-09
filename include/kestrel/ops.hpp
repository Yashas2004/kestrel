#pragma once

#include <cstddef>

#include "kestrel/tensor.hpp"

// Core tensor operations used by transformer inference.
// Every function takes its inputs by const reference and returns a new Tensor.
// Shape problems throw std::invalid_argument with a message describing them.
namespace kestrel::ops {

// Elementwise a + b. Shapes must match exactly (no broadcasting).
Tensor add(const Tensor& a, const Tensor& b);

// Raw-array version: out[i] = a[i] + b[i] for i < n. out may be a or b.
void add(const float* a, const float* b, float* out, std::size_t n);

// Elementwise a * b. Shapes must match exactly (no broadcasting).
Tensor mul(const Tensor& a, const Tensor& b);

// Matrix product of 2D tensors: [M, K] x [K, N] -> [M, N].
// This is the one to use. With AVX2 + FMA available at compile time it runs a
// packed 6x16 register-blocked micro-kernel; otherwise it uses matmul_blocked.
// When a has one row (M == 1, e.g. decoding one token) it uses a separate
// GEMV path that streams b without packing.
Tensor matmul(const Tensor& a, const Tensor& b);

// Cache-blocked matmul with a plain C++ inner loop (no packing, no intrinsics).
// The portable fallback for matmul, and a benchmark comparison point.
Tensor matmul_blocked(const Tensor& a, const Tensor& b);

// Same result as matmul, computed with a simple triple loop. Slow, but easy
// to verify by eye, so tests use it as the reference for matmul.
Tensor matmul_naive(const Tensor& a, const Tensor& b);

// Matrix-vector product for weights stored [out, in] (row-major, as in
// llama2.c checkpoints): y[o] = dot(W[o, :], x). W is [out, in], x is [in];
// returns [out]. Rows are split across threads.
Tensor matvec(const Tensor& W, const Tensor& x);

// Same, on raw arrays: W has out * in floats, x has in, y receives out.
// Writes into y and allocates nothing; for weights that are not Tensors
// (e.g. memory-mapped checkpoints). y must not overlap W or x.
void matvec(const float* W, const float* x, float* y, std::size_t out, std::size_t in);

// Softmax over the last dimension of a 2D tensor (each row sums to 1).
Tensor softmax(const Tensor& x);

// RMS normalization of each row of x ([rows, dim]), scaled by weight ([dim]):
//   out[r][i] = x[r][i] / sqrt(mean(x[r]^2) + eps) * weight[i]
Tensor rmsnorm(const Tensor& x, const Tensor& weight, float eps = 1e-5f);

// Raw-array version for one row of length dim. Writes out and allocates
// nothing; out may be x (normalizing in place).
void rmsnorm(const float* x, const float* weight, float* out, std::size_t dim, float eps = 1e-5f);

// Elementwise SiLU (a.k.a. swish): x * sigmoid(x).
Tensor silu(const Tensor& x);

}  // namespace kestrel::ops

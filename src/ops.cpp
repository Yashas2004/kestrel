#include "kestrel/ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace kestrel::ops {

namespace {

// Formats a shape as "[2, 3]" for error messages.
std::string shape_to_string(const Tensor::Shape& shape) {
    std::string text = "[";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) {
            text += ", ";
        }
        text += std::to_string(shape[i]);
    }
    text += "]";
    return text;
}

void require_same_shape(const char* op, const Tensor& a, const Tensor& b) {
    if (a.shape() != b.shape()) {
        throw std::invalid_argument(std::string(op) + ": shape mismatch " +
                                    shape_to_string(a.shape()) + " vs " +
                                    shape_to_string(b.shape()));
    }
}

void require_ndim(const char* op, const char* name, const Tensor& t, std::size_t ndim) {
    if (t.ndim() != ndim) {
        throw std::invalid_argument(std::string(op) + ": " + name + " must be " +
                                    std::to_string(ndim) + "D, got shape " +
                                    shape_to_string(t.shape()));
    }
}

// Checks a [M, K] x [K, N] matmul and returns {M, K, N}.
struct MatmulDims {
    std::size_t m;
    std::size_t k;
    std::size_t n;
};

MatmulDims check_matmul_shapes(const char* op, const Tensor& a, const Tensor& b) {
    require_ndim(op, "a", a, 2);
    require_ndim(op, "b", b, 2);
    if (b.shape()[0] != a.shape()[1]) {
        throw std::invalid_argument(std::string(op) + ": inner dimensions differ, " +
                                    shape_to_string(a.shape()) + " x " +
                                    shape_to_string(b.shape()));
    }
    return MatmulDims{a.shape()[0], a.shape()[1], b.shape()[1]};
}

// Block sizes for the cache-blocked matmul. Each block of work multiplies a
// kBlockM x kBlockK tile of A by a kBlockK x kBlockN tile of B into a
// kBlockM x kBlockN tile of C. With floats (4 bytes) that is:
//
//   C tile: 64 x 64  =  16 KiB  -> fits in L1 data cache (48 KiB on the dev
//                                   machine) with room to spare, so the C row
//                                   being updated stays in L1 across the k loop.
//   B tile: 256 x 64 =  64 KiB  -> too big for L1 but well inside L2
//                                   (1.25 MiB). It is re-read once for every
//                                   row i of the tile, so those re-reads hit L2
//                                   instead of main memory.
//   A tile: 64 x 256 =  64 KiB  -> each A element is loaded once per j-tile
//                                   and kept in a register for the inner loop.
//
// Together A, B and C tiles are ~144 KiB, comfortably inside L2. A row of the
// B tile and of the C tile is 64 floats = 256 bytes = 4 cache lines, long
// enough for SIMD and the hardware prefetcher to be effective.
constexpr std::size_t kBlockM = 64;
constexpr std::size_t kBlockK = 256;
constexpr std::size_t kBlockN = 64;

// Inner kernel: C[i0:i_end, j0:j_end] += A[i0:i_end, k0:k_end] * B[k0:k_end, j0:j_end].
// lda/ldb/ldc are row lengths (the leading dimension) of each full matrix.
//
// __restrict__ promises the compiler that A, B and C do not overlap, so a
// store to C cannot change a value already loaded from A or B. Without it the
// compiler must assume they might alias and is much more reluctant to
// vectorize the j loop.
void matmul_tile(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
                 std::size_t lda, std::size_t ldb, std::size_t ldc, std::size_t i0,
                 std::size_t i_end, std::size_t k0, std::size_t k_end, std::size_t j0,
                 std::size_t j_end) {
    for (std::size_t i = i0; i < i_end; ++i) {
        for (std::size_t k = k0; k < k_end; ++k) {
            const float a_ik = A[i * lda + k];
            for (std::size_t j = j0; j < j_end; ++j) {
                C[i * ldc + j] += a_ik * B[k * ldb + j];
            }
        }
    }
}

}  // namespace

Tensor add(const Tensor& a, const Tensor& b) {
    require_same_shape("add", a, b);
    Tensor out(a.shape());
    for (std::size_t i = 0; i < a.numel(); ++i) {
        out.data()[i] = a.data()[i] + b.data()[i];
    }
    return out;
}

Tensor mul(const Tensor& a, const Tensor& b) {
    require_same_shape("mul", a, b);
    Tensor out(a.shape());
    for (std::size_t i = 0; i < a.numel(); ++i) {
        out.data()[i] = a.data()[i] * b.data()[i];
    }
    return out;
}

Tensor matmul_naive(const Tensor& a, const Tensor& b) {
    const MatmulDims dims = check_matmul_shapes("matmul_naive", a, b);
    const std::size_t M = dims.m;
    const std::size_t K = dims.k;
    const std::size_t N = dims.n;

    const float* A = a.data();
    const float* B = b.data();
    Tensor out(Tensor::Shape{M, N});  // starts at zero, we accumulate into it
    float* C = out.data();

    // Loop order i-k-j rather than the textbook i-j-k.
    //
    // In i-j-k, the innermost loop walks k, reading B[k][j] for k = 0, 1, 2...
    // Those elements are N floats apart in memory (one per row of B), so every
    // step touches a different cache line and the cache gets little reuse.
    //
    // In i-k-j, the innermost loop walks j instead. A[i][k] is fixed for the
    // whole loop, and both B[k][j] and C[i][j] are read one element after the
    // next along a row, which is contiguous memory. That uses every float of
    // each cache line fetched, lets the hardware prefetcher stream rows ahead,
    // and is easy for the compiler to vectorize.
    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t k = 0; k < K; ++k) {
            const float a_ik = A[i * K + k];
            for (std::size_t j = 0; j < N; ++j) {
                C[i * N + j] += a_ik * B[k * N + j];
            }
        }
    }
    return out;
}

Tensor matmul(const Tensor& a, const Tensor& b) {
    const MatmulDims dims = check_matmul_shapes("matmul", a, b);
    const std::size_t M = dims.m;
    const std::size_t K = dims.k;
    const std::size_t N = dims.n;

    Tensor out(Tensor::Shape{M, N});  // starts at zero, tiles accumulate into it

    // Walk the output in tiles. The last tile in each direction may be
    // smaller than the block size when a dimension is not a multiple of it;
    // std::min clamps the tile end to the matrix edge.
    for (std::size_t i0 = 0; i0 < M; i0 += kBlockM) {
        const std::size_t i_end = std::min(i0 + kBlockM, M);
        for (std::size_t k0 = 0; k0 < K; k0 += kBlockK) {
            const std::size_t k_end = std::min(k0 + kBlockK, K);
            for (std::size_t j0 = 0; j0 < N; j0 += kBlockN) {
                const std::size_t j_end = std::min(j0 + kBlockN, N);
                matmul_tile(a.data(), b.data(), out.data(), K, N, N, i0, i_end, k0, k_end, j0,
                            j_end);
            }
        }
    }
    return out;
}

Tensor softmax(const Tensor& x) {
    require_ndim("softmax", "x", x, 2);
    const std::size_t rows = x.shape()[0];
    const std::size_t cols = x.shape()[1];
    Tensor out(x.shape());

    for (std::size_t r = 0; r < rows; ++r) {
        const float* in_row = x.data() + r * cols;
        float* out_row = out.data() + r * cols;

        // Subtracting the row max makes the largest exponent exp(0) = 1, so
        // exp() can't overflow to inf for large inputs. The result is
        // unchanged because the factor exp(-max) cancels in the division.
        float row_max = -INFINITY;
        for (std::size_t c = 0; c < cols; ++c) {
            if (in_row[c] > row_max) {
                row_max = in_row[c];
            }
        }

        // Accumulate in double: adding thousands of floats one at a time
        // loses precision as the running total grows.
        double sum = 0.0;
        for (std::size_t c = 0; c < cols; ++c) {
            out_row[c] = std::exp(in_row[c] - row_max);
            sum += static_cast<double>(out_row[c]);
        }

        for (std::size_t c = 0; c < cols; ++c) {
            out_row[c] = static_cast<float>(static_cast<double>(out_row[c]) / sum);
        }
    }
    return out;
}

Tensor rmsnorm(const Tensor& x, const Tensor& weight, float eps) {
    require_ndim("rmsnorm", "x", x, 2);
    require_ndim("rmsnorm", "weight", weight, 1);
    const std::size_t rows = x.shape()[0];
    const std::size_t dim = x.shape()[1];
    if (weight.shape()[0] != dim) {
        throw std::invalid_argument("rmsnorm: weight shape " + shape_to_string(weight.shape()) +
                                    " does not match last dimension of x " +
                                    shape_to_string(x.shape()));
    }

    Tensor out(x.shape());
    for (std::size_t r = 0; r < rows; ++r) {
        const float* in_row = x.data() + r * dim;
        float* out_row = out.data() + r * dim;

        // Accumulate in double for the same reason as softmax.
        double sum_squares = 0.0;
        for (std::size_t i = 0; i < dim; ++i) {
            const double v = static_cast<double>(in_row[i]);
            sum_squares += v * v;
        }
        const double mean_square = sum_squares / static_cast<double>(dim);
        const float inv_rms =
            static_cast<float>(1.0 / std::sqrt(mean_square + static_cast<double>(eps)));

        for (std::size_t i = 0; i < dim; ++i) {
            out_row[i] = in_row[i] * inv_rms * weight.data()[i];
        }
    }
    return out;
}

Tensor silu(const Tensor& x) {
    Tensor out(x.shape());
    for (std::size_t i = 0; i < x.numel(); ++i) {
        const float v = x.data()[i];
        const float sigmoid = 1.0f / (1.0f + std::exp(-v));
        out.data()[i] = v * sigmoid;
    }
    return out;
}

}  // namespace kestrel::ops

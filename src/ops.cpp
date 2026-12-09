#include "kestrel/ops.hpp"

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

Tensor matmul(const Tensor& a, const Tensor& b) {
    require_ndim("matmul", "a", a, 2);
    require_ndim("matmul", "b", b, 2);
    const std::size_t M = a.shape()[0];
    const std::size_t K = a.shape()[1];
    const std::size_t N = b.shape()[1];
    if (b.shape()[0] != K) {
        throw std::invalid_argument("matmul: inner dimensions differ, " +
                                    shape_to_string(a.shape()) + " x " +
                                    shape_to_string(b.shape()));
    }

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

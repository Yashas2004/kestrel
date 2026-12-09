#include "kestrel/ops.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "kestrel/tensor.hpp"
#include "kestrel/threading.hpp"

using kestrel::Tensor;
using Shape = Tensor::Shape;
namespace ops = kestrel::ops;

namespace {

constexpr float kTol = 1e-5f;

// Checks every element of `actual` against `expected` within kTol.
void expect_all_near(const Tensor& actual, const std::vector<float>& expected) {
    ASSERT_EQ(actual.numel(), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(actual.data()[i], expected[i], kTol) << "element " << i;
    }
}

}  // namespace

// --- add / mul ---------------------------------------------------------------

TEST(Ops, AddIsElementwise) {
    Tensor a(Shape{2, 2}, {1, 2, 3, 4});
    Tensor b(Shape{2, 2}, {10, 20, 30, 40});
    Tensor c = ops::add(a, b);
    EXPECT_EQ(c.shape(), (Shape{2, 2}));
    expect_all_near(c, {11, 22, 33, 44});
}

TEST(Ops, MulIsElementwise) {
    Tensor a(Shape{2, 2}, {1, 2, 3, 4});
    Tensor b(Shape{2, 2}, {10, 20, 30, -0.5f});
    expect_all_near(ops::mul(a, b), {10, 40, 90, -2});
}

TEST(Ops, AddAndMulRejectShapeMismatch) {
    Tensor a(Shape{2, 3});
    Tensor b(Shape{3, 2});  // same numel, different shape
    Tensor c(Shape{6});
    EXPECT_THROW(ops::add(a, b), std::invalid_argument);
    EXPECT_THROW(ops::add(a, c), std::invalid_argument);
    EXPECT_THROW(ops::mul(a, b), std::invalid_argument);
}

// --- matmul ------------------------------------------------------------------

TEST(Ops, MatmulTwoByThreeTimesThreeByTwo) {
    // [1 2 3]   [ 7  8]   [1*7+2*9+3*11  1*8+2*10+3*12]   [ 58  64]
    // [4 5 6] x [ 9 10] = [4*7+5*9+6*11  4*8+5*10+6*12] = [139 154]
    //           [11 12]
    Tensor a(Shape{2, 3}, {1, 2, 3, 4, 5, 6});
    Tensor b(Shape{3, 2}, {7, 8, 9, 10, 11, 12});
    Tensor c = ops::matmul(a, b);
    EXPECT_EQ(c.shape(), (Shape{2, 2}));
    expect_all_near(c, {58, 64, 139, 154});
    expect_all_near(ops::matmul_naive(a, b), {58, 64, 139, 154});
    expect_all_near(ops::matmul_blocked(a, b), {58, 64, 139, 154});
}

TEST(Ops, MatmulByIdentityReturnsInput) {
    Tensor a(Shape{2, 3}, {1, -2, 3.5f, 4, 0, -6});
    Tensor identity(Shape{3, 3}, {1, 0, 0, 0, 1, 0, 0, 0, 1});
    expect_all_near(ops::matmul(a, identity), {1, -2, 3.5f, 4, 0, -6});
}

TEST(Ops, MatmulRejectsBadShapes) {
    Tensor a(Shape{2, 3});
    Tensor b(Shape{2, 2});  // inner dims 3 vs 2
    EXPECT_THROW(ops::matmul(a, b), std::invalid_argument);
    EXPECT_THROW(ops::matmul(Tensor(Shape{3}), Tensor(Shape{3, 1})), std::invalid_argument);
    EXPECT_THROW(ops::matmul_naive(a, b), std::invalid_argument);
    EXPECT_THROW(ops::matmul_blocked(a, b), std::invalid_argument);
}

Tensor random_tensor(const Shape& shape, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    Tensor t(shape);
    for (std::size_t i = 0; i < t.numel(); ++i) {
        t.data()[i] = dist(rng);
    }
    return t;
}

// Compares every matmul implementation against matmul_naive. The shapes
// cover 1x1x1, exactly one 6x16 micro-tile (6x16x1), one past it in every
// direction (7x17x3), exact and ragged 64-blocks, and shapes larger than the
// packing blocks (MC=72, KC=256) so several pack/edge paths run per call.
//
// Why a tolerance instead of exact equality: float arithmetic rounds after
// every operation, so results depend on how the sum is formed. The AVX2
// matmul uses fused multiply-add (FMA), which rounds a*b+c once instead of
// twice, so its results differ from matmul_naive in the last bits even
// though both add the K products in the same k order. Future kernels may
// also split or reorder the sum. Each of those is correct, just rounded
// differently.
//
// The tolerance is relative to the result's size, with a floor of 1 so
// values near zero (where the K terms cancelled out) are compared on an
// absolute scale instead of demanding tiny relative error. 1e-4 is far
// above float rounding for K <= 300 but far below the error from a missed
// or doubled term (each term is up to 1 in size).
TEST(Ops, MatmulImplementationsMatchNaive) {
    struct Case {
        std::size_t m;
        std::size_t k;
        std::size_t n;
    };
    const Case cases[] = {{1, 1, 1},    {6, 1, 16},    {7, 3, 17},      {37, 53, 71},
                          {64, 64, 64}, {65, 129, 33}, {200, 300, 150}, {513, 257, 129}};

    struct Impl {
        const char* name;
        Tensor (*fn)(const Tensor&, const Tensor&);
    };
    const Impl impls[] = {{"matmul", ops::matmul}, {"matmul_blocked", ops::matmul_blocked}};

    constexpr float kRelTol = 1e-4f;

    unsigned seed = 100;
    for (const Case& c : cases) {
        const Tensor a = random_tensor({c.m, c.k}, seed++);
        const Tensor b = random_tensor({c.k, c.n}, seed++);
        const Tensor expected = ops::matmul_naive(a, b);

        for (const Impl& impl : impls) {
            SCOPED_TRACE(std::string(impl.name) + " on " + std::to_string(c.m) + "x" +
                         std::to_string(c.k) + "x" + std::to_string(c.n));
            const Tensor actual = impl.fn(a, b);
            ASSERT_EQ(actual.shape(), (Shape{c.m, c.n}));

            for (std::size_t i = 0; i < expected.numel(); ++i) {
                const float ref = expected.data()[i];
                const float tol = kRelTol * std::max(1.0f, std::fabs(ref));
                ASSERT_NEAR(actual.data()[i], ref, tol) << "element " << i;
            }
        }
    }
}

// Restores the thread count when a test ends, even if an assertion fails.
class ThreadCountGuard {
   public:
    ThreadCountGuard() : saved_(kestrel::get_num_threads()) {}
    ~ThreadCountGuard() { kestrel::set_num_threads(saved_); }
    ThreadCountGuard(const ThreadCountGuard&) = delete;
    ThreadCountGuard& operator=(const ThreadCountGuard&) = delete;

   private:
    int saved_;
};

// Runs matmul on random m x k x n inputs with 1, 2, 4 and the maximum
// number of threads, checking each result against matmul_naive (same
// tolerance and reasoning as above).
//
// It also checks that every thread count gives bit-for-bit the same result as
// one thread. That holds because each element of C is written by exactly one
// thread per K block, and K blocks are separated by barriers, so the order of
// operations per element never depends on the thread count. A data race
// would very likely break this exact match.
void check_matmul_at_all_thread_counts(std::size_t m, std::size_t k, std::size_t n, unsigned seed) {
    SCOPED_TRACE("shape " + std::to_string(m) + "x" + std::to_string(k) + "x" + std::to_string(n));
    ThreadCountGuard guard;
    const int max_threads = kestrel::get_num_threads();
    const int thread_counts[] = {1, 2, 4, max_threads};
    constexpr float kRelTol = 1e-4f;

    const Tensor a = random_tensor({m, k}, seed);
    const Tensor b = random_tensor({k, n}, seed + 1);
    const Tensor expected = ops::matmul_naive(a, b);

    kestrel::set_num_threads(1);
    const Tensor single = ops::matmul(a, b);

    for (int threads : thread_counts) {
        SCOPED_TRACE(std::to_string(threads) + " threads");
        kestrel::set_num_threads(threads);
        const Tensor actual = ops::matmul(a, b);
        ASSERT_EQ(actual.shape(), (Shape{m, n}));

        for (std::size_t i = 0; i < expected.numel(); ++i) {
            const float ref = expected.data()[i];
            const float tol = kRelTol * std::max(1.0f, std::fabs(ref));
            ASSERT_NEAR(actual.data()[i], ref, tol) << "element " << i;
            ASSERT_EQ(actual.data()[i], single.data()[i]) << "element " << i;
        }
    }
}

TEST(Ops, MatmulIsCorrectAtAnyThreadCount) {
    check_matmul_at_all_thread_counts(37, 53, 71, 500);
    check_matmul_at_all_thread_counts(513, 257, 129, 502);
    // 1000^3 is the realistic size, but the naive reference takes ~25 s in a
    // Debug + ASan build (no optimization), so Debug uses a smaller shape that
    // still spans several MC, KC and NR blocks.
#ifdef NDEBUG
    check_matmul_at_all_thread_counts(1000, 1000, 1000, 504);
#else
    check_matmul_at_all_thread_counts(300, 200, 250, 504);
#endif
}

// M == 1 goes through the GEMV path. 1x7x33 has a scalar tail (33 is not a
// multiple of 8); 4096x4096 and 4096x11008 are real decode sizes (attention
// and MLP projections of a 7B-class model), the latter with a partial last
// 256-column chunk.
TEST(Ops, GemvIsCorrectAtAnyThreadCount) {
    check_matmul_at_all_thread_counts(1, 1, 1, 600);
    check_matmul_at_all_thread_counts(1, 7, 33, 602);
    check_matmul_at_all_thread_counts(1, 4096, 4096, 604);
    // ~7 s in a Debug + ASan build, so only in optimized builds.
#ifdef NDEBUG
    check_matmul_at_all_thread_counts(1, 4096, 11008, 606);
#endif
}

// matvec(W[out, in], x[in]) against matmul_naive(W, x as [in, 1]), at every
// thread count. Each y[o] is one row's dot product, computed by one thread
// in a fixed order, so results must also be bit-identical across threads.
void check_matvec(std::size_t out, std::size_t in, unsigned seed) {
    SCOPED_TRACE("matvec " + std::to_string(out) + "x" + std::to_string(in));
    ThreadCountGuard guard;
    const int thread_counts[] = {1, 2, 4, kestrel::get_num_threads()};
    constexpr float kRelTol = 1e-4f;

    const Tensor W = random_tensor({out, in}, seed);
    const Tensor x_column = random_tensor({in, 1}, seed + 1);
    const Tensor x(Shape{in}, std::vector<float>(x_column.data(), x_column.data() + in));
    const Tensor expected = ops::matmul_naive(W, x_column);  // [out, 1]

    kestrel::set_num_threads(1);
    const Tensor single = ops::matvec(W, x);

    for (int threads : thread_counts) {
        SCOPED_TRACE(std::to_string(threads) + " threads");
        kestrel::set_num_threads(threads);
        const Tensor y = ops::matvec(W, x);
        ASSERT_EQ(y.shape(), (Shape{out}));
        for (std::size_t o = 0; o < out; ++o) {
            const float ref = expected.data()[o];
            ASSERT_NEAR(y.data()[o], ref, kRelTol * std::max(1.0f, std::fabs(ref))) << "row " << o;
            ASSERT_EQ(y.data()[o], single.data()[o]) << "row " << o;
        }
    }
}

TEST(Ops, MatvecMatchesNaive) {
    check_matvec(1, 1, 700);
    check_matvec(7, 33, 702);  // 33 = 32 + scalar tail of 1
    check_matvec(4096, 4096, 704);
    // ~45M multiply-adds through the unoptimized naive reference: Release only.
#ifdef NDEBUG
    check_matvec(11008, 4096, 706);
#endif
}

TEST(Ops, MatvecRawPointerMatchesTensorVersion) {
    const Tensor W = random_tensor({5, 40}, 710);
    const Tensor x = Tensor(Shape{40}, std::vector<float>(40, 0.25f));
    std::vector<float> y(5, -1.0f);
    ops::matvec(W.data(), x.data(), y.data(), 5, 40);
    const Tensor expected = ops::matvec(W, x);
    for (std::size_t o = 0; o < 5; ++o) {
        EXPECT_EQ(y[o], expected.data()[o]);
    }
}

TEST(Ops, MatvecRejectsBadShapes) {
    EXPECT_THROW(ops::matvec(Tensor(Shape{3, 4}), Tensor(Shape{5})), std::invalid_argument);
    EXPECT_THROW(ops::matvec(Tensor(Shape{3, 4}), Tensor(Shape{4, 1})), std::invalid_argument);
    EXPECT_THROW(ops::matvec(Tensor(Shape{12}), Tensor(Shape{4})), std::invalid_argument);
}

TEST(Threading, SetNumThreadsRejectsLessThanOne) {
    EXPECT_THROW(kestrel::set_num_threads(0), std::invalid_argument);
    EXPECT_THROW(kestrel::set_num_threads(-3), std::invalid_argument);
    EXPECT_GE(kestrel::get_num_threads(), 1);
}

// --- softmax -----------------------------------------------------------------

TEST(Ops, SoftmaxMatchesHandComputedValues) {
    // For {1, 2, 3}: subtract max -> {-2, -1, 0}; exp -> {0.135335, 0.367879, 1};
    // sum = 1.503215; divide -> {0.0900306, 0.2447285, 0.6652410}.
    // Second row is all equal, so each entry is 1/2.
    Tensor x(Shape{2, 3}, {1, 2, 3, 5, 5, 5});
    Tensor y = ops::softmax(x);
    expect_all_near(y, {0.0900306f, 0.2447285f, 0.6652410f, 1.0f / 3, 1.0f / 3, 1.0f / 3});
}

TEST(Ops, SoftmaxRowsSumToOne) {
    Tensor x(Shape{3, 4}, {0.1f, -2, 3, 0, 10, 10, -10, 1, -1, -2, -3, -4});
    Tensor y = ops::softmax(x);
    for (std::size_t r = 0; r < 3; ++r) {
        float sum = 0.0f;
        for (std::size_t c = 0; c < 4; ++c) {
            sum += y.at({r, c});
        }
        EXPECT_NEAR(sum, 1.0f, kTol) << "row " << r;
    }
}

TEST(Ops, SoftmaxIsStableForLargeValues) {
    // Without subtracting the max, exp(1000) overflows float to inf and the
    // result is NaN. With it, this row behaves exactly like {1, 2, 3}.
    Tensor x(Shape{1, 3}, {1000, 1001, 1002});
    Tensor y = ops::softmax(x);
    for (std::size_t i = 0; i < 3; ++i) {
        EXPECT_TRUE(std::isfinite(y.data()[i])) << "element " << i;
    }
    expect_all_near(y, {0.0900306f, 0.2447285f, 0.6652410f});
}

TEST(Ops, SoftmaxRejectsNon2D) {
    EXPECT_THROW(ops::softmax(Tensor(Shape{3})), std::invalid_argument);
}

// --- rmsnorm -----------------------------------------------------------------

TEST(Ops, RmsnormMatchesHandComputedRow) {
    // Row {1, 2, 3, 4}: mean(x^2) = (1 + 4 + 9 + 16) / 4 = 7.5
    // 1 / sqrt(7.5 + 1e-5) = 0.3651481
    // x * 0.3651481 = {0.3651481, 0.7302963, 1.0954444, 1.4605925}
    // times weight {1, 1, 2, 0.5} = {0.3651481, 0.7302963, 2.1908888, 0.7302963}
    //
    // Row {-2, 0, 2, 0}: mean(x^2) = 8 / 4 = 2, 1 / sqrt(2 + 1e-5) = 0.7071050
    // x * 0.7071050 = {-1.4142100, 0, 1.4142100, 0}
    // times weight {1, 1, 2, 0.5} = {-1.4142100, 0, 2.8284200, 0}
    Tensor x(Shape{2, 4}, {1, 2, 3, 4, -2, 0, 2, 0});
    Tensor w(Shape{4}, {1, 1, 2, 0.5f});
    Tensor y = ops::rmsnorm(x, w);
    expect_all_near(y, {0.3651481f, 0.7302963f, 2.1908888f, 0.7302963f,  //
                        -1.4142100f, 0.0f, 2.8284200f, 0.0f});
}

TEST(Ops, RmsnormRejectsBadWeight) {
    Tensor x(Shape{2, 4});
    EXPECT_THROW(ops::rmsnorm(x, Tensor(Shape{3})), std::invalid_argument);
    EXPECT_THROW(ops::rmsnorm(x, Tensor(Shape{1, 4})), std::invalid_argument);
    EXPECT_THROW(ops::rmsnorm(Tensor(Shape{4}), Tensor(Shape{4})), std::invalid_argument);
}

// --- silu --------------------------------------------------------------------

TEST(Ops, SiluAtZeroPositiveAndNegative) {
    // silu(x) = x / (1 + e^-x)
    // silu(0)  = 0
    // silu(1)  = 1 / (1 + 0.3678794)  =  0.7310586
    // silu(-1) = -1 / (1 + 2.7182818) = -0.2689414
    // silu(2)  = 2 / (1 + 0.1353353)  =  1.7615942
    // silu(-3) = -3 / (1 + 20.085537) = -0.1422776
    Tensor x(Shape{5}, {0, 1, -1, 2, -3});
    expect_all_near(ops::silu(x), {0.0f, 0.7310586f, -0.2689414f, 1.7615942f, -0.1422776f});
}

#include "kestrel/ops.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "kestrel/tensor.hpp"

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

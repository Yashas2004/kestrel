#include "kestrel/tensor.hpp"

#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

using kestrel::Tensor;
using Shape = Tensor::Shape;

TEST(Tensor, OneDimensionalNumelAndStrides) {
    Tensor t(Shape{5});
    EXPECT_EQ(t.ndim(), 1u);
    EXPECT_EQ(t.numel(), 5u);
    EXPECT_EQ(t.strides(), (Shape{1}));
}

TEST(Tensor, TwoDimensionalNumelAndStrides) {
    Tensor t(Shape{2, 3});
    EXPECT_EQ(t.ndim(), 2u);
    EXPECT_EQ(t.numel(), 6u);
    EXPECT_EQ(t.shape(), (Shape{2, 3}));
    EXPECT_EQ(t.strides(), (Shape{3, 1}));
}

TEST(Tensor, ThreeDimensionalNumelAndStrides) {
    Tensor t(Shape{2, 3, 4});
    EXPECT_EQ(t.ndim(), 3u);
    EXPECT_EQ(t.numel(), 24u);
    EXPECT_EQ(t.strides(), (Shape{12, 4, 1}));
}

TEST(Tensor, ShapeConstructorZeroFills) {
    Tensor t(Shape{3, 4});
    for (std::size_t i = 0; i < t.numel(); ++i) {
        EXPECT_EQ(t.data()[i], 0.0f) << "element " << i;
    }
}

TEST(Tensor, FactoriesFillWithExpectedValue) {
    Tensor z = Tensor::zeros(Shape{2, 2});
    Tensor o = Tensor::ones(Shape{2, 2});
    Tensor f = Tensor::full(Shape{2, 2}, 7.5f);
    for (std::size_t i = 0; i < 4; ++i) {
        EXPECT_EQ(z.data()[i], 0.0f);
        EXPECT_EQ(o.data()[i], 1.0f);
        EXPECT_EQ(f.data()[i], 7.5f);
    }
}

TEST(Tensor, DataSizeMismatchThrows) {
    EXPECT_THROW(Tensor(Shape{2, 3}, std::vector<float>{1, 2, 3, 4, 5}), std::invalid_argument);
    EXPECT_THROW(Tensor(Shape{2, 3}, std::vector<float>(7)), std::invalid_argument);
}

TEST(Tensor, AtReadsRowMajorData) {
    Tensor t(Shape{2, 3}, {0, 1, 2, 3, 4, 5});
    EXPECT_EQ(t.at({0, 0}), 0.0f);
    EXPECT_EQ(t.at({0, 2}), 2.0f);
    EXPECT_EQ(t.at({1, 0}), 3.0f);
    EXPECT_EQ(t.at({1, 2}), 5.0f);
}

TEST(Tensor, AtReadsThroughConstReference) {
    const Tensor t(Shape{2, 2}, {1, 2, 3, 4});
    EXPECT_EQ(t.at({1, 1}), 4.0f);
}

TEST(Tensor, AtWritesToTheRightElement) {
    Tensor t(Shape{2, 3, 4});
    t.at({1, 2, 3}) = 9.0f;
    EXPECT_EQ(t.at({1, 2, 3}), 9.0f);
    // offset = 1*12 + 2*4 + 3*1 = 23, the last element
    EXPECT_EQ(t.data()[23], 9.0f);
    EXPECT_EQ(t.data()[0], 0.0f);
}

TEST(Tensor, AtOutOfRangeIndexThrows) {
    Tensor t(Shape{2, 3});
    EXPECT_THROW(t.at({2, 0}), std::out_of_range);
    EXPECT_THROW(t.at({0, 3}), std::out_of_range);

    const Tensor& ct = t;
    EXPECT_THROW(ct.at({5, 5}), std::out_of_range);
}

TEST(Tensor, AtWrongRankThrows) {
    Tensor t(Shape{2, 3});
    EXPECT_THROW(t.at({1}), std::out_of_range);
    EXPECT_THROW(t.at({1, 1, 1}), std::out_of_range);
    EXPECT_THROW(t.at({}), std::out_of_range);
}

TEST(Tensor, EmptyDimensionHasNoElements) {
    Tensor t(Shape{0, 3});
    EXPECT_EQ(t.ndim(), 2u);
    EXPECT_EQ(t.numel(), 0u);
    EXPECT_EQ(t.strides(), (Shape{3, 1}));
    EXPECT_THROW(t.at({0, 0}), std::out_of_range);
    EXPECT_NO_THROW(Tensor(Shape{0, 3}, std::vector<float>{}));
    EXPECT_THROW(Tensor(Shape{0, 3}, std::vector<float>{1.0f}), std::invalid_argument);
}

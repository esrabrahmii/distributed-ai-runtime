#include <gtest/gtest.h>
#include "airt/ops/activation.h"
#include "airt/ops/elementwise.h"
#include "airt/ops/matmul.h"
#include "airt/tensor.h"

using airt::Shape;
using airt::Tensor;

TEST(Ops, AddSubtractMultiply) {
    Tensor<float> a({2, 2}, {1, 2, 3, 4});
    Tensor<float> b({2, 2}, {10, 20, 30, 40});

    auto sum = airt::ops::add(a, b);
    EXPECT_FLOAT_EQ(sum(0, 0), 11.0f);
    EXPECT_FLOAT_EQ(sum(1, 1), 44.0f);

    auto diff = airt::ops::subtract(b, a);
    EXPECT_FLOAT_EQ(diff(0, 0), 9.0f);

    auto prod = airt::ops::multiply(a, b);
    EXPECT_FLOAT_EQ(prod(1, 1), 160.0f);
}

TEST(Ops, ShapeMismatchThrows) {
    auto a = Tensor<float>::zeros({2, 3});
    auto b = Tensor<float>::zeros({3, 2});
    EXPECT_THROW(airt::ops::add(a, b), std::invalid_argument);
}

TEST(Ops, MatmulIdentity) {
    auto a = Tensor<float>::random({4, 4});
    auto eye = Tensor<float>::eye(4);
    auto out = airt::ops::matmul(a, eye);
    EXPECT_TRUE(out.equals(a, 1e-5f));
}

TEST(Ops, MatmulRectangular) {
    Tensor<float> a({2, 3}, {1, 2, 3, 4, 5, 6});
    Tensor<float> b({3, 2}, {7, 8, 9, 10, 11, 12});
    auto c = airt::ops::matmul(a, b);
    EXPECT_EQ(c.shape(), Shape({2, 2}));
    // [1*7+2*9+3*11, 1*8+2*10+3*12] = [58, 64]
    // [4*7+5*9+6*11, 4*8+5*10+6*12] = [139, 154]
    EXPECT_FLOAT_EQ(c(0, 0), 58.0f);
    EXPECT_FLOAT_EQ(c(0, 1), 64.0f);
    EXPECT_FLOAT_EQ(c(1, 0), 139.0f);
    EXPECT_FLOAT_EQ(c(1, 1), 154.0f);
}

TEST(Ops, MatmulInnerDimMismatchThrows) {
    auto a = Tensor<float>::zeros({2, 3});
    auto b = Tensor<float>::zeros({4, 2});
    EXPECT_THROW(airt::ops::matmul(a, b), std::invalid_argument);
}

TEST(Ops, ReluClampsNegatives) {
    Tensor<float> x({4}, {-2.0f, -0.5f, 0.0f, 3.5f});
    auto y = airt::ops::relu(x);
    EXPECT_FLOAT_EQ(y(0), 0.0f);
    EXPECT_FLOAT_EQ(y(1), 0.0f);
    EXPECT_FLOAT_EQ(y(2), 0.0f);
    EXPECT_FLOAT_EQ(y(3), 3.5f);
}

TEST(Ops, SigmoidAtZeroIsHalf) {
    Tensor<float> x({1}, {0.0f});
    auto y = airt::ops::sigmoid(x);
    EXPECT_NEAR(y(0), 0.5f, 1e-6f);
}

TEST(Ops, TanhAtZeroIsZero) {
    Tensor<float> x({1}, {0.0f});
    auto y = airt::ops::tanh_op(x);
    EXPECT_NEAR(y(0), 0.0f, 1e-6f);
}

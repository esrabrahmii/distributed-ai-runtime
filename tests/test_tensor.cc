#include <gtest/gtest.h>
#include "airt/tensor.h"

using airt::Shape;
using airt::Tensor;

TEST(Tensor, DefaultIsEmpty) {
    Tensor<float> t;
    EXPECT_EQ(t.size(), 0u);
}

TEST(Tensor, ZerosFactory) {
    auto t = Tensor<float>::zeros({3, 4});
    EXPECT_EQ(t.size(), 12u);
    for (size_t i = 0; i < 3; ++i)
        for (size_t j = 0; j < 4; ++j) EXPECT_FLOAT_EQ(t(i, j), 0.0f);
}

TEST(Tensor, OnesFactory) {
    auto t = Tensor<double>::ones({2, 3});
    EXPECT_EQ(t.size(), 6u);
    for (size_t k = 0; k < t.size(); ++k) EXPECT_DOUBLE_EQ(t.data()[k], 1.0);
}

TEST(Tensor, EyeIsIdentity) {
    auto t = Tensor<float>::eye(4);
    for (size_t i = 0; i < 4; ++i)
        for (size_t j = 0; j < 4; ++j) EXPECT_FLOAT_EQ(t(i, j), i == j ? 1.0f : 0.0f);
}

TEST(Tensor, FromInitList) {
    Tensor<int> t({2, 3}, {1, 2, 3, 4, 5, 6});
    EXPECT_EQ(t(0, 0), 1);
    EXPECT_EQ(t(0, 2), 3);
    EXPECT_EQ(t(1, 0), 4);
    EXPECT_EQ(t(1, 2), 6);
}

TEST(Tensor, FromInitListWrongSizeThrows) {
    EXPECT_THROW((Tensor<int>({2, 2}, {1, 2, 3})), std::invalid_argument);
}

TEST(Tensor, AccessNdimMismatchThrows) {
    auto t = Tensor<float>::zeros({2, 3});
    EXPECT_THROW(t(0), std::invalid_argument);  // 1D access on 2D tensor
}

TEST(Tensor, RandomInBounds) {
    auto t = Tensor<float>::random({100}, 0.0f, 1.0f, /*seed=*/123);
    for (size_t i = 0; i < t.size(); ++i) {
        EXPECT_GE(t.data()[i], 0.0f);
        EXPECT_LE(t.data()[i], 1.0f);
    }
}

TEST(Tensor, EqualsWithTolerance) {
    auto a = Tensor<float>::ones({2, 2});
    auto b = Tensor<float>::ones({2, 2});
    EXPECT_TRUE(a.equals(b));
    b(0, 0) = 1.0f + 1e-7f;
    EXPECT_TRUE(a.equals(b));   // within default tol
    b(0, 0) = 1.5f;
    EXPECT_FALSE(a.equals(b));
}

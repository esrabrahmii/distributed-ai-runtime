#include <gtest/gtest.h>
#include "airt/shape.h"

using airt::Shape;

TEST(Shape, EmptyByDefault) {
    Shape s;
    EXPECT_EQ(s.ndim(), 0u);
    EXPECT_EQ(s.numel(), 0u);
    EXPECT_TRUE(s.empty());
}

TEST(Shape, FromInitList) {
    Shape s{3, 4, 5};
    EXPECT_EQ(s.ndim(), 3u);
    EXPECT_EQ(s.numel(), 60u);
    EXPECT_EQ(s[0], 3u);
    EXPECT_EQ(s[1], 4u);
    EXPECT_EQ(s[2], 5u);
}

TEST(Shape, RowMajorStrides) {
    Shape s{3, 4, 5};
    auto strides = s.strides();
    ASSERT_EQ(strides.size(), 3u);
    EXPECT_EQ(strides[0], 20u);
    EXPECT_EQ(strides[1], 5u);
    EXPECT_EQ(strides[2], 1u);
}

TEST(Shape, OutOfRangeThrows) {
    Shape s{2, 3};
    EXPECT_THROW({ (void)s[5]; }, std::out_of_range);
}

TEST(Shape, EqualityAndStr) {
    EXPECT_EQ(Shape({2, 3}), Shape({2, 3}));
    EXPECT_NE(Shape({2, 3}), Shape({3, 2}));
    EXPECT_EQ(Shape({2, 3}).str(), "(2,3)");
}

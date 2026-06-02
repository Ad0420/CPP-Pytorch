#include <gtest/gtest.h>

#include "cppt/core/DType.h"

using namespace cppt;

TEST(DType, ItemSize) {
    EXPECT_EQ(itemsize(DType::Float32), 4u);
    EXPECT_EQ(itemsize(DType::Float16), 2u);
    EXPECT_EQ(itemsize(DType::BFloat16), 2u);
    EXPECT_EQ(itemsize(DType::Int32), 4u);
    EXPECT_EQ(itemsize(DType::Int64), 8u);
    EXPECT_EQ(itemsize(DType::Bool), 1u);
}

TEST(DType, Name) {
    EXPECT_EQ(dtype_name(DType::Float32), "float32");
    EXPECT_EQ(dtype_name(DType::BFloat16), "bfloat16");
    EXPECT_EQ(dtype_name(DType::Int64), "int64");
    EXPECT_EQ(dtype_name(DType::Bool), "bool");
}

TEST(DType, ItemSizeIsConstexpr) {
    static_assert(itemsize(DType::Float32) == 4, "itemsize must be constexpr");
    static_assert(itemsize(DType::Int64) == 8, "itemsize must be constexpr");
    SUCCEED();
}

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "cppt/core/Tensor.h"

using namespace cppt;

TEST(Tensor, EmptyMetadata) {
    Tensor t = Tensor::empty({2, 3, 4});
    EXPECT_EQ(t.ndim(), 3);
    EXPECT_EQ(t.numel(), 24);
    EXPECT_EQ(t.dtype(), DType::Float32);
    EXPECT_TRUE(t.defined());
    EXPECT_TRUE(t.is_contiguous());
    EXPECT_EQ(t.sizes(), (std::vector<int64_t>{2, 3, 4}));
    EXPECT_EQ(t.strides(), (std::vector<int64_t>{12, 4, 1}));
    EXPECT_EQ(t.offset(), 0);
}

TEST(Tensor, Zeros) {
    Tensor t = Tensor::zeros({5});
    for (int i = 0; i < 5; ++i) EXPECT_FLOAT_EQ(t.data_ptr<float>()[i], 0.0f);
}

TEST(Tensor, Ones) {
    EXPECT_FLOAT_EQ(Tensor::ones({3}).data_ptr<float>()[2], 1.0f);

    Tensor i64 = Tensor::ones({3}, DType::Int64);
    EXPECT_EQ(i64.data_ptr<int64_t>()[0], 1);
    EXPECT_EQ(i64.data_ptr<int64_t>()[2], 1);

    Tensor i32 = Tensor::ones({2}, DType::Int32);
    EXPECT_EQ(i32.data_ptr<int32_t>()[1], 1);
}

TEST(Tensor, DefaultIsUndefined) {
    Tensor t;
    EXPECT_FALSE(t.defined());
    EXPECT_EQ(t.numel(), 0);
    EXPECT_EQ(t.data_ptr(), nullptr);
    EXPECT_EQ(t.ndim(), 0);
}

TEST(Tensor, ScalarZeroDim) {
    Tensor t = Tensor::empty({});
    EXPECT_EQ(t.ndim(), 0);
    EXPECT_EQ(t.numel(), 1);
    EXPECT_TRUE(t.is_contiguous());
    EXPECT_TRUE(t.strides().empty());
}

TEST(Tensor, FromBlobSharesExternalMemory) {
    float buf[4] = {1, 2, 3, 4};
    Tensor t = Tensor::from_blob(buf, {2, 2});
    EXPECT_EQ(t.data_ptr<float>(), buf);
    EXPECT_EQ(t.numel(), 4);
    buf[0] = 9.0f;  // mutate the backing buffer
    EXPECT_FLOAT_EQ(t.data_ptr<float>()[0], 9.0f);
}

TEST(Tensor, ContiguityOfNonContiguousIsFalse) {
    Tensor t = Tensor::empty({2, 3});
    EXPECT_TRUE(t.is_contiguous());
    EXPECT_FALSE(t.transpose(0, 1).is_contiguous());
}
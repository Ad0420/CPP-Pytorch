#include <gtest/gtest.h>

#include <vector>

#include "cppt/core/Tensor.h"

using namespace cppt;

namespace {

// Contiguous float tensor filled 0,1,2,...
Tensor iota(std::vector<int64_t> sizes) {
    Tensor t = Tensor::empty(std::move(sizes), DType::Float32);
    float* p = t.data_ptr<float>();
    for (int64_t i = 0; i < t.numel(); ++i) p[i] = static_cast<float>(i);
    return t;
}

// Strided element read of a 2-D view, honouring offset and strides.
float at2(const Tensor& t, int64_t i, int64_t j) {
    const float* base = t.offset_ptr<float>();
    return base[i * t.strides()[0] + j * t.strides()[1]];
}

}  // namespace

TEST(Views, ViewSharesStorage) {
    Tensor t = iota({2, 3});
    Tensor v = t.view({3, 2});
    EXPECT_EQ(v.sizes(), (std::vector<int64_t>{3, 2}));
    EXPECT_TRUE(v.is_contiguous());
    EXPECT_EQ(v.data_ptr<float>(), t.data_ptr<float>());  // same storage
    v.data_ptr<float>()[0] = 99.0f;
    EXPECT_FLOAT_EQ(t.data_ptr<float>()[0], 99.0f);  // write is visible through both
}

TEST(Views, ViewInferMinusOne) {
    Tensor t = iota({2, 3});
    EXPECT_EQ(t.view({-1}).sizes(), (std::vector<int64_t>{6}));
    EXPECT_EQ(t.view({3, -1}).sizes(), (std::vector<int64_t>{3, 2}));
}

TEST(Views, PermuteSwapsStridesZeroCopy) {
    Tensor t = iota({2, 3});
    Tensor p = t.permute({1, 0});
    EXPECT_EQ(p.sizes(), (std::vector<int64_t>{3, 2}));
    EXPECT_EQ(p.strides(), (std::vector<int64_t>{1, 3}));
    EXPECT_FALSE(p.is_contiguous());
    EXPECT_EQ(p.data_ptr<float>(), t.data_ptr<float>());
    for (int64_t i = 0; i < 3; ++i)
        for (int64_t j = 0; j < 2; ++j) EXPECT_FLOAT_EQ(at2(p, i, j), at2(t, j, i));
}

TEST(Views, Transpose2D) {
    Tensor t = iota({2, 3});
    Tensor tt = t.transpose(0, 1);
    EXPECT_EQ(tt.sizes(), (std::vector<int64_t>{3, 2}));
    EXPECT_FLOAT_EQ(at2(tt, 2, 1), at2(t, 1, 2));
    EXPECT_FLOAT_EQ(t.t().data_ptr<float>()[0], t.data_ptr<float>()[0]);
}

TEST(Views, Slice) {
    Tensor t = iota({5});  // 0 1 2 3 4
    Tensor s = t.slice(0, 1, 4);
    EXPECT_EQ(s.sizes(), (std::vector<int64_t>{3}));
    EXPECT_EQ(s.offset(), 1);
    EXPECT_FLOAT_EQ(s.offset_ptr<float>()[0], 1.0f);
    EXPECT_FLOAT_EQ(s.offset_ptr<float>()[2], 3.0f);
}

TEST(Views, SliceWithStep) {
    Tensor t = iota({6});  // 0 1 2 3 4 5
    Tensor s = t.slice(0, 0, 6, 2);
    EXPECT_EQ(s.sizes(), (std::vector<int64_t>{3}));
    EXPECT_EQ(s.strides(), (std::vector<int64_t>{2}));
    const float* p = s.offset_ptr<float>();
    EXPECT_FLOAT_EQ(p[0 * s.strides()[0]], 0.0f);
    EXPECT_FLOAT_EQ(p[1 * s.strides()[0]], 2.0f);
    EXPECT_FLOAT_EQ(p[2 * s.strides()[0]], 4.0f);
}

TEST(Views, Narrow) {
    Tensor t = iota({5});
    Tensor n = t.narrow(0, 2, 2);
    EXPECT_EQ(n.sizes(), (std::vector<int64_t>{2}));
    EXPECT_FLOAT_EQ(n.offset_ptr<float>()[0], 2.0f);
    EXPECT_FLOAT_EQ(n.offset_ptr<float>()[1], 3.0f);
}

TEST(Views, SelectDropsDim) {
    Tensor t = iota({2, 3});  // [[0,1,2],[3,4,5]]
    Tensor r = t.select(0, 1);
    EXPECT_EQ(r.sizes(), (std::vector<int64_t>{3}));
    EXPECT_EQ(r.offset(), 3);
    EXPECT_TRUE(r.is_contiguous());
    EXPECT_FLOAT_EQ(r.offset_ptr<float>()[0], 3.0f);
    EXPECT_FLOAT_EQ(r.offset_ptr<float>()[2], 5.0f);
}

TEST(Views, SqueezeAndUnsqueeze) {
    Tensor t = Tensor::empty({1, 3, 1});
    EXPECT_EQ(t.squeeze().sizes(), (std::vector<int64_t>{3}));
    EXPECT_EQ(t.squeeze(0).sizes(), (std::vector<int64_t>{3, 1}));
    EXPECT_EQ(t.squeeze(1).sizes(), (std::vector<int64_t>{1, 3, 1}));  // no-op, dim != 1

    Tensor u = Tensor::empty({3});
    EXPECT_EQ(u.unsqueeze(0).sizes(), (std::vector<int64_t>{1, 3}));
    EXPECT_EQ(u.unsqueeze(1).sizes(), (std::vector<int64_t>{3, 1}));
    EXPECT_EQ(u.unsqueeze(-1).sizes(), (std::vector<int64_t>{3, 1}));
}

TEST(Views, ExpandStrideZeroBroadcast) {
    Tensor t = iota({3, 1});  // column [[0],[1],[2]]
    Tensor e = t.expand({3, 4});
    EXPECT_EQ(e.sizes(), (std::vector<int64_t>{3, 4}));
    EXPECT_EQ(e.strides(), (std::vector<int64_t>{1, 0}));  // stride-0 on broadcast dim
    EXPECT_EQ(e.data_ptr<float>(), t.data_ptr<float>());   // shares storage
    for (int64_t i = 0; i < 3; ++i)
        for (int64_t j = 0; j < 4; ++j) EXPECT_FLOAT_EQ(at2(e, i, j), static_cast<float>(i));
}

TEST(Views, AsStrided) {
    Tensor t = iota({6});
    Tensor v = t.as_strided({2, 2}, {2, 1}, 1);  // window into 1..4
    EXPECT_EQ(v.sizes(), (std::vector<int64_t>{2, 2}));
    EXPECT_FLOAT_EQ(at2(v, 0, 0), 1.0f);
    EXPECT_FLOAT_EQ(at2(v, 1, 1), 4.0f);
}

TEST(Views, ReshapeNonContiguousCopies) {
    Tensor t = iota({2, 3});
    Tensor tt = t.transpose(0, 1);  // non-contiguous
    Tensor r = tt.reshape({6});     // forces a contiguous copy
    EXPECT_TRUE(r.is_contiguous());
    // column-major traversal of t: 0,3,1,4,2,5
    const float expected[6] = {0, 3, 1, 4, 2, 5};
    for (int i = 0; i < 6; ++i) EXPECT_FLOAT_EQ(r.data_ptr<float>()[i], expected[i]);
    // copy is independent of the source
    r.data_ptr<float>()[0] = -1.0f;
    EXPECT_FLOAT_EQ(t.data_ptr<float>()[0], 0.0f);
}

TEST(Views, ContiguousReturnsSelfWhenContiguous) {
    Tensor t = iota({2, 3});
    Tensor c = t.contiguous();
    EXPECT_EQ(c.data_ptr<float>(), t.data_ptr<float>());  // no copy
}

TEST(Views, ContiguousCopiesWhenNonContiguous) {
    Tensor t = iota({2, 3});
    Tensor tt = t.transpose(0, 1);
    Tensor c = tt.contiguous();
    EXPECT_TRUE(c.is_contiguous());
    EXPECT_NE(c.data_ptr<float>(), t.data_ptr<float>());  // distinct storage
    for (int64_t i = 0; i < 3; ++i)
        for (int64_t j = 0; j < 2; ++j) EXPECT_FLOAT_EQ(at2(c, i, j), at2(tt, i, j));
}

TEST(Views, CloneIsDeepCopy) {
    Tensor t = iota({4});
    Tensor c = t.clone();
    EXPECT_NE(c.data_ptr<float>(), t.data_ptr<float>());
    c.data_ptr<float>()[0] = 42.0f;
    EXPECT_FLOAT_EQ(t.data_ptr<float>()[0], 0.0f);
}

TEST(Views, Flatten) {
    Tensor t = Tensor::empty({2, 3, 4});
    EXPECT_EQ(t.flatten().sizes(), (std::vector<int64_t>{24}));
    EXPECT_EQ(t.flatten(1, 2).sizes(), (std::vector<int64_t>{2, 12}));
    EXPECT_EQ(t.flatten(0, 1).sizes(), (std::vector<int64_t>{6, 4}));
}
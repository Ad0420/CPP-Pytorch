#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "cppt/core/Tensor.h"
#include "cppt/dispatch/Dispatch.h"
#include "cppt/dispatch/Op.h"

using namespace cppt;

namespace {

Tensor from_values(std::vector<int64_t> sizes, const std::vector<float>& values) {
    Tensor t = Tensor::empty(std::move(sizes), DType::Float32);
    EXPECT_EQ(t.numel(), static_cast<int64_t>(values.size()));
    float* p = t.data_ptr<float>();
    for (size_t i = 0; i < values.size(); ++i) p[i] = values[i];
    return t;
}

Tensor iota(std::vector<int64_t> sizes, float start = 0.0f) {
    Tensor t = Tensor::empty(std::move(sizes), DType::Float32);
    float* p = t.data_ptr<float>();
    for (int64_t i = 0; i < t.numel(); ++i) p[i] = start + static_cast<float>(i);
    return t;
}

std::vector<float> values_of(const Tensor& t) {
    Tensor c = t.contiguous();
    const float* p = c.data_ptr<float>();
    return std::vector<float>(p, p + c.numel());
}

}  // namespace

TEST(Ops, AddSubMulDiv) {
    Tensor a = from_values({2, 2}, {1, 2, 3, 4});
    Tensor b = from_values({2, 2}, {10, 20, 30, 40});

    EXPECT_EQ(values_of(add(a, b)), (std::vector<float>{11, 22, 33, 44}));
    EXPECT_EQ(values_of(sub(b, a)), (std::vector<float>{9, 18, 27, 36}));
    EXPECT_EQ(values_of(mul(a, b)), (std::vector<float>{10, 40, 90, 160}));
    EXPECT_EQ(values_of(div(b, a)), (std::vector<float>{10, 10, 10, 10}));
}

TEST(Ops, AddBroadcastsRowVector) {
    Tensor a = iota({2, 3});            // [[0,1,2],[3,4,5]]
    Tensor row = from_values({3}, {10, 20, 30});
    Tensor out = add(a, row);
    EXPECT_EQ(out.sizes(), (std::vector<int64_t>{2, 3}));
    EXPECT_EQ(values_of(out), (std::vector<float>{10, 21, 32, 13, 24, 35}));
}

TEST(Ops, AddScalarBroadcast) {
    Tensor a = iota({4});
    Tensor s = from_values({1}, {100});
    EXPECT_EQ(values_of(add(a, s)), (std::vector<float>{100, 101, 102, 103}));
}

TEST(Ops, AddNonContiguousInput) {
    Tensor base = iota({3, 2});         // contiguous
    Tensor a = base.transpose(0, 1);    // {2,3}, non-contiguous view
    Tensor b = Tensor::ones({2, 3});
    Tensor out = add(a, b);
    EXPECT_EQ(out.sizes(), (std::vector<int64_t>{2, 3}));
    auto v = values_of(out);
    for (int64_t i = 0; i < 2; ++i)
        for (int64_t j = 0; j < 3; ++j)
            EXPECT_FLOAT_EQ(v[static_cast<size_t>(i * 3 + j)], static_cast<float>(j * 2 + i) + 1.0f);
}

TEST(Ops, UnaryOps) {
    Tensor x = from_values({4}, {-2.0f, -0.5f, 0.0f, 3.0f});
    EXPECT_EQ(values_of(relu(x)), (std::vector<float>{0, 0, 0, 3}));
    EXPECT_EQ(values_of(neg(x)), (std::vector<float>{2.0f, 0.5f, 0.0f, -3.0f}));

    Tensor p = from_values({3}, {1.0f, 2.0f, 4.0f});
    auto pv = values_of(p);
    auto e = values_of(exp(p));
    auto l = values_of(log(p));
    for (size_t i = 0; i < pv.size(); ++i) {
        EXPECT_NEAR(e[i], std::exp(pv[i]), 1e-5);
        EXPECT_NEAR(l[i], std::log(pv[i]), 1e-5);
    }
}

TEST(Ops, InPlaceAddMul) {
    Tensor a = iota({2, 2}, 1.0f);      // 1 2 3 4
    const void* before = a.data_ptr<void>();
    Tensor b = from_values({2, 2}, {10, 10, 10, 10});
    add_(a, b);
    EXPECT_EQ(a.data_ptr<void>(), before);   // wrote into the same storage
    EXPECT_EQ(values_of(a), (std::vector<float>{11, 12, 13, 14}));

    Tensor c = from_values({2, 2}, {1, 2, 3, 4});
    Tensor s = from_values({1}, {2});
    mul_(c, s);                              // broadcast scalar
    EXPECT_EQ(values_of(c), (std::vector<float>{2, 4, 6, 8}));
}

TEST(Ops, AddScaledInPlace) {
    Tensor a = from_values({6}, {1, 2, 3, 4, 5, 6});
    const void* before = a.data_ptr<void>();
    Tensor b = from_values({6}, {2, 2, 2, 2, 2, 2});
    add_scaled_(a, b, -0.5f);                 // a -= 0.5 * b  (NEON path + scalar tail)
    EXPECT_EQ(a.data_ptr<void>(), before);    // wrote in place
    EXPECT_EQ(values_of(a), (std::vector<float>{0, 1, 2, 3, 4, 5}));
}

TEST(Ops, FullReductions) {
    Tensor x = iota({2, 3});  // 0..5
    Tensor s = sum(x);
    EXPECT_EQ(s.numel(), 1);
    EXPECT_FLOAT_EQ(values_of(s)[0], 15.0f);
    EXPECT_FLOAT_EQ(values_of(mean(x))[0], 2.5f);
    EXPECT_FLOAT_EQ(values_of(cppt::max(x))[0], 5.0f);
}

TEST(Ops, DimReductions) {
    Tensor x = iota({2, 3});  // [[0,1,2],[3,4,5]]

    Tensor s0 = sum(x, 0);
    EXPECT_EQ(s0.sizes(), (std::vector<int64_t>{3}));
    EXPECT_EQ(values_of(s0), (std::vector<float>{3, 5, 7}));

    Tensor s1 = sum(x, 1);
    EXPECT_EQ(s1.sizes(), (std::vector<int64_t>{2}));
    EXPECT_EQ(values_of(s1), (std::vector<float>{3, 12}));

    Tensor s1k = sum(x, 1, /*keepdim=*/true);
    EXPECT_EQ(s1k.sizes(), (std::vector<int64_t>{2, 1}));
    EXPECT_EQ(values_of(s1k), (std::vector<float>{3, 12}));

    EXPECT_EQ(values_of(mean(x, 1)), (std::vector<float>{1, 4}));
    EXPECT_EQ(values_of(cppt::max(x, 0)), (std::vector<float>{3, 4, 5}));
}

TEST(Ops, DimReductionNonContiguous) {
    Tensor x = iota({2, 3}).transpose(0, 1);  // {3,2}, non-contiguous
    Tensor s = sum(x, 1);                      // reduce the length-2 dim
    EXPECT_EQ(s.sizes(), (std::vector<int64_t>{3}));
    // rows of x are [0,3],[1,4],[2,5]
    EXPECT_EQ(values_of(s), (std::vector<float>{3, 5, 7}));
}

TEST(Ops, Matmul) {
    Tensor a = from_values({2, 2}, {1, 2, 3, 4});
    Tensor b = from_values({2, 2}, {5, 6, 7, 8});
    Tensor out = matmul(a, b);
    EXPECT_EQ(out.sizes(), (std::vector<int64_t>{2, 2}));
    EXPECT_EQ(values_of(out), (std::vector<float>{19, 22, 43, 50}));
}

TEST(Ops, MatmulNonSquareAndTransposed) {
    Tensor a = from_values({2, 3}, {1, 2, 3, 4, 5, 6});       // 2x3
    Tensor bt = from_values({2, 3}, {1, 0, 1, 0, 1, 0});      // 2x3
    Tensor b = bt.transpose(0, 1);                            // 3x2, non-contiguous
    Tensor out = matmul(a, b);
    EXPECT_EQ(out.sizes(), (std::vector<int64_t>{2, 2}));
    // b = [[1,0],[0,1],[1,0]];  a@b row0 = [1+3, 2], row1 = [4+6, 5]
    EXPECT_EQ(values_of(out), (std::vector<float>{4, 2, 10, 5}));
}

TEST(Ops, MatmulRejectsBadShapes) {
    Tensor a = Tensor::ones({2, 3});
    Tensor b = Tensor::ones({2, 2});  // inner dims 3 vs 2 mismatch
    EXPECT_THROW(matmul(a, b), std::runtime_error);
}

TEST(Dispatch, WithDtypeResolvesFloatAndRejectsOthers) {
    int tag = dispatch::with_dtype(DType::Float32, []<class scalar_t>() {
        return static_cast<int>(sizeof(scalar_t));
    });
    EXPECT_EQ(tag, 4);
    EXPECT_THROW(dispatch::with_dtype(DType::Int32, []<class scalar_t>() { return 0; }),
                 std::runtime_error);
}

TEST(Dispatch, RegistrationSeamForNonCpuDevice) {
    using dispatch::OpId;
    dispatch::Kernel fake = +[](TensorIterator&) {};
    dispatch::register_kernel(DeviceType::Metal, OpId::Add, fake);
    EXPECT_EQ(dispatch::kernel_for(DeviceType::Metal, OpId::Add), fake);
    // An op with no registered kernel for that device throws rather than guessing.
    EXPECT_THROW(dispatch::kernel_for(DeviceType::Metal, OpId::Div), std::runtime_error);
}

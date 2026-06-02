#include <gtest/gtest.h>

#include <algorithm>
#include <limits>
#include <vector>

#include "cppt/core/Loops.h"
#include "cppt/core/Tensor.h"
#include "cppt/core/TensorIterator.h"
#include "cppt/core/TensorIteratorBuilder.h"

using namespace cppt;

namespace {

Tensor iota(std::vector<int64_t> sizes, float start = 0.0f) {
    Tensor t = Tensor::empty(std::move(sizes), DType::Float32);
    float* p = t.data_ptr<float>();
    for (int64_t i = 0; i < t.numel(); ++i) p[i] = start + static_cast<float>(i);
    return t;
}

// Stand-in kernels for exercising the iterator.
void add_kernel(TensorIterator& it) {
    cpu_kernel(it, [](float a, float b) { return a + b; });
}
void mul_kernel(TensorIterator& it) {
    cpu_kernel(it, [](float a, float b) { return a * b; });
}
void relu_kernel(TensorIterator& it) {
    cpu_kernel(it, [](float x) { return x > 0.0f ? x : 0.0f; });
}
void sum_kernel(TensorIterator& it) {
    reduce_kernel<float>(
        it, 0.0, [](double a, float x) { return a + x; },
        [](double a, int64_t) { return static_cast<float>(a); });
}
void mean_kernel(TensorIterator& it) {
    reduce_kernel<float>(
        it, 0.0, [](double a, float x) { return a + x; },
        [](double a, int64_t n) { return static_cast<float>(a / static_cast<double>(n)); });
}
void max_kernel(TensorIterator& it) {
    reduce_kernel<float>(
        it, -std::numeric_limits<float>::infinity(),
        [](float a, float x) { return std::max(a, x); },
        [](float a, int64_t) { return a; });
}

}  // namespace

TEST(Iterator, AddContiguousFastPath) {
    Tensor a = iota({2, 3});
    Tensor b = Tensor::ones({2, 3});
    Tensor out;

    TensorIteratorBuilder builder;
    TensorIterator it = builder.add_output(out).add_input(a).add_input(b).build();

    EXPECT_EQ(it.numel(), 6);
    EXPECT_EQ(it.noperands(), 3);
    // Contiguous matching shapes collapse to a unit-stride flat loop (no copy).
    EXPECT_EQ(it.operand(0).stride_bytes, 4);
    EXPECT_EQ(it.operand(1).stride_bytes, 4);
    EXPECT_EQ(it.operand(2).stride_bytes, 4);

    add_kernel(it);
    EXPECT_EQ(out.sizes(), (std::vector<int64_t>{2, 3}));
    for (int i = 0; i < 6; ++i) EXPECT_FLOAT_EQ(out.data_ptr<float>()[i], static_cast<float>(i) + 1.0f);
}

TEST(Iterator, AddScalarBroadcastFastPath) {
    Tensor a = iota({2, 3});
    Tensor s = Tensor::empty({1});
    s.data_ptr<float>()[0] = 10.0f;
    Tensor out;

    TensorIteratorBuilder builder;
    TensorIterator it = builder.add_output(out).add_input(a).add_input(s).build();

    EXPECT_EQ(it.numel(), 6);
    EXPECT_EQ(it.operand(2).stride_bytes, 0);  // scalar broadcast => stride 0, still zero-copy

    add_kernel(it);
    for (int i = 0; i < 6; ++i) EXPECT_FLOAT_EQ(out.data_ptr<float>()[i], static_cast<float>(i) + 10.0f);
}

TEST(Iterator, AddGeneralBroadcast) {
    Tensor a = iota({3, 1});  // [[0],[1],[2]]
    Tensor b = iota({1, 4});  // [[0,1,2,3]]
    Tensor out;

    TensorIteratorBuilder builder;
    TensorIterator it = builder.add_output(out).add_input(a).add_input(b).build();
    add_kernel(it);

    EXPECT_EQ(out.sizes(), (std::vector<int64_t>{3, 4}));
    const float* o = out.data_ptr<float>();
    for (int64_t i = 0; i < 3; ++i)
        for (int64_t j = 0; j < 4; ++j)
            EXPECT_FLOAT_EQ(o[i * 4 + j], static_cast<float>(i + j));
}

TEST(Iterator, MulBroadcast) {
    Tensor a = iota({2, 2}, 1.0f);  // 1 2 3 4
    Tensor b = Tensor::empty({2, 1});
    b.data_ptr<float>()[0] = 10.0f;
    b.data_ptr<float>()[1] = 100.0f;
    Tensor out;

    TensorIteratorBuilder builder;
    TensorIterator it = builder.add_output(out).add_input(a).add_input(b).build();
    mul_kernel(it);

    const float* o = out.data_ptr<float>();
    EXPECT_FLOAT_EQ(o[0], 10.0f);   // 1*10
    EXPECT_FLOAT_EQ(o[1], 20.0f);   // 2*10
    EXPECT_FLOAT_EQ(o[2], 300.0f);  // 3*100
    EXPECT_FLOAT_EQ(o[3], 400.0f);  // 4*100
}

TEST(Iterator, ReluUnary) {
    Tensor x = Tensor::empty({4});
    float vals[4] = {-2.0f, -0.5f, 0.0f, 3.0f};
    for (int i = 0; i < 4; ++i) x.data_ptr<float>()[i] = vals[i];
    Tensor out;

    TensorIteratorBuilder builder;
    TensorIterator it = builder.add_output(out).add_input(x).build();
    EXPECT_EQ(it.noperands(), 2);
    relu_kernel(it);

    const float expected[4] = {0.0f, 0.0f, 0.0f, 3.0f};
    for (int i = 0; i < 4; ++i) EXPECT_FLOAT_EQ(out.data_ptr<float>()[i], expected[i]);
}

TEST(Iterator, AddNonContiguousInputMaterializes) {
    Tensor base = iota({3, 2});       // contiguous; rows [0,1],[2,3],[4,5]
    Tensor a = base.transpose(0, 1);  // {2,3}, non-contiguous
    Tensor b = Tensor::ones({2, 3});
    Tensor out;

    TensorIteratorBuilder builder;
    TensorIterator it = builder.add_output(out).add_input(a).add_input(b).build();
    add_kernel(it);

    EXPECT_EQ(out.sizes(), (std::vector<int64_t>{2, 3}));
    // a[i,j] = base[j,i]; out = a + 1
    const float* o = out.data_ptr<float>();
    for (int64_t i = 0; i < 2; ++i)
        for (int64_t j = 0; j < 3; ++j)
            EXPECT_FLOAT_EQ(o[i * 3 + j], static_cast<float>(j * 2 + i) + 1.0f);
}

TEST(Iterator, ProvidedOutputWrittenInPlace) {
    Tensor a = iota({4});
    Tensor b = Tensor::ones({4});
    Tensor out = Tensor::empty({4});
    float* op = out.data_ptr<float>();

    TensorIteratorBuilder builder;
    TensorIterator it = builder.add_output(out).add_input(a).add_input(b).build();
    add_kernel(it);

    EXPECT_EQ(out.data_ptr<float>(), op);  // wrote into the provided buffer
    for (int i = 0; i < 4; ++i) EXPECT_FLOAT_EQ(op[i], static_cast<float>(i) + 1.0f);
}

TEST(Iterator, SumAll) {
    Tensor x = iota({2, 3});  // sum 0..5 = 15
    Tensor out;

    TensorIteratorBuilder builder;
    TensorIterator it = builder.add_output(out).add_input(x).build_reduction();

    EXPECT_EQ(it.numel(), 6);
    EXPECT_EQ(it.noperands(), 2);
    EXPECT_EQ(it.operand(0).stride_bytes, 0);  // reduce target
    EXPECT_EQ(it.operand(1).stride_bytes, 4);

    sum_kernel(it);
    EXPECT_EQ(out.numel(), 1);
    EXPECT_FLOAT_EQ(out.data_ptr<float>()[0], 15.0f);
}

TEST(Iterator, MeanAll) {
    Tensor x = iota({2, 3});  // mean 15/6 = 2.5
    Tensor out;
    TensorIteratorBuilder builder;
    TensorIterator it = builder.add_output(out).add_input(x).build_reduction();
    mean_kernel(it);
    EXPECT_FLOAT_EQ(out.data_ptr<float>()[0], 2.5f);
}

TEST(Iterator, MaxAll) {
    Tensor x = Tensor::empty({5});
    float vals[5] = {1.0f, -3.0f, 7.0f, 2.0f, 0.0f};
    for (int i = 0; i < 5; ++i) x.data_ptr<float>()[i] = vals[i];
    Tensor out;
    TensorIteratorBuilder builder;
    TensorIterator it = builder.add_output(out).add_input(x).build_reduction();
    max_kernel(it);
    EXPECT_FLOAT_EQ(out.data_ptr<float>()[0], 7.0f);
}

TEST(Iterator, SumNonContiguousInput) {
    Tensor x = iota({3, 2}).transpose(0, 1);  // non-contiguous, same 6 elements
    Tensor out;
    TensorIteratorBuilder builder;
    TensorIterator it = builder.add_output(out).add_input(x).build_reduction();
    sum_kernel(it);
    EXPECT_FLOAT_EQ(out.data_ptr<float>()[0], 15.0f);  // 0+1+2+3+4+5
}

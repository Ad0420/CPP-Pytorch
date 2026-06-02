// Reference scalar CPU kernels used to validate the dispatch + ops layer on its
// own. They mirror the backend kernel signatures so the op layer can be exercised
// independently of the optimized NEON/Accelerate kernels, which live in the CPU
// backend. The element type is resolved through the same compile-time dispatch the
// real kernels use.
#include <algorithm>
#include <cmath>
#include <limits>

#include "cppt/backend/Kernel.h"
#include "cppt/core/Loops.h"
#include "cppt/dispatch/Dispatch.h"

namespace cppt::cpu {

void add_kernel(TensorIterator& it) {
    dispatch::with_dtype(it.operand(0).dtype, [&]<class scalar_t>() {
        cpu_kernel(it, [](scalar_t a, scalar_t b) { return a + b; });
    });
}
void sub_kernel(TensorIterator& it) {
    dispatch::with_dtype(it.operand(0).dtype, [&]<class scalar_t>() {
        cpu_kernel(it, [](scalar_t a, scalar_t b) { return a - b; });
    });
}
void mul_kernel(TensorIterator& it) {
    dispatch::with_dtype(it.operand(0).dtype, [&]<class scalar_t>() {
        cpu_kernel(it, [](scalar_t a, scalar_t b) { return a * b; });
    });
}
void div_kernel(TensorIterator& it) {
    dispatch::with_dtype(it.operand(0).dtype, [&]<class scalar_t>() {
        cpu_kernel(it, [](scalar_t a, scalar_t b) { return a / b; });
    });
}
void relu_kernel(TensorIterator& it) {
    dispatch::with_dtype(it.operand(0).dtype, [&]<class scalar_t>() {
        cpu_kernel(it, [](scalar_t x) { return x > scalar_t(0) ? x : scalar_t(0); });
    });
}
void exp_kernel(TensorIterator& it) {
    dispatch::with_dtype(it.operand(0).dtype, [&]<class scalar_t>() {
        cpu_kernel(it, [](scalar_t x) { return static_cast<scalar_t>(std::exp(x)); });
    });
}
void log_kernel(TensorIterator& it) {
    dispatch::with_dtype(it.operand(0).dtype, [&]<class scalar_t>() {
        cpu_kernel(it, [](scalar_t x) { return static_cast<scalar_t>(std::log(x)); });
    });
}
void neg_kernel(TensorIterator& it) {
    dispatch::with_dtype(it.operand(0).dtype, [&]<class scalar_t>() {
        cpu_kernel(it, [](scalar_t x) { return -x; });
    });
}

void sum_kernel(TensorIterator& it) {
    dispatch::with_dtype(it.operand(1).dtype, [&]<class scalar_t>() {
        reduce_kernel<scalar_t>(
            it, 0.0,
            [](double acc, scalar_t x) { return acc + static_cast<double>(x); },
            [](double acc, int64_t) { return static_cast<scalar_t>(acc); });
    });
}
void mean_kernel(TensorIterator& it) {
    dispatch::with_dtype(it.operand(1).dtype, [&]<class scalar_t>() {
        reduce_kernel<scalar_t>(
            it, 0.0,
            [](double acc, scalar_t x) { return acc + static_cast<double>(x); },
            [](double acc, int64_t n) {
                return static_cast<scalar_t>(acc / static_cast<double>(n));
            });
    });
}
void max_kernel(TensorIterator& it) {
    dispatch::with_dtype(it.operand(1).dtype, [&]<class scalar_t>() {
        reduce_kernel<scalar_t>(
            it, -std::numeric_limits<scalar_t>::infinity(),
            [](scalar_t acc, scalar_t x) { return std::max(acc, x); },
            [](scalar_t acc, int64_t) { return acc; });
    });
}

void gemm_kernel(float* out, const float* a, const float* b,
                 int64_t M, int64_t N, int64_t K) {
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int64_t k = 0; k < K; ++k)
                acc += static_cast<double>(a[m * K + k]) * static_cast<double>(b[k * N + n]);
            out[m * N + n] = static_cast<float>(acc);
        }
    }
}

}  // namespace cppt::cpu

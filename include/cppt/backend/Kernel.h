#pragma once
// Per-device kernel signatures. CPU kernels use NEON; Metal kernels use compute
// shaders. Both are registered behind the ops layer.
#include "../core/TensorIterator.h"

namespace cppt {

namespace cpu {

void add_kernel  (TensorIterator& iter);  // out[i] = a[i] + b[i]
void sub_kernel  (TensorIterator& iter);
void mul_kernel  (TensorIterator& iter);
void div_kernel  (TensorIterator& iter);
void relu_kernel (TensorIterator& iter);  // out[i] = max(0, x[i])
void exp_kernel  (TensorIterator& iter);
void log_kernel  (TensorIterator& iter);
void neg_kernel  (TensorIterator& iter);

// Reductions; output is a scalar or reduced-dimension tensor.
void sum_kernel  (TensorIterator& iter);
void mean_kernel (TensorIterator& iter);
void max_kernel  (TensorIterator& iter);

// GEMM via Accelerate (cblas_sgemm): a[M,K] * b[K,N] -> out[M,N], Float32, contiguous.
void gemm_kernel (float* out, const float* a, const float* b,
                  int64_t M, int64_t N, int64_t K);

// GEMM with optional operand transposes, mapped to cblas_sgemm's CblasTrans so a
// transposed multiply needs no materialized transpose copy. Computes
// out[M,N] = op(a) * op(b) where op(a) is [M,K] and op(b) is [K,N]; when trans_a
// the stored a is [K,M], when trans_b the stored b is [N,K] (both row-major).
void gemm_kernel (float* out, const float* a, const float* b,
                  int64_t M, int64_t N, int64_t K, bool trans_a, bool trans_b);

// Fused linear: out[M,N] = x[M,K] * w[K,N] + bias[N], Float32, contiguous. Uses the
// cblas_sgemm beta trick (pre-fill out with the broadcast bias, then beta = 1.0).
void linear_kernel (float* out, const float* x, const float* w, const float* bias,
                    int64_t M, int64_t N, int64_t K);

// In-place scaled add: a[i] += alpha * b[i] (fused multiply-add), Float32, contiguous.
// The SGD weight update p -= lr*grad is add_scaled_(p, grad, -lr).
void add_scaled_kernel(float* a, const float* b, float alpha, int64_t n);

// In-place scaled add: a[i] += alpha * b[i] (fused multiply-add), Float32, contiguous.
// The SGD weight update p -= lr*grad is add_scaled_(p, grad, -lr).
void add_scaled_kernel(float* a, const float* b, float alpha, int64_t n);

} // namespace cpu

namespace metal {

void add_kernel  (TensorIterator& iter);
void mul_kernel  (TensorIterator& iter);
void relu_kernel (TensorIterator& iter);
void sum_kernel  (TensorIterator& iter);
void gemm_kernel (float* out, const float* a, const float* b,
                  int64_t M, int64_t N, int64_t K);

} // namespace metal

} // namespace cppt

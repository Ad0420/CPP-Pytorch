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

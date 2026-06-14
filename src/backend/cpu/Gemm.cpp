#include "cppt/backend/Kernel.h"

#define ACCELERATE_NEW_LAPACK 1  // non-deprecated CBLAS headers; keeps 32-bit int (no ILP64)
#include <Accelerate/Accelerate.h>

#include <cstring>

namespace cppt::cpu {

// out[M,N] = op(a) * op(b), row-major fp32, via Accelerate's tuned SGEMM. The
// vendor BLAS already saturates the M1's FMA units, so we delegate rather than
// hand-roll a matmul we cannot beat. A transpose flag maps to CblasTrans with the
// matching leading dimension, so a transposed operand is read in place — no copy.
void gemm_kernel(float* out, const float* a, const float* b,
                 int64_t M, int64_t N, int64_t K, bool trans_a, bool trans_b) {
    const CBLAS_TRANSPOSE ta = trans_a ? CblasTrans : CblasNoTrans;
    const CBLAS_TRANSPOSE tb = trans_b ? CblasTrans : CblasNoTrans;
    const int lda = trans_a ? static_cast<int>(M) : static_cast<int>(K);
    const int ldb = trans_b ? static_cast<int>(K) : static_cast<int>(N);
    cblas_sgemm(CblasRowMajor, ta, tb,
                static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                1.0f, a, lda,
                b, ldb,
                0.0f, out, static_cast<int>(N));
}

void gemm_kernel(float* out, const float* a, const float* b,
                 int64_t M, int64_t N, int64_t K) {
    gemm_kernel(out, a, b, M, N, K, /*trans_a=*/false, /*trans_b=*/false);
}

// out[M,N] = x[M,K] * w[K,N] + bias[N], fused. Pre-fill every output row with the
// broadcast bias, then run SGEMM with beta = 1.0 so it computes out = x*w + out in
// a single BLAS call: no separate bias-add op and no extra allocation.
void linear_kernel(float* out, const float* x, const float* w, const float* bias,
                   int64_t M, int64_t N, int64_t K) {
    const size_t row_bytes = static_cast<size_t>(N) * sizeof(float);
    for (int64_t i = 0; i < M; ++i) std::memcpy(out + i * N, bias, row_bytes);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                1.0f, x, static_cast<int>(K),
                w, static_cast<int>(N),
                1.0f, out, static_cast<int>(N));
}

}  // namespace cppt::cpu

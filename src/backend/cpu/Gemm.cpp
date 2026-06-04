#include "cppt/backend/Kernel.h"

#include <Accelerate/Accelerate.h>

namespace cppt::cpu {

// out[M,N] = a[M,K] * b[K,N], row-major fp32, via Accelerate's tuned SGEMM. The
// vendor BLAS already saturates the M1's FMA units, so we delegate rather than
// hand-roll a matmul we cannot beat.
void gemm_kernel(float* out, const float* a, const float* b,
                 int64_t M, int64_t N, int64_t K) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                1.0f, a, static_cast<int>(K),
                b, static_cast<int>(N),
                0.0f, out, static_cast<int>(N));
}

}  // namespace cppt::cpu

#include "cppt/dispatch/Op.h"

#include "cppt/autograd/Functions.h"
#include "cppt/backend/Kernel.h"
#include "cppt/core/Error.h"
#include "cppt/dispatch/Dispatch.h"

namespace cppt {

Tensor matmul(const Tensor& a, const Tensor& b) {
    CPPT_CHECK(a.defined() && b.defined(), "matmul: inputs must be defined");
    CPPT_CHECK(a.ndim() == 2 && b.ndim() == 2, "matmul: both inputs must be 2-D");
    CPPT_CHECK(a.dtype() == DType::Float32 && b.dtype() == DType::Float32,
               "matmul: only float32 is supported");
    CPPT_CHECK(a.device() == b.device(), "matmul: inputs are on different devices");

    const int64_t M = a.sizes()[0];
    const int64_t K = a.sizes()[1];
    CPPT_CHECK(b.sizes()[0] == K, "matmul: inner dimensions do not match");
    const int64_t N = b.sizes()[1];

    // gemm_kernel expects row-major contiguous operands.
    Tensor ac = a.contiguous();
    Tensor bc = b.contiguous();
    Tensor out = Tensor::empty({M, N}, DType::Float32, a.device());

    float*       out_p = out.offset_ptr<float>();
    const float* a_p = ac.offset_ptr<float>();
    const float* b_p = bc.offset_ptr<float>();

    if (a.device().is_cpu()) {
        cpu::gemm_kernel(out_p, a_p, b_p, M, N, K);
    } else {
        dispatch::gemm_for(a.device().type)(out_p, a_p, b_p, M, N, K);
    }

    if (autograd::tracing(a, b)) autograd::record_matmul(out, a, b);
    return out;
}

}  // namespace cppt

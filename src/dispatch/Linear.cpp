#include "cppt/dispatch/Op.h"

#include "cppt/autograd/Functions.h"
#include "cppt/backend/Kernel.h"
#include "cppt/core/Error.h"

namespace cppt {

// out = x·W + b in one shot. The bias is folded into the GEMM via the cblas_sgemm
// beta trick (see cpu::linear_kernel), so there is no separate broadcast-add op and
// no second allocation — the two structural costs of add(matmul(x, W), b).
Tensor linear(const Tensor& x, const Tensor& W, const Tensor& b) {
    CPPT_CHECK(x.defined() && W.defined() && b.defined(), "linear: inputs must be defined");
    CPPT_CHECK(x.ndim() == 2 && W.ndim() == 2, "linear: x and W must be 2-D");
    CPPT_CHECK(x.dtype() == DType::Float32 && W.dtype() == DType::Float32 &&
                   b.dtype() == DType::Float32,
               "linear: only float32 is supported");
    CPPT_CHECK(x.device() == W.device() && x.device() == b.device(),
               "linear: inputs are on different devices");
    CPPT_CHECK(x.device().is_cpu(), "linear: only the CPU backend is implemented");

    const int64_t M = x.sizes()[0];
    const int64_t K = x.sizes()[1];
    CPPT_CHECK(W.sizes()[0] == K, "linear: inner dimensions do not match");
    const int64_t N = W.sizes()[1];
    CPPT_CHECK(b.numel() == N, "linear: bias must have W's output-dim elements");

    // gemm wants row-major contiguous operands; skip the copy when already so.
    Tensor xc = x.is_contiguous() ? x : x.contiguous();
    Tensor Wc = W.is_contiguous() ? W : W.contiguous();
    Tensor bc = b.is_contiguous() ? b : b.contiguous();
    Tensor out = Tensor::empty({M, N}, DType::Float32, x.device());

    cpu::linear_kernel(out.offset_ptr<float>(), xc.offset_ptr<float>(),
                       Wc.offset_ptr<float>(), bc.offset_ptr<float>(), M, N, K);

    if (autograd::tracing(x, W, b)) autograd::record_linear(out, x, W, b);
    return out;
}

}  // namespace cppt
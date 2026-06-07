#include "cppt/dispatch/Op.h"

#include <algorithm>
#include <cmath>

#include "cppt/autograd/Functions.h"
#include "cppt/core/Error.h"

namespace cppt {

namespace {

// Normalize a possibly-negative dim against the tensor rank.
int resolve_dim(const Tensor& x, int dim, const char* what) {
    const int nd = x.ndim();
    CPPT_CHECK(nd > 0, "softmax/cross_entropy: needs a non-scalar tensor");
    if (dim < 0) dim += nd;
    CPPT_CHECK(dim >= 0 && dim < nd, what);
    return dim;
}

}  // namespace

Tensor softmax(const Tensor& x, int dim) {
    CPPT_CHECK(x.defined(), "softmax: input must be defined");
    const int d = resolve_dim(x, dim, "softmax: dim out of range");

    Tensor out;
    {
        // Build the forward from primitives without recording history; the op
        // attaches its own fused backward below. Subtracting the row max keeps
        // exp() in range, and (being a max) contributes no gradient anyway.
        NoGradGuard ng;
        Tensor shifted = sub(x, max(x, d, /*keepdim=*/true));
        Tensor e       = exp(shifted);
        out            = div(e, sum(e, d, /*keepdim=*/true));
    }

    if (autograd::tracing(x)) autograd::record_softmax(out, x, d);
    return out;
}

Tensor cross_entropy(const Tensor& logits, const Tensor& target) {
    CPPT_CHECK(logits.defined() && target.defined(),
               "cross_entropy: inputs must be defined");
    CPPT_CHECK(logits.ndim() == 2, "cross_entropy: logits must be [N, C]");
    CPPT_CHECK(target.ndim() == 1, "cross_entropy: target must be [N]");
    CPPT_CHECK(logits.dtype() == DType::Float32,
               "cross_entropy: logits must be float32");
    CPPT_CHECK(target.dtype() == DType::Int64,
               "cross_entropy: target must be int64");

    const int64_t N = logits.sizes()[0];
    const int64_t C = logits.sizes()[1];
    CPPT_CHECK(target.sizes()[0] == N, "cross_entropy: target length must match N");

    Tensor lc = logits.contiguous();
    Tensor tc = target.contiguous();
    const float*   lp = lc.data_ptr<float>();
    const int64_t* tp = tc.data_ptr<int64_t>();

    // Mean over the batch of -log_softmax(logits)[target], via a stable
    // log-sum-exp per row: loss_i = logsumexp(row) - row[target_i].
    double total = 0.0;
    for (int64_t i = 0; i < N; ++i) {
        const float* row = lp + i * C;
        float mx = row[0];
        for (int64_t c = 1; c < C; ++c) mx = std::max(mx, row[c]);
        double se = 0.0;
        for (int64_t c = 0; c < C; ++c) se += std::exp(static_cast<double>(row[c] - mx));
        const int64_t t = tp[i];
        CPPT_CHECK(t >= 0 && t < C, "cross_entropy: target out of range");
        total += (static_cast<double>(mx) + std::log(se)) - static_cast<double>(row[t]);
    }

    Tensor out = Tensor::empty({}, DType::Float32, logits.device());
    *out.data_ptr<float>() = static_cast<float>(total / static_cast<double>(N));

    if (autograd::tracing(logits)) autograd::record_cross_entropy(out, logits, target);
    return out;
}

}  // namespace cppt
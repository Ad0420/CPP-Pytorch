#include "cppt/dispatch/Op.h"

#include <vector>

#include "cppt/autograd/Functions.h"
#include "cppt/backend/Kernel.h"
#include "cppt/core/Error.h"
#include "cppt/core/TensorIteratorBuilder.h"
#include "cppt/dispatch/Dispatch.h"

namespace cppt {

namespace {

// Full reduction over every element -> a 0-dim scalar.
template <dispatch::OpId Op, dispatch::Kernel CpuKernel>
Tensor reduce_all(const Tensor& x) {
    Tensor out;
    TensorIteratorBuilder builder;
    TensorIterator it = builder.add_output(out).add_input(x).build_reduction();
    dispatch::dispatch_kernel<Op, CpuKernel>(it);
    return builder.output();
}

// Reduce a single dimension: move it innermost, then fold each contiguous run with
// the full-reduction kernel. The result drops the reduced dim, or keeps it as size
// 1 when keepdim is set.
template <dispatch::OpId Op, dispatch::Kernel CpuKernel>
Tensor reduce_dim(const Tensor& x, int dim, bool keepdim) {
    const int nd = x.ndim();
    CPPT_CHECK(nd > 0, "reduction: a positive dim requires a non-scalar tensor");
    if (dim < 0) dim += nd;
    CPPT_CHECK(dim >= 0 && dim < nd, "reduction: dim out of range");

    // Permute the reduced dim to the end, preserving the order of the rest.
    std::vector<int64_t> perm;
    perm.reserve(static_cast<size_t>(nd));
    for (int d = 0; d < nd; ++d)
        if (d != dim) perm.push_back(d);
    perm.push_back(dim);

    const int64_t reduce_len = x.sizes()[static_cast<size_t>(dim)];
    Tensor packed = x.permute(perm).contiguous();             // [...kept..., reduce_len]
    const int64_t outer = (reduce_len == 0) ? 0 : x.numel() / reduce_len;
    Tensor rows = packed.reshape({outer, reduce_len});

    Tensor result = Tensor::empty({outer}, x.dtype(), x.device());
    for (int64_t r = 0; r < outer; ++r) {
        Tensor row = rows.select(0, r);       // [reduce_len] view
        Tensor cell = result.select(0, r);    // 0-dim view into the result storage
        TensorIteratorBuilder builder;
        TensorIterator it = builder.add_output(cell).add_input(row).build_reduction();
        dispatch::dispatch_kernel<Op, CpuKernel>(it);
    }

    std::vector<int64_t> out_shape;
    for (int d = 0; d < nd; ++d) {
        if (d == dim) {
            if (keepdim) out_shape.push_back(1);
        } else {
            out_shape.push_back(x.sizes()[static_cast<size_t>(d)]);
        }
    }
    return result.reshape(out_shape);
}

// dim < 0 reduces everything to a scalar; dim >= 0 reduces that one dimension.
template <dispatch::OpId Op, dispatch::Kernel CpuKernel>
Tensor reduce(const Tensor& x, int dim, bool keepdim) {
    CPPT_CHECK(x.defined(), "reduction: input must be defined");
    if (dim < 0) return reduce_all<Op, CpuKernel>(x);
    return reduce_dim<Op, CpuKernel>(x, dim, keepdim);
}

}  // namespace

Tensor sum(const Tensor& x, int dim, bool keepdim) {
    Tensor out = reduce<dispatch::OpId::Sum, cpu::sum_kernel>(x, dim, keepdim);
    if (autograd::tracing(x)) autograd::record_sum(out, x, dim, keepdim);
    return out;
}
Tensor mean(const Tensor& x, int dim, bool keepdim) {
    Tensor out = reduce<dispatch::OpId::Mean, cpu::mean_kernel>(x, dim, keepdim);
    if (autograd::tracing(x)) autograd::record_mean(out, x, dim, keepdim);
    return out;
}
Tensor max(const Tensor& x, int dim, bool keepdim) {
    return reduce<dispatch::OpId::Max, cpu::max_kernel>(x, dim, keepdim);
}

}  // namespace cppt

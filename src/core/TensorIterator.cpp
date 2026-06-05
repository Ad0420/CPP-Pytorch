#include "cppt/core/TensorIteratorBuilder.h"

#include <algorithm>
#include <numeric>
#include <vector>

#include "cppt/core/Broadcast.h"
#include "cppt/core/Error.h"
#include "cppt/core/Tensor.h"
#include "cppt/core/TensorIterator.h"

namespace cppt {

TensorIteratorBuilder& TensorIteratorBuilder::add_output(Tensor& out) {
    outputs_.push_back(out);
    output_refs_.push_back(&out);
    return *this;
}

TensorIteratorBuilder& TensorIteratorBuilder::add_input(const Tensor& in) {
    inputs_.push_back(in);
    return *this;
}

TensorIterator TensorIteratorBuilder::build() {
    CPPT_CHECK(outputs_.size() == 1, "TensorIterator: exactly one output is supported");
    CPPT_CHECK(!inputs_.empty(), "TensorIterator: at least one input is required");
    const int ninputs = static_cast<int>(inputs_.size());
    const int nop = 1 + ninputs;
    CPPT_CHECK(nop <= kMaxTensorIteratorOperands, "TensorIterator: too many operands");

    // ---- Fast path -----------------------------------------------------------
    // The dominant elementwise case: one output and inputs that already share an
    // identical, contiguous shape and dtype/device (no broadcast, no transpose).
    // Set the operands straight from pointers + numel, skipping broadcast_shapes /
    // expand / reorder / coalesce and every per-operand std::vector allocation in
    // the general path. Produces the exact same operands that path would (after it
    // collapses to a single unit-stride dimension), so results are identical.
    {
        const Tensor& a0 = inputs_[0];
        bool fast = true;
        for (const auto& in : inputs_) {
            if (in.dtype() != a0.dtype() || !(in.device() == a0.device()) ||
                in.sizes() != a0.sizes() || !in.is_contiguous()) {
                fast = false;
                break;
            }
        }
        if (fast && outputs_[0].defined()) {
            const Tensor& o = outputs_[0];
            fast = o.dtype() == a0.dtype() && o.device() == a0.device() &&
                   o.sizes() == a0.sizes() && o.is_contiguous();
        }
        if (fast) {
            const DType dtype = a0.dtype();
            const Device dev = a0.device();
            Tensor& out = outputs_[0];
            if (!out.defined()) {
                out = Tensor::empty_dims_(a0.sizes(), dtype, dev);  // no std::vector temporary
                if (output_refs_[0]) *output_refs_[0] = out;
            }
            const int64_t es = static_cast<int64_t>(itemsize(dtype));
            TensorIterator it;
            it.numel_ = a0.numel();
            it.noperands_ = nop;
            it.device_ = dev;
            it.operands_[0] = OperandInfo{out.offset_ptr<void>(), dtype, es, true};
            for (int k = 0; k < ninputs; ++k) {
                it.operands_[static_cast<size_t>(1 + k)] =
                    OperandInfo{inputs_[static_cast<size_t>(k)].offset_ptr<void>(), dtype, es, false};
            }
            return it;
        }
    }

    // dtype/device come from the inputs (no type promotion yet).
    const DType dtype = inputs_[0].dtype();
    const Device dev = inputs_[0].device();
    for (const auto& in : inputs_) {
        CPPT_CHECK(in.dtype() == dtype, "TensorIterator: mixed input dtypes are not supported");
        CPPT_CHECK(in.device() == dev, "TensorIterator: inputs are on different devices");
    }

    // Common broadcast shape over the inputs.
    DimVector shape = inputs_[0].sizes();
    for (int k = 1; k < ninputs; ++k) shape = broadcast_shapes(shape, inputs_[k].sizes());

    // Output: allocate if undefined, else validate against the broadcast shape.
    Tensor& out = outputs_[0];
    if (!out.defined()) {
        out = Tensor::empty_dims_(shape, dtype, dev);
        if (output_refs_[0]) *output_refs_[0] = out;
    } else {
        CPPT_CHECK(out.dtype() == dtype, "TensorIterator: output dtype does not match inputs");
        CPPT_CHECK(out.device() == dev, "TensorIterator: output is on a different device");
        CPPT_CHECK(out.sizes() == shape, "TensorIterator: output shape != broadcast shape");
        CPPT_CHECK(out.is_contiguous(), "TensorIterator: a provided output must be contiguous");
    }

    const int nd = static_cast<int>(shape.size());
    const int64_t es = static_cast<int64_t>(itemsize(dtype));

    // Aligned (rank == nd) operand views + their per-dim byte strides; op 0 = output.
    std::vector<Tensor> aligned;  // local; storage kept alive by outputs_/inputs_
    aligned.reserve(static_cast<size_t>(nop));
    aligned.push_back(out);
    for (const auto& in : inputs_) aligned.push_back(in.expand(shape.to_vector()));  // stride-0 broadcast

    std::vector<std::vector<int64_t>> sb(static_cast<size_t>(nop),
                                         std::vector<int64_t>(static_cast<size_t>(nd)));
    for (int op = 0; op < nop; ++op) {
        const auto& st = aligned[static_cast<size_t>(op)].strides();
        for (int d = 0; d < nd; ++d) sb[static_cast<size_t>(op)][static_cast<size_t>(d)] = st[static_cast<size_t>(d)] * es;
    }

    // Reorder dims by the output's byte stride ascending (innermost dim first).
    std::vector<int> perm(static_cast<size_t>(nd));
    std::iota(perm.begin(), perm.end(), 0);
    std::stable_sort(perm.begin(), perm.end(), [&](int a, int b) {
        return sb[0][static_cast<size_t>(a)] < sb[0][static_cast<size_t>(b)];
    });
    std::vector<int64_t> rshape(static_cast<size_t>(nd));
    std::vector<std::vector<int64_t>> rstride(static_cast<size_t>(nop),
                                              std::vector<int64_t>(static_cast<size_t>(nd)));
    for (int i = 0; i < nd; ++i) {
        rshape[static_cast<size_t>(i)] = shape[static_cast<size_t>(perm[static_cast<size_t>(i)])];
        for (int op = 0; op < nop; ++op)
            rstride[static_cast<size_t>(op)][static_cast<size_t>(i)] =
                sb[static_cast<size_t>(op)][static_cast<size_t>(perm[static_cast<size_t>(i)])];
    }

    // Coalesce adjacent dims (dim 0 innermost) that are contiguous in every operand.
    int ndc = nd;
    if (nd >= 1) {
        auto can_coalesce = [&](int a, int b) {  // a inner, b outer
            if (rshape[static_cast<size_t>(a)] == 1 || rshape[static_cast<size_t>(b)] == 1) return true;
            for (int op = 0; op < nop; ++op) {
                if (rstride[static_cast<size_t>(op)][static_cast<size_t>(b)] !=
                    rstride[static_cast<size_t>(op)][static_cast<size_t>(a)] * rshape[static_cast<size_t>(a)])
                    return false;
            }
            return true;
        };
        int prev = 0;
        for (int dim = 1; dim < nd; ++dim) {
            if (can_coalesce(prev, dim)) {
                if (rshape[static_cast<size_t>(prev)] == 1)
                    for (int op = 0; op < nop; ++op)
                        rstride[static_cast<size_t>(op)][static_cast<size_t>(prev)] =
                            rstride[static_cast<size_t>(op)][static_cast<size_t>(dim)];
                rshape[static_cast<size_t>(prev)] *= rshape[static_cast<size_t>(dim)];
            } else {
                ++prev;
                if (prev != dim) {
                    rshape[static_cast<size_t>(prev)] = rshape[static_cast<size_t>(dim)];
                    for (int op = 0; op < nop; ++op)
                        rstride[static_cast<size_t>(op)][static_cast<size_t>(prev)] =
                            rstride[static_cast<size_t>(op)][static_cast<size_t>(dim)];
                }
            }
        }
        ndc = prev + 1;
    }

    int64_t numel = 1;
    for (int64_t s : shape) numel *= s;

    TensorIterator it;
    it.numel_ = numel;
    it.noperands_ = nop;
    it.device_ = dev;

    if (ndc <= 1) {
        // FAST PATH: a single stride per operand expresses the whole iteration
        // (contiguous, regularly-strided, or scalar-broadcast inputs) — zero copy.
        for (int op = 0; op < nop; ++op) {
            const int64_t stride = (ndc == 1) ? rstride[static_cast<size_t>(op)][0] : 0;
            it.operands_[static_cast<size_t>(op)] =
                OperandInfo{aligned[static_cast<size_t>(op)].offset_ptr<void>(), dtype, stride, op == 0};
        }
    } else {
        // GENERAL PATH: materialize each input to a contiguous copy of `shape` so all
        // operands become a flat contiguous walk (single stride = element size). The
        // builder owns the copies, keeping their storage alive for the iterator.
        const std::vector<int64_t> shape_v = shape.to_vector();
        for (int k = 0; k < ninputs; ++k) {
            inputs_[static_cast<size_t>(k)] = inputs_[static_cast<size_t>(k)].expand(shape_v).contiguous();
        }
        it.operands_[0] = OperandInfo{out.offset_ptr<void>(), dtype, es, true};
        for (int k = 0; k < ninputs; ++k) {
            it.operands_[static_cast<size_t>(1 + k)] =
                OperandInfo{inputs_[static_cast<size_t>(k)].offset_ptr<void>(), dtype, es, false};
        }
    }
    return it;
}

TensorIterator TensorIteratorBuilder::build_reduction() {
    CPPT_CHECK(inputs_.size() == 1, "reduction: exactly one input is required");
    CPPT_CHECK(outputs_.size() == 1, "reduction: exactly one output is required");

    // The input is walked as a flat contiguous run; materialize if needed.
    Tensor in = inputs_[0];
    if (!in.is_contiguous()) {
        in = in.contiguous();
        inputs_[0] = in;
    }
    const DType dtype = in.dtype();
    const Device dev = in.device();

    Tensor& out = outputs_[0];
    if (!out.defined()) {
        out = Tensor::empty({}, dtype, dev);  // 0-dim scalar
        if (output_refs_[0]) *output_refs_[0] = out;
    } else {
        CPPT_CHECK(out.dtype() == dtype, "reduction: output dtype does not match input");
        CPPT_CHECK(out.device() == dev, "reduction: output is on a different device");
        CPPT_CHECK(out.numel() == 1, "reduction: full-reduction output must hold one element");
    }

    const int64_t es = static_cast<int64_t>(itemsize(dtype));
    TensorIterator it;
    it.numel_ = in.numel();
    it.noperands_ = 2;
    it.device_ = dev;
    it.operands_[0] = OperandInfo{out.offset_ptr<void>(), dtype, 0, true};   // stride 0 = reduce target
    it.operands_[1] = OperandInfo{in.offset_ptr<void>(), dtype, es, false};
    return it;
}

}  // namespace cppt

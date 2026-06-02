#pragma once
// Builds a flat TensorIterator from operands, resolving broadcasting and stride
// alignment so a kernel can iterate numel() elements with one stride per operand.
#include <cstddef>
#include <vector>
#include "Tensor.h"
#include "TensorIterator.h"

namespace cppt {

// Lifetime: the builder OWNS its operand Tensors — both the originals and any
// materialized broadcast/contiguous temporaries. The TensorIterator it produces
// holds raw pointers into them, so the builder must outlive use of the iterator.
// The natural pattern (a builder local to an op function) satisfies this:
//
//   Tensor out;
//   TensorIteratorBuilder b;
//   auto it = b.add_output(out).add_input(a).add_input(c).build();
//   cpu::add_kernel(it);   // `b` still in scope
//   return out;
class TensorIteratorBuilder {
public:
    // `out` may be undefined; build() then allocates it (contiguous, broadcast
    // shape) and writes the allocation back through this reference.
    TensorIteratorBuilder& add_output(Tensor& out);
    TensorIteratorBuilder& add_input(const Tensor& in);

    // Elementwise: broadcast inputs (and any defined output) to a common shape,
    // allocate undefined outputs, collapse to a flat single-stride iteration, and
    // materialize any operand that a single stride cannot express.
    TensorIterator build();

    // Full reduction: all input elements fold into the one output element
    // (output stride 0). Allocates a 0-dim scalar output if undefined.
    TensorIterator build_reduction();

    // Output tensor after build() (e.g. one the builder allocated).
    Tensor& output(int i = 0) { return outputs_[static_cast<std::size_t>(i)]; }

private:
    std::vector<Tensor>  outputs_;
    std::vector<Tensor*> output_refs_;  // caller variables to write allocations back to
    std::vector<Tensor>  inputs_;
};

}  // namespace cppt

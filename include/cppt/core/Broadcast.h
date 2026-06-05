#pragma once
// NumPy/PyTorch broadcasting helpers, shared by the ops layer and TensorIterator.
// Shapes are DimVector (what Tensor::sizes()/strides() return); a std::vector or
// braced-init-list converts implicitly at call sites.
#include <cstdint>
#include "DimVector.h"
#include "Tensor.h"

namespace cppt {

// Broadcast two shapes to their common shape (right-aligned; a size-1 dim
// stretches to match). Throws if the shapes are incompatible.
DimVector broadcast_shapes(const DimVector& a, const DimVector& b);

// True if `from` can broadcast to `to` (right-aligned, size-1 dims stretch).
bool can_broadcast_to(const DimVector& from, const DimVector& to);

// Zero-copy stride-0 broadcast of `t` to `shape` (see Tensor::expand). Throws if
// the broadcast is not valid.
Tensor broadcast_to(const Tensor& t, const DimVector& shape);

}  // namespace cppt

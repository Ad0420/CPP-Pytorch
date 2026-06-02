#pragma once
// NumPy/PyTorch broadcasting helpers, shared by the ops layer and TensorIterator.
#include <cstdint>
#include <vector>
#include "Tensor.h"

namespace cppt {

// Broadcast two shapes to their common shape (right-aligned; a size-1 dim
// stretches to match). Throws if the shapes are incompatible.
std::vector<int64_t> broadcast_shapes(const std::vector<int64_t>& a,
                                      const std::vector<int64_t>& b);

// True if `from` can broadcast to `to` (right-aligned, size-1 dims stretch).
bool can_broadcast_to(const std::vector<int64_t>& from,
                      const std::vector<int64_t>& to);

// Zero-copy stride-0 broadcast of `t` to `shape` (see Tensor::expand). Throws if
// the broadcast is not valid.
Tensor broadcast_to(const Tensor& t, const std::vector<int64_t>& shape);

}  // namespace cppt

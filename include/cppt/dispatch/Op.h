#pragma once
// Ops are free functions with compile-time dtype/device dispatch: no boxing and
// no dynamic dispatch-key lookup on the fp32/CPU fast path.
#include "../core/Tensor.h"

namespace cppt {

// Elementwise
Tensor add (const Tensor& a, const Tensor& b);
Tensor sub (const Tensor& a, const Tensor& b);
Tensor mul (const Tensor& a, const Tensor& b);
Tensor div (const Tensor& a, const Tensor& b);
Tensor relu(const Tensor& x);
Tensor exp (const Tensor& x);
Tensor log (const Tensor& x);
Tensor neg (const Tensor& x);

// In-place variants; avoid allocating an output (matters for small-op latency).
void add_  (Tensor& a, const Tensor& b);
void mul_  (Tensor& a, const Tensor& b);

// Reductions
Tensor sum (const Tensor& x, int dim = -1, bool keepdim = false);
Tensor mean(const Tensor& x, int dim = -1, bool keepdim = false);
Tensor max (const Tensor& x, int dim = -1, bool keepdim = false);

// Linear algebra; matmul is backed by Accelerate (cblas_sgemm).
Tensor matmul(const Tensor& a, const Tensor& b);

// Activations and losses
// Numerically stable softmax over `dim` (subtracts the row max before exp).
Tensor softmax(const Tensor& x, int dim = -1);
// Mean negative-log-likelihood of `logits` [N, C] (float32) under integer class
// targets `target` [N] (int64). Returns a scalar loss.
Tensor cross_entropy(const Tensor& logits, const Tensor& target);

} // namespace cppt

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
// In-place scaled add: a += alpha * b (fused). The SGD update is add_scaled_(p, grad, -lr).
void add_scaled_(Tensor& a, const Tensor& b, float alpha);

// Reductions
Tensor sum (const Tensor& x, int dim = -1, bool keepdim = false);
Tensor mean(const Tensor& x, int dim = -1, bool keepdim = false);
Tensor max (const Tensor& x, int dim = -1, bool keepdim = false);

// Linear algebra; matmul is backed by Accelerate (cblas_sgemm).
Tensor matmul(const Tensor& a, const Tensor& b);

// Fused linear layer: x·W + b in a single BLAS call (cblas_sgemm beta trick), with
// one autograd node. Equivalent to add(matmul(x, W), b) but without the separate
// bias-add op or its extra allocation. x:[M,K], W:[K,N], b:[N] -> out:[M,N].
Tensor linear(const Tensor& x, const Tensor& W, const Tensor& b);

// Activations and losses
// Numerically stable softmax over `dim` (subtracts the row max before exp).
Tensor softmax(const Tensor& x, int dim = -1);
// Mean negative-log-likelihood of `logits` [N, C] (float32) under integer class
// targets `target` [N] (int64). Returns a scalar loss.
Tensor cross_entropy(const Tensor& logits, const Tensor& target);

} // namespace cppt

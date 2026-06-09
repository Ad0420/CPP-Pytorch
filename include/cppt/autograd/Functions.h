#pragma once
// Forward-pass hooks that build the backward graph for differentiable ops. Each
// op calls the matching record_* only after the cheap tracing() gate passes, so a
// no-grad forward allocates nothing and pays no autograd cost.
#include "Node.h"

namespace cppt::autograd {

// requires_grad is checked first: in the common no-grad case this is a single
// bool read on a tensor already in cache, and is_grad_enabled() is never reached.
inline bool tracing(const Tensor& a) {
    return a.requires_grad() && is_grad_enabled();
}
inline bool tracing(const Tensor& a, const Tensor& b) {
    return (a.requires_grad() || b.requires_grad()) && is_grad_enabled();
}
inline bool tracing(const Tensor& a, const Tensor& b, const Tensor& c) {
    return (a.requires_grad() || b.requires_grad() || c.requires_grad()) && is_grad_enabled();
}

void record_add(Tensor& out, const Tensor& a, const Tensor& b);
void record_sub(Tensor& out, const Tensor& a, const Tensor& b);
void record_mul(Tensor& out, const Tensor& a, const Tensor& b);
void record_div(Tensor& out, const Tensor& a, const Tensor& b);

void record_relu(Tensor& out, const Tensor& x);
void record_exp (Tensor& out, const Tensor& x);
void record_log (Tensor& out, const Tensor& x);
void record_neg (Tensor& out, const Tensor& x);

void record_sum (Tensor& out, const Tensor& x, int dim, bool keepdim);
void record_mean(Tensor& out, const Tensor& x, int dim, bool keepdim);

void record_matmul(Tensor& out, const Tensor& a, const Tensor& b);
void record_linear(Tensor& out, const Tensor& x, const Tensor& W, const Tensor& b);

void record_softmax(Tensor& out, const Tensor& x, int dim);
void record_cross_entropy(Tensor& out, const Tensor& logits, const Tensor& target);

}  // namespace cppt::autograd

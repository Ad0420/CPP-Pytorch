#include "cppt/dispatch/Op.h"

#include "cppt/autograd/Functions.h"
#include "cppt/backend/Kernel.h"
#include "cppt/core/Broadcast.h"
#include "cppt/core/Error.h"
#include "cppt/core/TensorIteratorBuilder.h"
#include "cppt/dispatch/Dispatch.h"

namespace cppt {

namespace {

template <dispatch::OpId Op, dispatch::Kernel CpuKernel>
Tensor binary_op(const Tensor& a, const Tensor& b) {
    CPPT_CHECK(a.defined() && b.defined(), "elementwise: inputs must be defined");
    Tensor out;
    TensorIteratorBuilder builder;
    TensorIterator it = builder.add_output(out).add_input(a).add_input(b).build();
    dispatch::dispatch_kernel<Op, CpuKernel>(it);
    return builder.output();
}

template <dispatch::OpId Op, dispatch::Kernel CpuKernel>
Tensor unary_op(const Tensor& x) {
    CPPT_CHECK(x.defined(), "elementwise: input must be defined");
    Tensor out;
    TensorIteratorBuilder builder;
    TensorIterator it = builder.add_output(out).add_input(x).build();
    dispatch::dispatch_kernel<Op, CpuKernel>(it);
    return builder.output();
}

template <dispatch::OpId Op, dispatch::Kernel CpuKernel>
void binary_inplace(Tensor& a, const Tensor& b) {
    CPPT_CHECK(a.defined() && b.defined(), "in-place op: inputs must be defined");
    CPPT_CHECK(can_broadcast_to(b.sizes(), a.sizes()),
               "in-place op: rhs is not broadcastable to the target shape");
    CPPT_CHECK(a.is_contiguous(), "in-place op: target must be contiguous");
    TensorIteratorBuilder builder;
    TensorIterator it = builder.add_output(a).add_input(a).add_input(b).build();
    dispatch::dispatch_kernel<Op, CpuKernel>(it);
}

}  // namespace

Tensor add(const Tensor& a, const Tensor& b) {
    Tensor out = binary_op<dispatch::OpId::Add, cpu::add_kernel>(a, b);
    if (autograd::tracing(a, b)) autograd::record_add(out, a, b);
    return out;
}
Tensor sub(const Tensor& a, const Tensor& b) {
    Tensor out = binary_op<dispatch::OpId::Sub, cpu::sub_kernel>(a, b);
    if (autograd::tracing(a, b)) autograd::record_sub(out, a, b);
    return out;
}
Tensor mul(const Tensor& a, const Tensor& b) {
    Tensor out = binary_op<dispatch::OpId::Mul, cpu::mul_kernel>(a, b);
    if (autograd::tracing(a, b)) autograd::record_mul(out, a, b);
    return out;
}
Tensor div(const Tensor& a, const Tensor& b) {
    Tensor out = binary_op<dispatch::OpId::Div, cpu::div_kernel>(a, b);
    if (autograd::tracing(a, b)) autograd::record_div(out, a, b);
    return out;
}

Tensor relu(const Tensor& x) {
    Tensor out = unary_op<dispatch::OpId::Relu, cpu::relu_kernel>(x);
    if (autograd::tracing(x)) autograd::record_relu(out, x);
    return out;
}
Tensor exp(const Tensor& x) {
    Tensor out = unary_op<dispatch::OpId::Exp, cpu::exp_kernel>(x);
    if (autograd::tracing(x)) autograd::record_exp(out, x);
    return out;
}
Tensor log(const Tensor& x) {
    Tensor out = unary_op<dispatch::OpId::Log, cpu::log_kernel>(x);
    if (autograd::tracing(x)) autograd::record_log(out, x);
    return out;
}
Tensor neg(const Tensor& x) {
    Tensor out = unary_op<dispatch::OpId::Neg, cpu::neg_kernel>(x);
    if (autograd::tracing(x)) autograd::record_neg(out, x);
    return out;
}

void add_(Tensor& a, const Tensor& b) { binary_inplace<dispatch::OpId::Add, cpu::add_kernel>(a, b); }
void mul_(Tensor& a, const Tensor& b) { binary_inplace<dispatch::OpId::Mul, cpu::mul_kernel>(a, b); }

void add_scaled_(Tensor& a, const Tensor& b, float alpha) {
    CPPT_CHECK(a.defined() && b.defined(), "add_scaled_: inputs must be defined");
    CPPT_CHECK(a.dtype() == DType::Float32 && b.dtype() == DType::Float32,
               "add_scaled_: only float32 is supported");
    CPPT_CHECK(a.is_contiguous(), "add_scaled_: target must be contiguous");
    CPPT_CHECK(a.sizes() == b.sizes(), "add_scaled_: shapes must match");
    Tensor bc = b.contiguous();
    cpu::add_scaled_kernel(a.offset_ptr<float>(), bc.offset_ptr<float>(), alpha, a.numel());
}

}  // namespace cppt

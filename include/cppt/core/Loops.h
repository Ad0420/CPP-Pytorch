#pragma once
// Templated loop helpers kernel authors build elementwise and reduction ops on.
// Both are header templates: the scalar op is inlined into the loop with no type
// erasure, and the iterator has already folded broadcasting/strides into a single
// per-operand stride, so each kernel is one flat pass over numel().
#include <cstdint>
#include <tuple>
#include <type_traits>
#include "TensorIterator.h"

namespace cppt {

namespace detail {

// Extract result type and argument types of a callable (lambda / functor /
// function pointer). Argument types are decayed (const& -> value).
template<class T>
struct fn_traits : fn_traits<decltype(&std::remove_reference_t<T>::operator())> {};

template<class C, class R, class... A>
struct fn_traits<R (C::*)(A...) const> {
    using result = R;
    static constexpr std::size_t arity = sizeof...(A);
    template<std::size_t I>
    using arg = std::decay_t<std::tuple_element_t<I, std::tuple<A...>>>;
};

template<class C, class R, class... A>
struct fn_traits<R (C::*)(A...)> {
    using result = R;
    static constexpr std::size_t arity = sizeof...(A);
    template<std::size_t I>
    using arg = std::decay_t<std::tuple_element_t<I, std::tuple<A...>>>;
};

template<class R, class... A>
struct fn_traits<R (*)(A...)> {
    using result = R;
    static constexpr std::size_t arity = sizeof...(A);
    template<std::size_t I>
    using arg = std::decay_t<std::tuple_element_t<I, std::tuple<A...>>>;
};

}  // namespace detail

// Elementwise kernel. `op` is a unary or binary scalar callable; its argument and
// return types decide how operands are read and written. Operand 0 is the output,
// inputs follow (matching TensorIterator's layout).
template<class Func>
void cpu_kernel(TensorIterator& it, Func op) {
    using traits = detail::fn_traits<Func>;
    using R = typename traits::result;
    const int64_t n = it.numel();
    char* out = static_cast<char*>(it.operand(0).data);
    const int64_t so = it.operand(0).stride_bytes;

    if constexpr (traits::arity == 1) {
        using A0 = typename traits::template arg<0>;
        const char* a = static_cast<const char*>(it.operand(1).data);
        const int64_t sa = it.operand(1).stride_bytes;
        for (int64_t i = 0; i < n; ++i) {
            *reinterpret_cast<R*>(out + i * so) =
                op(*reinterpret_cast<const A0*>(a + i * sa));
        }
    } else if constexpr (traits::arity == 2) {
        using A0 = typename traits::template arg<0>;
        using A1 = typename traits::template arg<1>;
        const char* a = static_cast<const char*>(it.operand(1).data);
        const char* b = static_cast<const char*>(it.operand(2).data);
        const int64_t sa = it.operand(1).stride_bytes;
        const int64_t sb = it.operand(2).stride_bytes;
        for (int64_t i = 0; i < n; ++i) {
            *reinterpret_cast<R*>(out + i * so) =
                op(*reinterpret_cast<const A0*>(a + i * sa),
                   *reinterpret_cast<const A1*>(b + i * sb));
        }
    } else {
        static_assert(traits::arity == 1 || traits::arity == 2,
                      "cpu_kernel supports unary and binary elementwise ops");
    }
}

// Full reduction. Folds all numel() input elements into the single output element:
//   acc = identity; for each x: acc = combine(acc, x); out = project(acc, count).
// `T` is the element type; `Acc` the accumulator (e.g. double for a stable sum).
template<class T, class Acc, class Combine, class Project>
void reduce_kernel(TensorIterator& it, Acc identity, Combine combine, Project project) {
    const int64_t n = it.numel();
    const char* in = static_cast<const char*>(it.operand(1).data);
    const int64_t si = it.operand(1).stride_bytes;
    Acc acc = identity;
    for (int64_t i = 0; i < n; ++i) {
        acc = combine(acc, *reinterpret_cast<const T*>(in + i * si));
    }
    *reinterpret_cast<T*>(it.operand(0).data) = project(acc, n);
}

}  // namespace cppt

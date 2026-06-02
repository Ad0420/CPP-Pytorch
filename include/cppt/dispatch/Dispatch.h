#pragma once
// Compile-time op dispatch. The common case (CPU, fp32, contiguous) carries no
// dynamic dispatch-key lookup and no boxing: the element type is resolved at
// compile time and the CPU kernel is called directly. Other devices (e.g. Metal)
// register their kernels in a small table that the CPU path never touches.
#include <array>
#include <cstdint>

#include "../core/DType.h"
#include "../core/Device.h"
#include "../core/Error.h"
#include "../core/TensorIterator.h"

namespace cppt::dispatch {

// Identifies an op for the device kernel table. Only consulted off the CPU path.
enum class OpId : uint8_t {
    Add, Sub, Mul, Div, Relu, Exp, Log, Neg, Sum, Mean, Max, Count
};

// Kernels that consume a prebuilt iterator (elementwise and full reductions).
using Kernel = void (*)(TensorIterator&);
// GEMM has its own signature: out[M,N] = a[M,K] * b[K,N], float32, contiguous.
using GemmKernel = void (*)(float*, const float*, const float*, int64_t, int64_t, int64_t);

// Registration seam: a device backend records its kernels once at startup. The CPU
// fast path never reads this table, so registration costs nothing on the hot path.
void register_kernel(DeviceType device, OpId op, Kernel fn);
void register_gemm(DeviceType device, GemmKernel fn);

// Look up a registered kernel for a non-CPU device; throws if none is registered.
Kernel     kernel_for(DeviceType device, OpId op);
GemmKernel gemm_for(DeviceType device);

// Resolve a runtime DType to a compile-time element type and invoke
// f.operator()<scalar_t>(). fp32 is checked first as the common, predicted case;
// this is how a kernel monomorphizes its loop with no virtual call and no boxing.
template <class F>
decltype(auto) with_dtype(DType dt, F&& f) {
    switch (dt) {
        case DType::Float32: return f.template operator()<float>();
        default:             break;
    }
    CPPT_CHECK(false, "dispatch: only float32 is supported on this path");
    return f.template operator()<float>();  // unreachable; preserves the return type
}

// Run a TensorIterator kernel: a direct, inlinable CPU call on the fast path; a
// table lookup only for other devices. `CpuKernel` is a compile-time function
// pointer, so the CPU branch is one predicted comparison and a direct call.
template <OpId Op, Kernel CpuKernel>
inline void dispatch_kernel(TensorIterator& it) {
    if (it.device().is_cpu()) {
        CpuKernel(it);
        return;
    }
    kernel_for(it.device().type, Op)(it);
}

}  // namespace cppt::dispatch

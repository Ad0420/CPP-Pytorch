#pragma once
// NEON fast paths for the contiguous fp32 elementwise loops. Each helper returns
// true when it handled the iteration and false when the operand layout is one a
// single vector pass cannot express (strided output, strided input), so the caller
// falls back to the generic strided loop in Loops.h.
#include <arm_neon.h>
#include <cstdint>

#include "cppt/core/TensorIterator.h"

namespace cppt::cpu::vec {

inline constexpr int64_t kF32Stride = static_cast<int64_t>(sizeof(float));

// Binary elementwise. Vectorizes when the output is contiguous and each input is
// either contiguous or a broadcast scalar (stride 0). `vop` applies the op to a
// 4-lane vector; `sop` is the scalar form used for the < 4 tail.
template <class VecOp, class ScalarOp>
bool binary(TensorIterator& it, VecOp vop, ScalarOp sop) {
    const OperandInfo& o = it.operand(0);
    const OperandInfo& A = it.operand(1);
    const OperandInfo& B = it.operand(2);
    if (o.stride_bytes != kF32Stride) return false;
    const bool a_contig = A.stride_bytes == kF32Stride, a_bcast = A.stride_bytes == 0;
    const bool b_contig = B.stride_bytes == kF32Stride, b_bcast = B.stride_bytes == 0;
    if (!(a_contig || a_bcast) || !(b_contig || b_bcast)) return false;

    const int64_t n = it.numel();
    float* out      = static_cast<float*>(o.data);
    const float* a  = static_cast<const float*>(A.data);
    const float* b  = static_cast<const float*>(B.data);

    float32x4_t va = vdupq_n_f32(a_bcast ? a[0] : 0.0f);
    float32x4_t vb = vdupq_n_f32(b_bcast ? b[0] : 0.0f);
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        if (a_contig) va = vld1q_f32(a + i);
        if (b_contig) vb = vld1q_f32(b + i);
        vst1q_f32(out + i, vop(va, vb));
    }
    for (; i < n; ++i)
        out[i] = sop(a_contig ? a[i] : a[0], b_contig ? b[i] : b[0]);
    return true;
}

// Unary elementwise on a contiguous fp32 input and output. Broadcast/strided
// layouts (rare for a unary op) return false for the generic path.
template <class VecOp, class ScalarOp>
bool unary(TensorIterator& it, VecOp vop, ScalarOp sop) {
    const OperandInfo& o = it.operand(0);
    const OperandInfo& A = it.operand(1);
    if (o.stride_bytes != kF32Stride || A.stride_bytes != kF32Stride) return false;

    const int64_t n = it.numel();
    float* out      = static_cast<float*>(o.data);
    const float* a  = static_cast<const float*>(A.data);
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(out + i, vop(vld1q_f32(a + i)));
    for (; i < n; ++i) out[i] = sop(a[i]);
    return true;
}

}  // namespace cppt::cpu::vec

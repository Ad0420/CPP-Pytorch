#include "cppt/backend/Kernel.h"

#include <arm_neon.h>

#include <algorithm>
#include <cstdint>
#include <limits>

#include "cppt/core/Loops.h"
#include "cppt/dispatch/Dispatch.h"

namespace cppt::cpu {
namespace {

// fp32 accumulation matches PyTorch's CPU reductions (also fp32-vectorized), which
// is the parity target; the strided fallback below accumulates in double instead.
float neon_sum(const float* a, int64_t n) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) acc = vaddq_f32(acc, vld1q_f32(a + i));
    float s = vaddvq_f32(acc);
    for (; i < n; ++i) s += a[i];
    return s;
}

float neon_max(const float* a, int64_t n) {
    if (n <= 0) return -std::numeric_limits<float>::infinity();
    float32x4_t acc = vdupq_n_f32(-std::numeric_limits<float>::infinity());
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) acc = vmaxq_f32(acc, vld1q_f32(a + i));
    float m = vmaxvq_f32(acc);
    for (; i < n; ++i) m = std::max(m, a[i]);
    return m;
}

bool is_contig_f32(const OperandInfo& in) {
    return in.dtype == DType::Float32 &&
           in.stride_bytes == static_cast<int64_t>(sizeof(float));
}

}  // namespace

void sum_kernel(TensorIterator& it) {
    const OperandInfo& in = it.operand(1);
    if (is_contig_f32(in)) {
        *static_cast<float*>(it.operand(0).data) =
            neon_sum(static_cast<const float*>(in.data), it.numel());
        return;
    }
    dispatch::with_dtype(in.dtype, [&]<class scalar_t>() {
        reduce_kernel<scalar_t>(
            it, 0.0,
            [](double acc, scalar_t x) { return acc + static_cast<double>(x); },
            [](double acc, int64_t) { return static_cast<scalar_t>(acc); });
    });
}

void mean_kernel(TensorIterator& it) {
    const OperandInfo& in = it.operand(1);
    if (is_contig_f32(in)) {
        const int64_t n = it.numel();
        const float s = neon_sum(static_cast<const float*>(in.data), n);
        *static_cast<float*>(it.operand(0).data) = s / static_cast<float>(n);
        return;
    }
    dispatch::with_dtype(in.dtype, [&]<class scalar_t>() {
        reduce_kernel<scalar_t>(
            it, 0.0,
            [](double acc, scalar_t x) { return acc + static_cast<double>(x); },
            [](double acc, int64_t n) {
                return static_cast<scalar_t>(acc / static_cast<double>(n));
            });
    });
}

void max_kernel(TensorIterator& it) {
    const OperandInfo& in = it.operand(1);
    if (is_contig_f32(in)) {
        *static_cast<float*>(it.operand(0).data) =
            neon_max(static_cast<const float*>(in.data), it.numel());
        return;
    }
    dispatch::with_dtype(in.dtype, [&]<class scalar_t>() {
        reduce_kernel<scalar_t>(
            it, -std::numeric_limits<scalar_t>::infinity(),
            [](scalar_t acc, scalar_t x) { return std::max(acc, x); },
            [](scalar_t acc, int64_t) { return acc; });
    });
}

}  // namespace cppt::cpu

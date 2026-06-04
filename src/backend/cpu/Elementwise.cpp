#include "cppt/backend/Kernel.h"

#include <cmath>
#include <type_traits>

#include "cppt/core/Loops.h"
#include "cppt/dispatch/Dispatch.h"
#include "Vec.h"

namespace cppt::cpu {

void add_kernel(TensorIterator& it) {
    dispatch::with_dtype(it.operand(0).dtype, [&]<class scalar_t>() {
        if constexpr (std::is_same_v<scalar_t, float>) {
            if (vec::binary(it,
                    [](float32x4_t a, float32x4_t b) { return vaddq_f32(a, b); },
                    [](float a, float b) { return a + b; }))
                return;
        }
        cpu_kernel(it, [](scalar_t a, scalar_t b) { return a + b; });
    });
}

void sub_kernel(TensorIterator& it) {
    dispatch::with_dtype(it.operand(0).dtype, [&]<class scalar_t>() {
        if constexpr (std::is_same_v<scalar_t, float>) {
            if (vec::binary(it,
                    [](float32x4_t a, float32x4_t b) { return vsubq_f32(a, b); },
                    [](float a, float b) { return a - b; }))
                return;
        }
        cpu_kernel(it, [](scalar_t a, scalar_t b) { return a - b; });
    });
}

void mul_kernel(TensorIterator& it) {
    dispatch::with_dtype(it.operand(0).dtype, [&]<class scalar_t>() {
        if constexpr (std::is_same_v<scalar_t, float>) {
            if (vec::binary(it,
                    [](float32x4_t a, float32x4_t b) { return vmulq_f32(a, b); },
                    [](float a, float b) { return a * b; }))
                return;
        }
        cpu_kernel(it, [](scalar_t a, scalar_t b) { return a * b; });
    });
}

void div_kernel(TensorIterator& it) {
    dispatch::with_dtype(it.operand(0).dtype, [&]<class scalar_t>() {
        if constexpr (std::is_same_v<scalar_t, float>) {
            if (vec::binary(it,
                    [](float32x4_t a, float32x4_t b) { return vdivq_f32(a, b); },
                    [](float a, float b) { return a / b; }))
                return;
        }
        cpu_kernel(it, [](scalar_t a, scalar_t b) { return a / b; });
    });
}

void relu_kernel(TensorIterator& it) {
    dispatch::with_dtype(it.operand(0).dtype, [&]<class scalar_t>() {
        if constexpr (std::is_same_v<scalar_t, float>) {
            const float32x4_t zero = vdupq_n_f32(0.0f);
            if (vec::unary(it,
                    [zero](float32x4_t x) { return vmaxq_f32(x, zero); },
                    [](float x) { return x > 0.0f ? x : 0.0f; }))
                return;
        }
        cpu_kernel(it, [](scalar_t x) { return x > scalar_t(0) ? x : scalar_t(0); });
    });
}

void neg_kernel(TensorIterator& it) {
    dispatch::with_dtype(it.operand(0).dtype, [&]<class scalar_t>() {
        if constexpr (std::is_same_v<scalar_t, float>) {
            if (vec::unary(it,
                    [](float32x4_t x) { return vnegq_f32(x); },
                    [](float x) { return -x; }))
                return;
        }
        cpu_kernel(it, [](scalar_t x) { return -x; });
    });
}

// exp/log have no exact NEON equivalent; keep the scalar libm form so parity holds.
// A vectorized vvexpf/vvlogf path can replace these later if a benchmark justifies it.
void exp_kernel(TensorIterator& it) {
    dispatch::with_dtype(it.operand(0).dtype, [&]<class scalar_t>() {
        cpu_kernel(it, [](scalar_t x) { return static_cast<scalar_t>(std::exp(x)); });
    });
}

void log_kernel(TensorIterator& it) {
    dispatch::with_dtype(it.operand(0).dtype, [&]<class scalar_t>() {
        cpu_kernel(it, [](scalar_t x) { return static_cast<scalar_t>(std::log(x)); });
    });
}

}  // namespace cppt::cpu

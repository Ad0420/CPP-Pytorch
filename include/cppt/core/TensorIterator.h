#pragma once
#include <cstddef>
#include <cstdint>
#include <array>
#include "DType.h"
#include "Device.h"

namespace cppt {

class Tensor;  // forward

// Maximum number of operands a single kernel handles (inputs + outputs).
inline constexpr int kMaxTensorIteratorOperands = 8;

struct OperandInfo {
    void*         data{nullptr};
    DType         dtype{DType::Float32};
    int64_t       stride_bytes{0};  // 0 = broadcasted scalar
    bool          is_output{false};
};

// Abstracts stride and broadcasting so a kernel can be written as a single flat
// loop over numel() elements. Built by the ops layer and passed to kernels.
class TensorIterator {
public:
    TensorIterator() = default;

    int64_t numel()      const { return numel_; }
    int     noperands()  const { return noperands_; }
    Device  device()     const { return device_; }

    OperandInfo&       operand(int i)       { return operands_[i]; }
    const OperandInfo& operand(int i) const { return operands_[i]; }

    // Operand 0 is the output; inputs follow.
    void* output_ptr() const { return operands_[0].data; }
    void* input_ptr(int i)  const { return operands_[1 + i].data; }

private:
    int64_t     numel_{0};
    int         noperands_{0};
    Device      device_{Device::cpu()};
    std::array<OperandInfo, kMaxTensorIteratorOperands> operands_{};

    friend class TensorIteratorBuilder;
};

} // namespace cppt

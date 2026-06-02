#pragma once
#include <cstdint>
#include <memory>
#include <vector>
#include "Storage.h"
#include "DType.h"
#include "Device.h"

namespace cppt {

struct AutogradMeta;  // defined in autograd/Node.h

// A strided view over a shared Storage. All data lives in the Storage, so a
// Tensor is cheap to copy: a shared_ptr plus shape/stride metadata.
class Tensor {
public:
    Tensor() = default;

    // Accessors
    DType                       dtype()         const { return dtype_; }
    Device                      device()        const;
    const std::vector<int64_t>& sizes()         const { return sizes_; }
    const std::vector<int64_t>& strides()       const { return strides_; }
    int64_t                     offset()        const { return offset_; }
    int                         ndim()          const { return static_cast<int>(sizes_.size()); }
    int64_t                     numel()         const;
    bool                        is_contiguous() const;

    // Pointer to the first element.
    template<typename T = void>
    T* data_ptr() const { return static_cast<T*>(storage_ ? storage_->data() : nullptr); }

    // Views and reshapes (zero-copy)
    Tensor view(std::vector<int64_t> new_sizes)          const;
    Tensor permute(std::vector<int64_t> dims)            const;
    Tensor expand(std::vector<int64_t> new_sizes)        const;  // stride-0 broadcast
    Tensor slice(int dim, int64_t start, int64_t end,
                 int64_t step = 1)                       const;
    Tensor contiguous()                                  const;

    // Autograd
    bool                            requires_grad()  const { return requires_grad_; }
    const std::shared_ptr<AutogradMeta>& autograd()  const { return autograd_; }

    // Factory helpers
    static Tensor empty(std::vector<int64_t> sizes, DType dtype = DType::Float32,
                        Device device = Device::cpu());
    static Tensor zeros(std::vector<int64_t> sizes, DType dtype = DType::Float32,
                        Device device = Device::cpu());
    static Tensor ones (std::vector<int64_t> sizes, DType dtype = DType::Float32,
                        Device device = Device::cpu());
    static Tensor from_blob(void* data, std::vector<int64_t> sizes,
                            DType dtype = DType::Float32,
                            Device device = Device::cpu());

private:
    std::shared_ptr<Storage>       storage_;
    int64_t                        offset_       {0};
    std::vector<int64_t>           sizes_;
    std::vector<int64_t>           strides_;
    DType                          dtype_        {DType::Float32};
    bool                           requires_grad_{false};
    std::shared_ptr<AutogradMeta>  autograd_;
};

} // namespace cppt

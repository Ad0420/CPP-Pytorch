#pragma once
#include <cstdint>
#include <memory>
#include <vector>
#include "DimVector.h"
#include "Storage.h"
#include "DType.h"
#include "Device.h"

namespace cppt {

struct AutogradMeta;            // defined in autograd/Node.h
class TensorIteratorBuilder;    // builds iterators; uses the fast-path factory below

// A strided view over a shared Storage. All data lives in the Storage, so a
// Tensor is cheap to copy: a shared_ptr plus shape/stride metadata.
class Tensor {
public:
    Tensor() = default;

    // Accessors
    DType                       dtype()         const { return dtype_; }
    Device                      device()        const;
    const DimVector&            sizes()         const { return sizes_; }
    const DimVector&            strides()       const { return strides_; }
    int64_t                     offset()        const { return offset_; }
    int                         ndim()          const { return static_cast<int>(sizes_.size()); }
    int64_t                     numel()         const;
    bool                        is_contiguous() const;
    bool                        defined()       const { return static_cast<bool>(storage_); }

    // Pointer to the first element.
    template<typename T = void>
    T* data_ptr() const { return static_cast<T*>(storage_ ? storage_->data() : nullptr); }

    // Pointer to the first *logical* element, accounting for the view offset.
    // data_ptr() returns the raw Storage base and ignores offset(); views with a
    // non-zero offset (slice/select) must use this to address their first element.
    template<typename T = void>
    T* offset_ptr() const {
        if (!storage_) return nullptr;
        auto* base = static_cast<char*>(storage_->data());
        return reinterpret_cast<T*>(base + offset_ * static_cast<int64_t>(itemsize(dtype_)));
    }

    // Views and reshapes (zero-copy)
    Tensor view(std::vector<int64_t> new_sizes)          const;
    Tensor permute(std::vector<int64_t> dims)            const;
    Tensor expand(std::vector<int64_t> new_sizes)        const;  // stride-0 broadcast
    Tensor slice(int dim, int64_t start, int64_t end,
                 int64_t step = 1)                       const;
    Tensor contiguous()                                  const;

    // Additional shape ops and views (zero-copy unless noted otherwise).
    Tensor reshape(std::vector<int64_t> new_sizes)        const;  // view if viewable, else copy
    Tensor transpose(int dim0, int dim1)                  const;  // swap two dims
    Tensor t()                                            const;  // 2-D transpose
    Tensor narrow(int dim, int64_t start, int64_t length) const;  // slice [start, start+length)
    Tensor select(int dim, int64_t index)                 const;  // index out one dim
    Tensor squeeze()                                      const;  // drop all size-1 dims
    Tensor squeeze(int dim)                               const;  // drop one size-1 dim
    Tensor unsqueeze(int dim)                             const;  // insert a size-1 dim
    Tensor flatten(int start_dim = 0, int end_dim = -1)   const;  // view if viewable, else copy
    Tensor as_strided(std::vector<int64_t> sizes,
                      std::vector<int64_t> strides,
                      int64_t storage_offset)             const;  // raw strided view
    Tensor clone()                                        const;  // deep, contiguous copy

    // Autograd
    bool                            requires_grad()  const { return requires_grad_; }
    const std::shared_ptr<AutogradMeta>& autograd()  const { return autograd_; }

    // Mark this tensor as a differentiable leaf (or clear it). Allocates the
    // tensor's AutogradMeta the first time it is enabled. Returns *this so it can
    // be chained onto a factory call.
    Tensor& set_requires_grad(bool requires_grad = true);
    // The accumulated gradient. Undefined until backward() runs, and undefined for
    // tensors that do not require grad.
    Tensor  grad() const;
    // Drop any accumulated gradient (the next backward() starts from zero).
    void    zero_grad();
    // A zero-copy view sharing this tensor's storage but cut out of the autograd
    // graph: requires_grad == false and no grad_fn.
    Tensor  detach() const;
    // A leaf requires grad but was not produced by a recorded op.
    bool    is_leaf() const;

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
    // Builds a zero-copy view sharing `storage`. Autograd metadata is not
    // propagated here; the autograd layer attaches view nodes at the op level.
    static Tensor make_view_(std::shared_ptr<Storage> storage, int64_t offset,
                             DimVector sizes, DimVector strides, DType dtype);

    // Allocation fast path: build a contiguous tensor straight from a DimVector
    // shape, with no std::vector temporary. Used by the elementwise iterator
    // fast path (a friend) to keep small-op output allocation off the heap.
    static Tensor empty_dims_(const DimVector& sizes, DType dtype = DType::Float32,
                              Device device = Device::cpu());

    std::shared_ptr<Storage>       storage_;
    int64_t                        offset_       {0};
    // sizes_/strides_ use an inline small-vector (DimVector) so a Tensor/view does
    // not heap-allocate two std::vectors per op. The public sizes()/strides() now
    // return const DimVector& (drop-in for the old std::vector& at call sites).
    DimVector                      sizes_;
    DimVector                      strides_;
    DType                          dtype_        {DType::Float32};
    bool                           requires_grad_{false};
    std::shared_ptr<AutogradMeta>  autograd_;

    friend class TensorIteratorBuilder;
};

} // namespace cppt

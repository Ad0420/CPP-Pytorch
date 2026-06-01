#pragma once
#include <cstddef>
#include "Device.h"
#include "Allocator.h"

namespace cppt {

// Reference-counted raw memory buffer. A Tensor holds a shared_ptr<Storage> and
// views into it. Allocations are 64-byte aligned for NEON.
class Storage {
public:
    Storage() = default;
    // Allocates nbytes through alloc, or get_default_allocator(device) if null.
    explicit Storage(size_t nbytes, Device device = Device::cpu(),
                     Allocator* alloc = nullptr);
    ~Storage();

    // Non-copyable; ownership is shared via shared_ptr<Storage>.
    Storage(const Storage&)            = delete;
    Storage& operator=(const Storage&) = delete;
    Storage(Storage&&)                 = default;
    Storage& operator=(Storage&&)      = default;

    void*  data()   const { return data_; }
    size_t nbytes() const { return nbytes_; }
    Device device() const { return device_; }

    // Wraps external memory this Storage does not own (no deallocation).
    static Storage from_data(void* data, size_t nbytes, Device device);

private:
    void*      data_  {nullptr};
    size_t     nbytes_{0};
    Device     device_{Device::cpu()};
    Allocator* alloc_ {nullptr};
    bool       owned_ {false};
};

} // namespace cppt

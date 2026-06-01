#pragma once
// FROZEN — interface owned by Orchestrator. Do not modify; file a change request.
#include <cstddef>
#include "Device.h"
#include "Allocator.h"

namespace cppt {

// Refcounted raw memory buffer. Tensor holds std::shared_ptr<Storage>.
// Alignment: 64 bytes (NEON-safe). Implemented by Tensor Core agent (Phase 1).
class Storage {
public:
    Storage() = default;
    // Allocates nbytes via alloc (or get_default_allocator(device) if nullptr).
    explicit Storage(size_t nbytes, Device device = Device::cpu(),
                     Allocator* alloc = nullptr);
    ~Storage();

    // Non-copyable; ownership is managed via shared_ptr<Storage>.
    Storage(const Storage&)            = delete;
    Storage& operator=(const Storage&) = delete;
    Storage(Storage&&)                 = default;
    Storage& operator=(Storage&&)      = default;

    void*  data()   const { return data_; }
    size_t nbytes() const { return nbytes_; }
    Device device() const { return device_; }

    // Build a Storage that views external (non-owned) memory. No dealloc.
    static Storage from_data(void* data, size_t nbytes, Device device);

private:
    void*      data_  {nullptr};
    size_t     nbytes_{0};
    Device     device_{Device::cpu()};
    Allocator* alloc_ {nullptr};
    bool       owned_ {false};
};

} // namespace cppt

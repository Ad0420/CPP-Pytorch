#pragma once
// FROZEN — interface owned by Orchestrator. Do not modify; file a change request.
#include <cstddef>
#include "Device.h"

namespace cppt {

struct Allocator {
    virtual ~Allocator() = default;
    // Returns 64-byte-aligned memory. Throws std::bad_alloc on failure.
    virtual void* allocate(size_t nbytes)              = 0;
    virtual void  deallocate(void* ptr, size_t nbytes) = 0;
};

// Returns the process-global default allocator for the given device.
// Implemented by Tensor Core agent (Phase 1).
Allocator* get_default_allocator(Device device);

} // namespace cppt

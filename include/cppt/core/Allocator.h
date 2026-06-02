#pragma once
#include <cstddef>
#include "Device.h"

namespace cppt {

struct Allocator {
    virtual ~Allocator() = default;
    // Returns 64-byte-aligned memory; throws std::bad_alloc on failure.
    virtual void* allocate(size_t nbytes)              = 0;
    virtual void  deallocate(void* ptr, size_t nbytes) = 0;
};

// Process-global default allocator for the given device.
Allocator* get_default_allocator(Device device);

} // namespace cppt

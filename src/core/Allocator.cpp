#include "cppt/core/Allocator.h"

#include <cstdlib>
#include <new>

namespace cppt {

namespace {

// 64-byte alignment: one ARM64 cache line and the natural alignment for NEON
// loads/stores. Aligning every Storage buffer lets the CPU kernels assume
// aligned vector access on the contiguous fast path.
constexpr size_t kAlignment = 64;

// Round a request up to a multiple of kAlignment. posix_memalign tolerates any
// size, but padding keeps neighbouring allocations off a shared cache line
// (false-sharing hygiene for the future threaded path).
constexpr size_t round_up(size_t n) noexcept {
    return (n + kAlignment - 1) & ~(kAlignment - 1);
}

struct CPUAllocator final : Allocator {
    void* allocate(size_t nbytes) override {
        if (nbytes == 0) {
            return nullptr;  // a zero-element Storage owns no buffer
        }
        void* ptr = nullptr;
        // posix_memalign requires alignment to be a power of two and a multiple
        // of sizeof(void*); 64 satisfies both.
        if (::posix_memalign(&ptr, kAlignment, round_up(nbytes)) != 0) {
            throw std::bad_alloc();
        }
        return ptr;
    }

    void deallocate(void* ptr, size_t /*nbytes*/) override {
        std::free(ptr);  // free(nullptr) is a no-op
    }
};

}  // namespace

Allocator* get_default_allocator(Device device) {
    // CPU-only for now; a Metal backend would register its own allocator here.
    // Process-global singleton, so there is no per-allocation cost beyond the
    // virtual call, which is off the hot path.
    static CPUAllocator cpu_instance;
    switch (device.type) {
        case DeviceType::CPU:
            return &cpu_instance;
        case DeviceType::Metal:
            // No Metal allocator yet; return null rather than silently hand back
            // CPU memory the GPU cannot address.
            return nullptr;
    }
    return &cpu_instance;
}

}  // namespace cppt

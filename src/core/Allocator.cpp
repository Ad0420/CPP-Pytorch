#include "cppt/core/Allocator.h"

#include <cstdlib>
#include <new>
#include <unordered_map>
#include <vector>

namespace cppt {

namespace {

// 64-byte alignment: one ARM64 cache line and the natural alignment for NEON
// loads/stores. Aligning every Storage buffer lets the CPU kernels assume
// aligned vector access on the contiguous fast path.
constexpr size_t kAlignment = 64;

// Round a request up to a multiple of kAlignment. This is also the cache bucket
// key, so two requests that round to the same size share a free list.
constexpr size_t round_up(size_t n) noexcept {
    return (n + kAlignment - 1) & ~(kAlignment - 1);
}

void* aligned_alloc_or_throw(size_t rounded) {
    void* ptr = nullptr;
    // posix_memalign requires alignment to be a power of two and a multiple of
    // sizeof(void*); 64 satisfies both.
    if (::posix_memalign(&ptr, kAlignment, rounded) != 0) {
        throw std::bad_alloc();
    }
    return ptr;
}

// Per-thread caching free list, bucketed by rounded byte size. A small elementwise
// op allocates and frees an output of the same size on every call; recycling the
// freed block removes the malloc/free round-trip (~0.5 us measured) from the hot
// path. Thread-local => no locking on the latency-critical path. Cached blocks are
// returned to the OS when the thread exits, or sooner once the cap is exceeded.
class FreeListCache {
public:
    void* take(size_t rounded) {
        auto it = buckets_.find(rounded);
        if (it != buckets_.end() && !it->second.empty()) {
            void* p = it->second.back();
            it->second.pop_back();
            cached_bytes_ -= rounded;
            return p;
        }
        return nullptr;
    }

    // Caches `ptr` and returns true, or returns false if the caller must free it
    // (cache full, or the bookkeeping allocation failed). Never throws: it runs on
    // the deallocation path, including during Storage destruction.
    bool give(void* ptr, size_t rounded) noexcept {
        if (cached_bytes_ + rounded > kMaxCachedBytes) return false;
        try {
            buckets_[rounded].push_back(ptr);
        } catch (...) {
            return false;
        }
        cached_bytes_ += rounded;
        return true;
    }

    ~FreeListCache() {
        for (auto& [size, blocks] : buckets_) {
            for (void* p : blocks) std::free(p);
        }
    }

private:
    // Bound retained memory so a workload with wildly varying sizes cannot grow the
    // cache without limit; excess deallocations fall back to the OS.
    static constexpr size_t kMaxCachedBytes = 256u * 1024u * 1024u;  // 256 MiB
    std::unordered_map<size_t, std::vector<void*>> buckets_;
    size_t cached_bytes_{0};
};

thread_local FreeListCache g_cache;

struct CPUAllocator final : Allocator {
    void* allocate(size_t nbytes) override {
        if (nbytes == 0) {
            return nullptr;  // a zero-element Storage owns no buffer
        }
        const size_t rounded = round_up(nbytes);
        if (void* recycled = g_cache.take(rounded)) {
            return recycled;
        }
        return aligned_alloc_or_throw(rounded);
    }

    void deallocate(void* ptr, size_t nbytes) override {
        if (ptr == nullptr) return;
        if (!g_cache.give(ptr, round_up(nbytes))) {
            std::free(ptr);
        }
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
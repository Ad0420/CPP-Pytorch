#include "cppt/core/Storage.h"

namespace cppt {

Storage::Storage(size_t nbytes, Device device, Allocator* alloc)
    : nbytes_(nbytes),
      device_(device),
      alloc_(alloc ? alloc : get_default_allocator(device)) {
    // alloc_ may legitimately be null only for an unsupported device; in that
    // case there is nothing to allocate against.
    if (nbytes_ > 0 && alloc_ != nullptr) {
        data_ = alloc_->allocate(nbytes_);  // throws std::bad_alloc on failure
        owned_ = true;
    }
}

Storage::~Storage() {
    if (owned_ && data_ != nullptr && alloc_ != nullptr) {
        alloc_->deallocate(data_, nbytes_);
    }
}

Storage Storage::from_data(void* data, size_t nbytes, Device device) {
    // Non-owning view over caller-managed memory: no allocator, no free in the
    // destructor. The caller guarantees the buffer outlives this Storage.
    Storage s;
    s.data_   = data;
    s.nbytes_ = nbytes;
    s.device_ = device;
    s.alloc_  = nullptr;
    s.owned_  = false;
    return s;
}

}  // namespace cppt

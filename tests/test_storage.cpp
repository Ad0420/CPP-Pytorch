#include <gtest/gtest.h>

#include <cstdint>

#include "cppt/core/Allocator.h"
#include "cppt/core/Storage.h"

using namespace cppt;

namespace {
bool is_aligned(const void* p, std::uintptr_t a) {
    return (reinterpret_cast<std::uintptr_t>(p) % a) == 0;
}
}  // namespace

TEST(Storage, AllocatesAligned64) {
    Storage s(256);
    ASSERT_NE(s.data(), nullptr);
    EXPECT_TRUE(is_aligned(s.data(), 64));
    EXPECT_EQ(s.nbytes(), 256u);
    EXPECT_TRUE(s.device().is_cpu());
}

TEST(Storage, ZeroBytesOwnsNoBuffer) {
    Storage s(0);
    EXPECT_EQ(s.data(), nullptr);
    EXPECT_EQ(s.nbytes(), 0u);
}

TEST(Storage, FromDataIsNonOwning) {
    alignas(64) std::int32_t buf[4] = {1, 2, 3, 4};
    {
        Storage s = Storage::from_data(buf, sizeof(buf), Device::cpu());
        EXPECT_EQ(s.data(), buf);
        EXPECT_EQ(s.nbytes(), sizeof(buf));
        // Leaving this scope destroys `s`; it must NOT free `buf`.
    }
    // buf is still valid and untouched.
    EXPECT_EQ(buf[0], 1);
    EXPECT_EQ(buf[3], 4);
}

TEST(Storage, DefaultAllocatorReturnsAligned) {
    Allocator* a = get_default_allocator(Device::cpu());
    ASSERT_NE(a, nullptr);
    void* p = a->allocate(100);
    ASSERT_NE(p, nullptr);
    EXPECT_TRUE(is_aligned(p, 64));
    a->deallocate(p, 100);  // must not crash
}

TEST(Storage, SharedOwnershipViaSharedPtr) {
    auto s = std::make_shared<Storage>(128);
    EXPECT_EQ(s.use_count(), 1);
    {
        auto s2 = s;  // shared
        EXPECT_EQ(s.use_count(), 2);
        EXPECT_EQ(s2->data(), s->data());
    }
    EXPECT_EQ(s.use_count(), 1);
}

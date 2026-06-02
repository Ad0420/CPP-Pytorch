#include <gtest/gtest.h>

#include <vector>

#include "cppt/core/Broadcast.h"
#include "cppt/core/Tensor.h"

using namespace cppt;

using Shape = std::vector<int64_t>;

TEST(Broadcast, Shapes) {
    EXPECT_EQ(broadcast_shapes({3, 1}, {1, 4}), (Shape{3, 4}));
    EXPECT_EQ(broadcast_shapes({5}, {3, 5}), (Shape{3, 5}));
    EXPECT_EQ(broadcast_shapes({}, {2, 3}), (Shape{2, 3}));
    EXPECT_EQ(broadcast_shapes({1}, {2, 3, 4}), (Shape{2, 3, 4}));
    EXPECT_EQ(broadcast_shapes({2, 1, 4}, {3, 4}), (Shape{2, 3, 4}));
}

TEST(Broadcast, ShapesIncompatibleThrows) {
    EXPECT_THROW(broadcast_shapes({3}, {4}), std::runtime_error);
    EXPECT_THROW(broadcast_shapes({2, 3}, {2, 4}), std::runtime_error);
}

TEST(Broadcast, CanBroadcastTo) {
    EXPECT_TRUE(can_broadcast_to({1}, {3}));
    EXPECT_TRUE(can_broadcast_to({3}, {3}));
    EXPECT_TRUE(can_broadcast_to({3, 1}, {3, 4}));
    EXPECT_TRUE(can_broadcast_to({4}, {3, 4}));
    EXPECT_TRUE(can_broadcast_to({}, {2, 3}));

    EXPECT_FALSE(can_broadcast_to({2}, {3}));
    EXPECT_FALSE(can_broadcast_to({3}, {4}));
    EXPECT_FALSE(can_broadcast_to({2, 3}, {3}));  // cannot add a dim by shrinking rank
}

TEST(Broadcast, BroadcastToIsStrideZeroView) {
    Tensor t = Tensor::empty({3, 1});
    float* p = t.data_ptr<float>();
    p[0] = 10; p[1] = 20; p[2] = 30;

    Tensor b = broadcast_to(t, {3, 4});
    EXPECT_EQ(b.sizes(), (Shape{3, 4}));
    EXPECT_EQ(b.strides(), (Shape{1, 0}));
    EXPECT_EQ(b.data_ptr<float>(), t.data_ptr<float>());  // shares storage

    const float* base = b.offset_ptr<float>();
    for (int64_t i = 0; i < 3; ++i)
        for (int64_t j = 0; j < 4; ++j)
            EXPECT_FLOAT_EQ(base[i * b.strides()[0] + j * b.strides()[1]], p[i]);
}

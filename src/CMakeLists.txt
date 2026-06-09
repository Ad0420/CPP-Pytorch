# Core implementation library. Public headers live in include/cppt/ and are
# exposed through the cppt_core INTERFACE target defined in the root CMakeLists.
add_library(cppt_impl
    core/Allocator.cpp
    core/Storage.cpp
    core/Tensor.cpp
    core/TensorIterator.cpp
    dispatch/Dispatch.cpp
    dispatch/Elementwise.cpp
    dispatch/Reduction.cpp
    dispatch/Matmul.cpp
    dispatch/Linear.cpp
    dispatch/Softmax.cpp
    autograd/Engine.cpp
    autograd/Functions.cpp
    backend/cpu/Elementwise.cpp
    backend/cpu/Reduction.cpp
    backend/cpu/Gemm.cpp
)
target_link_libraries(cppt_impl PUBLIC cppt_core ${ACCELERATE_FRAMEWORK})

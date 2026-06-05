enable_testing()

# GoogleTest is located by the root CMakeLists (find_package(GTest)), which also
# provides gtest_discover_tests().
include(GoogleTest)

# One executable per suite: granular ctest targets and isolated link failures.
foreach(suite
    test_dtype
    test_storage
    test_tensor
    test_views
    test_broadcasting
    test_iterator)
    add_executable(${suite} ${suite}.cpp)
    target_link_libraries(${suite} PRIVATE GTest::gtest_main cppt_impl)
    gtest_discover_tests(${suite})
endforeach()

# The ops suite runs against the real CPU backend kernels compiled into cppt_impl.
add_executable(test_ops test_ops.cpp)
target_link_libraries(test_ops PRIVATE GTest::gtest_main cppt_impl)
gtest_discover_tests(test_ops)

# Autograd: finite-difference gradient checks and an end-to-end MLP train step.
add_executable(test_autograd test_autograd.cpp)
target_link_libraries(test_autograd PRIVATE GTest::gtest_main cppt_impl)
gtest_discover_tests(test_autograd)

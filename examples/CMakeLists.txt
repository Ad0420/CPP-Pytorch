add_executable(mlp_train mlp_train.cpp)
target_link_libraries(mlp_train PRIVATE cppt_impl)

add_executable(mnist mnist.cpp)
target_link_libraries(mnist PRIVATE cppt_impl)

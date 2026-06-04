# pybind11 module exposing the cppt ops to the Python benchmark harness.
# Importable as `cppt`; build output lands in build/python/.
pybind11_add_module(cppt_py binding.cpp)
set_target_properties(cppt_py PROPERTIES OUTPUT_NAME cppt)
target_link_libraries(cppt_py PRIVATE cppt_impl cppt_core)
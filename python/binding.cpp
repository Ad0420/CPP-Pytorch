// Python binding for the cppt ops, used only by the benchmark/parity harness.
// The library itself stays Python-free; this module lives in a separate target
// and simply lets the head-to-head script call cppt the same way it calls torch.

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <cstring>
#include <vector>

#include <cppt/core/Tensor.h>
#include <cppt/dispatch/Op.h>

namespace py = pybind11;
using cppt::Tensor;

namespace {

// Copy a contiguous float32 numpy array into an owned cppt tensor. We copy rather
// than alias so the tensor stays valid independent of the array's lifetime.
Tensor from_numpy(py::array_t<float, py::array::c_style | py::array::forcecast> arr) {
    const py::buffer_info info = arr.request();
    std::vector<int64_t> sizes(info.shape.begin(), info.shape.end());
    Tensor t = Tensor::empty(sizes);
    std::memcpy(t.data_ptr<float>(), info.ptr,
                static_cast<size_t>(info.size) * sizeof(float));
    return t;
}

// Copy a cppt tensor out to a freshly allocated numpy array, densifying first so
// views and reductions read back correctly.
py::array_t<float> to_numpy(const Tensor& t) {
    const Tensor c = t.contiguous();
    std::vector<py::ssize_t> shape(c.sizes().begin(), c.sizes().end());
    py::array_t<float> out(shape);
    std::memcpy(out.request().ptr, c.offset_ptr<float>(),
                static_cast<size_t>(c.numel()) * sizeof(float));
    return out;
}

}  // namespace

PYBIND11_MODULE(cppt, m) {
    m.doc() = "cppt op bindings for benchmarking against PyTorch";

    py::class_<Tensor>(m, "Tensor")
        .def("numpy", &to_numpy)
        .def_property_readonly("shape",
                               [](const Tensor& t) { return t.sizes(); })
        .def("__repr__", [](const Tensor& t) {
            std::string s = "Tensor(shape=[";
            for (size_t i = 0; i < t.sizes().size(); ++i)
                s += (i ? "," : "") + std::to_string(t.sizes()[i]);
            return s + "])";
        });

    m.def("from_numpy", &from_numpy, py::arg("array"));

    m.def("add", &cppt::add, py::arg("a"), py::arg("b"));
    m.def("sub", &cppt::sub, py::arg("a"), py::arg("b"));
    m.def("mul", &cppt::mul, py::arg("a"), py::arg("b"));
    m.def("div", &cppt::div, py::arg("a"), py::arg("b"));
    m.def("relu", &cppt::relu, py::arg("x"));
    m.def("exp", &cppt::exp, py::arg("x"));
    m.def("log", &cppt::log, py::arg("x"));
    m.def("neg", &cppt::neg, py::arg("x"));

    // Reductions over the last dim by default, matching the workloads we time.
    m.def("sum",  [](const Tensor& x) { return cppt::sum(x); },  py::arg("x"));
    m.def("mean", [](const Tensor& x) { return cppt::mean(x); }, py::arg("x"));
    m.def("max",  [](const Tensor& x) { return cppt::max(x); },  py::arg("x"));

    m.def("matmul", &cppt::matmul, py::arg("a"), py::arg("b"));
}

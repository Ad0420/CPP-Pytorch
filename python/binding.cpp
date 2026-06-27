// Thin Python binding for cppt: tensors, ops, and reverse-mode autograd, so the
// engine can be used and trained from Python. The library itself stays
// Python-free; this is a separate target that forwards to the C++ ops.

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <cstring>
#include <optional>
#include <string>
#include <vector>

#include <cppt/autograd/Node.h>
#include <cppt/core/Tensor.h>
#include <cppt/dispatch/Op.h>

namespace py = pybind11;
using cppt::Tensor;

namespace {

// Copy a numpy array into an owned cppt tensor: integer arrays become Int64,
// everything else Float32. We copy rather than alias so the tensor stays valid
// independent of the array's lifetime.
Tensor from_numpy(py::array arr) {
    const py::buffer_info info = arr.request();
    std::vector<int64_t> sizes(info.shape.begin(), info.shape.end());
    const char kind = arr.dtype().kind();
    if (kind == 'i' || kind == 'u') {
        auto a = py::array_t<int64_t, py::array::c_style | py::array::forcecast>(arr);
        Tensor t = Tensor::empty(sizes, cppt::DType::Int64);
        std::memcpy(t.data_ptr<int64_t>(), a.request().ptr,
                    static_cast<size_t>(t.numel()) * sizeof(int64_t));
        return t;
    }
    auto a = py::array_t<float, py::array::c_style | py::array::forcecast>(arr);
    Tensor t = Tensor::empty(sizes, cppt::DType::Float32);
    std::memcpy(t.data_ptr<float>(), a.request().ptr,
                static_cast<size_t>(t.numel()) * sizeof(float));
    return t;
}

// Copy a cppt tensor out to a numpy array, densifying views/reductions first.
py::array to_numpy(const Tensor& t) {
    const Tensor c = t.contiguous();
    std::vector<py::ssize_t> shape(c.sizes().begin(), c.sizes().end());
    if (c.dtype() == cppt::DType::Int64) {
        py::array_t<int64_t> out(shape);
        std::memcpy(out.request().ptr, c.offset_ptr<int64_t>(),
                    static_cast<size_t>(c.numel()) * sizeof(int64_t));
        return out;
    }
    py::array_t<float> out(shape);
    std::memcpy(out.request().ptr, c.offset_ptr<float>(),
                static_cast<size_t>(c.numel()) * sizeof(float));
    return out;
}

// Context manager mirroring torch.no_grad(): disables autograd within the block.
struct NoGradCtx {
    std::optional<cppt::NoGradGuard> guard;
};

}  // namespace

PYBIND11_MODULE(cppt, m) {
    m.doc() = "cppt: a from-scratch C++ tensor + autograd engine, usable from Python";

    py::class_<Tensor>(m, "Tensor")
        .def("numpy", &to_numpy)
        .def("item", [](const Tensor& t) { return t.contiguous().offset_ptr<float>()[0]; })
        .def_property_readonly("shape", [](const Tensor& t) { return t.sizes().to_vector(); })
        .def_property_readonly("requires_grad", [](const Tensor& t) { return t.requires_grad(); })
        .def("requires_grad_",
             [](Tensor& t, bool requires_grad) { t.set_requires_grad(requires_grad); return t; },
             py::arg("requires_grad") = true)
        .def("grad", [](const Tensor& t) { return t.grad(); })
        .def("zero_grad", [](Tensor& t) { t.zero_grad(); })
        .def("detach", [](const Tensor& t) { return t.detach(); })
        // Operator overloading forwards to the C++ ops.
        .def("__add__",     [](const Tensor& a, const Tensor& b) { return cppt::add(a, b); })
        .def("__sub__",     [](const Tensor& a, const Tensor& b) { return cppt::sub(a, b); })
        .def("__mul__",     [](const Tensor& a, const Tensor& b) { return cppt::mul(a, b); })
        .def("__truediv__", [](const Tensor& a, const Tensor& b) { return cppt::div(a, b); })
        .def("__matmul__",  [](const Tensor& a, const Tensor& b) { return cppt::matmul(a, b); })
        .def("__neg__",     [](const Tensor& a) { return cppt::neg(a); })
        .def("__repr__", [](const Tensor& t) {
            std::string s = "Tensor(shape=[";
            for (size_t i = 0; i < t.sizes().size(); ++i)
                s += (i ? "," : "") + std::to_string(t.sizes()[i]);
            return s + "], requires_grad=" + (t.requires_grad() ? "True" : "False") + ")";
        });

    py::class_<NoGradCtx>(m, "no_grad")
        .def(py::init<>())
        .def("__enter__", [](NoGradCtx& c) { c.guard.emplace(); })
        .def("__exit__", [](NoGradCtx& c, const py::args&) { c.guard.reset(); });

    m.def("from_numpy", &from_numpy, py::arg("array"));
    m.def("zeros", [](std::vector<int64_t> shape) { return Tensor::zeros(std::move(shape)); },
          py::arg("shape"));

    // Elementwise
    m.def("add", &cppt::add, py::arg("a"), py::arg("b"));
    m.def("sub", &cppt::sub, py::arg("a"), py::arg("b"));
    m.def("mul", &cppt::mul, py::arg("a"), py::arg("b"));
    m.def("div", &cppt::div, py::arg("a"), py::arg("b"));
    m.def("relu", &cppt::relu, py::arg("x"));
    m.def("exp", &cppt::exp, py::arg("x"));
    m.def("log", &cppt::log, py::arg("x"));
    m.def("neg", &cppt::neg, py::arg("x"));

    // Reductions (full)
    m.def("sum",  [](const Tensor& x) { return cppt::sum(x); },  py::arg("x"));
    m.def("mean", [](const Tensor& x) { return cppt::mean(x); }, py::arg("x"));
    m.def("max",  [](const Tensor& x) { return cppt::max(x); },  py::arg("x"));

    // Linear algebra + NN
    m.def("matmul", &cppt::matmul, py::arg("a"), py::arg("b"));
    m.def("linear", &cppt::linear, py::arg("x"), py::arg("W"), py::arg("b"));
    m.def("softmax", [](const Tensor& x, int dim) { return cppt::softmax(x, dim); },
          py::arg("x"), py::arg("dim") = -1);
    m.def("cross_entropy", &cppt::cross_entropy, py::arg("logits"), py::arg("target"));

    // Autograd + optimizer step
    m.def("backward", [](const Tensor& loss) { cppt::backward(loss); }, py::arg("loss"));
    m.def("add_scaled_",
          [](Tensor& a, const Tensor& b, float alpha) { cppt::add_scaled_(a, b, alpha); return a; },
          py::arg("a"), py::arg("b"), py::arg("alpha"));
}

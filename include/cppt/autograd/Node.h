#pragma once
// Tape-based reverse-mode autograd.
#include <cstdint>
#include <memory>
#include <vector>
#include "../core/Tensor.h"

namespace cppt {

struct Node;

// An edge in the autograd graph: a producer node and which of its outputs.
struct Edge {
    std::shared_ptr<Node> fn;
    uint32_t              output_nr{0};

    bool is_valid() const { return fn != nullptr; }
};

// Each differentiable op records a Node. backward() receives the output gradient
// and returns one input gradient per input the op consumed.
struct Node {
    virtual ~Node() = default;
    virtual std::vector<Tensor> backward(const std::vector<Tensor>& grad_out) = 0;

    // Edges to producer nodes, one per input the op consumed (an invalid edge for
    // inputs that do not require grad, so the index lines up with backward()).
    std::vector<Edge> next_edges;

    // Sequence number for reverse-topological traversal.
    uint64_t sequence_nr{0};
};

// Stored on each Tensor with requires_grad == true.
struct AutogradMeta {
    Tensor                grad;
    std::shared_ptr<Node> grad_fn;   // null for leaf tensors
    uint32_t              output_nr{0};

    // The accumulator that writes gradients into `grad` for a leaf. Held weakly so
    // the leaf's metadata never forms a reference cycle with the graph; the live
    // graph keeps the accumulator alive through its edges.
    std::weak_ptr<Node>   grad_accumulator;
};

// Runs the backward pass over the graph rooted at loss.
void backward(const Tensor& loss);

namespace detail {

// One thread-local flag (default on). A function-local static gives a single
// instance across translation units without a separately defined global.
inline bool& grad_enabled_flag() {
    thread_local bool enabled = true;
    return enabled;
}

}  // namespace detail

inline bool is_grad_enabled() { return detail::grad_enabled_flag(); }

// RAII guard that disables gradient recording within its scope.
struct NoGradGuard {
    NoGradGuard() : prev_(detail::grad_enabled_flag()) { detail::grad_enabled_flag() = false; }
    ~NoGradGuard() { detail::grad_enabled_flag() = prev_; }
    NoGradGuard(const NoGradGuard&)            = delete;
    NoGradGuard& operator=(const NoGradGuard&) = delete;

private:
    bool prev_;
};

} // namespace cppt

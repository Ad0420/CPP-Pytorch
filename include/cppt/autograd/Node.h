#pragma once
// Tape-based reverse-mode autograd.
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

    // Edges to producer nodes, one per input that required grad.
    std::vector<Edge> next_edges;

    // Sequence number for reverse-topological traversal.
    uint64_t sequence_nr{0};
};

// Stored on each Tensor with requires_grad == true.
struct AutogradMeta {
    Tensor                grad;
    std::shared_ptr<Node> grad_fn;   // null for leaf tensors
    uint32_t              output_nr{0};
};

// Runs the backward pass over the graph rooted at loss.
void backward(const Tensor& loss);

// RAII guard that disables gradient recording within its scope.
struct NoGradGuard {
    NoGradGuard();
    ~NoGradGuard();
private:
    bool prev_;
};

bool is_grad_enabled();

} // namespace cppt

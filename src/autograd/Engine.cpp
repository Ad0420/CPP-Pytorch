#include "cppt/autograd/Node.h"

#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "cppt/core/Error.h"
#include "cppt/dispatch/Op.h"

namespace cppt {
namespace {

// Add a gradient contribution into a node's per-output buffer.
void accumulate(std::vector<Tensor>& buf, uint32_t slot, const Tensor& g) {
    if (buf.size() <= slot) buf.resize(slot + 1);
    if (!buf[slot].defined()) buf[slot] = g;
    else                      buf[slot] = add(buf[slot], g);
}

}  // namespace

void backward(const Tensor& loss) {
    CPPT_CHECK(loss.defined(), "backward: tensor is undefined");
    const auto& meta = loss.autograd();
    CPPT_CHECK(loss.requires_grad() && meta, "backward: tensor does not require grad");

    // Nothing recorded here should itself be differentiated.
    NoGradGuard no_grad;

    // d(loss)/d(loss) = 1. For a scalar loss this is a single 1.0; for a tensor
    // loss it sums the outputs, which is the convention training code relies on.
    Tensor seed = Tensor::ones(loss.sizes().to_vector(), loss.dtype(), loss.device());

    Node* root = meta->grad_fn.get();
    if (!root) {
        // The loss is itself a leaf: the seed accumulates straight into its grad.
        if (!meta->grad.defined()) meta->grad = seed;
        else                       meta->grad = add(meta->grad, seed);
        return;
    }

    // Count, for every reachable node, how many edges feed gradients into it. A
    // node is ready to run once all of them have arrived.
    std::unordered_map<Node*, int> deps;
    {
        std::vector<Node*> stack{root};
        std::unordered_set<Node*> seen{root};
        while (!stack.empty()) {
            Node* n = stack.back();
            stack.pop_back();
            for (const Edge& e : n->next_edges) {
                if (!e.is_valid()) continue;
                Node* m = e.fn.get();
                ++deps[m];
                if (seen.insert(m).second) stack.push_back(m);
            }
        }
    }

    std::unordered_map<Node*, std::vector<Tensor>> buffers;
    buffers[root] = {seed};

    std::queue<Node*> ready;
    ready.push(root);
    while (!ready.empty()) {
        Node* n = ready.front();
        ready.pop();

        std::vector<Tensor> grad_out = std::move(buffers[n]);
        buffers.erase(n);
        std::vector<Tensor> grad_in = n->backward(grad_out);

        const auto& edges = n->next_edges;
        for (size_t i = 0; i < edges.size(); ++i) {
            const Edge& e = edges[i];
            if (!e.is_valid()) continue;
            Node* m = e.fn.get();
            if (i < grad_in.size() && grad_in[i].defined())
                accumulate(buffers[m], e.output_nr, grad_in[i]);
            if (--deps[m] == 0) ready.push(m);
        }
    }
}

}  // namespace cppt

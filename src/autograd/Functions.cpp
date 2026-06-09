#include "cppt/autograd/Functions.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <utility>

#include "cppt/backend/Kernel.h"
#include "cppt/core/Broadcast.h"
#include "cppt/dispatch/Op.h"

namespace cppt::autograd {
namespace {

uint64_t next_sequence_nr() {
    static std::atomic<uint64_t> counter{0};
    return counter.fetch_add(1, std::memory_order_relaxed) + 1;
}

// Sum a broadcast gradient back down to `target`, the original input shape. The
// reverse of how a forward op stretched a size-1 (or missing) dim to the output.
Tensor reduce_grad_to(Tensor grad, const DimVector& target) {
    if (grad.sizes() == target) return grad;
    while (grad.ndim() > static_cast<int>(target.size()))
        grad = sum(grad, /*dim=*/0, /*keepdim=*/false);
    for (int d = 0; d < static_cast<int>(target.size()); ++d) {
        if (target[d] == 1 && grad.sizes()[d] != 1)
            grad = sum(grad, d, /*keepdim=*/true);
    }
    if (grad.sizes() != target) grad = grad.reshape(target.to_vector());
    return grad;
}

// Broadcast a reduction's output gradient back over the reduced dimension(s).
Tensor expand_grad(Tensor grad, const DimVector& x_shape, int dim, bool keepdim) {
    if (dim >= 0 && !keepdim) grad = grad.unsqueeze(dim);
    return broadcast_to(grad, x_shape).contiguous();
}

// ---------------------------------------------------------------------------
// Backward nodes. Each captures only what its backward needs; tensor captures
// are detached (value only) so a node never co-owns the graph it belongs to.
// ---------------------------------------------------------------------------

struct AddBackward : Node {
    DimVector a_shape, b_shape;
    std::vector<Tensor> backward(const std::vector<Tensor>& g) override {
        return {reduce_grad_to(g[0], a_shape), reduce_grad_to(g[0], b_shape)};
    }
};

struct SubBackward : Node {
    DimVector a_shape, b_shape;
    std::vector<Tensor> backward(const std::vector<Tensor>& g) override {
        return {reduce_grad_to(g[0], a_shape), reduce_grad_to(neg(g[0]), b_shape)};
    }
};

struct MulBackward : Node {
    Tensor a, b;
    std::vector<Tensor> backward(const std::vector<Tensor>& g) override {
        return {reduce_grad_to(mul(g[0], b), a.sizes()),
                reduce_grad_to(mul(g[0], a), b.sizes())};
    }
};

struct DivBackward : Node {
    Tensor a, b;
    std::vector<Tensor> backward(const std::vector<Tensor>& g) override {
        Tensor ga = div(g[0], b);                       // d/da = grad / b
        Tensor gb = neg(div(mul(g[0], a), mul(b, b)));  // d/db = -grad * a / b^2
        return {reduce_grad_to(ga, a.sizes()), reduce_grad_to(gb, b.sizes())};
    }
};

struct ReluBackward : Node {
    Tensor x;
    std::vector<Tensor> backward(const std::vector<Tensor>& g) override {
        Tensor grad = g[0].contiguous();
        Tensor xc   = x.contiguous();
        Tensor out  = Tensor::empty(xc.sizes().to_vector(), xc.dtype(), xc.device());
        const float* xp = xc.data_ptr<float>();
        const float* gp = grad.data_ptr<float>();
        float*       op = out.data_ptr<float>();
        const int64_t n = out.numel();
        for (int64_t i = 0; i < n; ++i) op[i] = xp[i] > 0.0f ? gp[i] : 0.0f;
        return {out};
    }
};

struct ExpBackward : Node {
    Tensor out;  // exp'(x) = exp(x), reuse the forward output
    std::vector<Tensor> backward(const std::vector<Tensor>& g) override {
        return {mul(g[0], out)};
    }
};

struct LogBackward : Node {
    Tensor x;
    std::vector<Tensor> backward(const std::vector<Tensor>& g) override {
        return {div(g[0], x)};  // log'(x) = 1/x
    }
};

struct NegBackward : Node {
    std::vector<Tensor> backward(const std::vector<Tensor>& g) override {
        return {neg(g[0])};
    }
};

struct SumBackward : Node {
    DimVector x_shape;
    int       dim;
    bool      keepdim;
    std::vector<Tensor> backward(const std::vector<Tensor>& g) override {
        return {expand_grad(g[0], x_shape, dim, keepdim)};
    }
};

struct MeanBackward : Node {
    DimVector x_shape;
    int       dim;
    bool      keepdim;
    int64_t   count;
    std::vector<Tensor> backward(const std::vector<Tensor>& g) override {
        Tensor expanded = expand_grad(g[0], x_shape, dim, keepdim);
        Tensor scale    = Tensor::empty({}, expanded.dtype(), expanded.device());
        *scale.data_ptr<float>() = 1.0f / static_cast<float>(count);
        return {mul(expanded, scale)};
    }
};

struct MatmulBackward : Node {
    Tensor a, b;
    std::vector<Tensor> backward(const std::vector<Tensor>& g) override {
        return {matmul(g[0], b.t()),     // dL/dA = grad @ B^T
                matmul(a.t(), g[0])};     // dL/dB = A^T @ grad
    }
};

// Fused linear backward: dx = grad·Wᵀ, dW = xᵀ·grad, db = grad summed down to b's
// shape (the broadcast bias's reverse). One node replaces matmul's + add's nodes.
// The two GEMMs pass transpose flags to BLAS instead of materializing Wᵀ/xᵀ, so a
// training step does no per-call transpose copy (linear is CPU-only, see Linear.cpp).
struct LinearBackward : Node {
    Tensor    x, W;    // detached forward inputs, [M,K] and [K,N]
    DimVector b_shape;
    std::vector<Tensor> backward(const std::vector<Tensor>& g) override {
        Tensor gc = g[0].contiguous();
        Tensor xc = x.contiguous();   // no-op when already contiguous (the common case)
        Tensor Wc = W.contiguous();
        const int64_t M = xc.sizes()[0];
        const int64_t K = xc.sizes()[1];
        const int64_t N = Wc.sizes()[1];

        Tensor dx = Tensor::empty({M, K}, DType::Float32, xc.device());
        Tensor dW = Tensor::empty({K, N}, DType::Float32, xc.device());
        // dx[M,K] = grad[M,N] · Wᵀ  (W stored [K,N], transposed in place by BLAS)
        cpu::gemm_kernel(dx.offset_ptr<float>(), gc.offset_ptr<float>(),
                         Wc.offset_ptr<float>(), M, K, N,
                         /*trans_a=*/false, /*trans_b=*/true);
        // dW[K,N] = xᵀ · grad[M,N]  (x stored [M,K], transposed in place by BLAS)
        cpu::gemm_kernel(dW.offset_ptr<float>(), xc.offset_ptr<float>(),
                         gc.offset_ptr<float>(), K, N, M,
                         /*trans_a=*/true, /*trans_b=*/false);
        return {dx, dW, reduce_grad_to(gc, b_shape)};  // dL/db = sum(grad, dim=0)
    }
};

struct SoftmaxBackward : Node {
    Tensor out;  // forward output y = softmax(x), reused below
    int    dim;
    // dx_i = y_i * (g_i - sum_j g_j y_j), summed over the softmax dim.
    std::vector<Tensor> backward(const std::vector<Tensor>& g) override {
        Tensor dot = sum(mul(g[0], out), dim, /*keepdim=*/true);
        return {mul(out, sub(g[0], dot))};
    }
};

// Fused softmax + NLL backward: dlogits = (softmax(logits) - onehot(target)) / N,
// scaled by the upstream scalar grad. Computed in one pass so no gather is needed.
struct CrossEntropyBackward : Node {
    Tensor logits;  // detached [N, C] float32
    Tensor target;  // detached [N]   int64
    std::vector<Tensor> backward(const std::vector<Tensor>& g) override {
        Tensor lc = logits.contiguous();
        Tensor tc = target.contiguous();
        const int64_t  N  = lc.sizes()[0];
        const int64_t  C  = lc.sizes()[1];
        const float*   lp = lc.data_ptr<float>();
        const int64_t* tp = tc.data_ptr<int64_t>();

        float gscale = 1.0f;
        if (!g.empty() && g[0].defined()) gscale = g[0].contiguous().data_ptr<float>()[0];
        const float inv_n = gscale / static_cast<float>(N);

        Tensor dx  = Tensor::empty({N, C}, DType::Float32, lc.device());
        float* dp  = dx.data_ptr<float>();
        for (int64_t i = 0; i < N; ++i) {
            const float* row = lp + i * C;
            float*       d   = dp + i * C;
            float mx = row[0];
            for (int64_t c = 1; c < C; ++c) mx = std::max(mx, row[c]);
            float se = 0.0f;
            for (int64_t c = 0; c < C; ++c) { d[c] = std::exp(row[c] - mx); se += d[c]; }
            const float inv = 1.0f / se;
            for (int64_t c = 0; c < C; ++c) d[c] *= inv;   // softmax(logits)
            d[tp[i]] -= 1.0f;                              // - onehot(target)
            for (int64_t c = 0; c < C; ++c) d[c] *= inv_n; // / N (with upstream scale)
        }
        return {dx};
    }
};

// Writes incoming gradients into a leaf's .grad. Kept alive by the graph's edges
// while it accumulates; the leaf metadata it points at is where the user reads.
struct AccumulateGrad : Node {
    explicit AccumulateGrad(std::shared_ptr<AutogradMeta> meta) : meta(std::move(meta)) {}
    std::vector<Tensor> backward(const std::vector<Tensor>& g) override {
        if (g.empty() || !g[0].defined()) return {};
        if (!meta->grad.defined()) meta->grad = g[0].contiguous();
        else                       meta->grad = add(meta->grad, g[0]);
        return {};
    }
    std::shared_ptr<AutogradMeta> meta;
};

std::shared_ptr<Node> accumulator_for(const std::shared_ptr<AutogradMeta>& meta) {
    if (auto cached = meta->grad_accumulator.lock()) return cached;
    auto acc = std::make_shared<AccumulateGrad>(meta);
    meta->grad_accumulator = acc;
    return acc;
}

// The edge a gradient for `input` flows to: its producer node for a non-leaf, its
// accumulator for a differentiable leaf, or an empty edge if it needs no grad.
Edge edge_for(const Tensor& input) {
    if (!input.requires_grad()) return Edge{};
    const auto& meta = input.autograd();
    if (!meta) return Edge{};
    if (meta->grad_fn) return Edge{meta->grad_fn, meta->output_nr};
    return Edge{accumulator_for(meta), 0};
}

// Link `node` to its inputs and attach it as `out`'s grad_fn.
void set_history(Tensor& out, const std::shared_ptr<Node>& node, std::vector<Edge> edges) {
    node->next_edges  = std::move(edges);
    node->sequence_nr = next_sequence_nr();
    out.set_requires_grad(true);
    out.autograd()->grad_fn   = node;
    out.autograd()->output_nr = 0;
}

}  // namespace

void record_add(Tensor& out, const Tensor& a, const Tensor& b) {
    auto node = std::make_shared<AddBackward>();
    node->a_shape = a.sizes();
    node->b_shape = b.sizes();
    set_history(out, node, {edge_for(a), edge_for(b)});
}

void record_sub(Tensor& out, const Tensor& a, const Tensor& b) {
    auto node = std::make_shared<SubBackward>();
    node->a_shape = a.sizes();
    node->b_shape = b.sizes();
    set_history(out, node, {edge_for(a), edge_for(b)});
}

void record_mul(Tensor& out, const Tensor& a, const Tensor& b) {
    auto node = std::make_shared<MulBackward>();
    node->a = a.detach();
    node->b = b.detach();
    set_history(out, node, {edge_for(a), edge_for(b)});
}

void record_div(Tensor& out, const Tensor& a, const Tensor& b) {
    auto node = std::make_shared<DivBackward>();
    node->a = a.detach();
    node->b = b.detach();
    set_history(out, node, {edge_for(a), edge_for(b)});
}

void record_relu(Tensor& out, const Tensor& x) {
    auto node = std::make_shared<ReluBackward>();
    node->x = x.detach();
    set_history(out, node, {edge_for(x)});
}

void record_exp(Tensor& out, const Tensor& x) {
    auto node = std::make_shared<ExpBackward>();
    node->out = out.detach();
    set_history(out, node, {edge_for(x)});
}

void record_log(Tensor& out, const Tensor& x) {
    auto node = std::make_shared<LogBackward>();
    node->x = x.detach();
    set_history(out, node, {edge_for(x)});
}

void record_neg(Tensor& out, const Tensor& x) {
    auto node = std::make_shared<NegBackward>();
    set_history(out, node, {edge_for(x)});
}

void record_sum(Tensor& out, const Tensor& x, int dim, bool keepdim) {
    auto node = std::make_shared<SumBackward>();
    node->x_shape = x.sizes();
    node->dim     = dim;
    node->keepdim = keepdim;
    set_history(out, node, {edge_for(x)});
}

void record_mean(Tensor& out, const Tensor& x, int dim, bool keepdim) {
    auto node = std::make_shared<MeanBackward>();
    node->x_shape = x.sizes();
    node->dim     = dim;
    node->keepdim = keepdim;
    node->count   = (dim < 0) ? x.numel() : x.sizes()[static_cast<size_t>(dim)];
    set_history(out, node, {edge_for(x)});
}

void record_matmul(Tensor& out, const Tensor& a, const Tensor& b) {
    auto node = std::make_shared<MatmulBackward>();
    node->a = a.detach();
    node->b = b.detach();
    set_history(out, node, {edge_for(a), edge_for(b)});
}

void record_linear(Tensor& out, const Tensor& x, const Tensor& W, const Tensor& b) {
    auto node = std::make_shared<LinearBackward>();
    node->x       = x.detach();
    node->W       = W.detach();
    node->b_shape = b.sizes();
    set_history(out, node, {edge_for(x), edge_for(W), edge_for(b)});
}

void record_softmax(Tensor& out, const Tensor& x, int dim) {
    auto node = std::make_shared<SoftmaxBackward>();
    node->out = out.detach();
    node->dim = dim;
    set_history(out, node, {edge_for(x)});
}

void record_cross_entropy(Tensor& out, const Tensor& logits, const Tensor& target) {
    auto node = std::make_shared<CrossEntropyBackward>();
    node->logits = logits.detach();
    node->target = target.detach();
    // Only logits carry a gradient; the integer targets are a constant input.
    set_history(out, node, {edge_for(logits)});
}

}  // namespace cppt::autograd

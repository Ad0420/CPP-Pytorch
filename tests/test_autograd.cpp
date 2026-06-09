#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <functional>
#include <vector>

#include "cppt/autograd/Node.h"
#include "cppt/core/Tensor.h"
#include "cppt/dispatch/Op.h"

using namespace cppt;

namespace {

Tensor with_values(std::vector<int64_t> sizes, std::vector<float> vals, bool requires_grad) {
    Tensor t = Tensor::empty(std::move(sizes), DType::Float32);
    EXPECT_EQ(t.numel(), static_cast<int64_t>(vals.size()));
    float* p = t.data_ptr<float>();
    for (size_t i = 0; i < vals.size(); ++i) p[i] = vals[i];
    if (requires_grad) t.set_requires_grad(true);
    return t;
}

// Deterministic pseudo-random fill in [-0.5, 0.5], so tests are reproducible.
Tensor randf(std::vector<int64_t> sizes, uint32_t seed, bool requires_grad = false) {
    Tensor t = Tensor::empty(std::move(sizes), DType::Float32);
    float* p = t.data_ptr<float>();
    uint32_t s = seed;
    for (int64_t i = 0; i < t.numel(); ++i) {
        s = s * 1664525u + 1013904223u;
        p[i] = (static_cast<float>(s >> 9) / static_cast<float>(1u << 23)) - 0.5f;
    }
    if (requires_grad) t.set_requires_grad(true);
    return t;
}

std::vector<float> values_of(const Tensor& t) {
    Tensor c = t.contiguous();
    const float* p = c.data_ptr<float>();
    return std::vector<float>(p, p + c.numel());
}

float scalar(const Tensor& t) {
    Tensor c = t.contiguous();
    return c.data_ptr<float>()[0];
}

using LossFn = std::function<Tensor(std::vector<Tensor>&)>;

// Compare each requires_grad input's analytic gradient (from backward) against a
// central finite-difference estimate. The finite-difference value approximates the
// true gradient, which is exactly what torch.autograd also computes; matching it is
// the in-repo equivalent of matching PyTorch.
void gradcheck(const LossFn& f, std::vector<Tensor> inputs,
               float eps = 1e-2f, float atol = 2e-2f, float rtol = 2e-2f) {
    for (auto& t : inputs) t.zero_grad();
    Tensor loss = f(inputs);
    ASSERT_EQ(loss.numel(), 1) << "gradcheck loss must be a scalar";
    backward(loss);

    for (size_t k = 0; k < inputs.size(); ++k) {
        if (!inputs[k].requires_grad()) continue;
        Tensor g = inputs[k].grad();
        ASSERT_TRUE(g.defined()) << "no gradient produced for input " << k;
        std::vector<float> analytic = values_of(g);
        const int64_t n = inputs[k].numel();
        ASSERT_EQ(static_cast<int64_t>(analytic.size()), n);

        float* data = inputs[k].data_ptr<float>();
        for (int64_t i = 0; i < n; ++i) {
            const float orig = data[i];
            float lp, lm;
            { NoGradGuard ng; data[i] = orig + eps; lp = scalar(f(inputs)); }
            { NoGradGuard ng; data[i] = orig - eps; lm = scalar(f(inputs)); }
            data[i] = orig;
            const float numeric = (lp - lm) / (2.0f * eps);
            const float tol = atol + rtol * std::fabs(numeric);
            EXPECT_NEAR(analytic[static_cast<size_t>(i)], numeric, tol)
                << "input " << k << " element " << i;
        }
    }
}

}  // namespace

// --------------------------- elementwise backwards ---------------------------

TEST(Autograd, AddBackward) {
    gradcheck([](std::vector<Tensor>& in) { return sum(add(in[0], in[1])); },
              {with_values({2, 2}, {1, -2, 3, 4}, true),
               with_values({2, 2}, {5, 6, -7, 8}, true)});
}

TEST(Autograd, AddBroadcastsBias) {
    // a:[2,3], b:[3] broadcasts over rows; b's grad sums the broadcast dim.
    gradcheck([](std::vector<Tensor>& in) { return sum(add(in[0], in[1])); },
              {randf({2, 3}, 1, true), with_values({3}, {1, -1, 2}, true)});
}

TEST(Autograd, SubBackward) {
    gradcheck([](std::vector<Tensor>& in) { return sum(sub(in[0], in[1])); },
              {randf({3, 2}, 2, true), randf({3, 2}, 3, true)});
}

TEST(Autograd, MulBackward) {
    gradcheck([](std::vector<Tensor>& in) { return sum(mul(in[0], in[1])); },
              {randf({2, 3}, 4, true), randf({2, 3}, 5, true)});
}

TEST(Autograd, MulBroadcasts) {
    gradcheck([](std::vector<Tensor>& in) { return sum(mul(in[0], in[1])); },
              {randf({2, 3}, 6, true), randf({1, 3}, 7, true)});
}

TEST(Autograd, DivBackward) {
    // Keep the denominator away from zero.
    gradcheck([](std::vector<Tensor>& in) { return sum(div(in[0], in[1])); },
              {randf({2, 3}, 8, true),
               with_values({2, 3}, {2, 3, 4, 5, 6, 7}, true)});
}

TEST(Autograd, ReluBackward) {
    // Values are away from the kink at 0 so the finite difference is well defined.
    gradcheck([](std::vector<Tensor>& in) { return sum(relu(in[0])); },
              {with_values({6}, {-3, -1, -0.5f, 0.5f, 2, 4}, true)});
}

TEST(Autograd, ReluZerosNegativeGrad) {
    Tensor x = with_values({4}, {-2, -1, 1, 3}, true);
    backward(sum(relu(x)));
    EXPECT_EQ(values_of(x.grad()), (std::vector<float>{0, 0, 1, 1}));
}

TEST(Autograd, ExpBackward) {
    gradcheck([](std::vector<Tensor>& in) { return sum(exp(in[0])); },
              {with_values({5}, {-1, -0.5f, 0, 0.5f, 1}, true)});
}

TEST(Autograd, LogBackward) {
    gradcheck([](std::vector<Tensor>& in) { return sum(log(in[0])); },
              {with_values({5}, {0.5f, 1, 2, 3, 4}, true)});
}

TEST(Autograd, NegBackward) {
    gradcheck([](std::vector<Tensor>& in) { return sum(neg(in[0])); },
              {randf({3, 2}, 9, true)});
}

// ---------------------------- reduction backwards ----------------------------

TEST(Autograd, SumFull) {
    gradcheck([](std::vector<Tensor>& in) { return sum(in[0]); }, {randf({3, 4}, 10, true)});
}

TEST(Autograd, SumOverDim) {
    // weight by a constant row vector so the gradient is not uniformly 1.
    gradcheck(
        [](std::vector<Tensor>& in) {
            return sum(mul(sum(in[0], /*dim=*/1, /*keepdim=*/false), in[1]));
        },
        {randf({3, 4}, 11, true), with_values({3}, {2, -1, 3}, false)});
}

TEST(Autograd, MeanFull) {
    gradcheck([](std::vector<Tensor>& in) { return mean(in[0]); }, {randf({2, 5}, 12, true)});
}

TEST(Autograd, MeanOverDim) {
    gradcheck(
        [](std::vector<Tensor>& in) {
            return sum(mul(mean(in[0], /*dim=*/1, /*keepdim=*/false), in[1]));
        },
        {randf({3, 4}, 13, true), with_values({3}, {1, 2, -1}, false)});
}

// ------------------------------ matmul backward ------------------------------

TEST(Autograd, MatmulBackward) {
    gradcheck([](std::vector<Tensor>& in) { return sum(matmul(in[0], in[1])); },
              {randf({3, 4}, 14, true), randf({4, 2}, 15, true)});
}

// ------------------------------ linear backward ------------------------------

TEST(Autograd, LinearBackward) {
    // Fused x·W + b; x:[N,K], W:[K,O], b:[O]. All three inputs carry gradients.
    gradcheck([](std::vector<Tensor>& in) { return sum(linear(in[0], in[1], in[2])); },
              {randf({3, 4}, 16, true), randf({4, 2}, 17, true), randf({2}, 18, true)});
}

TEST(Autograd, LinearMatchesAddMatmul) {
    // The fused op must be numerically identical to add(matmul(x, W), b), both in
    // its forward value and in the gradients it produces for x, W, and b.
    Tensor x = randf({3, 4}, 19);
    Tensor W = randf({4, 2}, 20);
    Tensor b = randf({2}, 21);

    std::vector<float> fused = values_of(linear(x, W, b));
    std::vector<float> split = values_of(add(matmul(x, W), b));
    ASSERT_EQ(fused.size(), split.size());
    for (size_t i = 0; i < fused.size(); ++i) EXPECT_NEAR(fused[i], split[i], 1e-5f);

    // Weight the output by a fixed non-uniform tensor so the gradients are non-trivial.
    Tensor wt = with_values({3, 2}, {1, -2, 0.5f, 3, -1, 2}, false);
    auto grads = [&](bool fuse) {
        Tensor xg = randf({3, 4}, 19, true);  // same seeds -> same values as x/W/b
        Tensor Wg = randf({4, 2}, 20, true);
        Tensor bg = randf({2}, 21, true);
        Tensor y = fuse ? linear(xg, Wg, bg) : add(matmul(xg, Wg), bg);
        backward(sum(mul(y, wt)));
        return std::array<std::vector<float>, 3>{
            values_of(xg.grad()), values_of(Wg.grad()), values_of(bg.grad())};
    };
    std::array<std::vector<float>, 3> gf = grads(true), gs = grads(false);
    for (int t = 0; t < 3; ++t) {
        ASSERT_EQ(gf[t].size(), gs[t].size());
        for (size_t i = 0; i < gf[t].size(); ++i)
            EXPECT_NEAR(gf[t][i], gs[t][i], 1e-5f) << "grad " << t << " element " << i;
    }
}

// ----------------------- softmax / cross_entropy backward --------------------

namespace {

Tensor int64_vec(std::vector<int64_t> vals) {
    Tensor t = Tensor::empty({static_cast<int64_t>(vals.size())}, DType::Int64);
    int64_t* p = t.data_ptr<int64_t>();
    for (size_t i = 0; i < vals.size(); ++i) p[i] = vals[i];
    return t;
}

}  // namespace

TEST(Autograd, SoftmaxRowsSumToOne) {
    Tensor x = randf({3, 4}, 300);
    Tensor y = softmax(x, /*dim=*/-1);
    std::vector<float> row_sums = values_of(sum(y, /*dim=*/1, /*keepdim=*/false));
    for (float s : row_sums) EXPECT_NEAR(s, 1.0f, 1e-5f);
}

TEST(Autograd, SoftmaxBackward) {
    // Weight the output by a fixed non-uniform tensor so the gradient is non-trivial
    // (the gradient of a bare sum(softmax) is ~0 everywhere and tests nothing).
    Tensor w = with_values({2, 3}, {1, -2, 0.5f, 3, -1, 2}, false);
    gradcheck(
        [&](std::vector<Tensor>& in) { return sum(mul(softmax(in[0], /*dim=*/-1), w)); },
        {randf({2, 3}, 301, true)});
}

TEST(Autograd, CrossEntropyMatchesManualNll) {
    // Two rows; check the forward value against a hand-computed log-softmax NLL.
    Tensor logits = with_values({2, 3}, {1, 2, 3, 1, 1, 1}, false);
    Tensor target = int64_vec({2, 0});
    float loss = scalar(cross_entropy(logits, target));
    // row 0: -log_softmax([1,2,3])[2]; row 1: -log(1/3); averaged.
    float l0 = std::log(std::exp(1.f) + std::exp(2.f) + std::exp(3.f)) - 3.f;
    float l1 = std::log(3.f);
    EXPECT_NEAR(loss, 0.5f * (l0 + l1), 1e-5f);
}

TEST(Autograd, CrossEntropyBackward) {
    Tensor target = int64_vec({0, 2, 1, 0});
    gradcheck([&](std::vector<Tensor>& in) { return cross_entropy(in[0], target); },
              {randf({4, 3}, 302, true)});
}

// --------------------------- accumulation / scoping --------------------------

TEST(Autograd, UsedTwiceAccumulates) {
    // d/da sum(a*a) = 2a; the leaf is consumed twice and its grads must sum.
    Tensor a = with_values({4}, {1, 2, 3, 4}, true);
    backward(sum(mul(a, a)));
    EXPECT_EQ(values_of(a.grad()), (std::vector<float>{2, 4, 6, 8}));
}

TEST(Autograd, GradAccumulatesAcrossBackward) {
    Tensor a = with_values({3}, {1, 2, 3}, true);
    backward(sum(mul(a, a)));      // grad = 2a
    backward(sum(mul(a, a)));      // accumulates again -> 4a
    EXPECT_EQ(values_of(a.grad()), (std::vector<float>{4, 8, 12}));
    a.zero_grad();
    backward(sum(mul(a, a)));      // fresh -> 2a
    EXPECT_EQ(values_of(a.grad()), (std::vector<float>{2, 4, 6}));
}

TEST(Autograd, NoGradGuardDisablesRecording) {
    Tensor x = with_values({3}, {1, 2, 3}, true);
    Tensor y;
    {
        NoGradGuard ng;
        y = relu(x);
    }
    EXPECT_FALSE(y.requires_grad());
    EXPECT_FALSE(y.autograd());
}

TEST(Autograd, DetachStopsGradient) {
    Tensor x = with_values({3}, {1, 2, 3}, true);
    Tensor d = x.detach();
    EXPECT_FALSE(d.requires_grad());
    EXPECT_EQ(values_of(d), values_of(x));   // shares data
    // A graph built on the detached tensor leaves x with no gradient.
    Tensor loss = sum(mul(d, d));
    EXPECT_FALSE(loss.requires_grad());
}

TEST(Autograd, InferencePathLeavesNoHistory) {
    // No tensor requires grad: ops must not attach any autograd metadata.
    Tensor a = with_values({2, 2}, {1, 2, 3, 4}, false);
    Tensor b = with_values({2, 2}, {5, 6, 7, 8}, false);
    Tensor out = add(mul(a, b), a);
    EXPECT_FALSE(out.requires_grad());
    EXPECT_FALSE(out.autograd());
}

// -------------------------------- the MLP ------------------------------------

namespace {

// One hidden layer: h = relu(x @ W1 + b1); y = h @ W2 + b2; loss = sum((y - t)^2).
Tensor mlp_loss(const Tensor& x, const Tensor& t, const Tensor& W1, const Tensor& b1,
                const Tensor& W2, const Tensor& b2) {
    Tensor h    = relu(add(matmul(x, W1), b1));
    Tensor y    = add(matmul(h, W2), b2);
    Tensor diff = sub(y, t);
    return sum(mul(diff, diff));
}

}  // namespace

TEST(Autograd, MlpGradcheck) {
    const int64_t N = 4, D = 3, H = 5, O = 2;
    Tensor x = randf({N, D}, 100);
    Tensor t = randf({N, O}, 101);
    // A positive bias keeps the pre-activations clear of the relu kink, so the
    // finite-difference check is stable; the kink branch is covered above.
    Tensor b1 = with_values({H}, std::vector<float>(H, 3.0f), true);

    gradcheck(
        [&](std::vector<Tensor>& in) {
            return mlp_loss(x, t, in[0], in[1], in[2], in[3]);
        },
        {randf({D, H}, 102, true), b1, randf({H, O}, 103, true),
         randf({O}, 104, true)});
}

TEST(Autograd, MlpTrains) {
    const int64_t N = 8, D = 4, H = 6, O = 3;
    Tensor x = randf({N, D}, 200);
    Tensor t = randf({N, O}, 201);

    Tensor W1 = randf({D, H}, 202, true);
    Tensor b1 = Tensor::zeros({H}).set_requires_grad(true);
    Tensor W2 = randf({H, O}, 203, true);
    Tensor b2 = Tensor::zeros({O}).set_requires_grad(true);

    auto step = [&](Tensor& p, float lr) {
        std::vector<float> g = values_of(p.grad());
        float* d = p.data_ptr<float>();
        for (int64_t i = 0; i < p.numel(); ++i) d[i] -= lr * g[i];
    };

    const float lr = 1e-2f;
    const float initial = scalar(mlp_loss(x, t, W1, b1, W2, b2));
    float loss = initial;
    for (int it = 0; it < 400; ++it) {
        W1.zero_grad(); b1.zero_grad(); W2.zero_grad(); b2.zero_grad();
        Tensor l = mlp_loss(x, t, W1, b1, W2, b2);
        loss = scalar(l);
        backward(l);
        NoGradGuard ng;
        step(W1, lr); step(b1, lr); step(W2, lr); step(b2, lr);
    }
    EXPECT_TRUE(std::isfinite(loss));
    EXPECT_LT(loss, 0.5f * initial) << "loss " << initial << " -> " << loss;
}

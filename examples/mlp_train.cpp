// Trains a one-hidden-layer MLP on a small synthetic regression target using
// cppt's tensors, ops, and reverse-mode autograd only. Run it to watch the loss
// fall as plain gradient descent updates the weights.
#include <cstdint>
#include <cstdio>
#include <vector>

#include "cppt/autograd/Node.h"
#include "cppt/core/Tensor.h"
#include "cppt/dispatch/Op.h"

using namespace cppt;

namespace {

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

float item(const Tensor& t) { return t.contiguous().data_ptr<float>()[0]; }

void sgd_step(Tensor& p, float lr) {
    Tensor g = p.grad().contiguous();
    const float* gp = g.data_ptr<float>();
    float* d = p.data_ptr<float>();
    for (int64_t i = 0; i < p.numel(); ++i) d[i] -= lr * gp[i];
}

}  // namespace

int main() {
    const int64_t N = 16, D = 4, H = 8, O = 2;
    Tensor x = randf({N, D}, 1);
    Tensor target = randf({N, O}, 2);

    Tensor W1 = randf({D, H}, 3, true);
    Tensor b1 = Tensor::zeros({H}).set_requires_grad(true);
    Tensor W2 = randf({H, O}, 4, true);
    Tensor b2 = Tensor::zeros({O}).set_requires_grad(true);

    const float lr = 1e-2f;
    const int   epochs = 500;
    for (int e = 0; e <= epochs; ++e) {
        W1.zero_grad(); b1.zero_grad(); W2.zero_grad(); b2.zero_grad();

        Tensor h    = relu(add(matmul(x, W1), b1));   // [N, H]
        Tensor y    = add(matmul(h, W2), b2);         // [N, O]
        Tensor diff = sub(y, target);
        Tensor loss = sum(mul(diff, diff));           // sum of squared errors

        if (e % 50 == 0) std::printf("epoch %3d  loss %.6f\n", e, item(loss));

        backward(loss);

        NoGradGuard ng;
        sgd_step(W1, lr); sgd_step(b1, lr);
        sgd_step(W2, lr); sgd_step(b2, lr);
    }
    return 0;
}

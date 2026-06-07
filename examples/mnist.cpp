// MNIST handwritten-digit classifier built on cppt: a 784 -> 128 -> 10 MLP with a
// relu hidden layer, trained by mini-batch SGD against the fused softmax + NLL
// cross-entropy loss. Run it to watch the test accuracy climb past 95%, then see a
// few test digits classified as ASCII art.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "cppt/autograd/Node.h"
#include "cppt/core/Tensor.h"
#include "cppt/dispatch/Op.h"
#include "mnist_data.h"

using namespace cppt;

namespace {

// He-uniform init for a relu layer: U(-l, l) with l = sqrt(6 / fan_in).
Tensor he_uniform(int64_t fan_in, int64_t fan_out, std::mt19937& rng) {
    Tensor w = Tensor::empty({fan_in, fan_out}, DType::Float32);
    const float limit = std::sqrt(6.0f / static_cast<float>(fan_in));
    std::uniform_real_distribution<float> dist(-limit, limit);
    float* p = w.data_ptr<float>();
    for (int64_t i = 0; i < w.numel(); ++i) p[i] = dist(rng);
    return w.set_requires_grad(true);
}

struct Model {
    Tensor W1, b1, W2, b2;

    static Model init(int64_t in, int64_t hidden, int64_t out, std::mt19937& rng) {
        return {he_uniform(in, hidden, rng), Tensor::zeros({hidden}).set_requires_grad(true),
                he_uniform(hidden, out, rng), Tensor::zeros({out}).set_requires_grad(true)};
    }

    Tensor logits(const Tensor& x) const {
        Tensor h = relu(add(matmul(x, W1), b1));   // [B, hidden]
        return add(matmul(h, W2), b2);             // [B, out]
    }

    void zero_grad() { W1.zero_grad(); b1.zero_grad(); W2.zero_grad(); b2.zero_grad(); }
};

float item(const Tensor& t) { return t.contiguous().data_ptr<float>()[0]; }

// In-place p <- p - lr * grad, outside the autograd graph.
void sgd_step(Tensor& p, float lr) {
    Tensor g = p.grad().contiguous();
    const float* gp = g.data_ptr<float>();
    float*       d  = p.data_ptr<float>();
    for (int64_t i = 0; i < p.numel(); ++i) d[i] -= lr * gp[i];
}

// Gather rows perm[start, start+B) of a contiguous [N, D] image tensor into [B, D].
Tensor batch_images(const Tensor& src, const std::vector<int64_t>& perm, int64_t start, int64_t B) {
    const int64_t D = src.sizes()[1];
    Tensor out = Tensor::empty({B, D}, DType::Float32);
    const float* s = src.data_ptr<float>();
    float*       d = out.data_ptr<float>();
    for (int64_t i = 0; i < B; ++i) {
        const float* row = s + perm[static_cast<size_t>(start + i)] * D;
        std::copy(row, row + D, d + i * D);
    }
    return out;
}

Tensor batch_labels(const Tensor& src, const std::vector<int64_t>& perm, int64_t start, int64_t B) {
    Tensor out = Tensor::empty({B}, DType::Int64);
    const int64_t* s = src.data_ptr<int64_t>();
    int64_t*       d = out.data_ptr<int64_t>();
    for (int64_t i = 0; i < B; ++i) d[i] = s[perm[static_cast<size_t>(start + i)]];
    return out;
}

int64_t argmax_row(const float* row, int64_t C) {
    int64_t best = 0;
    for (int64_t c = 1; c < C; ++c)
        if (row[c] > row[best]) best = c;
    return best;
}

// Fraction (percent) of correct top-1 predictions over a whole split, no autograd.
double accuracy(const Model& model, const mnist::Split& split) {
    NoGradGuard ng;
    Tensor logits = model.logits(split.images).contiguous();
    const int64_t N = split.n, C = logits.sizes()[1];
    const float*   lp = logits.data_ptr<float>();
    const int64_t* yp = split.labels.data_ptr<int64_t>();
    int64_t correct = 0;
    for (int64_t i = 0; i < N; ++i)
        if (argmax_row(lp + i * C, C) == yp[i]) ++correct;
    return 100.0 * static_cast<double>(correct) / static_cast<double>(N);
}

// Render one 28x28 image as ASCII art using an intensity ramp.
void print_ascii(const Tensor& images, int64_t idx) {
    const float* p = images.data_ptr<float>() + idx * 784;
    static const char ramp[] = " .:-=+*#%@";  // 10 levels, dark -> bright
    for (int r = 0; r < 28; ++r) {
        std::string line;
        for (int c = 0; c < 28; ++c) {
            int level = static_cast<int>(p[r * 28 + c] * 9.0f + 0.5f);
            line += ramp[std::clamp(level, 0, 9)];
        }
        std::printf("  %s\n", line.c_str());
    }
}

}  // namespace

int main() {
    std::printf("Loading MNIST ...\n");
    mnist::Dataset data = mnist::load("data");
    std::printf("  train: %lld images   test: %lld images\n\n",
                static_cast<long long>(data.train.n), static_cast<long long>(data.test.n));

    std::mt19937 rng(42);
    Model model = Model::init(/*in=*/784, /*hidden=*/128, /*out=*/10, rng);

    const int64_t N      = data.train.n;
    const int64_t B      = 100;
    const int     epochs = 15;
    const float   lr     = 0.1f;

    std::vector<int64_t> perm(static_cast<size_t>(N));
    std::iota(perm.begin(), perm.end(), 0);

    const auto t_train0 = std::chrono::steady_clock::now();
    for (int epoch = 1; epoch <= epochs; ++epoch) {
        std::shuffle(perm.begin(), perm.end(), rng);

        double running = 0.0;
        for (int64_t start = 0; start + B <= N; start += B) {
            Tensor xb = batch_images(data.train.images, perm, start, B);
            Tensor yb = batch_labels(data.train.labels, perm, start, B);

            model.zero_grad();
            Tensor loss = cross_entropy(model.logits(xb), yb);
            running += item(loss);
            backward(loss);

            NoGradGuard ng;
            sgd_step(model.W1, lr); sgd_step(model.b1, lr);
            sgd_step(model.W2, lr); sgd_step(model.b2, lr);
        }

        const double train_loss = running / static_cast<double>(N / B);
        const double test_acc   = accuracy(model, data.test);
        std::printf("epoch %2d   train_loss %.4f   test_acc %.2f%%\n",
                    epoch, train_loss, test_acc);
    }

    const double train_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_train0).count();
    const double final_acc = accuracy(model, data.test);
    std::printf("\nFinal test accuracy: %.2f%%\n", final_acc);

    // ---- Speed report (compare against examples/mnist_torch.py) ----
    {
        NoGradGuard ng;
        const float* tp = data.test.images.data_ptr<float>();
        Tensor one = Tensor::empty({1, 784}, DType::Float32);
        const int iters = 2000;
        std::vector<double> us(static_cast<size_t>(iters));
        volatile float sink = 0.0f;
        for (int k = 0; k < iters; ++k) {
            const int64_t r = k % data.test.n;
            std::copy(tp + r * 784, tp + r * 784 + 784, one.data_ptr<float>());
            const auto a = std::chrono::steady_clock::now();
            Tensor o = model.logits(one);
            const auto b = std::chrono::steady_clock::now();
            sink += o.contiguous().data_ptr<float>()[0];
            us[static_cast<size_t>(k)] = std::chrono::duration<double, std::micro>(b - a).count();
        }
        std::sort(us.begin(), us.end());
        const double med_us = us[static_cast<size_t>(iters / 2)];

        const auto c0 = std::chrono::steady_clock::now();
        Tensor all = model.logits(data.test.images).contiguous();
        const auto c1 = std::chrono::steady_clock::now();
        sink += all.data_ptr<float>()[0];
        (void)sink;
        const double batch_ms = std::chrono::duration<double, std::milli>(c1 - c0).count();

        std::printf("\n=== Speed (cppt) ===\n");
        std::printf("  training:                          %7.2f s total  (%.3f s/epoch)\n",
                    train_s, train_s / epochs);
        std::printf("  inference, single image (batch=1): %7.2f us/image (median)\n", med_us);
        std::printf("  inference, full test set (10k):    %7.1f ms       (%.0f images/s)\n\n",
                    batch_ms, data.test.n * 1000.0 / batch_ms);
    }

    // Classify a handful of test digits and show them as ASCII art.
    std::printf("Sample predictions:\n");
    NoGradGuard ng;
    Tensor logits = model.logits(data.test.images).contiguous();
    const float*   lp = logits.data_ptr<float>();
    const int64_t* yp = data.test.labels.data_ptr<int64_t>();
    for (int64_t idx : {0, 1, 2, 42, 1234}) {
        const int64_t pred = argmax_row(lp + idx * 10, 10);
        std::printf("\n  predicted %lld   true %lld   %s\n",
                    static_cast<long long>(pred), static_cast<long long>(yp[idx]),
                    pred == yp[idx] ? "(correct)" : "(WRONG)");
        print_ascii(data.test.images, idx);
    }
    return 0;
}
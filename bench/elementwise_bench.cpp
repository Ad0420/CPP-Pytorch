// Microbenchmarks for the cppt ops: pure per-op cost in ns/op, with no Python
// binding overhead. Inputs are built once outside the timed region; each timed
// iteration is one op call, output allocation included, since that allocation is
// part of the real per-op cost we compare against PyTorch.

#include <benchmark/benchmark.h>

#include <vector>

#include <cppt/core/Tensor.h>
#include <cppt/dispatch/Op.h>

namespace {

using cppt::Tensor;

Tensor iota(std::vector<int64_t> sizes, float start = 1.f, float step = 1.f) {
    Tensor t = Tensor::empty(std::move(sizes));
    float* p = t.data_ptr<float>();
    for (int64_t i = 0; i < t.numel(); ++i)
        p[i] = start + step * static_cast<float>(i);
    return t;
}

void BM_add(benchmark::State& state) {
    const int64_t n = state.range(0);
    Tensor a = iota({n}), b = iota({n}, 2.f);
    for (auto _ : state) {
        Tensor c = cppt::add(a, b);
        benchmark::DoNotOptimize(c.data_ptr<float>());
    }
    state.SetItemsProcessed(state.iterations() * n);
}

// In-place add allocates no output. Comparing against BM_add isolates how much of
// the per-op cost is output allocation versus the kernel itself.
void BM_add_inplace(benchmark::State& state) {
    const int64_t n = state.range(0);
    Tensor a = iota({n}), b = iota({n}, 2.f);
    for (auto _ : state) {
        cppt::add_(a, b);
        benchmark::DoNotOptimize(a.data_ptr<float>());
    }
    state.SetItemsProcessed(state.iterations() * n);
}

void BM_mul(benchmark::State& state) {
    const int64_t n = state.range(0);
    Tensor a = iota({n}), b = iota({n}, 0.5f);
    for (auto _ : state) {
        Tensor c = cppt::mul(a, b);
        benchmark::DoNotOptimize(c.data_ptr<float>());
    }
    state.SetItemsProcessed(state.iterations() * n);
}

void BM_relu(benchmark::State& state) {
    const int64_t n = state.range(0);
    Tensor x = iota({n}, -static_cast<float>(n) / 2);  // spans negative and positive
    for (auto _ : state) {
        Tensor c = cppt::relu(x);
        benchmark::DoNotOptimize(c.data_ptr<float>());
    }
    state.SetItemsProcessed(state.iterations() * n);
}

void BM_sum(benchmark::State& state) {
    const int64_t n = state.range(0);
    Tensor x = iota({n});
    for (auto _ : state) {
        Tensor c = cppt::sum(x);
        benchmark::DoNotOptimize(c.data_ptr<float>());
    }
    state.SetItemsProcessed(state.iterations() * n);
}

void BM_matmul(benchmark::State& state) {
    const int64_t m = state.range(0);
    Tensor a = iota({m, m}), b = iota({m, m}, 0.25f);
    for (auto _ : state) {
        Tensor c = cppt::matmul(a, b);
        benchmark::DoNotOptimize(c.data_ptr<float>());
    }
    state.SetItemsProcessed(state.iterations() * m * m * m);
}

}  // namespace

BENCHMARK(BM_add)->Arg(1)->Arg(16)->Arg(128)->Arg(1024)->Arg(4096);
BENCHMARK(BM_add_inplace)->Arg(1)->Arg(16)->Arg(128)->Arg(1024)->Arg(4096);
BENCHMARK(BM_mul)->Arg(1)->Arg(16)->Arg(128)->Arg(1024)->Arg(4096);
BENCHMARK(BM_relu)->Arg(1)->Arg(16)->Arg(128)->Arg(1024)->Arg(4096);
BENCHMARK(BM_sum)->Arg(1)->Arg(16)->Arg(128)->Arg(1024)->Arg(4096);
BENCHMARK(BM_matmul)->Arg(8)->Arg(32)->Arg(64)->Arg(128);

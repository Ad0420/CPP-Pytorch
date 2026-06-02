// Scalar baselines for the elementwise and reduction ops. These naive loops are
// the floor the NEON kernels must beat; they also exercise the timing harness
// before any cppt op exists. Swap each body for cppt::add etc. as ops land.

#include <benchmark/benchmark.h>
#include <cstdint>
#include <vector>

namespace {

void add_loop(const float* a, const float* b, float* out, int64_t n) {
    for (int64_t i = 0; i < n; ++i) out[i] = a[i] + b[i];
}

void mul_loop(const float* a, const float* b, float* out, int64_t n) {
    for (int64_t i = 0; i < n; ++i) out[i] = a[i] * b[i];
}

void relu_loop(const float* x, float* out, int64_t n) {
    for (int64_t i = 0; i < n; ++i) out[i] = x[i] > 0.f ? x[i] : 0.f;
}

float sum_loop(const float* x, int64_t n) {
    float acc = 0.f;
    for (int64_t i = 0; i < n; ++i) acc += x[i];
    return acc;
}

void BM_add(benchmark::State& state) {
    const int64_t n = state.range(0);
    std::vector<float> a(n, 1.f), b(n, 2.f), out(n);
    for (auto _ : state) {
        add_loop(a.data(), b.data(), out.data(), n);
        benchmark::DoNotOptimize(out.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * n);
}

void BM_mul(benchmark::State& state) {
    const int64_t n = state.range(0);
    std::vector<float> a(n, 1.5f), b(n, 0.5f), out(n);
    for (auto _ : state) {
        mul_loop(a.data(), b.data(), out.data(), n);
        benchmark::DoNotOptimize(out.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * n);
}

void BM_relu(benchmark::State& state) {
    const int64_t n = state.range(0);
    std::vector<float> x(n), out(n);
    for (int64_t i = 0; i < n; ++i) x[i] = (i & 1) ? -1.f : 1.f;
    for (auto _ : state) {
        relu_loop(x.data(), out.data(), n);
        benchmark::DoNotOptimize(out.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * n);
}

void BM_sum(benchmark::State& state) {
    const int64_t n = state.range(0);
    std::vector<float> x(n, 1.f);
    for (auto _ : state) {
        benchmark::DoNotOptimize(sum_loop(x.data(), n));
    }
    state.SetItemsProcessed(state.iterations() * n);
}

}  // namespace

BENCHMARK(BM_add)->Arg(1)->Arg(16)->Arg(128)->Arg(1024)->Arg(4096);
BENCHMARK(BM_mul)->Arg(1)->Arg(16)->Arg(128)->Arg(1024)->Arg(4096);
BENCHMARK(BM_relu)->Arg(1)->Arg(16)->Arg(128)->Arg(1024)->Arg(4096);
BENCHMARK(BM_sum)->Arg(1)->Arg(16)->Arg(128)->Arg(1024)->Arg(4096);

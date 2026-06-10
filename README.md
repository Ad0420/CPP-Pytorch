# cppt

[![CI](https://github.com/Ad0420/CPP-Pytorch/actions/workflows/ci.yml/badge.svg)](https://github.com/Ad0420/CPP-Pytorch/actions/workflows/ci.yml)

**A from-scratch C++ tensor & autograd engine for Apple Silicon** — tensors, reverse-mode
autodiff, and hand-vectorized CPU kernels, built from the ground up with no Python in the
engine. On small-op CPU workloads and on an MNIST classifier, it **beats PyTorch** while
matching its accuracy.

~3,000 lines of C++20 · 89 tests passing · CPU (ARM NEON + Apple Accelerate)

---

## Highlights

- **Tensors** with zero-copy views, broadcasting, and strides (like PyTorch's `TensorImpl`).
- **Compile-time static dispatch** — the op layer resolves dtype/device at compile time; no
  per-op dynamic dispatcher.
- **Vectorized kernels** — ARM **NEON** SIMD for elementwise/reductions, Apple **Accelerate**
  (BLAS) for matmul, plus a fused `linear` (matmul + bias in one BLAS call).
- **Reverse-mode autograd** — it trains real models.
- **A real application** — an MNIST digit classifier at **97.6%** test accuracy.
- **Fast** — beats PyTorch on small ops and on the full MNIST task (numbers below).

## Benchmarks (M1 Pro, fp32)

### MNIST — a 784→128→10 MLP, vs out-of-the-box PyTorch
Same model, hyperparameters, and data; matching accuracy:

| Metric | cppt | PyTorch |
|---|---|---|
| Training (15 epochs) | **4.9 s** | 6.6 s |
| Inference, single image | **17.6 µs** | 18.3 µs |
| Inference, 10k batch | **2.1 ms** | 3.0 ms |
| Test accuracy | 97.58% | 97.66% |

cppt wins all three. Reproduce: `./build/examples/mnist` and `python examples/mnist_torch.py`.

### Small ops, vs `torch.eager` (called from Python)
The design target — where per-op overhead dominates:

| Op (small tensors) | cppt vs torch-eager |
|---|---|
| add / mul / relu | 1.1–1.3× faster |
| sum | 1.4–2× faster |
| matmul | 1.1–1.6× faster |

At large tensor sizes the work becomes compute-bound and the two converge.

## The MNIST demo

```
$ ./build/examples/mnist
epoch  1   train_loss 0.4204   test_acc 93.02%
   ...
epoch 15   train_loss 0.0553   test_acc 97.59%
Final test accuracy: 97.59%

Sample predictions:
  predicted 8   true 8   (correct)
            .#=
          =#@@@@@*
        .*@@+ :.*@@.
        ...
```

## How it works

Layered, like a miniature PyTorch:

```
core/      Tensor, Storage, strided views, broadcasting, TensorIterator, a caching allocator
dispatch/  compile-time static op dispatch (add, mul, relu, sum, matmul, softmax, linear, ...)
backend/   NEON CPU kernels + Apple Accelerate GEMM
autograd/  reverse-mode engine + per-op backward nodes
```

The performance came from **measuring, not guessing** — a benchmark harness times every op
against PyTorch. The key wins:

- cut per-op overhead ~6× (a caching allocator, a fast path in `TensorIterator`, and an inline
  small-vector for shapes/strides);
- a fused `linear` (matmul + bias in one `cblas_sgemm` call via the beta trick);
- a transposed-GEMM backward that passes transpose flags to BLAS instead of copying `Wᵀ`/`xᵀ`.

## Build & run

Requires macOS on Apple Silicon, a C++20 compiler (Apple Clang 15+), CMake ≥ 3.30, and
GoogleTest (`brew install googletest`).

```bash
cmake -B build
cmake --build build
ctest --test-dir build/tests     # 89 tests
./build/examples/mnist           # train the digit classifier (downloads MNIST on first run)
./build/examples/mlp_train       # a minimal autograd training demo
```

The PyTorch reference and the op-level benchmark harness live under `examples/` and `scripts/`
(Python + PyTorch).

## Scope & limitations

This is a focused engine, not a PyTorch replacement — and that's deliberate. It is **fp32 and
CPU only**, with a small op set (~15 ops; no conv, attention, normalization, or the long tail),
and single-threaded. Its measured wins are in the **small-op / low-latency** regime and on the
MLP above; for large multi-threaded training or the broader ML ecosystem, use PyTorch. The
value here is a clean, fast, correct, *understandable* implementation of a deep-learning
engine's core — that happens to beat PyTorch where it's built to.

## License

[MIT](LICENSE) © Advik Unni

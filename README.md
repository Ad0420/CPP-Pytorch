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

## Benchmarks (M1 Pro, fp32, median of 10 runs)

### MNIST — a 784→128→10 MLP vs PyTorch
Same model, hyperparameters, and data; matching accuracy. cppt is single-threaded, so PyTorch
is shown two ways: pinned to **1 core** (a fair single-thread comparison) and at its
**out-of-the-box** thread count (normal CPU usage).

| Metric | cppt | PyTorch (1 core) | PyTorch (out-of-the-box) |
|---|---|---|---|
| Training (15 epochs) | **2.8 s** | 3.6 s | 6.0 s |
| Inference, single image | **12.7 µs** | 14.7 µs | 14.6 µs |
| Inference, 10k batch | **2.1 ms** | 3.8 ms | 3.3 ms |
| Test accuracy | 97.58% | 97.66% | 97.66% |

cppt wins **every speed metric against both** configurations — how much faster (median of 10 runs):

| | vs PyTorch (1 core) | vs PyTorch (out-of-the-box) |
|---|---|---|
| Training (15 epochs) | **20% faster** | **53% faster** |
| Inference, single image | **13% faster** | **13% faster** |
| Inference, 10k batch | **45% faster** | **35% faster** |

Run-to-run spread is small — cppt training over 10 runs was 2.75 / 2.83 / 2.90 s (min / median / max).
Reproduce: `./build/examples/mnist` and `python examples/mnist_torch.py --threads 1` (omit the flag for out-of-the-box).

### Small ops, vs `torch.eager` (called from Python)
Numerically **identical** to PyTorch (exact parity, 0 error), and faster where per-op overhead dominates:

| Op (small tensors) | cppt vs torch-eager |
|---|---|
| add / mul / relu | 1.1–1.3× faster |
| sum | 1.4–2× faster |
| matmul | 1.1–1.7× faster |

At large tensor sizes the work becomes compute-bound and the two converge.

### Where cppt wins, and how
- **Tiny operations (add, multiply, sum…) — 1.1–2× faster.** cppt picks which kernel to run *at compile time* and reuses memory buffers, so each small op skips the per-call bookkeeping (dynamic dispatch, a fresh allocation) a general framework pays on every call.
- **Training — 20–53% faster.** The weight update is hand-vectorized with ARM **NEON** (4 numbers per CPU instruction, fused multiply-add), the forward pass carries almost no framework overhead, and being single-threaded avoids the thread-coordination cost that actually slows PyTorch down at small batch sizes.
- **Inference (single image & batch) — 13–45% faster.** A fused `linear` layer (matrix-multiply + bias in one BLAS call) plus minimal per-op overhead make the forward pass almost pure math.
- **Same answers.** Every op matches PyTorch exactly (0 numerical error) and the model reaches the same ~97.6% accuracy.

cppt does **not** win large multi-threaded workloads or breadth — it's fp32/CPU-only with ~15 ops (see [Scope & limitations](#scope--limitations)).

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
